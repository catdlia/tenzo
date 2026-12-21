// LoweringProbe.cpp - how far do the existing Tenzo passes take one op for a given target?
//   tenzo-kernelc probe <file.mlir> <pipeline: linalg|explicit> <triple> <cpu> <features> [out.s]
// Prints one line: PROBE,<file>,<pipeline>,<triple>,<cpu>,<stage reached>,<detail>
// Stages: parse < tenzo-pass < bufferize < llvm-dialect < llvm-ir < codegen < asm (asm = success).
#include "context/HardwareProfile.h"
#include "dialect/TenzoDialect.h"
#include "passes/Passes.h"

#include "mlir/Conversion/BufferizationToMemRef/BufferizationToMemRef.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include <string>

namespace tenzo {

int runLoweringProbe(mlir::MLIRContext &ctx, int argc, char **argv) {
    if (argc < 5) {
        llvm::errs() << "usage: tenzo-kernelc probe <file.mlir> <linalg|explicit> <triple> <cpu> <features> [out.s]\n";
        return 2;
    }
    const std::string file = argv[0], pipeline = argv[1], triple = argv[2], cpu = argv[3], features = argv[4];
    const std::string base = file.substr(file.find_last_of('/') + 1);
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &d) {
        if (diag.empty() && d.getSeverity() == mlir::DiagnosticSeverity::Error) diag = d.str();
        return mlir::success();
    });
    auto done = [&](const char *stage, std::string detail) {
        for (char &c : detail) if (c == '\n' || c == ',') c = ' ';
        llvm::outs() << "\nPROBE," << base << "," << pipeline << "," << triple << "," << cpu << "," << stage << ","
                     << detail.substr(0, 200) << "\n";
        llvm::outs().flush();
        return std::string(stage) == "asm" ? 0 : 1;
    };
    llvm::InitializeAllTargetInfos(); llvm::InitializeAllTargets(); llvm::InitializeAllTargetMCs();
    llvm::InitializeAllAsmPrinters();
    registerAllTenzoDialectTranslations(ctx);

    auto m = mlir::parseSourceFile<mlir::ModuleOp>(file, &ctx);
    if (!m) return done("parse", diag);
    {
        mlir::PassManager pm(&ctx);
        if (pipeline == "linalg") addTenzoToLinalgPass(pm);
        else addExplicitMicroKernelPass(pm, MicroKernelParams{});
        if (mlir::failed(pm.run(*m))) return done("tenzo-pass", diag);
    }
    {
        bool left = false;
        m->walk([&](mlir::Operation *op) { left |= op->getName().getDialectNamespace() == "tenzo"; });
        if (left) return done("tenzo-pass", "tenzo op left after the pass");
        mlir::PassManager pm(&ctx);
        addTenzoBufferizationPasses(pm);
        if (mlir::failed(pm.run(*m))) return done("bufferize", diag);
    }
    {
        mlir::PassManager pm(&ctx);
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createConvertBufferizationToMemRefPass());
        pm.addPass(mlir::createReconcileUnrealizedCastsPass());
        addTenzoToLLVMPasses(pm, false, {4, 16, 16}, false, false);
        if (mlir::failed(pm.run(*m))) return done("llvm-dialect", diag);
    }
    llvm::LLVMContext lctx;
    struct H : llvm::DiagnosticHandler {   // instruction-selection errors arrive here
        std::string &s; explicit H(std::string &x) : s(x) {}
        bool handleDiagnostics(const llvm::DiagnosticInfo &d) override {
            if (d.getSeverity() == llvm::DS_Error) { llvm::raw_string_ostream os(s); llvm::DiagnosticPrinterRawOStream p(os); d.print(p); }
            return true;
        }
    };
    std::string cg;
    lctx.setDiagnosticHandler(std::make_unique<H>(cg));
    auto lm = mlir::translateModuleToLLVMIR(*m, lctx);
    if (!lm) return done("llvm-ir", diag);
    std::string err;
    const llvm::Target *t = llvm::TargetRegistry::lookupTarget(triple, err);
    if (!t) return done("codegen", err);
    std::unique_ptr<llvm::TargetMachine> tm(t->createTargetMachine(llvm::Triple(triple), cpu, features, {}, llvm::Reloc::PIC_,
                                                                  std::nullopt, llvm::CodeGenOptLevel::Aggressive));
    lm->setDataLayout(tm->createDataLayout());
    lm->setTargetTriple(llvm::Triple(triple));
    // A target intrinsic of another architecture can only become an unresolved external call: say so instead of "success".
    const bool x86 = llvm::Triple(triple).isX86();
    std::string foreign;
    for (const llvm::Function &f : *lm)
        if ((!x86 && f.getName().starts_with("llvm.x86.")) || (x86 && f.getName().starts_with("llvm.aarch64."))) foreign = f.getName().str();
    if (!foreign.empty()) return done("codegen", "IR calls foreign intrinsic " + foreign);
    if (auto e = mlir::makeOptimizingTransformer(3, 0, tm.get())(lm.get())) return done("llvm-ir", llvm::toString(std::move(e)));
    std::error_code ec;
    llvm::raw_fd_ostream os(argc > 5 ? argv[5] : "/dev/null", ec);
    llvm::legacy::PassManager lpm;
    if (tm->addPassesToEmitFile(lpm, os, nullptr, llvm::CodeGenFileType::AssemblyFile)) return done("codegen", "cannot emit asm");
    lpm.run(*lm);
    if (!cg.empty()) return done("codegen", cg);
    return done("asm", "");
}

} // namespace tenzo
