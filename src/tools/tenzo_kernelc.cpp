// tenzo_kernelc.cpp - ahead-of-time kernel compiler (build-time tool; the engine never links LLVM).
//   tenzo-kernelc compile <kernel.mlir> --target <name> -o <file> [--emit obj|asm|llvm|mlir]
//   tenzo-kernelc targets
//   tenzo-kernelc probe ...           (LoweringProbe.cpp: how far the older passes take one op)
// Every function of the module gets the suffix _<target>, so several variants can be linked into one binary.
#include "context/KernelTarget.h"
#include "context/TenzoContext.h"
#include "dialect/TenzoDialect.h"
#include "passes/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"

#include <cstring>
#include <string>

namespace tenzo {
int runLoweringProbe(mlir::MLIRContext &ctx, int argc, char **argv);
}

static int fail(const std::string &msg) {
    llvm::errs() << "tenzo-kernelc: error: " << msg << "\n";
    return 1;
}

static int compile(mlir::MLIRContext &ctx, const std::string &in, const tenzo::KernelTarget &target, const std::string &out,
                   const std::string &emit) {
    auto m = mlir::parseSourceFile<mlir::ModuleOp>(in, &ctx);
    if (!m) return fail("cannot parse " + in);
    for (auto f : m->getOps<mlir::func::FuncOp>()) f.setSymName((f.getSymName() + "_" + target.name).str());

    std::error_code ec;
    llvm::raw_fd_ostream os(out, ec, emit == "obj" ? llvm::sys::fs::OF_None : llvm::sys::fs::OF_Text);
    if (ec) return fail("cannot write " + out + ": " + ec.message());

    mlir::PassManager pm(&ctx);
    tenzo::addGemvI2SLoweringPass(pm, target);
    tenzo::addGemvI8LoweringPass(pm, target);
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    pm.addPass(mlir::createLoopInvariantCodeMotionPass());
    if (mlir::failed(pm.run(*m))) return fail("kernel lowering failed");
    if (emit == "mlir") { m->print(os); return 0; }

    mlir::PassManager lp(&ctx);
    tenzo::addTenzoToLLVMPasses(lp, false, {4, 16, 16}, false, false);
    if (mlir::failed(lp.run(*m))) return fail("lowering to the LLVM dialect failed");

    llvm::LLVMContext lctx;
    auto lm = mlir::translateModuleToLLVMIR(*m, lctx);
    if (!lm) return fail("translation to LLVM IR failed");

    std::string err;
    const llvm::Target *t = llvm::TargetRegistry::lookupTarget(target.triple, err);
    if (!t) return fail(err);
    std::unique_ptr<llvm::TargetMachine> tm(t->createTargetMachine(llvm::Triple(target.triple), target.cpu, target.features, {},
                                                                  llvm::Reloc::PIC_, std::nullopt, llvm::CodeGenOptLevel::Aggressive));
    lm->setDataLayout(tm->createDataLayout());
    lm->setTargetTriple(llvm::Triple(target.triple));
    if (auto e = mlir::makeOptimizingTransformer(3, 0, tm.get())(lm.get())) return fail(llvm::toString(std::move(e)));
    if (emit == "llvm") { lm->print(os, nullptr); return 0; }

    llvm::legacy::PassManager cg;
    const auto type = emit == "asm" ? llvm::CodeGenFileType::AssemblyFile : llvm::CodeGenFileType::ObjectFile;
    if (tm->addPassesToEmitFile(cg, os, nullptr, type)) return fail("target cannot emit this file type");
    cg.run(*lm);
    os.flush();
    return os.has_error() ? fail("write error on " + out) : 0;
}

int main(int argc, char **argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "targets") {
        for (const auto &t : tenzo::getKernelTargets()) llvm::outs() << t.name << " " << t.triple << " " << t.cpu << " " << t.features << "\n";
        return 0;
    }
    mlir::MLIRContext ctx;
    tenzo::registerAllDialects(ctx);
    if (cmd == "probe") return tenzo::runLoweringProbe(ctx, argc - 2, argv + 2);
    if (cmd == "compile" && argc > 2) {
        std::string target, out, emit = "obj";
        for (int i = 3; i + 1 < argc; i += 2) {
            const std::string a = argv[i];
            if (a == "--target") target = argv[i + 1];
            else if (a == "-o") out = argv[i + 1];
            else if (a == "--emit") emit = argv[i + 1];
            else return fail("unknown option " + a);
        }
        const tenzo::KernelTarget *t = tenzo::findKernelTarget(target);
        if (!t) return fail("unknown target '" + target + "' (see: tenzo-kernelc targets)");
        if (out.empty()) return fail("-o is required");
        if (emit != "obj" && emit != "asm" && emit != "llvm" && emit != "mlir") return fail("unknown --emit " + emit);
        llvm::InitializeAllTargetInfos(); llvm::InitializeAllTargets(); llvm::InitializeAllTargetMCs(); llvm::InitializeAllAsmPrinters();
        return compile(ctx, argv[2], *t, out, emit);
    }
    llvm::errs() << "usage: tenzo-kernelc compile <kernel.mlir> --target <name> -o <file> [--emit obj|asm|llvm|mlir]\n"
                    "       tenzo-kernelc targets | probe ...\n";
    return 2;
}
