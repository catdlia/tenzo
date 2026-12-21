// tenzo_kernelc.cpp - ahead-of-time kernel compiler driver (build-time tool; the engine never links LLVM).
#include "context/TenzoContext.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"
#include <cstring>

namespace tenzo {
int runLoweringProbe(mlir::MLIRContext &ctx, int argc, char **argv);
}

int main(int argc, char **argv) {
    mlir::MLIRContext ctx;
    if (argc > 1 && !std::strcmp(argv[1], "probe")) {
        tenzo::registerAllDialects(ctx);
        return tenzo::runLoweringProbe(ctx, argc - 2, argv + 2);
    }
    llvm::errs() << "usage: tenzo-kernelc probe ...\n";
    return 2;
}
