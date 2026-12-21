// KernelEmitter.h - small helpers shared by the lowerings of runtime kernels (GemvI2SLowering.cpp, GemvI8Lowering.cpp).
#pragma once

#include "context/KernelTarget.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

namespace tenzo {

class KernelEmitter {
protected:
    KernelEmitter(mlir::Operation *at, const KernelTarget &target) : t(target), b(at), root(at->getLoc()) {}

    const KernelTarget &t;
    mlir::OpBuilder b;
    mlir::Location root;

    mlir::Value idx(int64_t v) { return b.create<mlir::arith::ConstantIndexOp>(root, v); }
    mlir::Value splat(mlir::VectorType ty, int64_t v) {
        return b.create<mlir::arith::ConstantOp>(root, ty, mlir::DenseElementsAttr::get(ty, b.getIntegerAttr(ty.getElementType(), v)));
    }
    mlir::Value add(mlir::Value x, mlir::Value y) { return b.create<mlir::arith::AddIOp>(root, x, y); }
    mlir::Value half(mlir::Value v, bool high) { // low/high half of a vector as its own vector
        auto ty = mlir::cast<mlir::VectorType>(v.getType());
        const int64_t n = ty.getNumElements() / 2;
        return b.create<mlir::vector::ExtractStridedSliceOp>(root, v, llvm::ArrayRef<int64_t>{high ? n : 0}, llvm::ArrayRef<int64_t>{n},
                                                             llvm::ArrayRef<int64_t>{1});
    }
    mlir::Value intrinsic(llvm::StringRef name, mlir::Type res, mlir::ValueRange args) {
        return b.create<mlir::LLVM::CallIntrinsicOp>(root, res, b.getStringAttr(name), args).getResult(0);
    }
};

} // namespace tenzo
