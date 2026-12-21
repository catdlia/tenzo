// GemvI2SLowering.cpp - tenzo.gemv_i2s -> scf + vector + arith for a given KernelTarget.
//
// Shape of the generated code (MR = target.rows, VB = vector bytes):
//   for r in rows step MR, then a one-row loop for the tail
//     for chunk of blocks                       (16-bit rules only)
//       acc16 = 0
//       for block in chunk                      load 4 activation planes once, shared by the MR rows
//         acc16[row] += u(row, plane) * act(plane)
//       acc32[row] += extend(acc16[row])
//     out[r + row] = f32(sum(acc32[row]) - act_sum) * scale
// The chunk length is derived from the value ranges on the op so that 16-bit lanes cannot overflow.
//
// Target-specific knowledge is confined to emitDot(): which instruction multiplies and adds. Everything else is generic.
#include "context/KernelTarget.h"
#include "dialect/TenzoDialect.h"
#include "passes/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

constexpr int64_t kPlanes = 4; // 2-bit fields per byte

class GemvI2SEmitter {
public:
    GemvI2SEmitter(tenzo::GemvI2SOp op, const tenzo::KernelTarget &target) : op(op), t(target), b(op) {}

    LogicalResult run() {
        vb = t.vectorBits / 8;
        blockBytes = op.getBlockInputs() / kPlanes;
        if (op.getBlockInputs() % kPlanes || blockBytes % vb || vb % 16)
            return op.emitError("block of ") << blockBytes << " bytes does not split into " << vb << "-byte vectors";
        parts = blockBytes / vb;
        const bool wide = t.dot == tenzo::DotRule::Dpbusd || t.dot == tenzo::DotRule::Sdot;
        accPerRow = t.dot == tenzo::DotRule::Widen ? 2 : 1;
        // Products that land in one 16-bit lane per block: every byte product of the block, spread over accPerRow vectors.
        const int64_t lanes16 = accPerRow * vb / 2;
        const int64_t perLane = op.getBlockInputs() / lanes16;
        chunkBlocks = wide ? 0 : (int64_t(1) << 15) / (perLane * op.getWeightMax() * op.getActAbsMax());
        if (!wide && chunkBlocks < 1) return op.emitError("value ranges do not fit 16-bit accumulation");

        i8v = VectorType::get({vb}, b.getI8Type());
        i16v = VectorType::get({vb / 2}, b.getI16Type());
        i32v = VectorType::get({vb / 4}, b.getI32Type());

        Location loc = op.getLoc();
        c0 = idx(0); c1 = idx(1);
        Value rows = b.create<memref::DimOp>(loc, op.getWeights(), 0);
        Value rowBytes = b.create<memref::DimOp>(loc, op.getWeights(), 1);
        nBlocks = b.create<arith::DivUIOp>(loc, rowBytes, idx(blockBytes));
        Value mr = idx(t.rows);
        Value tail = b.create<arith::RemUIOp>(loc, rows, mr);
        Value mainRows = b.create<arith::SubIOp>(loc, rows, tail);
        rowLoop(c0, mainRows, mr, t.rows);
        rowLoop(mainRows, rows, c1, 1);
        op.erase();
        return success();
    }

private:
    tenzo::GemvI2SOp op;
    const tenzo::KernelTarget &t;
    OpBuilder b;
    int64_t vb = 0, blockBytes = 0, parts = 0, accPerRow = 0, chunkBlocks = 0;
    VectorType i8v, i16v, i32v;
    Value c0, c1, nBlocks;

    Value idx(int64_t v) { return b.create<arith::ConstantIndexOp>(op.getLoc(), v); }
    Value splat(VectorType ty, int64_t v) {
        return b.create<arith::ConstantOp>(op.getLoc(), ty, DenseElementsAttr::get(ty, b.getIntegerAttr(ty.getElementType(), v)));
    }
    Value add(Value x, Value y) { return b.create<arith::AddIOp>(op.getLoc(), x, y); }
    Value half(Value v, bool high) { // low/high half of a vector as its own vector
        auto ty = cast<VectorType>(v.getType());
        const int64_t n = ty.getNumElements() / 2;
        return b.create<vector::ExtractStridedSliceOp>(op.getLoc(), v, ArrayRef<int64_t>{high ? n : 0}, ArrayRef<int64_t>{n},
                                                       ArrayRef<int64_t>{1});
    }
    Value intrinsic(StringRef name, Type res, ValueRange args) {
        return b.create<LLVM::CallIntrinsicOp>(op.getLoc(), res, b.getStringAttr(name), args).getResult(0);
    }

    void rowLoop(Value lo, Value hi, Value step, int64_t nr) {
        Location loc = op.getLoc();
        auto loop = b.create<scf::ForOp>(loc, lo, hi, step);
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(loop.getBody());
        SmallVector<Value> rowIdx;
        for (int64_t i = 0; i < nr; ++i) rowIdx.push_back(add(loop.getInductionVar(), idx(i)));

        SmallVector<Value> acc32(nr, splat(i32v, 0));
        if (chunkBlocks == 0) {
            acc32 = blockLoop(c0, nBlocks, rowIdx, acc32);
        } else {
            auto chunks = b.create<scf::ForOp>(loc, c0, nBlocks, idx(chunkBlocks), acc32);
            {
                OpBuilder::InsertionGuard g2(b);
                b.setInsertionPointToStart(chunks.getBody());
                Value lo2 = chunks.getInductionVar();
                Value hi2 = b.create<arith::MinUIOp>(loc, add(lo2, idx(chunkBlocks)), nBlocks);
                auto acc16 = blockLoop(lo2, hi2, rowIdx, SmallVector<Value>(nr * accPerRow, splat(i16v, 0)));
                SmallVector<Value> next(chunks.getRegionIterArgs());
                for (int64_t i = 0; i < nr * accPerRow; ++i)
                    for (bool h : {false, true})
                        next[i / accPerRow] = add(next[i / accPerRow], b.create<arith::ExtSIOp>(loc, i32v, half(acc16[i], h)));
                b.create<scf::YieldOp>(loc, next);
            }
            acc32.assign(chunks.getResults().begin(), chunks.getResults().end());
        }
        for (int64_t i = 0; i < nr; ++i) {
            Value s = b.create<vector::ReductionOp>(loc, vector::CombiningKind::ADD, acc32[i]);
            s = b.create<arith::SubIOp>(loc, s, op.getActSum());
            Value f = b.create<arith::SIToFPOp>(loc, b.getF32Type(), s);
            b.create<memref::StoreOp>(loc, b.create<arith::MulFOp>(loc, f, op.getScale()), op.getOut(), ValueRange{rowIdx[i]});
        }
    }

    // Blocks [lo, hi): accumulates into `init` (accPerRow vectors per row, or one i32 vector per row for 4-way dot rules).
    SmallVector<Value> blockLoop(Value lo, Value hi, ArrayRef<Value> rowIdx, ArrayRef<Value> init) {
        Location loc = op.getLoc();
        auto loop = b.create<scf::ForOp>(loc, lo, hi, c1, ValueRange(init));
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(loop.getBody());
        Value wOff = b.create<arith::MulIOp>(loc, loop.getInductionVar(), idx(blockBytes));
        Value aOff = b.create<arith::MulIOp>(loc, loop.getInductionVar(), idx(op.getBlockInputs()));
        SmallVector<Value> act; // [part][plane]
        for (int64_t p = 0; p < parts; ++p)
            for (int64_t s = 0; s < kPlanes; ++s)
                act.push_back(b.create<vector::LoadOp>(loc, i8v, op.getAct(), ValueRange{add(aOff, idx(s * blockBytes + p * vb))}));
        Value mask = splat(i8v, 3);
        SmallVector<Value> acc(loop.getRegionIterArgs());
        for (size_t r = 0; r < rowIdx.size(); ++r) {
            MutableArrayRef<Value> rowAcc = MutableArrayRef<Value>(acc).slice(r * accPerRow, accPerRow);
            for (int64_t p = 0; p < parts; ++p) {
                Value bytes = b.create<vector::LoadOp>(loc, i8v, op.getWeights(), ValueRange{rowIdx[r], add(wOff, idx(p * vb))});
                SmallVector<Value> u;
                for (int64_t s = 0; s < kPlanes; ++s) {
                    Value x = s ? b.create<arith::ShRUIOp>(loc, bytes, splat(i8v, 2 * s)).getResult() : bytes;
                    u.push_back(b.create<arith::AndIOp>(loc, x, mask));
                }
                emitDot(u, ArrayRef<Value>(act).slice(p * kPlanes, kPlanes), rowAcc);
            }
        }
        b.create<scf::YieldOp>(loc, acc);
        return SmallVector<Value>(loop.getResults().begin(), loop.getResults().end());
    }

    // acc += sum over planes of u[s] * a[s]; how products are grouped into lanes is up to the rule.
    void emitDot(ArrayRef<Value> u, ArrayRef<Value> a, MutableArrayRef<Value> acc) {
        Location loc = op.getLoc();
        switch (t.dot) {
        case tenzo::DotRule::Widen: {
            auto wide = VectorType::get({vb / 2}, b.getI16Type());
            for (int64_t s = 0; s < kPlanes; ++s)
                for (int h = 0; h < 2; ++h) {
                    Value x = b.create<arith::ExtUIOp>(loc, wide, half(u[s], h));
                    Value y = b.create<arith::ExtSIOp>(loc, wide, half(a[s], h));
                    acc[h] = add(acc[h], b.create<arith::MulIOp>(loc, x, y));
                }
            return;
        }
        case tenzo::DotRule::Maddubs: {
            Value sum;
            for (int64_t s = 0; s < kPlanes; ++s) {
                Value p = intrinsic("llvm.x86.avx2.pmadd.ub.sw", i16v, {u[s], a[s]});
                sum = sum ? add(sum, p) : p;
            }
            acc[0] = add(acc[0], sum);
            return;
        }
        case tenzo::DotRule::Dpbusd:
            for (int64_t s = 0; s < kPlanes; ++s)
                acc[0] = intrinsic("llvm.x86.avx512.vpdpbusd.256", i32v,
                                   {acc[0], b.create<vector::BitCastOp>(loc, i32v, u[s]), b.create<vector::BitCastOp>(loc, i32v, a[s])});
            return;
        case tenzo::DotRule::Sdot:
            for (int64_t s = 0; s < kPlanes; ++s)
                acc[0] = intrinsic("llvm.aarch64.neon.sdot.v4i32.v16i8", i32v, {acc[0], u[s], a[s]});
            return;
        }
    }
};

struct LowerGemvI2SPass : public PassWrapper<LowerGemvI2SPass, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGemvI2SPass)
    tenzo::KernelTarget target;
    explicit LowerGemvI2SPass(const tenzo::KernelTarget &t) : target(t) {}

    StringRef getArgument() const override { return "tenzo-lower-gemv-i2s"; }
    void getDependentDialects(DialectRegistry &r) const override {
        r.insert<arith::ArithDialect, LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
    }
    void runOnOperation() override {
        SmallVector<tenzo::GemvI2SOp> ops;
        getOperation().walk([&](tenzo::GemvI2SOp op) { ops.push_back(op); });
        for (tenzo::GemvI2SOp op : ops)
            if (failed(GemvI2SEmitter(op, target).run())) return signalPassFailure();
    }
};

} // namespace

void tenzo::addGemvI2SLoweringPass(mlir::OpPassManager &pm, const tenzo::KernelTarget &target) {
    pm.addNestedPass<func::FuncOp>(std::make_unique<LowerGemvI2SPass>(target));
}
