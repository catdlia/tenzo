// GemvI8Lowering.cpp - tenzo.gemv_i8 -> scf + vector + arith for a given KernelTarget.
//
//   act_sum = sum(act)                          (rules with an unsigned operand only)
//   for r in rows step MR, then a one-row loop for the tail
//     for block of 32 inputs                    load the activations once, shared by the MR rows
//       acc32[row] += w(row) * act
//     out[r + row] = f32(sum(acc32[row]) - correction) * (act_scale * row_scale[r + row])
//
// Target-specific knowledge is confined to emitDot() and the unsigned-operand correction it needs (vpdpbusd).
#include "dialect/TenzoDialect.h"
#include "passes/KernelEmitter.h"
#include "passes/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

constexpr int64_t kBlock = 32; // inputs per iteration; K must be a multiple of it

class GemvI8Emitter : tenzo::KernelEmitter {
public:
    GemvI8Emitter(tenzo::GemvI8Op op, const tenzo::KernelTarget &target) : KernelEmitter(op, target), op(op) {}

    LogicalResult run() {
        vb = t.vectorBits / 8;
        if (vb % 16 || kBlock % vb) return op.emitError("block of ") << kBlock << " inputs does not split into " << vb << "-byte vectors";
        // two products share a 16-bit lane in the Widen rule
        if (t.dot == tenzo::DotRule::Widen && 2 * op.getWeightAbsMax() * op.getActAbsMax() > 32767)
            return op.emitError("value ranges do not fit 16-bit pair sums");
        i8v = VectorType::get({vb}, b.getI8Type());
        i16v = VectorType::get({vb / 2}, b.getI16Type());
        i32v = VectorType::get({vb / 4}, b.getI32Type());

        Location loc = op.getLoc();
        Value c0 = idx(0), c1 = idx(1);
        Value rows = b.create<memref::DimOp>(loc, op.getWeights(), 0);
        K = b.create<memref::DimOp>(loc, op.getWeights(), 1);
        if (t.dot == tenzo::DotRule::Dpbusd) {   // (w + 128) * a = w * a + 128 * a
            auto loop = b.create<scf::ForOp>(loc, c0, K, idx(vb), ValueRange{splat(i32v, 0)});
            {
                OpBuilder::InsertionGuard g(b);
                b.setInsertionPointToStart(loop.getBody());
                Value a = b.create<vector::LoadOp>(loc, i8v, op.getAct(), ValueRange{loop.getInductionVar()});
                b.create<scf::YieldOp>(loc, dpbusd(loop.getRegionIterArg(0), splat(i8v, 1), a));
            }
            Value sum = b.create<vector::ReductionOp>(loc, vector::CombiningKind::ADD, loop.getResult(0));
            correction = b.create<arith::ShLIOp>(loc, sum, b.create<arith::ConstantIntOp>(loc, 7, 32));
        }
        Value mr = idx(t.rows);
        Value mainRows = b.create<arith::SubIOp>(loc, rows, b.create<arith::RemUIOp>(loc, rows, mr));
        rowLoop(c0, mainRows, mr, t.rows);
        rowLoop(mainRows, rows, c1, 1);
        op.erase();
        return success();
    }

private:
    tenzo::GemvI8Op op;
    int64_t vb = 0;
    VectorType i8v, i16v, i32v;
    Value K, correction;

    Value ext16(Value v) { return b.create<arith::ExtSIOp>(root, i16v, v); }
    Value dpbusd(Value acc, Value u, Value s) {
        return intrinsic("llvm.x86.avx512.vpdpbusd.256", i32v,
                         {acc, b.create<vector::BitCastOp>(root, i32v, u), b.create<vector::BitCastOp>(root, i32v, s)});
    }

    void rowLoop(Value lo, Value hi, Value step, int64_t nr) {
        Location loc = op.getLoc();
        auto rowsLoop = b.create<scf::ForOp>(loc, lo, hi, step);
        OpBuilder::InsertionGuard g(b);
        b.setInsertionPointToStart(rowsLoop.getBody());
        SmallVector<Value> row;
        for (int64_t i = 0; i < nr; ++i) row.push_back(add(rowsLoop.getInductionVar(), idx(i)));

        auto loop = b.create<scf::ForOp>(loc, idx(0), K, idx(kBlock), SmallVector<Value>(nr, splat(i32v, 0)));
        {
            OpBuilder::InsertionGuard g2(b);
            b.setInsertionPointToStart(loop.getBody());
            SmallVector<Value> acc(loop.getRegionIterArgs());
            for (int64_t p = 0; p < kBlock / vb; ++p) {
                Value k = add(loop.getInductionVar(), idx(p * vb));
                Value a = b.create<vector::LoadOp>(loc, i8v, op.getAct(), ValueRange{k});
                for (int64_t i = 0; i < nr; ++i)
                    acc[i] = emitDot(acc[i], b.create<vector::LoadOp>(loc, i8v, op.getWeights(), ValueRange{row[i], k}), a);
            }
            b.create<scf::YieldOp>(loc, acc);
        }
        for (int64_t i = 0; i < nr; ++i) {
            Value s = b.create<vector::ReductionOp>(loc, vector::CombiningKind::ADD, loop.getResult(i));
            if (correction) s = b.create<arith::SubIOp>(loc, s, correction);
            Value f = b.create<arith::SIToFPOp>(loc, b.getF32Type(), s);
            Value rs = b.create<memref::LoadOp>(loc, op.getRowScale(), ValueRange{row[i]});
            Value scale = b.create<arith::MulFOp>(loc, op.getActScale(), rs);
            b.create<memref::StoreOp>(loc, b.create<arith::MulFOp>(loc, f, scale), op.getOut(), ValueRange{row[i]});
        }
    }

    // acc + sum of w * a over groups of lanes; the grouping is up to the rule.
    Value emitDot(Value acc, Value w, Value a) {
        Location loc = op.getLoc();
        switch (t.dot) {
        case tenzo::DotRule::Widen: {
            Value lo = b.create<arith::MulIOp>(loc, ext16(half(w, false)), ext16(half(a, false)));
            Value hi = b.create<arith::MulIOp>(loc, ext16(half(w, true)), ext16(half(a, true)));
            Value pair = add(lo, hi);
            for (bool h : {false, true}) acc = add(acc, b.create<arith::ExtSIOp>(loc, i32v, half(pair, h)));
            return acc;
        }
        case tenzo::DotRule::Maddubs:   // AVX2 family; both operands are signed, so the 16-bit member of the family is used
            for (bool h : {false, true}) acc = add(acc, intrinsic("llvm.x86.avx2.pmadd.wd", i32v, {ext16(half(w, h)), ext16(half(a, h))}));
            return acc;
        case tenzo::DotRule::Dpbusd:
            return dpbusd(acc, b.create<arith::XOrIOp>(loc, w, splat(i8v, -128)), a);
        case tenzo::DotRule::Sdot:
            return intrinsic("llvm.aarch64.neon.sdot.v4i32.v16i8", i32v, {acc, w, a});
        }
        llvm_unreachable("unknown DotRule");
    }
};

struct LowerGemvI8Pass : public PassWrapper<LowerGemvI8Pass, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGemvI8Pass)
    tenzo::KernelTarget target;
    explicit LowerGemvI8Pass(const tenzo::KernelTarget &t) : target(t) {}

    StringRef getArgument() const override { return "tenzo-lower-gemv-i8"; }
    void getDependentDialects(DialectRegistry &r) const override {
        r.insert<arith::ArithDialect, LLVM::LLVMDialect, memref::MemRefDialect, scf::SCFDialect, vector::VectorDialect>();
    }
    void runOnOperation() override {
        SmallVector<tenzo::GemvI8Op> ops;
        getOperation().walk([&](tenzo::GemvI8Op op) { ops.push_back(op); });
        for (tenzo::GemvI8Op op : ops)
            if (failed(GemvI8Emitter(op, target).run())) return signalPassFailure();
    }
};

} // namespace

void tenzo::addGemvI8LoweringPass(mlir::OpPassManager &pm, const tenzo::KernelTarget &target) {
    pm.addNestedPass<func::FuncOp>(std::make_unique<LowerGemvI8Pass>(target));
}
