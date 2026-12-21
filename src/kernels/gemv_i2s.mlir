// The I2_S ternary GEMV of the engine: one description for every CPU target.
//
// tenzo-kernelc compiles this file once per hardware profile (src/context/KernelTarget.cpp). The profile supplies the vector
// width, the number of rows of the micro-kernel and the available dot-product instruction; nothing target-specific is
// allowed here. The semantics of tenzo.gemv_i2s and the weight layout are defined in src/dialect/TenzoOps.td.
module {
  func.func @tenzo_gemv_i2s(%weights: memref<?x?xi8>, %act: memref<?xi8>, %act_sum: i32, %scale: f32, %out: memref<?xf32>) {
    tenzo.gemv_i2s %weights, %act, %act_sum, %scale, %out : memref<?x?xi8>, memref<?xi8>, memref<?xf32>
    return
  }
}
