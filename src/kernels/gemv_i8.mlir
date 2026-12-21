// The LM head of the engine (int8 matrix x int8 vector, one scale per row): one description for every CPU target.
//
// Compiled by tenzo-kernelc like gemv_i2s.mlir; nothing target-specific is allowed here. The semantics of tenzo.gemv_i8 are
// defined in src/dialect/TenzoOps.td.
module {
  func.func @tenzo_gemv_i8(%weights: memref<?x?xi8>, %act: memref<?xi8>, %act_scale: f32, %row_scale: memref<?xf32>, %out: memref<?xf32>) {
    tenzo.gemv_i8 %weights, %act, %act_scale, %row_scale, %out : memref<?x?xi8>, memref<?xi8>, memref<?xf32>, memref<?xf32>
    return
  }
}
