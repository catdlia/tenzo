func.func @k(%x: tensor<1x1x2560xf32>, %w: tensor<2560xf32>) -> tensor<1x1x2560xf32> {
  %r = "tenzo.rmsnorm"(%x, %w) {eps = 1.0e-05 : f32} : (tensor<1x1x2560xf32>, tensor<2560xf32>) -> tensor<1x1x2560xf32>
  return %r : tensor<1x1x2560xf32>
}
