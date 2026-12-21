func.func @k(%x: tensor<1x20x1x128xf32>, %p: tensor<1xi32>) -> tensor<1x20x1x128xf32> {
  %r = "tenzo.rope"(%x, %p) {theta = 500000.0 : f64} : (tensor<1x20x1x128xf32>, tensor<1xi32>) -> tensor<1x20x1x128xf32>
  return %r : tensor<1x20x1x128xf32>
}
