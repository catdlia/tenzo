func.func @k(%q: tensor<1x20x1x128xf32>, %k: tensor<1x5x1024x128xf32>, %v: tensor<1x5x1024x128xf32>, %p: tensor<1xi32>) -> tensor<1x20x1x128xf32> {
  %r = "tenzo.attention"(%q, %k, %v, %p) : (tensor<1x20x1x128xf32>, tensor<1x5x1024x128xf32>, tensor<1x5x1024x128xf32>, tensor<1xi32>) -> tensor<1x20x1x128xf32>
  return %r : tensor<1x20x1x128xf32>
}
