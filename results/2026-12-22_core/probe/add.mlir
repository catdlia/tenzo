func.func @k(%x: tensor<1x1x2560xf32>, %y: tensor<1x1x2560xf32>) -> tensor<1x1x2560xf32> {
  %r = "tenzo.add"(%x, %y) : (tensor<1x1x2560xf32>, tensor<1x1x2560xf32>) -> tensor<1x1x2560xf32>
  return %r : tensor<1x1x2560xf32>
}
