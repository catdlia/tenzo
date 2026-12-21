func.func @k(%x: tensor<1x1x2560xf32>) -> tensor<1x1x2560xf32> {
  %r = "tenzo.relu2"(%x) : (tensor<1x1x2560xf32>) -> tensor<1x1x2560xf32>
  return %r : tensor<1x1x2560xf32>
}
