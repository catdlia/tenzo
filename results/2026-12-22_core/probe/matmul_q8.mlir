func.func @k(%x: tensor<1x1x2560xf32>, %w: tensor<1024x2560xi8>, %s: tensor<1024xf32>) -> tensor<1x1x1024xf32> {
  %r = "tenzo.matmul_q8"(%x, %w, %s) : (tensor<1x1x2560xf32>, tensor<1024x2560xi8>, tensor<1024xf32>) -> tensor<1x1x1024xf32>
  return %r : tensor<1x1x1024xf32>
}
