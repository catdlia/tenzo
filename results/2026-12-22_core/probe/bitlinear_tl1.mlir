func.func @k(%x: tensor<1x1x2560xf32>, %w: tensor<10x1280x32xi8>, %s: f32) -> tensor<1x1x640xf32> {
  %r = "tenzo.bitlinear_tl1"(%x, %w, %s) : (tensor<1x1x2560xf32>, tensor<10x1280x32xi8>, f32) -> tensor<1x1x640xf32>
  return %r : tensor<1x1x640xf32>
}
