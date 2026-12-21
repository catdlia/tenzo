func.func @k(%x: tensor<1x1x2560xf32>, %w: tensor<640x640xi8>, %s: f32) -> tensor<1x1x640xf32> {
  %r = "tenzo.bitlinear_elut"(%x, %w, %s) : (tensor<1x1x2560xf32>, tensor<640x640xi8>, f32) -> tensor<1x1x640xf32>
  return %r : tensor<1x1x640xf32>
}
