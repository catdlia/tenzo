func.func @k(%x: tensor<1x2560xf32>) -> tensor<1x2560xi8> {
  %r = "tenzo.quantize"(%x) {bit_width = 8 : i32, quant_scheme = "int8"} : (tensor<1x2560xf32>) -> tensor<1x2560xi8>
  return %r : tensor<1x2560xi8>
}
