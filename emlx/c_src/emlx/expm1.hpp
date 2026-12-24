#pragma once

#include "mlx/ops.h"
#include "mlx/utils.h"

namespace emlx {

inline mlx::core::array expm1(const mlx::core::array &input,
                             mlx::core::StreamOrDevice stream) {
  using namespace mlx::core;

  if (to_stream(stream).device.type != Device::DeviceType::gpu ||
      input.dtype() == complex64) {
    return mlx::core::expm1(input, stream);
  }

  // The Metal expm1 kernel loses accuracy when it reduces the argument
  // by a multiple of ln(2). Within this interval no reduction is needed.
  // Outside it, subtracting one from exp does not suffer near-zero cancellation.
  auto x = astype(input, float32, stream);
  auto near_zero = less_equal(abs(x, stream), array(0.25f), stream);
  auto result = where(near_zero, mlx::core::expm1(x, stream),
                      subtract(exp(x, stream), array(1.0f), stream), stream);
  auto dtype = issubdtype(input.dtype(), floating) ? input.dtype() : float32;
  return astype(result, dtype, stream);
}

} // namespace emlx
