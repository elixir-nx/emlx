defmodule EMLX.Conformance do
  @moduledoc false

  # MLX uses different kernels from the reference backend and stores f64 as f32.
  # Keep the upstream exact default for tests without an observed rounding difference.
  @tolerances [
    {"Nx.LinAlg.least_squares/3", "overdetermined system", rtol: 1.0e-6},
    {"Nx.LinAlg.least_squares/3", "underdetermined system", rtol: 3.0e-6},
    {"Nx.LinAlg.lu/1", "factors of batched matrices multiply back", rtol: 1.0e-6},
    {"Nx.LinAlg.lu/1", "u of a 3x3 matrix", atol: 3.0e-7},
    {"Nx.LinAlg.lu/1", "u of batched matrices", atol: 3.0e-7},
    {"Nx.LinAlg.lu/1", "u of vectorized matrices", atol: 3.0e-7},
    {"Nx.LinAlg.norm/2", ":axes and :keep_axes options", rtol: 1.0e-6},
    {"Nx.LinAlg.pinv/2", "vector", rtol: 1.0e-6},
    {"Nx.LinAlg.solve/2", "batched matrix right-hand sides", rtol: 1.0e-6},
    {"Nx.LinAlg.triangular_solve/3", "integer upper matrix", rtol: 1.0e-6},
    {"Nx.acos/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.acos/1", "named tensor", rtol: 1.0e-6},
    {"Nx.acosh/1", "compiled", rtol: 1.0e-6},
    {"Nx.acosh/1", "real values", rtol: 1.0e-6},
    {"Nx.acosh/1", "vectorized input", rtol: 1.0e-6},
    {"Nx.asin/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.asin/1", "named tensor", rtol: 1.0e-6},
    {"Nx.asinh/1", "named tensor", rtol: 1.0e-6},
    {"Nx.asinh/1", "scalar", rtol: 1.0e-6},
    {"Nx.atan/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.atan/1", "named tensor", rtol: 1.0e-6},
    {"Nx.atan/1", "scalar", rtol: 1.0e-6},
    {"Nx.atan2/2", "broadcasts a scalar over named axes", rtol: 1.0e-6},
    {"Nx.atan2/2", "named tensor and scalar", rtol: 1.0e-6},
    {"Nx.atan2/2", "scalar and named tensor", rtol: 1.0e-6},
    {"Nx.atan2/2", "signed zeros as columns and rows", rtol: 1.0e-6},
    {"Nx.atanh/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.atanh/1", "named tensor", rtol: 1.0e-6},
    {"Nx.atanh/1", "scalar", rtol: 1.0e-6},
    {"Nx.cbrt/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.cos/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.cos/1", "named tensor", rtol: 1.0e-6},
    {"Nx.cosh/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.cosh/1", "named tensor", rtol: 1.0e-6},
    {"Nx.cosh/1", "scalar", rtol: 1.0e-6},
    {"Nx.covariance/1", "calculates the covariance of a tensor", rtol: 1.0e-6},
    {"Nx.covariance/1", "with tensor batch", rtol: 1.0e-6},
    {"Nx.covariance/2", "batched input", rtol: 1.0e-6},
    {"Nx.covariance/2", "complex values", rtol: 1.0e-6},
    {"Nx.covariance/2", "population covariance", rtol: 1.0e-6},
    {"Nx.covariance/2", "sample covariance", rtol: 1.0e-6},
    {"Nx.covariance/2", "uses optional ddof", rtol: 1.0e-6},
    {"Nx.erf/1", "named tensor", rtol: 1.0e-6},
    {"Nx.erf/1", "scalar", rtol: 1.0e-6},
    {"Nx.erf_inv/1", "named tensor", rtol: 1.0e-6},
    {"Nx.erfc/1", "named tensor", atol: 8.0e-7},
    {"Nx.erfc/1", "scalar", atol: 8.0e-7},
    {"Nx.exp/1", "NaN and infinity", rtol: 3.0e-6},
    {"Nx.exp/1", "compiled", rtol: 1.0e-6},
    {"Nx.exp/1", "compiled across types", rtol: 1.0e-6},
    {"Nx.exp/1", "double precision", rtol: 1.0e-6},
    {"Nx.exp/1", "keeps axis names", rtol: 1.0e-6},
    {"Nx.exp/1", "near zero or one", rtol: 1.0e-6},
    {"Nx.exp/1", "overflow and underflow", rtol: 3.0e-6},
    {"Nx.exp/1", "promotes integers to floats", rtol: 1.0e-6},
    {"Nx.exp/1", "real values", rtol: 1.0e-6},
    {"Nx.exp/1", "vectorized input", rtol: 1.0e-6},
    {"Nx.expm1/1", "NaN and infinity", rtol: 5.0e-5},
    {"Nx.expm1/1", "compiled", rtol: 5.0e-5},
    {"Nx.expm1/1", "double precision", rtol: 5.0e-5},
    {"Nx.expm1/1", "keeps axis names", rtol: 5.0e-5},
    {"Nx.expm1/1", "near zero or one", rtol: 5.0e-5},
    {"Nx.expm1/1", "overflow and underflow", rtol: 2.0e-4},
    {"Nx.expm1/1", "promotes integers to floats", rtol: 5.0e-5},
    {"Nx.expm1/1", "real values", rtol: 5.0e-5},
    {"Nx.expm1/1", "vectorized input", rtol: 5.0e-5},
    {"Nx.log/1", "double precision", rtol: 1.0e-6},
    {"Nx.log/1", "near zero or one", atol: 6.0e-8, rtol: 1.0e-6},
    {"Nx.log/1", "promotes integers to floats", rtol: 1.0e-6},
    {"Nx.log/2", "integer base", rtol: 1.0e-6},
    {"Nx.log1p/1", "double precision", rtol: 1.0e-6},
    {"Nx.log1p/1", "near zero or one", rtol: 1.0e-6},
    {"Nx.log1p/1", "vectorized input", rtol: 1.0e-6},
    {"Nx.logsumexp/2", "each axis of a named tensor", rtol: 1.0e-6},
    {"Nx.logsumexp/2", "exp scaling factor", rtol: 1.0e-6},
    {"Nx.logsumexp/2", "promotes integers to floats", rtol: 1.0e-6},
    {"Nx.logsumexp/2", "vectorized input", rtol: 1.0e-6},
    {"Nx.pow/2", "complex scalars", rtol: 1.0e-6},
    {"Nx.product/2", "products of repeated factors", rtol: 1.0e-6},
    {"Nx.rsqrt/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.rsqrt/1", "double precision", rtol: 1.0e-6},
    {"Nx.rsqrt/1", "near zero or one", rtol: 1.0e-6},
    {"Nx.sin/1", "named tensor", rtol: 1.0e-6},
    {"Nx.sin/1", "scalar", rtol: 1.0e-6},
    {"Nx.sinh/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.sqrt/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.sqrt/1", "double precision", rtol: 1.0e-6},
    {"Nx.sqrt/1", "near zero or one", rtol: 1.0e-6},
    {"Nx.standard_deviation/2", "integers with kept axes", rtol: 1.0e-6},
    {"Nx.tan/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.tan/1", "named tensor", rtol: 1.0e-6},
    {"Nx.tanh/1", "complex scalar", rtol: 1.0e-6},
    {"Nx.tanh/1", "named tensor", rtol: 1.0e-6},
    {"Nx.tanh/1", "scalar", rtol: 1.0e-6},
    {"Nx.variance/2", "promotes integers to floats", rtol: 1.0e-6},
    {"Nx.variance/2", "sample variance", rtol: 1.0e-6},
    {"Nx.variance/2", "uses optional axes", rtol: 1.0e-6}
  ]

  @exclusions [
    # Callbacks and bit operations without an EMLX implementation.
    "Nx.reduce/4",
    "Nx.window_reduce/5",
    "Nx.population_count/1",
    "Nx.count_leading_zeros/1",
    # Unsupported element types. Other input types in these tests are covered separately.
    {"Nx.pad/3", "pad value of a wider type"},
    {"Nx.indexed_add/3", "all integer types in indices"},
    {"Nx.from_binary/2", "round-trips sub-byte tensors whose binary is not byte-aligned"},
    {"Nx.acosh/1", "complex values"},
    {"Nx.exp/1", "complex values"},
    {"Nx.expm1/1", "complex values"},
    {"Nx.log/1", "complex values"},
    {"Nx.log1p/1", "complex values"},
    {"Nx.rsqrt/1", "complex values"},
    {"Nx.sqrt/1", "complex values"},
    {"Nx.sigmoid/1", "complex scalar"},
    # Batch groups and dynamic negative tensor indices.
    {"Nx.conv/2", "vectorized inputs"},
    {"Nx.slice/3", "access with tensor indices"},
    # Different eager padding, NaN and rounding behavior in MLX.
    {"Nx.window_scatter_min/5", "same padding"},
    {"Nx.argmax/2", "works with non finites"},
    {"Nx.argmin/2", "works with non finites"},
    {"Nx.sign/1", "returns NaN for NaN"},
    {"Nx.round/1", "named tensor"},
    # Float conversion loses the distinctions these tests require.
    {"Nx.acosh/1", "near one"},
    # Bitcasting the emulated f64 result to s64 changes its shape.
    {"Nx.atan2/2", "signed zeros"},
    {"Nx.all_close/3", "s32 integers above 2^24"},
    {"Nx.all_close/3", "s64 integers above 2^53"},
    {"Nx.LinAlg.svd/2", "converges to f64 precision"},
    {"Nx.LinAlg.svd/2", "small singular values next to dominant ones"},
    # These tests hardcode absolute tolerances below MLX's kernel precision.
    {"Nx.fft/2", "Bluestein clause"},
    {"Nx.LinAlg.invert/1", "numerical stability with tiny entries"},
    # MLX decompositions promote or reject these input types.
    {"Nx.LinAlg.cholesky/1", "random positive definite matrices reconstruct"},
    {"Nx.LinAlg.determinant/1", "complex anti-diagonal matrix"},
    {"Nx.LinAlg.determinant/1", "linearly dependent rows give 0"},
    {"Nx.LinAlg.eigh/2", "Hermitian matrix"},
    {"Nx.LinAlg.invert/1", "complex matrix"},
    {"Nx.LinAlg.invert/1", "keeps the input type"},
    {"Nx.LinAlg.lu/1", "random factorizable matrices reconstruct"},
    {"Nx.LinAlg.matrix_power/2", "complex matrix with negative exponent"},
    {"Nx.LinAlg.qr/2", "complex matrix"},
    {"Nx.LinAlg.qr/2", "random square, tall and wide matrices reconstruct"},
    {"Nx.LinAlg.solve/2", "complex matrix"},
    {"Nx.LinAlg.triangular_solve/3", "complex matrix"},
    # These eigh cases depend on the reference ordering or tolerance behavior.
    {"Nx.LinAlg.eigh/2", "eigenvalues of vectorized matrices"},
    {"Nx.LinAlg.eigh/2", "eigenvectors of vectorized matrices"},
    {"Nx.LinAlg.eigh/2", "keeps eigenvalues that are small only in absolute terms"},
    {"Nx.LinAlg.eigh/2", "random matrices with different eigenvalues"},
    {"Nx.LinAlg.eigh/2", "random matrices with close eigenvalues"},
    {"Nx.LinAlg.eigh/2", "converges to f64 precision"},
    {"Nx.LinAlg.eigh/2", "default eps reaches the precision of the input type"},
    # MLX expects different RHS shapes for these batched solves.
    {"Nx.LinAlg.solve/2", "batched input"},
    {"Nx.LinAlg.solve/2", "distinct vectorized axes"},
    {"Nx.LinAlg.triangular_solve/3", "batched input"},
    {"Nx.LinAlg.triangular_solve/3", "distinct vectorized axes"}
  ]

  @cpu_exclusions [
    # Native QR promotes f16 to f32.
    {"Nx.LinAlg.qr/2", "wide and rank deficient f16 matrices"}
  ]

  @gpu_exclusions [
    # These operations reach MLX CPU-only LU and solve kernels.
    "Nx.LinAlg.determinant/1",
    "Nx.LinAlg.invert/1",
    "Nx.LinAlg.lu/1",
    "Nx.LinAlg.solve/2",
    {"Nx.LinAlg.matrix_power/2", "inverse"},
    {"Nx.LinAlg.matrix_power/2", "negative power of exactly invertible matrices"},
    # Missing Metal kernels and unsupported scatter types.
    {"Nx.acosh/1", "complex scalar"},
    {"Nx.asinh/1", "complex scalar"},
    {"Nx.atanh/1", "complex scalar"},
    {"Nx.indexed_put/3", "complex updates"},
    {"Nx.indexed_put/4", "s64 updates widen an s32 target"},
    {"Nx.indexed_add/4", "s64 updates widen an s32 target"},
    {"Nx.pad/3", "compiled scalar"}
  ]

  def configure(backend, device) do
    tolerances =
      for {operation, test, opts} <- @tolerances do
        {operation, test, Keyword.merge([atol: 0.0, rtol: 0.0], opts)}
      end

    Nx.Testing.conformance(tolerances, backend: backend)

    device_exclusions = if device == :gpu, do: @gpu_exclusions, else: @cpu_exclusions
    Nx.Testing.conformance_exclude(@exclusions ++ device_exclusions)
  end
end
