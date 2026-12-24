defmodule EMLX.Conformance do
  @moduledoc false

  # Allow for measured rounding differences in MLX kernels.
  @tolerances [
    {"Nx.LinAlg.least_squares/3", "overdetermined system", ulps: 8},
    {"Nx.LinAlg.least_squares/3", "underdetermined system", ulps: 8},
    {"Nx.LinAlg.lu/1", "factors of batched matrices multiply back", ulps: 8},
    {"Nx.LinAlg.lu/1", "u of a 3x3 matrix", ulps: 3},
    {"Nx.LinAlg.lu/1", "u of batched matrices", ulps: 3},
    {"Nx.LinAlg.lu/1", "u of vectorized matrices", ulps: 3},
    {"Nx.LinAlg.norm/2", ":axes and :keep_axes options", ulps: 8},
    {"Nx.LinAlg.pinv/2", "vector", ulps: 8},
    {"Nx.LinAlg.solve/2", "batched matrix right-hand sides", ulps: 8},
    {"Nx.LinAlg.triangular_solve/3", "integer upper matrix", ulps: 8},
    {"Nx.acos/1", "complex scalar", ulps: 8},
    {"Nx.acosh/1", "compiled", ulps: 8},
    {"Nx.acosh/1", "real values", ulps: 8},
    {"Nx.acosh/1", "vectorized input", ulps: 8},
    {"Nx.asin/1", "complex scalar", ulps: 8},
    {"Nx.atan/1", "complex scalar", ulps: 8},
    {"Nx.atan2/2", "broadcasts a scalar over named axes", ulps: 8},
    {"Nx.atan2/2", "named tensor and scalar", ulps: 8},
    {"Nx.atan2/2", "scalar and named tensor", ulps: 8},
    {"Nx.atanh/1", "complex scalar", ulps: 8},
    {"Nx.cbrt/1", "complex scalar", ulps: 8},
    {"Nx.cos/1", "complex scalar", ulps: 8},
    {"Nx.cosh/1", "complex scalar", ulps: 8},
    {"Nx.covariance/1", "calculates the covariance of a tensor", ulps: 8},
    {"Nx.covariance/1", "with tensor batch", ulps: 8},
    {"Nx.covariance/2", "batched input", ulps: 8},
    {"Nx.covariance/2", "complex values", ulps: 8},
    {"Nx.covariance/2", "population covariance", ulps: 8},
    {"Nx.covariance/2", "uses optional ddof", ulps: 8},
    {"Nx.exp/1", "NaN and infinity", ulps: 8},
    {"Nx.exp/1", "compiled", ulps: 8},
    {"Nx.exp/1", "compiled across types", ulps: 8},
    {"Nx.exp/1", "keeps axis names", ulps: 8},
    {"Nx.exp/1", "promotes integers to floats", ulps: 8},
    {"Nx.exp/1", "real values", ulps: 8},
    {"Nx.exp/1", "vectorized input", ulps: 8},
    {"Nx.expm1/1", "NaN and infinity", ulps: 1},
    {"Nx.expm1/1", "compiled", ulps: 1},
    {"Nx.expm1/1", "keeps axis names", ulps: 1},
    {"Nx.expm1/1", "promotes integers to floats", ulps: 1},
    {"Nx.expm1/1", "real values", ulps: 1},
    {"Nx.expm1/1", "vectorized input", ulps: 1},
    {"Nx.ifft/2", "axis -1", ulps: 1},
    {"Nx.ifft/2", "six elements", ulps: 1},
    {"Nx.irfft/2", "four frequencies", ulps: 1},
    {"Nx.log/1", "promotes integers to floats", ulps: 8},
    {"Nx.log/2", "integer base", ulps: 8},
    {"Nx.log1p/1", "vectorized input", ulps: 8},
    {"Nx.logsumexp/2", "each axis of a named tensor", ulps: 8},
    {"Nx.logsumexp/2", "exp scaling factor", ulps: 8},
    {"Nx.logsumexp/2", "promotes integers to floats", ulps: 8},
    {"Nx.logsumexp/2", "vectorized input", ulps: 8},
    {"Nx.pow/2", "complex scalars", ulps: 8},
    {"Nx.rsqrt/1", "complex scalar", ulps: 8},
    {"Nx.sinh/1", "complex scalar", ulps: 8},
    {"Nx.sqrt/1", "complex scalar", ulps: 8},
    {"Nx.standard_deviation/2", "integers with kept axes", ulps: 8},
    {"Nx.tan/1", "complex scalar", ulps: 8},
    {"Nx.tanh/1", "complex scalar", ulps: 8},
    {"Nx.variance/2", "promotes integers to floats", ulps: 8},
    {"Nx.variance/2", "uses optional axes", ulps: 8}
  ]

  @exclusions [
    # Callbacks and bit operations without an EMLX implementation.
    "Nx.reduce/4",
    "Nx.window_reduce/5",
    "Nx.population_count/1",
    "Nx.count_leading_zeros/1",
    # Unsupported element types. Other input types in these tests are covered separately.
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
    {"Nx.all_close/3", "s32 integers above 2^24"},
    {"Nx.all_close/3", "s64 integers above 2^53"},
    # These tests hardcode absolute tolerances below MLX's kernel precision.
    {"Nx.fft/2", "Bluestein clause"},
    # MLX decompositions promote or reject these input types.
    {"Nx.LinAlg.cholesky/1", "random positive definite matrices reconstruct"},
    {"Nx.LinAlg.determinant/1", "complex anti-diagonal matrix"},
    {"Nx.LinAlg.eigh/2", "Hermitian matrix"},
    {"Nx.LinAlg.invert/1", "complex matrix"},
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
    # MLX expects different RHS shapes for these batched solves.
    {"Nx.LinAlg.solve/2", "batched input"},
    {"Nx.LinAlg.solve/2", "distinct vectorized axes"},
    {"Nx.LinAlg.triangular_solve/3", "batched input"},
    {"Nx.LinAlg.triangular_solve/3", "distinct vectorized axes"}
  ]

  @cpu_exclusions [
    # The MLX CPU exp kernel loses precision near the f32 range limits.
    {"Nx.exp/1", "overflow and underflow"},
    # Native QR promotes f16 to f32.
    {"Nx.LinAlg.qr/2", "wide and rank deficient f16 matrices"}
  ]

  @linux_x86_exclusions [
    # On Linux x86_64 the extreme s64 difference is incorrectly treated as zero.
    {"Nx.all_close/3", "s64 integers further apart than the s64 maximum"},
    # MLX casts positive infinity to 0 instead of saturating to 255.
    {"Nx.as_type/2", "non-finite values to u8"}
  ]

  @gpu_exclusions [
    # The Metal expm1 kernel has a range-reduction error on these f32 cases.
    {"Nx.expm1/1", "NaN and infinity"},
    {"Nx.expm1/1", "compiled"},
    {"Nx.expm1/1", "keeps axis names"},
    {"Nx.expm1/1", "overflow and underflow"},
    {"Nx.expm1/1", "promotes integers to floats"},
    {"Nx.expm1/1", "real values"},
    {"Nx.expm1/1", "vectorized input"},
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
    Nx.Testing.conformance(@tolerances, backend: backend)

    device_exclusions = if device == :gpu, do: @gpu_exclusions, else: @cpu_exclusions

    platform_exclusions =
      if :os.type() == {:unix, :linux} and
           List.starts_with?(:erlang.system_info(:system_architecture), ~c"x86_64") do
        @linux_x86_exclusions
      else
        []
      end

    # MLX emulates f64 with f32 and cannot meet the double-precision contract.
    [
      :f64
      | Nx.Testing.conformance_exclude(@exclusions ++ device_exclusions ++ platform_exclusions)
    ]
  end
end
