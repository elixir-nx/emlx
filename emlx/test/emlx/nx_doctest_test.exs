defmodule EMLX.Nx.DoctestTest do
  use EMLX.Case, async: true

  setup do
    Nx.default_backend(EMLX.Backend)
    :ok
  end

  @os_specific_rounding_error (case(:os.type()) do
                                 {:unix, :darwin} ->
                                   []

                                 {:unix, _} ->
                                   [
                                     # x86_64 Linux result differs from the aarch64-biased doctest
                                     ifft: 2,
                                     irfft: 2
                                   ]

                                 _ ->
                                   []
                               end)

  # 2 ULPs of f32 expressed in f64 ULPs.  MLX computes transcendentals
  # internally in f32 and upcasts to f64, so for the f64 doctests the
  # precision gap is at most 2 × ε(f32) = 2 × 1.19e-7 ≈ 2.38e-7, which
  # equals 2 × (ε(f32) / ε(f64)) ≈ 1_073_741_824 f64 ULPs.
  @f32_prec 1_073_741_824

  # Functions from Nx.Shared.unary_math_funs/0 whose doctests use f64 inputs.
  # MLX computes in f32 and upcasts, so the results differ by up to @f32_prec
  # f64 ULPs from the BinaryBackend reference.
  @f64_via_f32 [
    exp: 1,
    erf: 1,
    erfc: 1,
    expm1: 1,
    atan: 1,
    sigmoid: 1,
    asinh: 1,
    asin: 1,
    tan: 1,
    cos: 1,
    cosh: 1,
    acos: 1,
    acosh: 1,
    atanh: 1,
    cbrt: 1,
    erf_inv: 1,
    log: 1,
    log1p: 1,
    rsqrt: 1,
    sin: 1,
    sinh: 1,
    sqrt: 1,
    tanh: 1
  ]

  # Triple-form list for numeric_doctest :only (adds the per-function ulps override)
  @f64_via_f32_entries Enum.map(@f64_via_f32, fn {f, a} -> {f, a, ulps: @f32_prec} end)

  # These have f32 or exact-integer doctests; the default 4-ULP tolerance suffices.
  @default_numeric_doctests [
    standard_deviation: 2,
    covariance: 3,
    log10: 1
  ]

  @not_supported [
    reduce: 4,
    window_reduce: 5,
    population_count: 1,
    count_leading_zeros: 1,
    # f8_e4m3fn is not supported by MLX; skip all tensor/2 doctests
    tensor: 2,
    # reflect deprecated for pad_outer
    reflect: 2
  ]

  # Semantic or representation mismatches that tolerance cannot fix:
  #   atan2/2, as_type/2, from_binary/3 — MLX uses f32 where the reference
  #   uses f64, producing type mismatches in the doctest output.
  #   round/1 — MLX uses round-half-to-even (banker's rounding), the Nx
  #   doctest expects round-half-up.
  @not_compatible [
    atan2: 2,
    as_type: 2,
    from_binary: 3,
    round: 1
  ]

  @to_be_fixed [
    :moduledoc
  ]

  doctest Nx,
    except:
      @f64_via_f32 ++
        @default_numeric_doctests ++
        @not_compatible ++
        @os_specific_rounding_error ++
        @not_supported ++
        @to_be_fixed

  numeric_doctest(Nx, only: @f64_via_f32_entries)
  numeric_doctest(Nx, only: @default_numeric_doctests)

  describe "aarch64 approximations" do
    # On x86_64 Linux the irfft result for this input has a small non-zero 4th
    # element instead of exactly 0.0.  The exact doctest is excluded on Linux
    # via @os_specific_rounding_error above; this test covers all platforms
    # with assert_all_close.
    test "irfft/2 real-valued input (4th element rounds to ~0 on aarch64)" do
      assert_all_close(
        Nx.irfft(Nx.tensor([5.0, 1.0, -1.0, 1.0])),
        Nx.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0], type: :f32)
      )
    end
  end
end
