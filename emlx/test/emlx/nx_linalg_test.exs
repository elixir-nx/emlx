defmodule EMLX.Nx.LinalgTest do
  use EMLX.Case, async: true

  describe "native linalg: lu/1" do
    test "PLU reconstruction (batched, non-singular)" do
      # Both matrices must be non-singular for MLX native LU
      {p, l, u} =
        Nx.LinAlg.lu(
          Nx.tensor([
            [[2.0, 1.0, 3.0], [1.0, 4.0, 2.0], [5.0, 1.0, 1.0]],
            [[1.0, 2.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 2.0]]
          ])
        )

      # Verify P @ L @ U ≈ original for each batch element
      result = p |> Nx.dot([2], [0], l, [1], [0]) |> Nx.dot([2], [0], u, [1], [0])

      assert_all_close(
        result,
        Nx.tensor([
          [[2.0, 1.0, 3.0], [1.0, 4.0, 2.0], [5.0, 1.0, 1.0]],
          [[1.0, 2.0, 0.0], [0.0, 3.0, 1.0], [0.0, 0.0, 2.0]]
        ]),
        rtol: 1.0e-5
      )
    end

    test "PLU reconstruction roundtrip matches original" do
      a = Nx.tensor([[4.0, 3.0], [6.0, 3.0]])
      {p, l, u} = Nx.LinAlg.lu(a)
      reconstructed = p |> Nx.dot(l) |> Nx.dot(u)
      assert_all_close(reconstructed, a, rtol: 1.0e-5)
    end
  end

  describe "native linalg: qr/1" do
    test "QR reconstruction" do
      a = Nx.tensor([[3.0, 2.0], [2.0, 3.0]])
      {q, r} = Nx.LinAlg.qr(a)
      assert_all_close(Nx.dot(q, r), a, rtol: 1.0e-5)
    end

    test "Q is orthonormal" do
      a = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
      {q, _r} = Nx.LinAlg.qr(a)
      qt_q = q |> Nx.transpose() |> Nx.dot(q)
      assert_all_close(qt_q, Nx.eye(3, type: :f32), rtol: 1.0e-5)
    end
  end

  describe "native linalg: svd/1 (GPU eager fallback via defn_evaluator)" do
    @describetag :metal

    test "full_matrices?: true on a GPU-resident tensor doesn't crash under compiler: Nx.Defn.Evaluator" do
      # `EMLX.Backend.block/4` has no native `:gpu` kernel for `full_matrices?:
      # true` SVD, so it falls back to eagerly running the plain-Nx composite
      # algorithm (`Nx.LinAlg.SVD.svd/2`) op-by-op. That composite creates a
      # literal tensor internally without an explicit `:backend` (`qdwh/2`'s
      # `while`-loop condition seed, `Nx.iota({}, type: :u8, ...) + 1`), which
      # used to land on `Nx.default_backend()` instead of matching the real
      # (GPU) operand's backend/device -- crashing with a `FunctionClauseError`
      # in `Nx.BinaryBackend.put_slice/5` the first time the composite's
      # `while` loop tried to merge state across the mismatched backends.
      # `EMLX.Backend.block/4`'s `eager_fallback/3,4` helper pins the default
      # backend to the operand's own backend/device for the duration of the
      # fallback to prevent this.
      a =
        Nx.iota({6, 6}, type: :f32)
        |> Nx.add(Nx.eye(6))
        |> Nx.backend_transfer({EMLX.Backend, device: :gpu})

      {u, s, vt} =
        Nx.Defn.jit(fn t -> Nx.LinAlg.svd(t, full_matrices?: true) end,
          compiler: Nx.Defn.Evaluator
        ).(a)

      assert u.shape == {6, 6}
      assert s.shape == {6}
      assert vt.shape == {6, 6}

      recon = Nx.dot(Nx.multiply(u, Nx.reshape(s, {1, 6})), vt)
      assert_all_close(recon, Nx.backend_transfer(a), rtol: 1.0e-3)
    end
  end

  describe "native linalg: cholesky/1" do
    test "L @ L^T reconstruction" do
      a =
        Nx.tensor([
          [6.0, 3.0, 4.0, 8.0],
          [3.0, 6.0, 5.0, 1.0],
          [4.0, 5.0, 10.0, 7.0],
          [8.0, 1.0, 7.0, 25.0]
        ])

      l = Nx.LinAlg.cholesky(a)
      assert_all_close(Nx.dot(l, Nx.transpose(l)), a, rtol: 1.0e-5)
    end
  end

  describe "native linalg: eigh/1" do
    test "batched eigenvalues are ordered by magnitude with matching eigenvectors" do
      input = Nx.tensor([[[-1.0, 3.0], [3.0, -1.0]], [[1.0, 2.0], [2.0, 1.0]]])
      expected = Nx.tensor([[-4.0, 2.0], [3.0, -1.0]])

      for decompose <- [&Nx.LinAlg.eigh/1, Nx.Defn.jit(&Nx.LinAlg.eigh/1, compiler: EMLX)] do
        {values, vectors} = decompose.(input)
        assert_all_close(values, expected, ulps: 2)

        reconstructed =
          vectors
          |> Nx.multiply(Nx.new_axis(values, -2))
          |> Nx.dot([2], [0], Nx.transpose(vectors, axes: [0, 2, 1]), [1], [0])

        assert_all_close(reconstructed, input, ulps: 4)
      end
    end

    test "eigenvalue decomposition: A ≈ V @ diag(λ) @ V^T" do
      # symmetric positive-definite matrix
      a = Nx.tensor([[4.0, 2.0], [2.0, 3.0]])
      {eigenvalues, eigenvectors} = Nx.LinAlg.eigh(a)

      reconstructed =
        eigenvectors
        |> Nx.dot(Nx.make_diagonal(eigenvalues))
        |> Nx.dot(Nx.transpose(eigenvectors))

      assert_all_close(reconstructed, a, rtol: 1.0e-4)
    end
  end
end
