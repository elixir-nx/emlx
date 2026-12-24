defmodule EMLX.NxTest do
  use EMLX.Case, async: true

  alias EMLX.Backend, as: EB
  doctest EB

  @bf16_and_ints [{:s, 8}, {:u, 8}, {:s, 16}, {:s, 32}, {:s, 64}, {:bf, 16}]

  test "backend_transfer to the same EMLX device is a no-op" do
    tensor = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {EB, device: :cpu})

    assert Nx.backend_transfer(tensor, {EB, device: :cpu}) |> EB.from_nx() == EB.from_nx(tensor)
  end

  test "EMLX.copy creates an independent tensor ref" do
    tensor = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {EB, device: :cpu})
    ref = EB.from_nx(tensor)

    copied_ref = EMLX.copy(ref)

    assert copied_ref != ref

    Nx.backend_deallocate(tensor)
    assert Nx.to_flat_list(EB.to_nx(copied_ref, tensor)) == [1.0, 2.0, 3.0]
  end

  test "backend_copy to the same EMLX device creates an independent tensor ref" do
    tensor = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {EB, device: :cpu})

    copied = Nx.backend_copy(tensor, {EB, device: :cpu})

    assert EB.from_nx(copied) != EB.from_nx(tensor)

    Nx.backend_deallocate(tensor)
    assert Nx.to_flat_list(copied) == [1.0, 2.0, 3.0]
  end

  @tag :metal
  test "backend_copy to the same GPU device creates an independent tensor ref" do
    tensor = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: {EB, device: :gpu})

    copied = Nx.backend_copy(tensor, {EB, device: :gpu})

    assert EB.from_nx(copied) != EB.from_nx(tensor)

    Nx.backend_deallocate(tensor)
    assert Nx.to_flat_list(copied) == [1.0, 2.0, 3.0]
  end

  test "backend_copy to the same EMLX device creates independent quantized refs" do
    tensor = Nx.iota({2, 32}, type: :f32, backend: {EB, device: :cpu})
    quantized = EMLX.quantize(tensor, group_size: 32, type: {:s, 4})

    expected = EMLX.dequantize(quantized)
    copied = Nx.backend_copy(quantized, {EB, device: :cpu})

    assert EB.from_nx(copied) != EB.from_nx(quantized)

    assert EB.from_nx(copied.data.quantization_config.scales) !=
             EB.from_nx(quantized.data.quantization_config.scales)

    assert EB.from_nx(copied.data.quantization_config.biases) !=
             EB.from_nx(quantized.data.quantization_config.biases)

    Nx.backend_deallocate(quantized)
    Nx.backend_deallocate(quantized.data.quantization_config.scales)
    Nx.backend_deallocate(quantized.data.quantization_config.biases)

    assert_all_close(EMLX.dequantize(copied), expected)
  end

  @tag :metal
  test "backend_copy between EMLX devices preserves values" do
    tensor = Nx.iota({3, 4}, type: :f32, backend: {EB, device: :cpu})

    copied = Nx.backend_copy(tensor, {EB, device: :gpu})

    assert elem(EB.from_nx(copied), 0) == :gpu
    assert Nx.to_binary(copied) == Nx.to_binary(tensor)
  end

  test "remainder with emulated u64 operands" do
    a = Nx.tensor([9_223_372_036_854_775_808, 18_446_744_073_709_551_321], type: :u64)
    b = Nx.tensor(10, type: :u64)

    assert_equal(Nx.remainder(a, b), Nx.tensor([8, 1]))
  end

  describe "pad with a wider pad value" do
    test "pads in the merged type" do
      assert_equal(Nx.pad(Nx.tensor([1]), 0.5, [{1, 0, 0}]), Nx.tensor([0.5, 1.0]))

      assert_equal(
        Nx.pad(Nx.tensor([1, 2], type: :u8), -1, [{1, 1, 0}]),
        Nx.tensor([-1, 1, 2, -1], type: :s16)
      )
    end
  end

  # Division and power with bfloat16 are special cases in PyTorch,
  # because it upcasts bfloat16 args to float for numerical accuracy purposes.
  # So, e.g., the result of division is different from what direct bf16 by bf16 division gives us.
  # I.e. 1/5 == 0.19921875 in direct bf16 division and 0.2001953125 when dividing floats
  # converting them to bf16 afterwards (PyTorch style).
  describe "bfloat16" do
    for type_a <- @bf16_and_ints,
        type_b <- @bf16_and_ints,
        type_a == {:bf, 16} or type_b == {:bf, 16} do
      test "divide(#{Nx.Type.to_string(type_a)}, #{Nx.Type.to_string(type_b)})" do
        type_a = unquote(type_a)
        type_b = unquote(type_b)

        a = Nx.tensor([[1, 2], [3, 4]], type: type_a)
        b = Nx.tensor([[5, 6], [7, 8]], type: type_b)

        c = Nx.divide(a, b)

        assert_equal(
          c,
          Nx.tensor([[0.2001953125, 0.333984375], [0.427734375, 0.5]])
        )
      end
    end
  end

  test "dot with mixed backends" do
    t1 = Nx.tensor([1, 2, 3.0], backend: EMLX.Backend)
    t2 = Nx.tensor([4, 5, 6], backend: Nx.BinaryBackend)

    assert_equal(Nx.dot(t1, t2), Nx.tensor(32))

    assert_equal(Nx.dot(t2, t1), Nx.tensor(32))
  end

  test "mean works with emulated u64 when using unsigned integers" do
    t = Nx.tensor([1, 2, 3], type: {:u, 8}, names: [:x])

    assert_equal(Nx.mean(t, axes: [:x]), Nx.tensor(2))
  end

  test "quotient with mixed unsigned integer widths" do
    assert_equal(
      Nx.tensor([[10, 20], [5, 10]], type: {:u, 32}),
      Nx.quotient(
        Nx.tensor([[10, 20]], type: {:u, 8}),
        Nx.tensor([[1], [2]], type: {:u, 32})
      )
    )
  end

  describe "take_along_axis" do
    test "accepts signed and unsigned indices" do
      t = Nx.iota({10})
      i = Nx.iota({3}, type: {:s, 8})
      result = Nx.iota({3})
      assert_equal(result, Nx.take_along_axis(t, i))
      assert_equal(result, Nx.take_along_axis(t, Nx.as_type(i, {:u, 8})))
    end
  end

  describe "squeeze" do
    test "squeezes only the given axes" do
      t = Nx.iota({1, 1, 1, 2, 3, 1})
      result = Nx.iota({1, 2, 3, 1})

      assert_equal(result, Nx.squeeze(t, axes: [1, 2]))
    end
  end

  describe "to_binary" do
    test "for unsigned integers" do
      assert Nx.tensor(1, type: :u8) |> Nx.to_binary() == <<1::native>>
      assert Nx.tensor(1, type: :u16) |> Nx.to_binary() == <<1::native-16>>
      assert Nx.tensor(1, type: :u32) |> Nx.to_binary() == <<1::native-32>>
      assert Nx.tensor(1, type: :u64) |> Nx.to_binary() == <<1::native-64>>
    end
  end

  describe "indexed_add and indexed_put with axes" do
    for {shape, axes, indices} <- [
          {{2, 3}, [1], [[0], [2]]},
          {{2, 4, 3}, [1], [[1], [3]]},
          {{3, 4, 5}, [0, 2], [[0, 1], [2, 4]]}
        ],
        op <- [:indexed_add, :indexed_put] do
      test "#{op} with axes #{inspect(axes)} on #{inspect(shape)}" do
        shape = unquote(Macro.escape(shape))
        axes = unquote(axes)
        indices = Nx.tensor(unquote(indices), backend: Nx.BinaryBackend)

        update_dims =
          for {size, axis} <- Enum.with_index(Tuple.to_list(shape)), axis not in axes, do: size

        updates =
          Nx.iota(List.to_tuple([Nx.axis_size(indices, 0) | update_dims]),
            type: :f32,
            backend: Nx.BinaryBackend
          )
          |> Nx.add(Nx.tensor(100.0, backend: Nx.BinaryBackend))

        target = Nx.iota(shape, type: :f32, backend: Nx.BinaryBackend)
        expected = apply(Nx, unquote(op), [target, indices, updates, [axes: axes]])

        result =
          apply(Nx, unquote(op), [
            Nx.backend_transfer(target, EMLX.Backend),
            Nx.backend_transfer(indices, EMLX.Backend),
            Nx.backend_transfer(updates, EMLX.Backend),
            [axes: axes]
          ])

        assert_equal(Nx.backend_transfer(result, Nx.BinaryBackend), expected)
      end
    end
  end
end

defmodule EMLX.RuntimeCallTest do
  use EMLX.Case, async: true
  import Nx.Defn

  defmodule Callbacks do
    def identity(x, _opts), do: x
  end

  defn smoke(x) do
    Nx.runtime_call(Nx.template(x.shape, x.type), x, [], &Callbacks.identity/2)
  end

  test "Nx.runtime_call/4 round-trips a tensor through a defn JIT" do
    t = Nx.tensor([1.0, 2.0, 3.0], type: :f32, backend: EMLX.Backend)
    result = Nx.Defn.jit(&smoke/1).(t)
    assert Nx.all_close(result, t) |> Nx.to_number() == 1
  end
end
