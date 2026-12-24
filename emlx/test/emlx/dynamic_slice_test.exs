defmodule EMLX.DynamicSliceTest do
  use EMLX.Case, async: true

  test "dynamic strided slices clamp wide signed starts before narrowing" do
    input = Nx.iota({8})
    slice = fn tensor, start -> Nx.slice(tensor, [start], [4], strides: [2]) end
    compiled = Nx.Defn.jit(slice, compiler: EMLX)

    for operation <- [slice, compiled] do
      assert_equal(operation.(input, Nx.tensor(-4_294_967_296, type: :s64)), Nx.tensor([0, 2]))
      assert_equal(operation.(input, Nx.tensor(4_294_967_296, type: :s64)), Nx.tensor([4, 6]))
    end
  end
end
