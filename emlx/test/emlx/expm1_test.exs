defmodule EMLX.Expm1Test do
  use EMLX.Case, async: true

  @tag :metal
  test "eager and compiled Metal expm1 preserve precision near zero and across range reduction" do
    input = Nx.tensor([-1.0e-20, 1.0e-20, 0.5, 1.0, 3.0], backend: {EMLX.Backend, device: :gpu})
    expected = Nx.tensor([-1.0e-20, 1.0e-20, 0.6487213, 1.7182819, 19.085537])
    compiled = Nx.Defn.jit(&Nx.expm1/1, compiler: EMLX, device: :gpu)

    for result <- [Nx.expm1(input), compiled.(input)] do
      assert {:gpu, _} = EMLX.Backend.from_nx(result)
      assert_equal(result[0..1], expected[0..1])
      assert_all_close(result[2..4], expected[2..4], ulps: 1)
    end
  end
end
