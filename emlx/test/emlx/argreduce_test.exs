defmodule EMLX.ArgreduceTest do
  use EMLX.Case, async: true

  test "eager and compiled reductions select the last NaN and respect numeric ties" do
    rows = Nx.tensor([[1.0, :nan, 2.0, :nan], [3.0, 3.0, -1.0, -1.0]])

    for {op, low, high} <- [{:argmax, 0, 1}, {:argmin, 2, 3}],
        {tie_break, finite} <- [{:low, low}, {:high, high}] do
      reduce = fn tensor -> apply(Nx, op, [tensor, [axis: 1, tie_break: tie_break]]) end
      global = fn tensor -> apply(Nx, op, [tensor, [tie_break: tie_break]]) end

      assert_equal(reduce.(rows), Nx.tensor([3, finite]))
      assert_equal(Nx.Defn.jit(reduce, compiler: EMLX).(rows), Nx.tensor([3, finite]))
      assert Nx.to_number(global.(rows)) == 3
      assert Nx.to_number(Nx.Defn.jit(global, compiler: EMLX).(rows)) == 3
    end
  end
end
