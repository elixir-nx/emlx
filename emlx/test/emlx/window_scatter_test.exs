defmodule EMLX.WindowScatterTest do
  use EMLX.Case, async: true

  test "padded windows ignore padding even when a real value equals the sentinel" do
    source = Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    padding = [padding: [{2, 2}]]

    for {op, values, expected} <- [
          {:window_scatter_min, [:infinity, 1.0], [2.0, 7.0]},
          {:window_scatter_max, [:neg_infinity, -1.0], [2.0, 7.0]}
        ] do
      scatter = fn tensor, updates -> apply(Nx, op, [tensor, updates, 0.0, {2}, padding]) end
      input = Nx.tensor(values)

      assert_equal(scatter.(input, source), Nx.tensor(expected))
      assert_equal(Nx.Defn.jit(scatter, compiler: EMLX).(input, source), Nx.tensor(expected))
    end
  end
end
