defmodule EMLX.DeviceInfoTest do
  use ExUnit.Case, async: true

  defp assert_valid_info_map(info) do
    assert is_map(info)

    Enum.each(info, fn {key, value} ->
      assert is_binary(key)
      assert is_binary(value) or (is_integer(value) and value >= 0)
    end)
  end

  test "device_info/0 matches default_device/0" do
    info = EMLX.device_info()
    assert_valid_info_map(info)
    assert info == EMLX.device_info(EMLX.default_device())
  end

  test "device_info(:cpu) returns valid hardware metadata" do
    info = EMLX.device_info(:cpu)
    assert_valid_info_map(info)
    assert is_binary(info["architecture"])
    assert byte_size(info["architecture"]) > 0
    assert EMLX.device_info({:cpu, 0}) == info
  end

  @tag :metal
  test "device_info(:gpu) returns Metal device metadata" do
    info = EMLX.device_info(:gpu)
    assert_valid_info_map(info)
    assert is_binary(info["architecture"])
    assert byte_size(info["architecture"]) > 0
    assert is_binary(info["device_name"])
    assert byte_size(info["device_name"]) > 0
    assert is_integer(info["memory_size"]) and info["memory_size"] > 0
    assert is_integer(info["max_buffer_length"]) and info["max_buffer_length"] > 0

    assert is_integer(info["max_recommended_working_set_size"]) and
             info["max_recommended_working_set_size"] > 0

    assert EMLX.device_info({:gpu, 0}) == info
  end

  test "device_info returns an empty map for unavailable device index" do
    assert EMLX.device_info({:gpu, 99}) == %{}
  end

  test "device_info raises ArgumentError for invalid device arguments" do
    assert_raise ArgumentError, ~r/unknown device/, fn ->
      apply(EMLX, :device_info, [:tpu])
    end

    assert_raise ArgumentError, ~r/unknown device/, fn ->
      apply(EMLX, :device_info, [{:tpu, 0}])
    end

    assert_raise ArgumentError, ~r/non-negative device index/, fn ->
      EMLX.device_info({:gpu, -1})
    end

    assert_raise ArgumentError, ~r/expected device/, fn ->
      apply(EMLX, :device_info, ["gpu"])
    end
  end

  test "EMLX.NIF.device_info/1 rejects invalid terms cleanly" do
    assert {:error, _} = EMLX.NIF.device_info(:tpu)
    assert {:error, _} = EMLX.NIF.device_info({:gpu, -1})
    assert {:error, _} = EMLX.NIF.device_info(123)
  end
end
