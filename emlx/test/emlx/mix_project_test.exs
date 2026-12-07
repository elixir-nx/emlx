defmodule EMLX.MixProjectTest do
  use ExUnit.Case, async: false

  @env_keys ~w(
    LIBMLX_VERSION
    LIBMLX_CACHE
    MLX_ARCHIVE_PATH
    LIBMLX_BUILD
    LIBMLX_ENABLE_JIT
    LIBMLX_ENABLE_DEBUG
    LIBMLX_DEPLOYMENT_TARGET
    LIBMLX_MACOS_COMPAT
    TARGET_ARCH
    TARGET_OS
    TARGET_ABI
  )

  @config_keys [
    :jit,
    :debug,
    :build,
    :macos_compat,
    :deployment_target,
    :libmlx_version,
    :cache_dir,
    :archive_path
  ]

  setup do
    previous_env = Map.new(@env_keys, fn key -> {key, System.get_env(key)} end)

    previous_config =
      Map.new(@config_keys, fn key -> {key, Application.fetch_env(:emlx, key)} end)

    on_exit(fn ->
      Enum.each(previous_env, fn
        {key, nil} -> System.delete_env(key)
        {key, val} -> System.put_env(key, val)
      end)

      Enum.each(previous_config, fn
        {key, :error} -> Application.delete_env(:emlx, key)
        {key, {:ok, val}} -> Application.put_env(:emlx, key, val)
      end)
    end)

    Enum.each(@env_keys, &System.delete_env/1)
    Enum.each(@config_keys, &Application.delete_env(:emlx, &1))
    :ok
  end

  defp set_darwin_target do
    System.put_env("TARGET_ARCH", "arm64")
    System.put_env("TARGET_OS", "apple")
    System.put_env("TARGET_ABI", "darwin")
  end

  defp set_linux_target(arch \\ "x86_64") do
    System.put_env("TARGET_ARCH", arch)
    System.put_env("TARGET_OS", "linux")
    System.put_env("TARGET_ABI", "gnu")
  end

  defp make_env do
    EMLX.MixProject.project()
    |> Keyword.fetch!(:make_env)
    |> then(& &1.())
  end

  describe "default libmlx options by target" do
    test "defaults to jit: true and debug: false on arm64-apple-darwin" do
      set_darwin_target()

      config = EMLX.MixProject.libmlx_config()
      assert config.target == "arm64-apple-darwin"
      assert config.features == %{jit?: true, debug?: false, build?: false}
      assert config.macos_deployment_target == "26.2"
      assert config.variant == "-26.2-jit"

      env = make_env()
      assert env["LIBMLX_ENABLE_JIT"] == "true"
      assert env["LIBMLX_ENABLE_DEBUG"] == "false"
      assert env["MLX_BUILD"] == "false"
      assert env["MLX_VARIANT"] == "-26.2-jit"
      assert env["MACOSX_DEPLOYMENT_TARGET"] == "26.2"
      assert :mlx in EMLX.MixProject.project()[:compilers]
    end

    test "defaults to jit: false and debug: false on Linux targets" do
      for arch <- ["x86_64", "aarch64"] do
        set_linux_target(arch)

        config = EMLX.MixProject.libmlx_config()
        assert config.target == "#{arch}-linux-gnu"
        assert config.features == %{jit?: false, debug?: false, build?: false}
        assert config.macos_deployment_target == nil
        assert config.variant == ""

        env = make_env()
        assert env["LIBMLX_ENABLE_JIT"] == "false"
        assert env["LIBMLX_ENABLE_DEBUG"] == "false"
        assert env["MLX_BUILD"] == "false"
        assert env["MLX_VARIANT"] == ""
        assert env["MACOSX_DEPLOYMENT_TARGET"] == nil
      end
    end

    test "source builds keep platform JIT defaults and forward LIBMLX_ENABLE_JIT" do
      set_darwin_target()
      System.put_env("LIBMLX_BUILD", "true")

      darwin_env = make_env()
      assert darwin_env["LIBMLX_ENABLE_JIT"] == "true"
      assert darwin_env["LIBMLX_ENABLE_DEBUG"] == "false"
      assert darwin_env["MLX_BUILD"] == "true"
      assert darwin_env["MLX_VARIANT"] == "-build-jit"
      refute :mlx in EMLX.MixProject.project()[:compilers]

      set_linux_target("x86_64")

      linux_env = make_env()
      assert linux_env["LIBMLX_ENABLE_JIT"] == "false"
      assert linux_env["MLX_BUILD"] == "true"
      assert linux_env["MLX_VARIANT"] == "-build"
    end
  end

  describe "config :emlx options and env > config > default precedence" do
    test "config :emlx, jit: false disables JIT on macOS" do
      set_darwin_target()
      Application.put_env(:emlx, :jit, false)

      config = EMLX.MixProject.libmlx_config()
      assert config.features.jit? == false
      assert config.variant == "-26.2"

      env = make_env()
      assert env["LIBMLX_ENABLE_JIT"] == "false"
      assert env["MLX_VARIANT"] == "-26.2"
    end

    test "config :emlx, debug: true, build: true, macos_compat: true configures all features" do
      set_darwin_target()
      Application.put_env(:emlx, :debug, true)
      Application.put_env(:emlx, :build, true)
      Application.put_env(:emlx, :macos_compat, true)

      config = EMLX.MixProject.libmlx_config()
      assert config.features == %{jit?: true, debug?: true, build?: true}
      assert config.macos_deployment_target == "14.0"
      assert config.variant == "-14.0-build-debug-jit"

      env = make_env()
      assert env["LIBMLX_ENABLE_JIT"] == "true"
      assert env["LIBMLX_ENABLE_DEBUG"] == "true"
      assert env["MLX_BUILD"] == "true"
      assert env["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
      assert env["MLX_VARIANT"] == "-14.0-build-debug-jit"
      refute :mlx in EMLX.MixProject.project()[:compilers]
    end

    test "LIBMLX_ENABLE_JIT=false overrides both config :emlx, jit: true and macOS default" do
      set_darwin_target()

      for falsy <- ["false", "0", "no", "off"] do
        Application.put_env(:emlx, :jit, true)
        System.put_env("LIBMLX_ENABLE_JIT", falsy)

        config = EMLX.MixProject.libmlx_config()
        assert config.features.jit? == false
        assert config.variant == "-26.2"
        assert make_env()["LIBMLX_ENABLE_JIT"] == "false"

        Application.delete_env(:emlx, :jit)
        assert EMLX.MixProject.libmlx_config().features.jit? == false
      end
    end

    test "empty env var falls through to config and defaults" do
      set_darwin_target()
      System.put_env("LIBMLX_ENABLE_JIT", "")
      assert EMLX.MixProject.libmlx_config().features.jit? == true

      Application.put_env(:emlx, :jit, false)
      assert EMLX.MixProject.libmlx_config().features.jit? == false
    end

    test "LIBMLX_ENABLE_DEBUG and LIBMLX_BUILD env vars override config values" do
      set_darwin_target()
      Application.put_env(:emlx, :debug, false)
      Application.put_env(:emlx, :build, true)

      System.put_env("LIBMLX_ENABLE_DEBUG", "true")
      System.put_env("LIBMLX_BUILD", "false")

      config = EMLX.MixProject.libmlx_config()
      assert config.features == %{jit?: true, debug?: true, build?: false}
      assert config.variant == "-26.2-debug-jit"

      env = make_env()
      assert env["LIBMLX_ENABLE_DEBUG"] == "true"
      assert env["MLX_BUILD"] == "false"
      assert :mlx in EMLX.MixProject.project()[:compilers]

      Application.put_env(:emlx, :debug, true)
      System.put_env("LIBMLX_ENABLE_DEBUG", "false")
      assert make_env()["LIBMLX_ENABLE_DEBUG"] == "false"
    end

    test "normalizes truthy LIBMLX_ENABLE_JIT values to true" do
      set_linux_target("x86_64")
      System.put_env("LIBMLX_BUILD", "true")

      for value <- ["true", "1", "yes", "on"] do
        System.put_env("LIBMLX_ENABLE_JIT", value)
        env = make_env()
        assert env["LIBMLX_ENABLE_JIT"] == "true"
        assert env["MLX_VARIANT"] == "-build-jit"
      end
    end

    test "config :emlx supports libmlx_version, cache_dir, and archive_path with env override" do
      set_darwin_target()
      Application.put_env(:emlx, :libmlx_version, "0.99.0")
      Application.put_env(:emlx, :cache_dir, "/tmp/emlx-config-cache")
      Application.put_env(:emlx, :archive_path, "/tmp/custom-config.tar.gz")

      config = EMLX.MixProject.libmlx_config()
      assert config.version == "0.99.0"
      assert config.cache_dir == Path.expand("/tmp/emlx-config-cache")
      assert config.libmlx_archive == "/tmp/custom-config.tar.gz"

      env = make_env()
      assert env["MLX_VERSION"] == "0.99.0"
      assert env["EMLX_CACHE_DIR"] == Path.expand("/tmp/emlx-config-cache")

      System.put_env("LIBMLX_VERSION", "0.99.1")
      System.put_env("LIBMLX_CACHE", "/tmp/emlx-env-cache")
      System.put_env("MLX_ARCHIVE_PATH", "/tmp/custom-env.tar.gz")

      env_config = EMLX.MixProject.libmlx_config()
      assert env_config.version == "0.99.1"
      assert env_config.cache_dir == Path.expand("/tmp/emlx-env-cache")
      assert env_config.libmlx_archive == "/tmp/custom-env.tar.gz"
    end

    test "config :emlx, archive_path prevents source-build fallback on unsupported targets" do
      System.put_env("TARGET_ARCH", "aarch64")
      System.put_env("TARGET_OS", "linux")
      System.put_env("TARGET_ABI", "musl")
      Application.put_env(:emlx, :archive_path, "/tmp/mlx-musl.tar.gz")

      config = EMLX.MixProject.libmlx_config()
      assert config.features.build? == false
      assert config.libmlx_archive == "/tmp/mlx-musl.tar.gz"
      assert :mlx in EMLX.MixProject.project()[:compilers]
    end

    test "rejects invalid non-boolean and non-string config :emlx values" do
      set_darwin_target()

      for key <- [:jit, :debug, :build, :macos_compat] do
        Application.put_env(:emlx, key, "true")

        assert_raise Mix.Error, ~r/Invalid config :emlx, :#{key}.*Expected a boolean/, fn ->
          EMLX.MixProject.libmlx_config()
        end

        Application.delete_env(:emlx, key)
      end

      for key <- [:deployment_target, :libmlx_version, :cache_dir, :archive_path] do
        Application.put_env(:emlx, key, 14)

        assert_raise Mix.Error, ~r/Invalid config :emlx, :#{key}.*Expected a string/, fn ->
          EMLX.MixProject.libmlx_config()
        end

        Application.delete_env(:emlx, key)
      end
    end
  end

  describe "macOS deployment target resolution" do
    test "source builds leave MACOSX_DEPLOYMENT_TARGET unset by default" do
      set_darwin_target()
      System.put_env("LIBMLX_BUILD", "true")

      env = make_env()
      assert env["MACOSX_DEPLOYMENT_TARGET"] == nil
      assert env["MLX_VARIANT"] == "-build-jit"
    end

    test "source builds forward LIBMLX_MACOS_COMPAT=true as 14.0" do
      set_darwin_target()
      System.put_env("LIBMLX_BUILD", "true")
      System.put_env("LIBMLX_MACOS_COMPAT", "true")

      env = make_env()
      assert env["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
      assert env["MLX_VARIANT"] == "-14.0-build-jit"
    end

    test "source builds forward explicit LIBMLX_DEPLOYMENT_TARGET over LIBMLX_MACOS_COMPAT" do
      set_darwin_target()
      System.put_env("LIBMLX_BUILD", "true")
      System.put_env("LIBMLX_MACOS_COMPAT", "true")
      System.put_env("LIBMLX_DEPLOYMENT_TARGET", "15.0")

      env = make_env()
      assert env["MACOSX_DEPLOYMENT_TARGET"] == "15.0"
      assert env["MLX_VARIANT"] == "-15.0-build-jit"
    end

    test "config :emlx, deployment_target works for precompiled and source builds with env override" do
      set_darwin_target()
      Application.put_env(:emlx, :deployment_target, "14.0")

      precompiled = make_env()
      assert precompiled["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
      assert precompiled["MLX_VARIANT"] == "-14.0-jit"

      System.put_env("LIBMLX_DEPLOYMENT_TARGET", "26.2")
      overridden = make_env()
      assert overridden["MACOSX_DEPLOYMENT_TARGET"] == "26.2"
      assert overridden["MLX_VARIANT"] == "-26.2-jit"

      System.delete_env("LIBMLX_DEPLOYMENT_TARGET")
      Application.put_env(:emlx, :build, true)

      source_from_config = make_env()
      assert source_from_config["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
      assert source_from_config["MLX_VARIANT"] == "-14.0-build-jit"

      System.put_env("LIBMLX_DEPLOYMENT_TARGET", "15.0")
      source_overridden = make_env()
      assert source_overridden["MACOSX_DEPLOYMENT_TARGET"] == "15.0"
      assert source_overridden["MLX_VARIANT"] == "-15.0-build-jit"
    end

    test "LIBMLX_MACOS_COMPAT=false overrides config :emlx, macos_compat: true" do
      set_darwin_target()
      Application.put_env(:emlx, :macos_compat, true)
      assert make_env()["MACOSX_DEPLOYMENT_TARGET"] == "14.0"

      System.put_env("LIBMLX_MACOS_COMPAT", "false")
      assert make_env()["MACOSX_DEPLOYMENT_TARGET"] == "26.2"
    end

    test "source builds reject malformed LIBMLX_DEPLOYMENT_TARGET values" do
      set_darwin_target()
      System.put_env("LIBMLX_BUILD", "true")

      for invalid <- ["not-a-version", "14.0; echo bad", "14"] do
        System.put_env("LIBMLX_DEPLOYMENT_TARGET", invalid)

        assert_raise Mix.Error, ~r/Invalid LIBMLX_DEPLOYMENT_TARGET/, fn ->
          make_env()
        end
      end
    end

    test "prebuilt Darwin builds keep default 26.2 and 14.0 compat selection" do
      set_darwin_target()

      assert make_env()["MACOSX_DEPLOYMENT_TARGET"] == "26.2"

      System.put_env("LIBMLX_MACOS_COMPAT", "true")
      assert make_env()["MACOSX_DEPLOYMENT_TARGET"] == "14.0"
    end

    test "non-Darwin targets leave MACOSX_DEPLOYMENT_TARGET nil" do
      set_linux_target()
      System.put_env("LIBMLX_BUILD", "true")
      System.put_env("LIBMLX_MACOS_COMPAT", "true")
      System.put_env("LIBMLX_DEPLOYMENT_TARGET", "14.0")

      env = make_env()
      assert env["MACOSX_DEPLOYMENT_TARGET"] == nil
      assert env["MLX_VARIANT"] == "-build"
    end

    if :os.type() == {:unix, :darwin} do
      test "source builds reject a deployment target newer than the host macOS" do
        System.put_env("LIBMLX_BUILD", "true")
        System.put_env("LIBMLX_DEPLOYMENT_TARGET", "99.0")

        assert_raise Mix.Error, ~r/Source-built libmlx for macOS deployment target 99\.0/, fn ->
          make_env()
        end
      end
    end
  end
end
