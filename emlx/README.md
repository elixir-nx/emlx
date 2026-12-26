# EMLX

[![Package](https://img.shields.io/badge/-Package-important)](https://hex.pm/packages/emlx) [![Documentation](https://img.shields.io/badge/-Documentation-blueviolet)](https://hexdocs.pm/emlx)

EMLX is the Nx Backend for the [MLX](https://github.com/ml-explore/mlx) library.

Because of MLX's nature, EMLX with GPU backend is only supported on macOS.

MLX with CPU backend is available on most mainstream platforms, however, the CPU backend may not be as optimized as the GPU backend,
especially for non-macOS OSes, as they're not prioritized for development. Right now, EMLX supports x86_64 and arm64 architectures
on both macOS and Linux.

The M-Series Macs have an unified memory architecture, which allows for more passing data between the CPU and GPU to be effectively a no-op.

Besides the backend, this library also provides a `Nx.Defn.Compiler` implementation that JIT-compiles Nx functions with smart use of MLX command queues.

- **Worker-thread dispatch** — MLX ops run on dedicated threads instead of BEAM dirty schedulers, eliminating scheduler starvation under load.
- **Per-process Metal command queues (`EMLX.CommandQueue`)** — each BEAM process can get its own GPU command queue for true process-level GPU isolation.
- **GPU pointer interop** — `Nx.Backend.from_pointer/5` and `to_pointer/2` for zero-copy Metal buffer sharing with other languages, such as with Python via Pythonx.

Metal does not support 64-bit floats, so neither MLX nor EMLX do either.

## Usage

To use EMLX, you can add it as a dependency in your `mix.exs`:

```elixir
def deps do
  [
    {:emlx, github: "elixir-nx/emlx", sparse: "emlx", branch: "main"}
  ]
end
```

Then, you just need to set `EMLX.Backend` as the default backend for your Nx functions:

```elixir
Nx.default_backend(EMLX.Backend)

# Setting the device to the CPU (default)
Nx.default_backend({EMLX.Backend, device: :cpu})

# Setting the device to the GPU
Nx.default_backend({EMLX.Backend, device: :gpu})

# or use the application config using one of the alternatives above as the value:

config :nx, :default_backend, EMLX.Backend
config :nx, :default_backend, {EMLX.Backend, device: :cpu}
config :nx, :default_backend, {EMLX.Backend, device: :gpu}
```

If you want to use the JIT compiler, you can set the default compiler as shown below.

```elixir
Nx.Defn.default_options(compiler: EMLX)

# Alternatively, we can set this in the application environment

config :nx, :default_defn_options, compiler: EMLX
```

### Compile-time debug flags

Development-only assertion flags (`:enable_bounds_check`, `:detect_non_finites`,
`:compiler_debug`) are read at compile time via `Application.compile_env/3`.
See the [EMLX moduledoc](https://hexdocs.pm/emlx/EMLX.html#module-compile-time-debug-flags)
and `config/dev.exs` for how to enable them and what each flag does.

### MLX binaries

EMLX relies on the [MLX](https://github.com/ml-explore/mlx) library to function, and currently EMLX will download precompiled builds from [mlx-build](https://github.com/cocoa-xu/mlx-build).

#### Using precompiled binaries

While the default configuration should be suitable for most cases, you can customize the MLX binary variant via `config :emlx` in `config/config.exs` or via environment variables. Environment variables take precedence over `config :emlx`, which takes precedence over the built-in defaults (`env > config > default`):

```elixir
# config/config.exs
config :emlx,
  jit: true,                 # LIBMLX_ENABLE_JIT (default: true on macOS, false elsewhere)
  debug: false,              # LIBMLX_ENABLE_DEBUG (default: false)
  build: false,              # LIBMLX_BUILD (default: false)
  macos_compat: false,       # LIBMLX_MACOS_COMPAT (default: false)
  deployment_target: nil,    # LIBMLX_DEPLOYMENT_TARGET (default: "26.2" precompiled, host macOS for source builds)
  libmlx_version: nil,       # LIBMLX_VERSION (default: pinned MLX version)
  cache_dir: nil,            # LIBMLX_CACHE (default: OS user cache dir)
  archive_path: nil          # MLX_ARCHIVE_PATH (default: computed archive path)
```

Because these options are evaluated when `:emlx` is compiled, changing `config :emlx` requires recompiling the dependency:

```bash
mix deps.compile emlx --force
```

If you prefer environment variables, export them in `.bash_profile` or a similar shell configuration file so they stay consistent across sessions.

##### `LIBMLX_VERSION` (`config :emlx, libmlx_version: ...`)

The version of the MLX binary to download. By default EMLX uses its pinned MLX version.

##### `LIBMLX_MACOS_COMPAT` (`config :emlx, macos_compat: ...`)

Defaults to `false`.

On Apple Silicon macOS, precompiled libmlx archives are keyed by deployment target ([mlx-build](https://github.com/cocoa-xu/mlx-build#macos)):

| deployment target | runs on     | AOT NAX kernels |
|-------------------|-------------|-----------------|
| `26.2` (default)  | macOS 26.2+ | yes             |
| `14.0`            | macOS 14+   | no              |

The reduced featureset is only the missing **ahead-of-time NAX kernels** -- MLX's fast GEMM/attention paths on Apple's `MetalPerformancePrimitives` (Metal 4). The `14.0` archive still provides normal Metal GPU ops. On macOS 26.2+, Metal JIT (`jit: true`) can still JIT-compile NAX at runtime even with the `14.0` archive.

Set `LIBMLX_MACOS_COMPAT=true` (or `config :emlx, macos_compat: true`) to download the `14.0` archive. Use this on macOS 15 (and any host older than 26.2); the default `26.2` build will refuse to compile there instead of crashing the VM at runtime.

##### `LIBMLX_DEPLOYMENT_TARGET` (`config :emlx, deployment_target: ...`)

Optional explicit override of the macOS deployment target segment. Accepted values for precompiled archives: `26.2`, `14.0` (source builds accept any dotted macOS version such as `14.0` or `15.0`). When set, this wins over `LIBMLX_MACOS_COMPAT` / `:macos_compat`.

##### `LIBMLX_ENABLE_JIT` (`config :emlx, jit: ...`)

Defaults to `true` on macOS (`apple-darwin`) and `false` on non-Darwin targets (Linux/Windows).

Uses JIT compilation for Metal kernels when `true`. Set `LIBMLX_ENABLE_JIT=false` or `config :emlx, jit: false` on macOS to use the non-JIT precompiled archive or disable `MLX_METAL_JIT` for source builds.

##### `LIBMLX_ENABLE_DEBUG` (`config :emlx, debug: ...`)

Defaults to `false`.

Enhance metal debug workflow by enabling debug information in the Metal shaders when set to `true`.

##### `LIBMLX_CACHE` (`config :emlx, cache_dir: ...`)

The directory to store the downloaded and built archives in. Defaults to the standard cache location for the given operating system.

##### `MLX_ARCHIVE_PATH` (`config :emlx, archive_path: ...`)

Optional path to a local prebuilt libmlx archive tarball, bypassing automatic download.

#### Compiling from source

If you want to compile MLX from source, set `LIBMLX_BUILD=true` or `config :emlx, build: true`.

All options listed in the previous section also apply to source builds. On macOS, source builds leave `CMAKE_OSX_DEPLOYMENT_TARGET` unset by default (targeting the host macOS version) unless `:deployment_target` / `LIBMLX_DEPLOYMENT_TARGET` or `:macos_compat` / `LIBMLX_MACOS_COMPAT` is set.

#### Testing on macOS 15

On a macOS 15 machine locally:

```bash
export LIBMLX_MACOS_COMPAT=true
cd emlx && mix deps.get && mix test
```

Without `LIBMLX_MACOS_COMPAT=true` (or `config :emlx, macos_compat: true`), compilation fails with a message naming both options instead of crashing the VM at runtime.
