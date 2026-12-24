# Load the upstream suite from a local test entry point so it also runs
# when the test runner invokes each file under test/ separately.
nx_path = Map.fetch!(Mix.Project.deps_paths(), :nx)
files = Path.wildcard(Path.join(nx_path, "conformance/*_test.exs"))

if files == [] do
  raise "No Nx conformance tests found in #{nx_path}"
end

for test_file <- files do
  Code.require_file(test_file)
end
