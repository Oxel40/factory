## T-053: Fail every allocation of the GGUF file parser
status: in-progress

TigerStyle: handle every error, out of memory included. `src/gguf/file.zig` is the only product
file that allocates (`parse` allocates the metadata and tensor-info arrays), and no test fails
those allocations, so the `allocation-failure-tests` fitness function counts it (1 file).

- Add a test that runs `parse` on a small two-tensor file from the T-006 builder under
  `std.testing.checkAllAllocationFailures`: every allocation fails once, and each run must return
  `error.OutOfMemory` without leaking (the testing allocator checks).
- If a failure leaks or leaves a half-built `File`, fix `parse` so that it frees what it
  allocated before the failure (`errdefer`).

### Acceptance
- `alloc_untested_files` is 0.
- The evaluator deletes one `errdefer` in `parse` in a scratch copy and shows the new test failing
  with a leak.

