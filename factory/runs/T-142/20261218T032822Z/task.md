## T-142: Split `src/cli/forward_test.zig` by concern
status: in-progress

A refactoring task, with no change in behaviour. `src/cli/forward_test.zig` is 1,911 lines with
three concerns (T-133's round-2 Concerns named them): the report and capture-file tests with
their capture writers (`write_capture`, `write_routing`, `write_digest_list`, ...), the tables of
the two-block model image (`image_*_rows`, `image_specs`, `image_file`, `image_paths`), and the
tests that walk that image end to end through `check_model`. T-103 and T-139 add walk tests here
before this runs, and T-147 adds more after it.

1. Split the file along those three concerns. The plan picks the file names and says which
   helpers two files share and where they live.
2. Every new file is reachable from `src/cli.zig`'s test roots (the `registered-files` and
   `referenced-files` gates).

### Acceptance
- The same tests run, and the test count does not drop. The plan lists each test's new file.
- Each file is under 1,000 lines and holds one concern.
- Every gate passes.

