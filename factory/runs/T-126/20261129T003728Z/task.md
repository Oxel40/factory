## T-126: Split `src/model/config_test.zig` in two
status: in-progress

`src/model/config_test.zig` is the #1 hotspot in `factory/hotspots.sh`: 1,446 lines and 54 tests,
changed by four tasks in a row. Every task that touches it pastes it whole into its plan, and
T-114's planner needed two attempts partly because of it. It holds two kinds of tests: ones that
build a GGUF fixture and parse a `Config` from it, and ones that build a `Config` by hand and test
`validate` and the derived values. Move the second kind into `src/model/config_validate_test.zig`
and register it in `src/model.zig`'s test block next to `config_test.zig`. A fixture helper both
files need goes in `src/model/testing.zig`, or stays where it is and is imported.

This is a move. Change no test, assertion or helper body, and add none.

### Acceptance
- `src/model/config_test.zig` and `src/model/config_validate_test.zig` are each under 900 lines.
- The `tests` metric is unchanged, and each of the 54 test names appears exactly once across the
  two files: `grep -h '^test "' src/model/config*_test.zig | sort | uniq -d` prints nothing.
- Every moved test is byte-identical to the base: `diff` of each test block shows only the move.
- Every gate passes, and the mutation score of `src/model/config.zig` does not fall.

