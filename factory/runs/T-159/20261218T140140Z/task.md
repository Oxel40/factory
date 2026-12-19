## T-159: Move the tests of `src/model/reference.zig` into their own file
status: in-progress

A refactoring task, with no change in behaviour. `src/model/reference.zig` is the top refactor
hotspot with no split task (4 of the last 20 tasks, about 1,000 lines changed, complexity 71,
coupled with `src/cli/forward.zig` in 4 tasks), and T-156 adds the node reader to it: about 350
lines of readers sit above about 660 lines of tests and capture fixtures. Move the tests and
their fixtures to `src/model/reference_test.zig`, as T-108 did for the config, registered in
`src/model.zig` (T-157's retro, proposal 3). Since 2026-12-18 the `allocation-failure-tests` gate
counts a `<name>_test.zig` sibling's `checkAllAllocationFailures` tests for the file it tests, so
the three allocation-failure tests move with the rest (the answer in `factory/questions/T-159.md`).

### Acceptance
- No behaviour change: on the real model, `app forward --check` prints the same bytes before and
  after. The plan pastes `cmp` of both.
- `src/model/reference.zig` holds no `test` block and no fixture; the test count does not drop, and
  every gate passes.

