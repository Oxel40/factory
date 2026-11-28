## T-120: Move the weight binder's fixture and tests out of `src/model/weights.zig`
status: in-progress

`src/model/weights.zig` (1,543 lines) is the third hotspot, and `Binder.derived` is 69 lines
against TigerStyle's fixed 70-line cap: the next tensor M3 prices will break that gate. Do for this
file what T-108 did for `config.zig`.

- Move the test fixture builders (`fix_*`) and the `test` blocks into
  `src/model/weights_test.zig`, registered in `src/model.zig`'s test block, with shared helpers in
  `src/model/testing.zig` where `config_test.zig` already keeps its own.
- Split `derived` into named steps (for example one per group of tensors it prices) so that no
  function is over 50 lines, without changing what it computes.
- Move code without rewriting it: comments that move stay as they are (T-114 sweeps them).

### Acceptance
- `src/model/weights.zig` holds no `test` block and no `fix_*` function; the moved tests all run
  (`tests` does not fall) and pass.
- No function in `src/model/weights.zig` is longer than 50 lines.
- Only `src/model/` and `src/model.zig` change; `app inspect` on the real model is unchanged.

