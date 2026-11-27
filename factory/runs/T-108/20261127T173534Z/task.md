## T-108: Move the config fixture and tests out of `src/model/config.zig`
status: in-progress

`src/model/config.zig` is the top hotspot of the last 20 tasks (3 tasks, 1,861 lines changed,
2,383 lines now). Only about 600 of those lines are product code. From `const Spec = struct`
(line ~599) to the end, it is the synthetic-GGUF fixture (`fixture_specs`, `array_specs`,
`Fixture`, `build_fixture`, `write_entry`, `write_array_entries`, `parse_fixture`, the byte-map
constants) and the tests built on it. Every task that adds a config key regenerates the whole
file: T-107's plan reproduced 2,164 lines to add about 220. This is the same move T-067 made for
quant.

- Move the fixture to `src/model/testing.zig`, a file only tests import, as
  `src/quant/testing.zig` and `src/gguf/testing.zig` do. Its helpers keep (or get) their
  `/// Test helper` comments, so the mutation tool leaves them alone.
- Move the tests that use the fixture to `src/model/config_test.zig`. Tests that need no fixture
  may stay next to the code they test; the planner decides which, and says why.
- Register both files in `src/model.zig`'s test block.
- Move the code; do not rewrite it. Every test keeps its name and its body. The test-only imports
  of `config.zig` (`gguf_builder`, `gguf_tensor_info`, `gguf_header`) move with it.
- A private name the tests need becomes `pub` in `config.zig`, and only that.
- Do not touch `src/model/weights.zig`; its own fixture is a later task.

### Acceptance
- `zig build test` passes with the same `tests` count as the base.
- `src/model/config.zig` is at most 700 lines and holds no `test` block that uses the fixture,
  and no fixture declaration.
- A mutation run of the file, `fitness/mutate.sh . "$TMPDIR/m" HEAD src/model/config.zig`, plants
  no mutant in fixture code and leaves no unclaimed survivor.
- Only `src/model/`, `src/model.zig` and `tests/equivalent_mutants.jsonl` change.

