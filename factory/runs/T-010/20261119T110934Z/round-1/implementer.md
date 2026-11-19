# T-010 round 1 — implementer

## Summary

Replaced the placeholder program in `src/main.zig` with the `inspect` command, exactly the design
in `plan.md` §4: `parse_args` (three guards: argument count, command name, empty path), `inspect`
(open every shard through `gguf_model.open`, `defer close`, config from `model/config.zig`),
`count_tensors`, `collect_type_bytes`, `add_tensor_bytes`, the stable insertion sort
`sort_type_bytes`, `print_config` (inline over `Config`'s field names), and `print_type_bytes`
(`{d:.2}` GiB, divisor `gib_bytes`). Report to stdout; the single usage line to stderr followed by
`std.process.exit(2)`. A path-shaped argument that names no model is handed to `open`.

Constants shared as the plan names them: `command_inspect`, `argument_count_inspect`,
`exit_status_usage`, `gib_bytes`, `gib_bytes_f64`, `usage_message`, `type_slot_count_max`, with the
`comptime` block tying `type_slot_count_max` to the tensor-type table and `gib_bytes` to its units.

All 9 tests of §7 are written, and the 9 `test { _ = @import(...) }` anchor blocks are kept at the
bottom; only the placeholder test was deleted. Nothing outside `src/main.zig` changed.

Verified, in this session:

- `zig build`, `zig build test` → 114/114 pass; `zig fmt --check src build.zig` clean.
- `zig build run -- inspect <first-shard>` → exit 0, 0.3 s, 41 lines; diffed byte-for-byte against
  the plan's measured output (`match: True`): `architecture = qwen4exp`, `shard_count = 2`,
  `tensor_count = 1224`, `block_count = 48`, `embedding_length = 2560`, `expert_count = 512`,
  `expert_used_count = 10`, `full_attention_interval = 4`, then 13 type lines led by
  `iq4_nl = 44.00 GiB` and ending `f16 = 0.00 GiB`.
- Argument paths, run against the installed binary: `app`, `app inspect`, `app inspect a.gguf
  b.gguf`, `app bogus x.gguf`, `app inspect ""` and `app inspect <300 args>` → exit 2 with exactly
  `usage: app inspect <path-to-first-shard.gguf>` on stderr; `app inspect <shard 2>` → exit 1
  `InvalidShardName`; `app inspect <directory>` → exit 1 `IsDir`; `app inspect /nope/missing` and
  `app inspect --help` → exit 1 `FileNotFound`. The last two are the "not usage" cases §7.3 pins.

## Files changed

- `src/main.zig` — the only file (`git status`: `M src/main.zig`, 517 insertions, 10 deletions).

## Deviations from the plan

1. `assert(gib_bytes == 1_024 * 1_024 * 1_024)` instead of the plan's
   `assert(gib_bytes == 1_073_741_824)`. `gib_bytes` is declared `1 << 30`, so the plan's version
   compares a constant with its own value spelled twice and can never fire; the product form is the
   unit's definition and fires on a divisor off by an order of magnitude (`1 << 20`, `1 << 40`).
2. `add_tensor_bytes` omits the plan's
   `assert(totals.slots[totals.used - 1].bytes == bytes)`. It restates the assignment two lines
   above, so it cannot fire; the distinctness it was meant to protect is pinned by test 4's
   `used == 3` for four tensors (a per-tensor slot opens a fourth slot).
3. `@typeInfo(TensorType).@"enum".field_names.len`, not the plan's `.fields.len`: Zig 0.17's enum
   `@typeInfo` has `field_names`/`field_values` and no `fields` (`std/lang.zig:807`). Same in test
   6's `inline for`.
4. `if (arguments.len != argument_count_inspect)`, the plan's own line; it compiles as written in
   0.17 (comparison widens `u8` to `usize`), so no cast was needed. My first version cast the
   length to `u8`; that was dropped, and `app inspect <300 args>` now answers usage (exit 2)
   instead of panicking in `@intCast`.
5. §4 says "replace the module doc with the one above" but gives no module doc, so I wrote one in
   the house doc style (what each part does, why nothing is copied, why usage is an answer).
   `TypeTotals`'s doc carries the plan's invariant sentence.
6. Two extra comparisons inside tests the plan names, both on cases the plan already requires:
   test 2 asserts its table holds 9 lists (fixture shape), and test 6 asserts that after sorting
   `slots[0]` is `f32` (1024 bytes at 256 elements) and `slots[12]` is `q2_0` (72), which pins the
   order at both ends of the full 13-slot array. `test_info` also fills the dimension slots past
   `count` with 1 itself, so every fixture honours `element_count`'s contract whatever the caller
   passes; its two asserts (`count >= 1`, `count <= dimensions.len`) are the plan's.

## Feedback addressed

Not applicable — round 1.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **### Fitness: all gates pass**.

build 1, tests 1, fmt 1, fn_lines_max 40 (≤ 70), line_length_max 98 (≤ 100), assert_density
2.4762 (≥ 2), recursive_fns 0, unbounded_loops 0, swallowed_errors 0, dependencies 0,
parse_errors 0, tests 114 (up from 106), usize_count 0, allocation_sites 2 (unchanged),
todo_count 0, loc 5674. Every gate metric matches the plan's §8 prediction; `loc` is 30 lines
above the estimate, all of it comments.

## Concerns

- Exit status for a path-shaped argument is 1 with a Zig error trace on stderr (the plan's stated
  behaviour), not the tidier one-line error a human might want from a CLI. Worth a later task if
  the trace bothers anyone; nothing in T-010 asks for it.
- `print_config`'s `assert(printed == 25)` is a deliberate tie between this file and `Config`'s
  field count: adding a hyperparameter to `model/config.zig` without printing it panics here. That
  is the plan's design and it is loud rather than silent, but it is the one place this file knows
  `Config`'s size.
- `app inspect --help` prints `FileNotFound` rather than the usage line. That is what §2/§7.3
  prescribe (flags are paths, only argument *shape* is usage), and a human reading the plan will
  agree; flagging it in case a human expects `--help` to be usage.
