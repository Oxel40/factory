# T-009 round 1 — implementer

## Summary

Model configuration, as planned. `src/model/config.zig` holds `Config` (25 fields, one per
`qwen4exp.*` key of `docs/ROADMAP.md`), `from_metadata` (architecture check first, then the 25
reads in field order, then the three relations), `is_full_attention`, the seven-reason `Error`
set, `architecture_name`, and the 26 key constants. Guards live in leaf helpers —
`check_architecture`, `get_u32`, `widen_signed`, `get_f32`, `validate`, `divides` — so
`from_metadata` owns only their order. Bad input is always an error, never an assertion; the
zero divisors (`head_count_kv`, `full_attention_interval`) are refused before the line that
divides, and `is_full_attention` adds 1 to `layer` in a `u64` because `layer` may be
`maxInt(u32)`.

The tests build their own GGUF file: 26 entries carrying the values dumped out of
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, written by this repository's writer and
parsed by `gguf.parse`, with the keys spelled as **literal strings** in the fixture table so a
typo in a `key_*` constant still fails. Integer keys accept all eight GGUF integer types; float
keys take `float32` only, and only a positive finite value. 12 tests, 94 in the suite.

## Files changed

- `src/model/config.zig` — new, 748 lines (implementation + fixture + 12 tests).
- `src/gguf/builder.zig` — +40 lines only: `add_int` (the eight integer types, bytes out as the
  unsigned type of the same width), `add_bool`, `add_f32`, `add_f64`. `put_int`, `put_entry_head`,
  `init`, `finish`, `build_example` and the existing builder tests untouched.
- `src/main.zig` — +4 lines: `test { _ = @import("model/config.zig"); }` after the
  `gguf/file.zig` block. No CLI wiring.

## Deviations from the plan

1. **Fixture byte arithmetic.** The plan says the 26 entries end at 1194 with `% 32 == 10` and 22
   bytes of padding. Counted per entry (`8 + key_length + 4 + value_width`, summed over the
   plan's own key table) they end at **1202**, `1202 % 32 == 18`, padding **14**; the total is
   1216 as planned. Constants: `fixture_infos_end = 1_202`, `fixture_bytes = 1_216`; the
   container-scope asserts read `% 32 == 18` and `fixture_bytes == fixture_infos_end + 14`, and
   `build_fixture`'s runtime `builder.position == fixture_infos_end` passes.
2. **`parse_fixture` cannot assert `bytes.len == fixture_bytes`.** Every varied fixture changes
   the length — a `bool` under a key costs 1 byte where the `uint32` it replaces cost 4 — so that
   assert aborts the tests it is meant to serve. It asserts `bytes.len < fixture_buffer_bytes`
   (finish returns a prefix, not the buffer) and `file.entries.len + dropped == 26` instead.
   Test 2 keeps `bytes.len < fixture_bytes`, which is the one that kills a no-op drop.
3. **`build_fixture`'s absolute byte-map assert is guarded** by `omitted_key == null and
   replaced_key == null`, for the same reason, and paired with `builder.metadata_written ==
   entries` for the varied fixtures.
4. **One §4 assert dropped:** `assert(@as(u64, @intCast(widened)) == widened);` in `get_u32`.
   `widened` is already `u64`, so `@intCast` there is an identity and the assert cannot fire —
   a tautology, which the evaluator checklist forbids. The two meaningful ones
   (`@as(u64, count) == widened`, `widened <= 4_294_967_295`) are kept.
5. **Two test-only additions, after the mutation campaign below.** Test 4 gained the widest value
   of each unsigned type written under `context_length` (`uint8` 255, `uint16` 65_535, `uint32`
   4_294_967_295) and read back as those numbers: the plan's fixture only ever wrote 48, so a
   builder arm emitting the `int8` type id for a `uint8` survived every planned test. Test 7
   gained `0.0`, `-1e-6`, `±inf` and a NaN under `layer_norm_rms_epsilon` (→ `OutOfRange`) plus
   `1e-38` accepted: deleting `get_f32`'s positivity/finiteness guard survived the plan's suite.
   Test 7's name is now "a float key takes a float32 only, and a positive finite one". Test
   declarations still total 12, so the count matches the plan.

## Feedback addressed

Not applicable — round 1.

## Fitness

`zig build`, `zig build test`, `zig fmt src build.zig` (then `--check`: clean), and
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`: **all gates pass.**

| metric | value | threshold |
|---|---|---|
| build_ok / test_ok / fmt_ok | 1 / 1 / 1 | == 1 |
| fn_lines_max | 40 (`from_metadata` is 39) | <= 45 |
| line_length_max | 98 | <= 100 |
| assert_density | 2.5385 | >= 2.5 |
| recursive_fns | 0 | <= 0 |
| dependencies | 0 | <= 0 |
| parse_errors | 0 | <= 0 |
| tests | 94 (was 81) | no decrease |
| usize_count | 0 | no increase |

**Operand mutants run** (scratch copy under `$TMPDIR/mut`, one copy per mutant, `zig build test`):
32 mutants, **32 killed**. The plan's 17, plus the class it did not cover: `divides`' arguments
swapped at both call sites; `is_full_attention` reading `config.block_count` instead of
`full_attention_interval`; `interval % ordinal`; the expert comparison with its two counts
swapped; the `get_u32` bound compared against `maxInt(u64)` and the bound guard deleted; two
typo'd `key_*` constants (both die because the fixture table uses literal keys — the plan's
found-and-fixed gap stays fixed); `check_architecture`'s `MissingKey` switched to
`UnsupportedArchitecture`; the architecture compare truncated to the first five characters; and
four mistyped builder writers (wrong bit width, wrong type id, `float64` under the `float32` id,
`bool` four bytes wide). Two survived the first pass and are killed by the test-only additions in
deviation 5.

## Concerns

- **assert_density margin.** 2.5385 against a floor of 2.5, as the plan predicted. `validate` and
  `matches` carry no asserts (the plan's reasoning: anything in `validate` would restate its
  guards), and they are what pull the average down. Nothing here can be deleted without
  approaching the floor.
- **The test-only import links the writer.** `config.zig` imports `gguf/builder.zig` for the
  fixture. Today `main.zig` reaches `config.zig` only through a `test` block, so the writer is
  not in the product binary; the moment T-010 calls `from_metadata` from `main`, the builder's
  writer code is linked into the executable. Moving the fixture and tests to their own file is
  the fix if that matters more than keeping a file's tests beside its code.
- **`get_f32` policy.** Refusing zero, negative, NaN and infinite floats is the plan's rule, and
  both real values (1e-6, 1e7) pass. It is where a future model with a legitimately zero epsilon
  or a `freq_base` of 1.0 would be rejected, and `OutOfRange` is then the wrong-sounding name.
- `assert(file.entries.len >= 26)` is the weakest assert in the file: it states the contract's
  arithmetic, but no input that reaches that line can falsify it. `assert(@typeInfo(Config)
  …== 25)` is the one that actually earns its place.
