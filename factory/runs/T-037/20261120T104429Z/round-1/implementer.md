# Implementer report — T-037 Dequantize IQ2_S, round 1

## Summary

`src/quant/iq2_s.zig` is written: ggml's `dequantize_row_iq2_s`
(`third_party/llama.cpp/ggml/src/ggml-quants.c:2543`) ported as one `dequantize_iq2_s` over a row
plus one `decode_group` over one 32-element group, with the 10-bit grid index built as
`qs[i] | (qh[group] << (8 - 2*i) & 0x300)` and the values read out of the eight bytes of one
`iq2s_grid` entry. `.iq2_s` is now a real arm of the switch in `src/quant/dequantize.zig`, so
`UnsupportedTensorType` is gone from that file's code and from `dequantize`'s inferred error set.
The golden IQ2_S sample (`tests/golden/quant/iq2_s.bin`, 35,424 bytes = `16 + 1312 + 16384` twice)
dequantizes bit for bit against the values ggml wrote, and the golden table now walks 13 formats.
Every fitness gate passes; `tests` 194 → 201.

Plan-fidelity check: the new file is byte-identical to Appendix A, and each of the four edited
files is byte-identical to its HEAD version with Appendix B's hunks applied:

```
$ for f in src/main.zig src/quant/iq_tables.zig src/quant/dequantize.zig tests/golden/dequantize_test.zig; do
    git show HEAD:$f > $S/$f; patch $S/$f < <extracted Appendix B hunk>; done
$ diff -u $S/$f $f            # per file
identical                     # ×4, patch reported no offsets or rejects
$ python3 -c '... Appendix A fence == src/quant/iq2_s.zig ...'
iq2_s.zig == Appendix A: True
```

The only content not from the plan is two corrected comments in `dequantize.zig` (Deviation 2).

## Files changed

```
 src/main.zig                     |  1 +
 src/quant/dequantize.zig         | 75 +++++++++++++++++-----------------------
 src/quant/iq_tables.zig          |  9 +++--
 tests/golden/dequantize_test.zig | 29 +++++++++-------
 4 files changed, 54 insertions(+), 60 deletions(-)
?? src/quant/iq2_s.zig            (new, 406 lines, 8 tests)
```

- `src/quant/iq2_s.zig` — new. `block_bytes = 82`, `block_elements = 256`, 8 comptime layout
  asserts tying them to `tensor_type.block_bytes(.iq2_s)`, one `decode_group`, one
  `dequantize_iq2_s`, 8 tests (all eight of §7's names).
- `src/main.zig:545` — `_ = @import("quant/iq2_s.zig");` in the existing test block, so the new
  file's tests run.
- `src/quant/iq_tables.zig` — the "none of them reads `iq2s_grid` yet" sentence deleted (now false)
  and the temporary `_ = &iq2s_grid;` test anchor deleted (its caller exists now). Measured diff:
  `4 insertions(+), 5 deletions(-)`.
- `src/quant/dequantize.zig` — `.iq2_s => iq2_s.dequantize_iq2_s(blocks, out)`; header and doc
  comments now say all thirteen types reach f32; the
  `"a format the switch does not answer yet is refused, and it is refused before anything is read"`
  test is deleted (unreachable); the empty-row test is renamed
  `"an empty row dequantizes to nothing, for every format of the enum"` and iterates
  `@typeInfo(TensorType).@"enum".field_values`; `.iq2_s` added to the ±1 size test (both directions
  expect `SizeMismatch`). 5 tests remain.
- `tests/golden/dequantize_test.zig` — `@embedFile("quant/iq2_s.bin")`, its length assert
  (`35_424 // 16 + 1312 + 16384, then 16 + 1312 + 16384`), the table entry
  `.{ .bytes = samples_iq2_s, .kind = .iq2_s, .samples = 2, .elements = 8_192 }`,
  `assert(golden.len == 13)`, and the header/walk names rewritten from twelve to thirteen. 6 tests.

## Deviations from the plan

1. **"`dequantize`'s error set shrinks to `error{ SizeMismatch }`" (§2, §3) cannot be written as an
   annotation; Appendix B's inferred `!void` is kept.** `row_bytes` still answers
   `NotBlockAligned` and `TooManyElements`, so the declared set must carry them. Measured in a
   scratch copy of the finished tree:

   ```
   src/quant/dequantize.zig:41:33: error: expected type 'error{SizeMismatch}!void', found '...row_bytes...error_set'
   note: 'error.TooManyElements' not a member of destination error set
   note: 'error.NotBlockAligned' not a member of destination error set
   ```

   Replacing the annotation with `error{ SizeMismatch, NotBlockAligned, TooManyElements }!void`
   compiles and passes, which is the evidence that the inferred set no longer holds
   `UnsupportedTensorType` — the claim §2 cares about.
2. **Two comments Appendix B left false were rewritten** (the only non-plan bytes in the four files).
   After this change no format lacks a dequantizer, so both sentences asserted a case that no
   longer exists, and the first contradicts the sentence Appendix B puts directly after it:
   - header: `and a format whose dequantizer does not exist yet answers instead of doing nothing.`
     → `and a byte count that is not that price is refused before any format's bytes are read.`
     True: `row_bytes` and the `blocks.len != expected_bytes` answer both run before the switch, and
     `blocks` is indexed only inside a switch arm.
   - comptime block: `An unimplemented format is priced the same way, so dequantize compares byte
     counts before it refuses the format.` → `Every format has a price in that table, so dequantize
     compares byte counts before it chooses a format.` True: `block_bytes` prices all thirteen
     (`tensor_type.zig` comptime asserts one per type), and the comparison precedes the dispatch.
3. **§7's `zig build test -Dtest=iq2_s` does not exist**: `build.zig` declares no `test` option.
   Measured: `error: invalid option: "test"`. The whole suite was run instead — fresh compile and
   fresh run in a scratch copy with a private cache dir (the shared cache replays the planner's
   identical run): exit 0, 1645 stderr lines, 1641 of them the expected
   `sample N element M: expected …, dequantized …` lines from the two negative golden walks.
4. **§6 step 3's expected grep is off.** "`grep -n 'UnsupportedTensorType' src/quant/dequantize.zig`
   → only the two doc-comment sentences" measures one line, because Appendix B's rewritten header
   uses the phrase once:
   `9://! to compile here rather than answering `UnsupportedTensorType`.`
5. **§6 step 5's expected grep is off.** "`grep -n 'iq2_s' tests/golden/dequantize_test.zig` → 6
   lines" measures 4 (header, `@embedFile`, length assert, table entry) — consistent with §7's own
   note that the length and count comments carry no `iq2_s`.
6. **§6 step 4's `git diff --stat src/quant/iq_tables.zig`** predicts "5 changed lines at the top, 1
   deleted at the bottom"; measured `4 insertions(+), 5 deletions(-)`.
7. **§7's fitness predictions** for two numbers miss slightly: `assert_density` 2.15 predicted,
   measured `2.1964285714285716`; `loc` 10508 predicted, measured `10507` — while every file is
   byte-identical to the plan's own appendices, so the plan's 10508 counted one line its own
   appendices do not produce. All other predicted numbers (`tests` 201, `fn_lines_max`,
   `usize_count`, `line_length_max`) match.

## Feedback addressed

Not applicable — round 1, no feedback file.

## Fitness

```
$ zig fmt --check src build.zig          → fmt_check_exit=0
$ zig build                             → build_exit=0
$ zig build test                        → test_exit=0        (fresh copy: exit 0, stderr 1645 lines)
$ find src tests -name '*.zig' -exec awk 'length > 100 {print FILENAME":"FNR}' {} +   → no output
$ grep -rn 'usize' src/ | wc -l         → 0
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fit-final"
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.1964285714285716 | >= 2 | 2.2 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 201 | no_decrease - | 194 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 2 | track - | 2 | no | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| size | loc | 10507 | track - | 10106 | no | pass |
```

Every gate passes. Spot checks of §6/§7's greps, as run:
`grep -c 'kind = \.iq2_s' tests/golden/dequantize_test.zig` → `1`;
`grep -n 'golden.len' …` → `200: assert(golden.len == 13);`;
`grep -c 'twelve' tests/golden/dequantize_test.zig` → `0`;
`grep -n '_ = &iq2s_grid' src/quant/iq_tables.zig` → no match;
`grep -c 'pub fn dequantize' src/quant/dequantize.zig` → `1`;
`grep -c '^test ' src/quant/iq2_s.zig` → `8`; tree total `^test ` → `201`.

The plan's two `file:NNN` citations check out against the reference tree:
`ggml-quants.c:2543` is `void dequantize_row_iq2_s(...)`, and `ggml.c:845` is
`.to_float = (ggml_to_float_t) dequantize_row_iq2_s,` inside the `[GGML_TYPE_IQ2_S]` entry.

## Concerns

- **The mutation pass ran nothing for me.** With `FITNESS_MUTATION_BASE=$(git rev-parse HEAD)` it
  printed `### Mutation: not applicable (no mutable src/ line changed since 1251ee962f0c)` — my
  change is uncommitted (the contract says the orchestrator commits), so the diff it measures is
  empty. No mutant evidence in this report; the evaluator's pass after the commit is the first one.
- `assert_density` fell 2.2 → 2.1964 against a hard floor of 2. `iq2_s.zig` carries 8 tests and 30
  product lines of loop bodies per comptime assert; a later task that adds loops without asserts
  moves this gate, it does not break it.
- Two comments in `tests/golden/framing_test.zig` (lines 125, 422) still describe the golden files
  as what "the dequantizers … *will* be measured bit-exact against". After this task all thirteen
  dequantizers exist and `dequantize_test.zig` does measure against them, so the future tense is
  stale. §3 says "nothing else changes" and the file is not in §3's list, so I left it — one-line
  nit for a follow-up, not worth a hunk here.
- `decode_group` asserts `values.len == group_elements` and `signs.len == group_indices`; both
  slices are built by the only caller out of the row, and `dequantize_iq2_s` asserts
  `blocks.len == (out.len / 256) * 82` before any read. A wrong `out.len` (not a multiple of 256)
  still panics at `@divExact` — unchanged from the other row modules' shape, and `dequantize`
  refuses that length with `NotBlockAligned` before dispatch, so no caller in the tree can reach it.
