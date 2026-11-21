# T-051 round 1 — implementer

## Summary

Appendix A and Appendix B of the plan applied verbatim (`git apply` took both hunks sets with no
fuzz: `git apply --check` printed only the file names), plus three things the plan's text got wrong
or left ragged (see Deviations). No product line changed; the only behavioural change is a new
input — a third shard — reaching what `open`'s sibling loop and `shard_path` already guard.

Nit-by-nit verdict:

| nit | verdict | where / why |
|---|---|---|
| T-037-1 grid widths | fixed | `src/quant/iq_tables.zig:9-13` — "The u32 grids hold four element values each, packed little-endian into one integer, and `iq2s_grid`'s u64 entries hold eight". Checked against the tree: `iq3xxs_grid = [256]u32` (line 44), `iq3s_grid = [512]u32` (line 82), `iq2s_grid = [1024]u64` (line 152); `src/quant/iq2_s.zig:97` `for (0..grid_bytes) |byte|` reads eight bytes. The ggml citation in the new text was re-measured here: `grep -n 'void dequantize_row_iq2_s' …/ggml-quants.c` → `2543:`, and line 2561 is `const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | …));`. |
| T-037-2 "other four/five/nine" | **dropped, no edit** | the text is not in this tree (greps below). |
| T-038 overflow comment | fixed | `src/quant/dequantize.zig:683-686` — "2^32 rows of 68 bytes is 292 gigabytes, far past a 204-byte tensor, and 2^40 rows of it is 75 terabytes. `maxInt(u64)` names the case a multiply before the guard dies on: Zig's `*` traps on overflow ("integer overflow") instead of wrapping, and the guard divides first, so that product is never formed." Measured: 2^32 × 68 = 292 057 776 128; 2^40 × 68 = 74 766 790 688 768 (≈ 75 TB). The divide-first guard is `model_files`-independent and real: `dequantize.zig:115` `const rows_in_data: u64 = data_bytes / row_stride_bytes;`, `:116` the `RowOutOfRange` compare, `:117` the multiply that comes after. |
| T-052-1 `src/quant.zig:4` | fixed, **with a wording change** | the plan's (and the nit's) sentence "`main.zig` imports `quant/dequantize.zig` for its product code" is false at this base — see Deviations 1. |
| T-052-2 `src/gguf.zig:4-5` | fixed | now "a file no other file names reaches the build through one of the blocks below, and its tests run because of them." Same class in `src/cli.zig:4`, scoped identically. `src/model.zig` untouched, as the nit's own example. |
| T-040 `inspect.zig` / `dequantize.zig` banners | fixed, both | each now says no test reads one of the *real* model files under `models/`, and `dequantize.zig` names its own command-level test instead of denying one. Verified: `src/cli/dequantize.zig:227` `test "the command refuses through a shard this repository wrote, mapped and parsed whole"` → `build_shard` (`gguf/builder.zig`, `:120`) into `std.testing.tmpDir` (`:244`) and `print_row` (`:264`, `:272`); `src/cli/inspect.zig:255` is its one such test (`build_shard` at `:247`, `tmpDir` at `:274`, `inspect(` at `:286`). `inspect.zig:216` only names `no-such-model.gguf` and `.`. |
| T-050-1 `1 440` | fixed | `tests/golden/ops_test.zig:346` → "2 304 more than the file gives that case — one more block a row, 16 rows." Measured: 2 816 × 16 = 45 056 elements ÷ 256 = 176 blocks × 144 = 25 344; the case has 2 560 ÷ 256 = 10 × 144 × 16 = 23 040; 25 344 − 23 040 = 2 304 = 144 × 16. |
| T-050-2 `sample.zig:157` | fixed | names five: "one case for each of the five formats its goldens start with — q4_K, q6_K, iq3_s, iq4_xs and bf16". Measured: `tests/golden/gen/ops.c:62` `#define matvec_format_count 5u` and `tests/golden/ops/README.md:41-45` list exactly those five types in that order. |
| T-039 `model_files.zig` fixture | fixed | Appendix A: `split_third_infos_bytes`/`split_third_data_bytes`/`split_third_data_start_bytes`/`third_shard_name`, four new `comptime` asserts, `build_split_third`, the rename to "open maps a three-shard model…", and all three split tests given the third file; the 331 banner no longer says "every test below". |

## Files changed

`git diff --stat` (10 files; no file created, no `build.zig`/`build.zig.zon`/golden-`.bin` touch):

```
 src/cli.zig               |   2 +-
 src/cli/dequantize.zig    |   8 ++--
 src/cli/inspect.zig       |   3 +-
 src/gguf.zig              |   7 ++--
 src/gguf/model_files.zig  | 104 +++++++++++++++++++++++++++++++++++-----------
 src/quant.zig             |   9 ++--
 src/quant/dequantize.zig  |   7 ++--
 src/quant/iq_tables.zig   |   9 ++--
 tests/golden/ops_test.zig |   2 +-
 tests/golden/sample.zig   |   5 ++-
 10 files changed, 109 insertions(+), 47 deletions(-)
```

Dropped nit (T-037-2), measured here before dropping it:

```
$ grep -nE 'the other (four|five|nine) quantized' tests/golden/dequantize_test.zig
exit 1                     (no output)
$ grep -nE 'quantized' tests/golden/dequantize_test.zig
47:    // Every quantized file's model samples hold 4_096 elements, so their value sections are all
61:    // bytes as every other quantized file.
64:    // bytes: the same 4096 elements of 16_384 value bytes as every other quantized file.
68:    // bytes as every other quantized file.
71:    // bytes as every other quantized file.
$ grep -rnE 'other (four|five|nine|[a-z]+) quantized files' src tests
(no output — the phrase exists nowhere in the tree)
```

Four copies of one set, none of them stating a number, so nothing prints "three different numbers";
the nit's own alternative ("state the count once … and drop it from the other three") is already the
shape of the text. `tests/golden/dequantize_test.zig` was not touched.

The T-039 fixture's power, re-measured by hand in a copy of the tree under `$TMPDIR`
(`$TMPDIR/t051-swap`, never in the worktree) — three plants, each with the worktree's final file:

```
(a) shard_path(&buffer, path, number, count) -> shard_path(&buffer, path, count, number)   [line 294]
error: 'gguf.model_files.test.open maps a three-shard model, and each tensor's bytes come from its own shard' failed:
error: 'gguf.model_files.test.close unmaps every shard, and a second close unmaps nothing' failed:
error: 'gguf.model_files.test.a declared second shard that is not there is refused, and the first is released' failed:
       expected error.FileNotFound, found error.InvalidShardIndex
Build Summary: 7/9 steps succeeded (1 failed); 217/220 tests passed (3 failed)
scratch test exit 1

(b) for (1..count) -> for (1..2)                                [the sibling loop, line 288]
+- run test 216 pass, 2 fail, 2 crash (220 total)
error: '…open maps a three-shard model…' terminated with signal ABRT          (maps[2].? unwraps null)
error: '…close unmaps every shard, and a second close unmaps nothing' terminated with signal ABRT
error: 'cli.dequantize.test.the command refuses through a shard this repository wrote…' failed:
error: 'cli.inspect.test.the shard a report is read from is unregistered even when the config is refused' failed:
plant-a exit 1

(c) for (files.maps[0..files.shard_count], 0..) -> …[0..files.shard_count - 1]…  [`close`, line 315]
+- run test 215 pass, 5 crash (220 total)
plant-b exit 1
```

So the swapped `u16` arguments the nit hand-planted are not an equivalent mutant here: three tests
die, and the third dies with a *different error* (`InvalidShardIndex` against `FileNotFound`), which
is what pins both arguments rather than "some shard lookup happens".

## Deviations from the plan

1. **`src/quant.zig:4` — the plan's replacement text is false at this base, so it says something
   else.** The plan dictated the nit's wording: "`main.zig` imports `quant/dequantize.zig` for its
   product code and this root for the tests of the area". Measured here, `main.zig` has no such
   import — T-040 moved the commands into `src/cli/`:

   ```
   $ grep -n '@import("' src/main.zig
   11:const std = @import("std");
   13:const cli_run = @import("cli/run.zig");
   23:    _ = @import("cli.zig");
   24:    _ = @import("gguf.zig");
   25:    _ = @import("model.zig");
   26:    _ = @import("quant.zig");
   $ grep -rn '@import("[^"]*quant/dequantize.zig")' src
   src/quant.zig:11:const dequantize_module = @import("quant/dequantize.zig");
   src/quant.zig:26:    _ = @import("quant/dequantize.zig");
   src/cli/dequantize.zig:17:const quant_dequantize = @import("../quant/dequantize.zig");
   ```

   The shipped text keeps the nit's shape (no counts, what `main.zig` does do): "`main.zig` names
   this root in its test block, and the product's own path to `quant/dequantize.zig` runs through
   `src/cli/`, not through `main.zig`; nothing below re-declares a type, a function or a table of
   entries." The same false clause copied into the tree would have been a new nit.
2. **Re-wrapped three comment blocks the appendices broke mid-sentence** (words unchanged, `zig fmt`
   neutral, every line ≤ 98 columns): `src/gguf/model_files.zig:331-333` ("both a / complete GGUF
   with / their own header…"), `src/gguf.zig:4-5` ("the files above / them"), `src/cli/dequantize.zig:69-71`
   ("the one format whose / decoded values"). This is why the diff is 109/47 and `loc` 13280 rather
   than the plan's 102/38 and 13282.
3. **One existing `comptime` comment corrected.** With three shards in the block, `assert(split_first_infos_bytes == 147); // the two residues are what put the data at 160 …`
   reads false; it now says "the first two residues put their data at 160 …", matching the new line
   for the third's residue (112 → 128). Appendix A left that line as context.
4. **I ran mutation, which §9 forbids.** The orchestrator's prompt orders the round's pass
   (`FITNESS_MUTATION_BASE=beaf824e4…`, run once, 11 s, plus `zig build fuzz`/inspect inside it). I
   also ran `fitness/mutate.sh` once with the same base and the analyzer's own `--mutants` to name
   the one mutant the tool reports as invalid, and the three hand-plants above in a `$TMPDIR` copy —
   not a whole-tree pass, and nothing written in the worktree but the ten files.
5. **The plan's own arithmetic in §2 item 3 is off**: it prints 2^40 × 68 as 74 785 875 935 232; the
   product is 74 766 790 688 768. The comment it dictated says only "75 terabytes", which is true of
   both, so nothing in the tree inherits the error.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`zig fmt --check src tests` exit 0, `zig build` exit 0, `zig build test` exit 0 (it prints
`failed command: … --listen=-` from the CLI tests' stderr while exiting 0; the exit code is the
signal). `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → **`### Fitness: all gates
pass`**, exit 0; the same command with `FITNESS_MUTATION_BASE=beaf824e425f798596a46f12d835fdb30bb23867`
→ all gates pass, exit 0. Metrics that moved: `loc 13280`, `asserts 307`,
`assert_density 2.1180555555555554` (≥ 2, no `no_decrease` gate), `density_functions 144`,
`vacuous_asserts 0`, `tests 251` (17 `test` declarations in `src/gguf/model_files.zig` before and
after), `functions 176`, `fn_lines_max 48`, `line_length_max 100`, `usize_count 0`,
`allocation_sites 3`, `fuzz_tests 5`, `inspect_real_ok 1`, `fuzz_ok 1`, `mutation_ok 1`,
`mutants_survived 0`, `mutants_equivalent 0`.

The mutation pass, verbatim:

```
### Mutation: 0 of 0 mutants killed (lines changed since `beaf824e425f`)

None of the 1 mutants compiled, so no test was checked; 0 s.

No mutant survived.
```

The single mutant the tool generated (`fitness/analyzer --mutants` over the changed lines, run here
to name it) is `{"line":887,"lines":1,"operator":"limit","text":"const split_third_data_start_bytes: u64 = 129; // the nearest 32-byte boundary past 112"}` —
it is `invalid` (the build fails) because the `comptime` block's
`assert(split_third_data_start_bytes - split_third_infos_bytes == 16)` rejects a non-nearest
boundary at compile time, exactly as §4.3/§7 item 4 intend. Nothing survived, so
`tests/equivalent_mutants.jsonl` was not written.

## Concerns

- The 9 changed `src/` lines outside test/comptime/helper bodies are comments, so the tool plants
  almost nothing here: `no-surviving-mutants` passes by construction, and the judgment is hand-plant
  only. The three hand-plants above are what I could reach from `open`/`close`; a hand-plant inside
  `build_split_third` (drop the `add_tensor`, or `bias_dims` → `&weight_dims`) is a test-helper body
  the tool also skips — the first is caught by its own `builder.position == split_third_infos_bytes`
  assert and by the `196`-byte fixture size, the second by `expectEqualSlices(u8, &third_data, bias.data)`
  pricing 68 bytes.
- `assert_density` fell 2.1188811 → 2.1180556 because `build_split_third` adds 2 asserts to 1 more
  density-counting function. Both are fireable (§7 item 5: hand it another shard's 72-byte data
  array, or drop a tensor info); no filler was added to chase the ratio.
- `src/gguf/model_files.zig:898`'s comment about "residues" and the 331 banner are prose the gate
  cannot check; they were verified by reading, so a reader who disagrees has one line to nit, not a
  false claim about bytes.
