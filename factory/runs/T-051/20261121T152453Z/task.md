## T-051: Follow up the evaluator nits from T-037
status: in-progress
origin: nits of T-037, T-038, T-052, T-039, T-040, T-050

The evaluator approved T-037 (Dequantize IQ2_S) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/quant/iq_tables.zig:9` — `//! The grid entries hold four element values packed
>    little-endian into one integer` is false for one of the three grids the paragraph above it now
>    names (`each of the three grids below is read by the dequantizer of its own format`): an
>    `iq2s_grid` entry is a `u64` holding **eight** values, read as eight bytes at
>    `src/quant/iq2_s.zig:99-100`. Scope the count to the widths — e.g. `The u32 grids hold four
>    element values packed little-endian into one integer, and `iq2s_grid`'s u64 entries hold eight;
>    ggml reads them back as a `const uint8_t *` …` — and keep the following sentence's
>    `iq3xxs_grid`/elements 0..3 example as the u32 case.
> 2. `tests/golden/dequantize_test.zig:68` and `:71` — `as the other four quantized files` and
>    `as the other five quantized files` describe the same set as `:75` and `:78`, which this change
>    rewrote to `the other nine`; ten quantized sample files are walked, so all four copies mean
>    nine and now print three different numbers. Either make all four read `the other nine
>    quantized files`, or state the count once above the `samples_q8_0.len` assert and drop it from
>    the other three comments.

### Nits from T-038 (Dequantize rows of a model tensor)

> - `src/quant/dequantize.zig:683-686` — the comment states three false numbers about the overflow
>   boundary it is defending. `2^32` rows of *68* bytes is 292 GB (272 GiB), not "275 gigabytes"
>   (275 GB is `2^32 × 64`, the very stride this design refuses). `maxInt(u64) × 68` does not "wrap
>   to 92, well inside the tensor": with Zig's checked `*` in a Debug build it traps with
>   `panic: integer overflow` — that is exactly how my multiply-first mutant died — and were it to
>   wrap the product would be 2^64 − 68 = 18446744073709551548, still past the 204-byte tensor.
>   Restate the mechanism truthfully, e.g.: `2^32` rows of 68 bytes is 292 gigabytes past a
>   204-byte tensor, `2^40` is 75 terabytes, and `maxInt(u64)` is what a byte offset worked out
>   before the comparison traps on ("integer overflow"); the guard divides first so that product is
>   never formed.

### Nits from T-052 (Each area registers its own tests)

> 1. `src/quant.zig:4` — "`main.zig` imports the same files directly" is false from this change on:
>    at the base `main.zig` named all ten `src/quant/` files (its anchor block, `9a1946e:src/main.zig` lines 693–702); now it names only `quant/dequantize.zig` plus `quant.zig`. The clause is
>    dangerous in the safe-looking direction: an implementer who deletes this file's block sees a green
>    build (measured: 194 → 127 declarations, exit 0). Fix: drop the clause, or restate it as what is
>    true now — `main.zig` imports `quant/dequantize.zig` for its product code and this root for the
>    tests of the area. Put no counts in the replacement.
> 2. `src/gguf.zig:4-5` — "and the tests of `src/gguf/` run because of them" over-claims: with all
>    eight blocks deleted only 8 of the 90 test declarations under `src/gguf/` disappear; the rest reach
>    the build through `main.zig`'s product imports and the area's own imports. Fix: scope the sentence
>    to the case the preceding clause names ("a file no other file names"), as `src/quant.zig:6-7` and
>    `src/model.zig:3-4` already do, so the three roots make the same claim.

### Nits from T-039 (Test opening a two-shard model from a temporary directory)

> - `src/gguf/model_files.zig:294` — the sibling loop's `shard_path(&buffer, path, number, count)`
>   survives swapping its two `u16` arguments (hand plant: 215/215 tests pass), because every
>   fixture in this file declares two shards, where `number == count == 2` for the only iteration.
>   It is **not** an equivalent mutant: with a three-shard model the swapped call asks for index 3
>   of count 2 and `shard_path` answers `error.InvalidShardIndex` (line 136), so `open` fails
>   instead of mapping three shards. Do: add a third shard file to the two-shard fixture (the
>   helper already takes `shards: u16` at line 904; give shard 3 a tensor no other shard holds),
>   declare 3, and assert `model.shard_count == 3`, the third map's `memory.len`, and that tensor's
>   bytes. That also runs the loop's second iteration — the one the comment at 291–292
>   ("before the next iteration overwrites them") describes but no test exercises.

### Nits from T-040 (Give `main` a testable front)

> - `src/cli/inspect.zig:188-190` and `src/cli/dequantize.zig:66-67` both say a test-level negative
>   that their own file disproves. `dequantize.zig:67` says "no test of this file reads a model file",
>   but `src/cli/dequantize.zig:225-262` writes a whole one-shard GGUF with `gguf/builder.zig` to a
>   `tmpDir` and has `print_row` map, parse and bound it; `inspect.zig:190` says "No test of this
>   file reads a model" one line after saying the command-level call "opens a whole one-shard model
>   that `gguf/builder.zig` wrote into a temporary directory". A reader who trusts either sentence
>   believes the file's fixtures are all in memory and misses the one test that reaches `open`. Fix
>   both copies in one edit to what is true: no test of these files opens one of the **real** model
>   files under `models/`; each has one command-level test that opens a shard this repository built.

### Nits from T-050 (Golden data for the first reference ops: RMSNorm, matvec and SwiGLU)

> - `tests/golden/ops_test.zig:346` — the comment `operand a, 1 440 more than the file gives that
>   case` is false. 2 816 elements × 16 rows is 45 056 elements = 176 q4_K blocks × 144 bytes =
>   25 344 bytes, against the 160 blocks = 23 040 bytes the first matvec case really has: the
>   difference is **2 304** bytes (144 is one row's extra block, 1 440 is what one 2 560-element row
>   costs). Write `2 304 more than the file gives that case`, or `one more 144-byte block per row`.
> - `tests/golden/sample.zig:157-158` — `Most cases one op file may hold. Units: cases.
>   \`matvec.bin\` holds one case per format the product covers` is false: the product covers
>   thirteen formats (the same diff says "the thirteen the product knows" at
>   `tests/golden/ops_test.zig:293`, and `framing_test.zig` holds thirteen quant files), while
>   `matvec.bin` holds five. Say it names five: "one case for each of the five formats the matvec
>   goldens start with: q4_K, q6_K, iq3_s, iq4_xs and bf16."

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

