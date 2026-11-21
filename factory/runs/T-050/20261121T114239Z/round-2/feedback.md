VERDICT: APPROVE

Round 1's three surviving mutants are dead, the generated data reproduces byte for byte, and every
value in the goldens traces to ggml (or to the one documented `double` dot). Two comments state a
number that is wrong; they are nits, listed below.

## Plan and task conformance

- Files changed are exactly plan §3's ten: `build.zig`, `tests/golden/{framing_test.zig,ops_test.zig,
  sample.zig}`, `tests/golden/gen/{ops.c,run.sh}`, `tests/golden/ops/{README.md,rms_norm.bin,
  matvec.bin,swiglu.bin}`. Nothing in `src/`, no new area, no scope creep beyond the README content
  test and `read_widths`/`meta_u32` in `ops.c`, both of which serve the README's metadata rows.
- Plan §7's eleven tests are all present (13 in the tree: §7.3 split into file- and section-level,
  §7.1 split into framing and coverage). Each is stronger than §7 asked: §7.7's both-limits input
  (`ops_test.zig:441` `both_past`), §7.7's boundary from both sides (4 097 vs `case_vector_elements_max`
  at `ops_test.zig:449`, and 17 rows against the real 16-row `matvec.bin` walk), §7.10's five-case
  file pinning the count bound from below (`ops_test.zig:471`), and §7.8's intent carried by
  `wide_a` (`ops_test.zig:347`, 2 816 elements of q4_K in the real 33 424-byte case answers
  `TruncatedCase`) plus `NotBlockAligned` at `ops_test.zig:365`.
- Acceptance, each checked by me, not by the gates:
  1. Files and README exist; 30 736 + 229 840 + 7 696 = 268 272 bytes < 1 MiB.
  2. `tests/golden/gen/run.sh` re-run in a scratch copy: `diff -r tests/golden` against the checked-in
     tree is empty — the three op files, the README, all thirteen quant files and the tables are
     byte-identical. That is also the determinism proof for the fixed-seed generator.
  3. `ops.c` calls ggml for everything it writes: `ggml_rms_norm` + `ggml_mul`, `ggml_mul_mat`,
     `ggml_swiglu_split` through `ggml_graph_compute`, one thread; the only other arithmetic is the
     `to_float` + `double` dot, labelled as such at `ops.c:484` onward.
  4. The README's five per-format largest relative differences (`0.0426469`, `0.0938878`,
     `0.0325599`, `0.027051`, `0.00478936`) are what the checked-in bytes give when recomputed.

## Correctness, checked against the data rather than the tests

- Operand `a` of all six model-fed cases is byte-identical to the model: I parsed shard 2's GGUF
  metadata and tensor table myself and compared `data_start + tensor_offset` for
  `blk.0.attn_gate.weight` (q4_K), `blk.0.attn_qkv.weight` (q6_K), `blk.17.ffn_gate_exps.weight`
  (iq3_s), `blk.0.ffn_up_shexp.weight` (iq4_xs), `blk.0.ffn_gate_inp.weight` (bf16) and
  `blk.0.hc_attn_norm.weight` (f32) against the sections the framing gives them: equal, 0 bytes
  differing out of 23 040 / 33 600 / 17 600 / 21 760 / 81 920 / 10 240. The README's tensor names,
  row ranges, formats, `qwen4exp` architecture, model name, widths 2560/640 and epsilon
  `9.99999997e-07` are all true of the shard.
- Matvec halves are in the documented order: recomputing the bf16 case's dot in `double` from the
  file's own bytes reproduces the **second** half bit for bit, and all 16 rows of all 5 cases differ
  from ggml's half (so "ggml first, exact second" is pinned, not assumed).
- RMSNorm operand order is pinned by the data: the output matches `x * rms(x) * w` to 1.1e-07
  relative; the reading with the operands swapped misses by up to 0.998. Same for SwiGLU:
  `silu(a) * b` agrees to 0.031 absolute on values up to 9e5 (f32 `expf`), `silu(b) * a` to 9.1e5.
- `read_case` cannot overflow or slice out of bounds: the two named limits keep
  `vector_elements × row_count` at 65 536, far under `row_elements_max` (`1 << 45`), so
  `row_bytes`'s own refusal is unreachable as its comment says; `output_values` has no named limit
  but is widened to `u64` before the multiply (max 1.7e10) and every derived length is checked
  against the buffer before any slice.
- The `cases of a file cover it exactly` walk reaches the fifth case of `matvec[0..229_712]` and
  refuses there (`read == 4`), so a cut tail is a refusal and not a short read.

## Round-1 feedback

| round-1 offender | round-2 kill | my own plant of it |
|---|---|---|
| `ops_test.zig:24` limit `1_048_576 → 1_048_577` | `fits_budget` + both-sides asserts (`ops_test.zig:205`, budget test) | EXIT=1 (panic on `assert(!fits_budget(1_048_576))`) |
| `sample.zig:193` guard-swap EmptyCase ⇄ TooManyElements | `no_rows_past`, `no_output_past` (`ops_test.zig:408-412`): 4 097 elements **and** no rows/no output values, expects `EmptyCase` | EXIT=1, `expected error.EmptyCase, found error.TooManyElements` |
| `sample.zig:194` guard-swap TooManyElements ⇄ TooManyRows | `both_past` (`ops_test.zig:441`): both counts past, expects `TooManyElements` | EXIT=1 |

`tests/equivalent_mutants.jsonl` is untouched: the survivors were killed with inputs, not claimed
away. The three pre-existing claims in that file still hold; note that the `read_sample`
EmptySample/TooManyElements claim is sound precisely because that guard tests **one** field, while
`read_case`'s empty guard tests three, so the new both-guard fixtures are not in tension with it.

## Mutants (this session only)

- Tool, round 2 (`round-2/fitness.md`): 54 generated, 52 planted, **52 killed**, 0 survived, 2 did
  not compile, 0 claimed equivalent.
- Hand plants in a scratch copy of `src tests build.zig build.zig.zig` (measured there, never in the
  read-only tree): **7 planted, 6 killed**.
  1. `op_file_bytes_max + 1` → killed. 2. EmptyCase ⇄ TooManyElements → killed. 3. TooManyElements ⇄
  TooManyRows → killed. 4. `.vector_bytes`/`.output_bytes` swapped in the `Case` `read_case` returns
  (a two-field swap the operators do not reach) → killed by 4 tests. 5. the whole statement
  `if (self.walked == case_count_max) return error.CasesCountTooLarge;` deleted → killed by the
  postcondition `assert(self.walked <= case_count_max)`, so that assert is fireable and meaningful.
  6. one bit flipped in byte 3000 of `tests/golden/ops/swiglu.bin` → killed by the file checksum.
  7. `assert(progress.rest.len < self.rest.len)` in `Cases.next` deleted → **survives**: no input can
  make it fire, because the empty guard plus the size table keep `consumed ≥ case_header_bytes`. It
  is a loop-progress postcondition copied verbatim from `Samples.next` because plan §4.5 asked for
  both assertions; it is not misleading and I am not queueing work for it, but the mutation pass can
  never pay for it.

## TigerStyle

Limits named and on both sides; guards answer errors, never assert, for hand-built headers; no
allocation in the framing (everything is `@embedFile`); loops bounded by `case_count_max` and the
table lengths; `snake_case` with units last (`case_row_count_max`, `output_checksum`); test helpers
marked `/// Test helper:`; the fixture, not the reader, carries the independent facts
(`assert(six.len == 263_264)`, `assert(one.?.tensor_bytes == 144)` for a q4_K row against the same
element count that costs 512 bytes of bf16). No vacuous assert that the four mechanical shapes miss:
the `expectEqual` that closes the budget test restates test 1's range arithmetic with literals, but
it is true and it names the f32 width independently of `f32_bytes_per_element`, so it is duplication
rather than an assertion that checks nothing. No function split to dodge `function-length`
(`fits_budget` exists so a test can put the budget on both sides of its bound). `ops.c` has four
lines over 100 columns (max 102), the same as the existing `dequant.c` (one, 102); the gate measures
Zig only, and C is not `zig fmt`-able, so no action.

## Nits (non-blocking)

- `tests/golden/ops_test.zig:346` — the comment `operand a, 1 440 more than the file gives that
  case` is false. 2 816 elements × 16 rows is 45 056 elements = 176 q4_K blocks × 144 bytes =
  25 344 bytes, against the 160 blocks = 23 040 bytes the first matvec case really has: the
  difference is **2 304** bytes (144 is one row's extra block, 1 440 is what one 2 560-element row
  costs). Write `2 304 more than the file gives that case`, or `one more 144-byte block per row`.
- `tests/golden/sample.zig:157-158` — `Most cases one op file may hold. Units: cases.
  \`matvec.bin\` holds one case per format the product covers` is false: the product covers
  thirteen formats (the same diff says "the thirteen the product knows" at
  `tests/golden/ops_test.zig:293`, and `framing_test.zig` holds thirteen quant files), while
  `matvec.bin` holds five. Say it names five: "one case for each of the five formats the matvec
  goldens start with: q4_K, q6_K, iq3_s, iq4_xs and bf16."

## Notes (for the retro, no action)

- Plan §6 step 5's `Check:` predicted `grep -c 'ops_test' build.zig` prints `2`; the finished tree
  prints `4` (`build.zig:79,81,86,87`). A mis-predicted check line, not a wrong tree.
- `output_values` is the one header field with no named limit; it is safe because it is widened to
  `u64` before the multiply and the truncation guard then bounds it by the buffer. A later task that
  lets a case size an allocation from it will need the named constant.
- The scratch `zig build test` exits 0 with `failed command: … --listen=-` in its output (a test
  binary writing to stderr); the exit code, not that line, is the result.
