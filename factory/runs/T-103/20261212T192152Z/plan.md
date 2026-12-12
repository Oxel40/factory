PLAN
## T-103: PLE injection

## 1. Goal

Land PLE injection for one token: the n-gram rows of `per_layer_token_embd`, its key/value/gate,
the grouped norms and the conv over a zero history, added to the wide residual before the block's
first mix at every block `injects_ple` names. The product change is the diff the evaluator of the
stopped attempt judged (guidance answer 2); this round adds the one thing that round left open, a
test that pins the association of the injection's final add.

## 2. Assumptions

- The rest of the change is the evaluated round, not a re-design. The guidance names it exactly:
  `git diff 0f850e8 e01e587 -- src tests build.zig`, branch `factory/T-103-20261212T141713Z`.
  It applies to this task base (`310f8ff`, task revision `d22430c`) with no conflict
  (`git apply --check` exits 0), and its `## Nits` item is the only product-side follow-up.
- Layers 1 and 2 are reported, not judged; their gap is T-156 (guidance answer 1). Routes are
  judged for blocks 0, 1 and 2 only (answers 1 and 3).
- No type assertion on `per_layer_token_embd.weight` (answer 4). No `src/ops/ple_conv.zig`: the
  conv is the pre-existing `src/ops/conv1d.zig`, as in the judged round.
- Bytes of the PLE shard one token reads: **1440**. The table is
  `per_layer_token_embd.weight [160, 320001536] IQ4_NL` (`docs/GGUF.md:89`); IQ4_NL holds 32
  elements per 18-byte block (`docs/GGUF.md:69`, and `src/gguf/tensor_type.zig` asserts
  `block_bytes(.iq4_nl) == 2 + 32 / 2` and `block_elements(.iq4_nl) == 32`), so one row of 160
  elements is 5 blocks = 90 bytes; one token gathers 16 rows (`fitness/holistic/m3/README.md:60`,
  "the 16 gathered rows of `per_layer_token_embd`, 160 values each"). 16 x 90 = 1440 bytes.
- The `tiny_ple` doc-comment nit from the earlier answer is already carried by that diff:
  `src/model/testing.zig` now names `Derived.ple_rows_min` and says the bound is a byte length,
  and `grep -rn table_rows_min src` prints nothing.

## 3. Files

All of section 3's first thirteen rows come from the judged diff; only the last row is new here.

| File | Purpose |
| --- | --- |
| `src/model/ple.zig` (new) | One PLE stage: `shape`, `Buffers.from_slice`, `row_indices`, `gather`, `inject`. |
| `src/model/ple_test.zig` (new) | Unit tests on a synthetic few-row table: the row hash, the gather stride, the refusals, the buffer carve, and the hand-computed injected row. |
| `src/ops/ple_score.zig` (new) | `score(scores, key, query, stream_count)`: one scaled dot per stream, f64 accumulator. |
| `src/ops/ple_rows.zig` | The n-gram row hash extended for the head list this task reads. |
| `src/ops/hyper.zig` | One comment corrected (the silu path the capture took). |
| `src/ops.zig`, `src/model.zig` | Reference the two new files so their tests run. |
| `src/model/layer.zig` | `step` takes `ple_run: ?*model_ple.Run` and injects before the first mix. |
| `src/model/reference.zig` | `ple_stage_names`, `ple_stage_count`, `ple_stage_name_bytes_max = 23`, and the stage file reader the check compares against. |
| `src/model/testing.zig` | `tiny_ple` counts and the PLE rows the image fixture declares. |
| `src/cli/forward.zig` | `Ple_run`, `ple_run`, `Stage`, `print_stage`, `route_checkpoint`, `ple_stage_diffs`, `gather_ple`: one line per PLE stage of block 1 in the text and `--json` report. |
| `src/cli/forward_test.zig` | A walk fixture with a PLE block, the ten stage needles in the text and `--json` forms, and the allocation-failure run. |
| `tests/equivalent_mutants.jsonl` | One appended claim (the `errdefer` in `ple_run`). |
| `src/model/ple_test.zig` (this round) | Plus one test pinning the association of the last add. |

## 4. Design

- `model_ple.Shape` prices the stage from `weights.Derived` and `model_config.Config`: `heads`,
  `head_width` (`ple_dim`), `gathered = heads * head_width`, `embd`, `hc_dim`, `streams`,
  `taps` (`ple_conv_kernel`), `kernel_elements = hc_dim * taps`, `row_elements`, `total_elements`.
  `shape` refuses a tap count a `u32` cannot hold; `Buffers.from_slice` carves 15 views from one
  caller buffer and refuses `NoMemory` for an empty slice and `BufferLengthMismatch` for a length
  other than `total_elements`.
- `row_indices(config, token, rows)` hashes the token's n-gram window into one table row per head
  (`(token *% mod) ^ (prev *% mod)`, reduced into the head's own range) and refuses
  `TokenOutOfRange` past `maxInt(u32)`, the reference's row-list bound.
- `gather(table, rows, emb)` puts head `h`'s row at element `h * head_width`, refusing
  `RowOutOfRange` on the tensor's byte length, not on a row count.
- `inject(run, mix, wide, eps)` runs `build_ple` in the graph's order: two matvecs, the two grouped
  norms, `ple_score.score` (f64 accumulator over one stream's width, scaled by 1/sqrt(width)),
  `ple_gate`, the gate broadcast over the value row, the third grouped norm, `conv1d` over
  `taps - 1` zero history columns plus `silu`, then the add. Assertions: `wide.len == hc_dim`, the
  gathered scratch at least `gathered`, and one `dimensions` assert per bound tensor (key answers
  `hc_dim`, value answers `embd`, each norm carries one weight per wide element, the conv is
  `[taps, hc_dim]`). The invariant the new test needs: `wide` is read whole before any of it is
  written, and the last add is `added = gated + conv` then `wide = wide + added`, matching the
  reference's `ggml_add(hidden, ggml_add(gated, conv_out))` (`qwen4exp.cpp`, `build_ple`).
- `model.layer.step` gains `ple_run: ?*model_ple.Run` and asserts
  `(layer.ple != null) == (ple_run != null)`: a block's PLE weights and its scratch travel
  together. The injection is the first statement of the step.
- `model.reference` names the ten stages of the capture (`ple_embd`, `ple_key-1`, `ple_value-1`,
  `ple_key_normed-1`, `ple_query_normed-1`, `ple_gate-1`, `ple_gated_value-1`, `ple_conv_in-1`,
  `ple_conv_out-1`, `ple_out-1`) and bounds a stage file name at 23 bytes, the length of the
  longest name it builds; `ple_stage_name` asserts the caller's buffer is exactly that wide.
- `cli.forward.ple_run` walks a block's stage and `ple_stage_diffs` compares each stage buffer with
  the capture's file for it, emitting one `Stage` record per stage (`print_stage` renders it in the
  text and in `--json`); `route_checkpoint` keeps the route line under the length ceiling.

## 5. Template

`src/model/layer.zig:step` and `src/cli/forward.zig:check_model` are the code the change extends,
and `src/ops/ple_gate.zig` the shape of a PLE op file. The new test copies this file's own existing
`test "the injection leaves the exact stream at its hand-computed residual"` fixture (same
`derived`, `ple_config`, `table_fixture`, `mix`, `eps`).

## 6. Steps

1. Apply `git diff 0f850e8 e01e587 -- src tests build.zig`. Check: `git status --short` lists 10
   modified and 3 new files; `zig build test` exits 0.
2. Find the association fixture by measurement, not arithmetic: in a copy of `src tests build.zig`
   under `$TMPDIR`, print the `gated`, `conv` and `wide` triple the existing fixture hands the last
   add, then widen the fixture's `wide` until `wide + (gated + conv)` and
   `(wide + gated) + conv` answer different f32 bits for some element. Check: the probe prints that
   element's two bit patterns.
3. Add the test from step 2 to `src/model/ple_test.zig`, asserting the shipped order's exact bits
   for that element and the whole row it hands the mix. Check: `zig build test` exits 0, and the
   plant `(wide[element] + gated) + conv` in the `$TMPDIR` copy makes at least one test step fail
   (paste its output).
4. `zig fmt src build.zig`, then `zig build && zig build test`, then
   `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`. Check: every gate passes; paste the
   ten PLE stage lines and the layer/route lines of `app forward --check` from that run.
5. Re-paste section 8's fence from that run. Then the mutation pass against `310f8ff`, each slice
   until the last mutant, killing every survivor.
6. Write `round-1/implementer.md` with the pasted `forward --check` output.

## 7. Tests

The judged diff's tests ship unchanged (`src/model/ple_test.zig`'s row hash, gather stride plus
`RowOutOfRange` on both sides of the byte bound, the buffer carve's two refusals, the shape's
element counts, the hand-computed injected row, and "the injection reads the residual it is handed
and leaves no element unwritten"; `src/ops/ple_score.zig`'s scale and accumulator tests; the PLE
block in `src/model/layer.zig`'s tests; the walk fixture and the ten stage needles, `missing` and
`--json` forms in `src/cli/forward_test.zig`; the allocation-failure run of `ple_run`). This round
adds one:

- `test "the injection adds the gated term and the convolution in the graph's order"`
  (`src/model/ple_test.zig`): the existing fixture with a `wide` row whose magnitude makes the two
  associations of the last add answer different f32 bits. It asserts, for that element, the exact
  bits of `wide + (gated + conv)` as a `@bitCast` literal, and it asserts the whole `out` row
  equals the row `wide` was left with. Its negative space: the other association,
  `(wide + gated) + conv`, answers a different literal at that element, so the assert fails for it;
  the fixture's own `comptime` block asserts the two bit patterns differ, so the test cannot be
  neutered by a fixture that makes the orders agree.
- Revised during the build: the shipped test holds no `comptime` block. It asserts the difference at
  run time from what the stage wrote — `const other4: f32 = (wide_far[4] + run.buffers.gated[4]) +
  run.buffers.conv[4];` then `expect(@as(u32, @bitCast(other4)) != @as(u32, @bitCast(wide[4]))`, and
  the same pair at element 5 — because `gated` and `conv` are values the stage computes, not fixture
  literals a `comptime` block could read. The live recomputation is what cannot be neutered: a
  fixture that made the two orders agree trips that assert before the bit literal is ever compared.
  The two `@bitCast` literals are pinned at elements 4 and 5, `0xc178_bb6f` and `0xc171_5e45`.

## 8. Fitness risks
| Gate | What this change lengthens | Measured on the tree (run.sh, 19:46 UTC) |
| --- | --- | --- |
| `function-length` (`fn_lines_max <= 70`) | The judged round's split of `src/cli/forward.zig` leaves `check_model` as the longest counted function, sitting exactly on the ceiling; this round adds no product line. | `fn_lines_max 70` (previous 65), pass |
| `assertion-density` (`assert_density >= 2`) | The new test adds asserts; no product assert is removed. Its blocks raise the numerator without adding a function to the denominator. | `assert_density 2.018552875695733` (`asserts 1117`, `density_asserts 1088`, `density_functions 539`) |
| `tests-never-shrink` | One new test block: `tests` rises over the task revision's 760. | `tests 761` (previous 738), `test_ok 1`, `zig build test` prints `587/587 tests passed` |
| `comment-ratio (<= 0.307)`, `line-length`, `usize_count`, `pub-documented` | The new test's comment lines and literals only; its `usize` index was replaced with two named elements to keep `usize_count` at the base. | `comment_ratio 0.305` (previous 0.303), `line_length_max 100`, `usize_count 0`, `pub_undocumented 20` |
| `forward-check-runs-gate`, `forward-layers-never-shrink` | The walk gains ten PLE stage records; `forward_layers` counts `layer` records only, and `forward_ok` needs exit 0 with layer 0 within tolerance. | `forward_ok 1`, `forward_layers 36`, `forward_rel_l2_layer0 7.955551070242233E-8`, `forward_routes_matched 3` (previous 0) |
| `mutation-runs`, `no-surviving-mutants` | Every line of the applied diff is in this task's diff, so the pass plants the whole PLE change. | three slices against `310f8ff`: `40 of 41 killed`, `43 of 43 killed`, `0 of 0 killed` (30 of 105 mutants did not compile); no survivor; one claimed equivalent |

The metrics object below is the `.metrics` of `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`
run on this tree at 20:21 UTC on 2026-12-12 (the 19:46 run, then the last test line), pasted from `$TMPDIR/fitness.json`.

```fitness-prediction
{
  "files": 86,
  "functions": 681,
  "tests": 761,
  "loc": 41091,
  "fn_lines_max": 70,
  "line_length_max": 100,
  "asserts": 1117,
  "assert_density": 2.018552875695733,
  "density_asserts": 1088,
  "density_functions": 539,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 16,
  "vacuous_asserts": 0,
  "guarded_asserts": 0,
  "layer_violations": 0,
  "import_cycles": 0,
  "unlisted_areas": 0,
  "alloc_untested_files": 0,
  "fuzz_tests": 6,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "build_ok": 1,
  "test_ok": 1,
  "test_releasesafe_ok": 1,
  "doc_lines_deleted": null,
  "fmt_ok": 1,
  "dependencies": 0,
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 843,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.305,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.955551070242233e-08,
  "forward_routes_matched": 3
}
```

## 9. Out of scope

- The layer-1 and layer-2 residual gap (`1.194e-3`, `3.315e-3`): T-156.
- The split of `src/cli/forward.zig`: T-157. The attention mixer for blocks 3, 7, ...: T-139.
- Routes of blocks past 2; a type assertion on `per_layer_token_embd.weight`; `fitness/run.sh`
  and any file outside `src/`, `tests/`, `build.zig`.
