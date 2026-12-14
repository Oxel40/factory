PLAN
## T-105: The output head: logits for the first token

## 1. Goal

Port the model's output head -- the final hyper-connection mix over `hc_head_*`, then the
projection to 248,320 logits -- so that `app forward --check` compares the logits with the M3
capture and `app forward` without `--check` prints the top 10 tokens and their logits. M3's
done-criterion is that the top-1 token of the reference token's logits equals the capture's.

## 2. Assumptions

- **The head mix has no inject.** `src/models/qwen4exp.cpp`'s graph constructor calls
  `build_hc_mix` with `nullptr, nullptr` for the two inject tensors, so the head runs the norm,
  `down`, the low-rank activation, `up` and the gated mean, and no combine: `head_mix.cur` goes
  straight into the projection. The head's answer is the mixed row, `embedding_length` values.
- **One epsilon.** The head's norm takes `layer_norm_rms_epsilon` (1e-6 in this checkpoint), the
  same value every layer's norms take; the checkpoint holds no separate output epsilon.
- **Vocabulary 248,320 is read, not written.** It is `output.weight`'s row count -- 248,320 rows
  of `embedding_length` -- and `weights.bind_model` already ties `output` to `token_embd` when the
  file holds no `output.weight`. This model holds `output.weight`, so no tying happens here.
- **The token of `app forward` without `--check` is 760**, the M3 capture's token
  (`fitness/holistic/m3/README.md`: `hc_init.bin` is 4 copies of the embedding row of token 760).
  Without `--check` there is no capture to read a token from, and the acceptance clause compares
  with the capture, so both modes run the same token. It goes in one named constant beside the
  model path.
- **The model path in `src/cli/forward.zig` is stale.** `model_path` names
  `/home/erik/Documents/gits/Strata-data/models/IQ3_S/...`, which is not on this machine; the
  shards are under `/home/erik/Documents/gits/Strata/data/models/IQ3_S/` (`app inspect` reads the
  first of them, `shard_count = 2`, `tensor_count = 1224`). No argument names a model for
  `forward`, so the constant is corrected -- the run mode has no other way to reach the model.
  `fitness/run.sh`'s own `$model` (outside my allowed paths) still points at the stale path, so
  the `forward_*` gates stay unmeasured by `run.sh`; §6 measures the acceptance clause with the
  command itself.
- **No tokenizer exists** (no `src/tokenizer/`), so "top 10 tokens" means the ten token *ids* and
  their logits.
- **The logits tolerance is mine to propose.** `fitness/holistic/m3/README.md` ends with "The
  logits' tolerance (T-105) is set when T-105 is planned", and `fitness/` is outside the paths I
  may change. The plan and the report carry the measured `max_abs`, `rel_l2` and KL and propose a
  bound for the humans; nothing in the product judges the logits line.
  Revised during the build: on the walk this build runs, the measured logits distances are
  `max_abs 7.698652029037476`, `rel_l2 6.459219603396198e-1`, `kl 9.915977834360061e-1` nats, and
  they are dominated by the 12 full-attention blocks no mixer runs here
  (`src/model/layer.zig`'s `MixerNotBuilt`, skipped by `src/cli/forward.zig`'s `runs_mixer`), not by
  the head. The top-1 id does match the capture's (`220` both sides).

## 3. Files

- `src/model/output_head.zig` (new) -- the head: its run shape, its scratch buffers, the mix
  without an inject, the projection through `output`, and the top-`k` selection the CLI prints.
- `src/model.zig` -- registers the new file in the area's test block, next to its siblings.
- `src/ops/compare.zig` -- adds `softmax_kl`, the third number of a checkpoint comparison.
- `src/model/reference.zig` -- adds `logits_name`, the capture's own name for the logits file.
- `src/cli/report.zig` -- the `logits` line carries its numbers, the KL and the two top-1 ids
  instead of `missing`; its doc comment stops saying the head is a task after this one.
- `src/cli/forward.zig` -- corrected `model_path`, the `reference_token` constant, the head run
  added to `Runs`, the head step in both modes, the logits comparison in `check_model`, the
  top-10 print in the new run mode.
- `src/cli/run.zig` -- `app forward` and `app forward --json` parse to the run mode; the usage
  line gains them.
- `src/cli/forward_test.zig` -- the synthetic capture extended with a `result_output.bin`, so the
  logits line is pinned through `check_model`; the run mode's printed rows.
- `tests/equivalent_mutants.jsonl` -- appended to only if a mutant is provably equivalent.

## 4. Design

`src/model/output_head.zig`:

- `pub const Shape = struct { streams: u64, embd: u64, hc_dim: u64, hc_lr: u64 }`, built by
  `pub fn shape(derived: *const model_weights.Derived) Shape`. `hc_dim = streams * embd`
  (10,240 for this model) and `hc_lr = hyper_connection_low_rank` (320).
- `pub fn scratch_elements(s: *const Shape) u64` -- the sum of the six parts; refused counts
  arrive as `Error.ShapeMismatch` from `Buffers.from_slice`, which is where the parts are priced.
- `pub const Error = error{ ShapeMismatch };`
- `pub const Buffers = struct { gamma, xn, low, act, gate, mixed: []f32 }` with
  `pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers` -- the `Cursor` pattern of
  `model/layer.zig` and `model/ffn.zig`; asserts that the carve ends exactly at the slice's end.
- `pub fn mix(b: *Buffers, s: *const Shape, norm: Tensor, down: Tensor, up: Tensor, wide: []const f32, eps: f32) !void`
  -- the five steps in `build_hc_mix`'s order: `quant_dequantize.dequantize_rows` of the norm
  weight, `ops_hyper.grouped_norm`, `matvec` of `down`, `ops_hyper.low_rank_activation`, `matvec`
  of `up`, `ops_hyper.gate_and_mean`. Assertions: `wide.len == s.hc_dim`, `b.mixed.len == s.embd`,
  the norm weight's row is `s.hc_dim` wide, `down`'s row count is `s.hc_lr * s.streams`, and the
  carve's six parts sum to `scratch_elements`. No `inject`, and that is stated once in the doc
  comment with the reference's `nullptr` arguments.
- `pub fn project(logits: []f32, output: Tensor, row: []const f32, scratch: []u8) !void` --
  asserts `row.len == output.info.dimensions[0]` and `@as(u64, logits.len) == output.info.dimensions[1]`,
  then one `ops_matvec.matvec(logits, output, 0, row, scratch)` call. Its errors are matvec's own.
- `pub fn top_tokens(logits: []const f32, want: u64, ids: []u32, values: []f32) void` -- one
  selection pass: `ids[i]` and `values[i]` hold the `i`-th largest logit, ties broken by the
  smaller index (a stable order the report can compare). Assertions: `ids.len == values.len`,
  `ids.len <= logits.len`, and on the way out that each stored value is at least the next one and
  every stored index is below `logits.len`. It rejects no input: it is given its own bounds by
  asserts, since only the CLI calls it.

`src/ops/compare.zig`:

- `pub fn softmax_kl(expected: []const f32, given: []const f32) Error!f64` -- the Kullback-Leibler
  divergence of the two softmaxes, `sum P * ln(P / Q)` with `P` from `expected` and `Q` from
  `given`, each softmax taken with the array's own maximum subtracted first. Reuses the existing
  `Error` set: `LengthMismatch`, `NotFinite`. `ZeroReference` cannot happen (a softmax sums to 1)
  and is not added. Assertions: the returned divergence is never negative, and `P` and `Q` are
  each the sum of exponentials of the shifted array. `expected == given` answers exactly 0.

`src/model/reference.zig`:

- `pub const logits_name: []const u8 = "result_output.bin";` -- the capture's name from its
  `index.tsv` (`result_output.bin f32 248320 1 1 1`). Read with the existing `residual` reader.

`src/cli/report.zig`:

- `pub const Logits = struct { diff: ops_compare.Diff, kl: f64, top1: u32, expected_top1: u32 };`
- `print_logits(out, json, logits: ?Logits)`: text
  `logits max_abs <e> rel_l2 <e> kl <e> top1 <id> reference_top1 <id> <match|differ>`; JSON
  `{"checkpoint":"logits","max_abs":e,"rel_l2":e,"kl":e,"top1":id,"reference_top1":id,"verdict":"..."}`.
  A null prints `logits missing` / `{"checkpoint":"logits","missing":true}` exactly as today, so a
  capture with no logits file keeps its present bytes.
- `write_report` gains one `?Logits` parameter. Assertions: a printed `kl` is never negative, and
  `top1 == expected_top1` exactly when the verdict word is `match`.

`src/cli/forward.zig`:

- `pub const model_path` corrected; `pub const reference_token: u64 = 760;`.
- `Runs` gains `head: Head_run` -- the head's scratch (`scratch_elements` f32), the logits row
  (`vocabulary` f32, 993,280 bytes) and the projection's input-row scratch; `Runs.deinit` frees it.
- `fn head_pass(...) !void` -- mix, then project, over the wide residual the last block left.
- `check_model` reads `logits_name` into its own row when the capture holds it, and hands the
  numbers to `write_report`; a capture that holds no such file (no row in `SHA256SUMS`) keeps the
  `missing` line. `reference.residual` is the reader, so the digest is checked like any other file.
- New `pub fn print_top_tokens(io, gpa, request, model, out) !void` for the run mode: open the
  shard, bind, walk the blocks with `model_layer.step`, run the head, print `want` rows of
  `token <id> logit <value>` (JSON: `{"rank":i,"token":id,"logit":v}`). No capture is read.
- The block loop of the run mode is the same `model_layer.step` call `block_checkpoint` makes;
  `walk_runs`, `init_wide_residual` and `gather_ple` are shared, the report and the node capture
  are not.

`src/cli/run.zig`: `app forward` (2 args) and `app forward --json` (3 args) answer the run mode;
`app forward --check DIR [--json]` keeps its meaning. `--json` is read in the mode's place only
when the mode is absent, so `app forward --json --check DIR` stays usage.

## 5. Template

`src/model/layer.zig:mix` and `src/model/layer.zig:parts_of`/`Buffers.from_slice` for the mix
sequence and the scratch carve; `src/model/ffn.zig:route` for one `matvec` over a whole tensor;
`src/cli/forward.zig:check_model` for the open-bind-walk-report shape of the run mode;
`src/cli/report.zig:print_route` for a checkpoint line with a verdict word.

## 6. Steps

Each step ends with `zig build test` green (Debug, incremental) and `zig fmt --check src`.

1. `src/model/output_head.zig`: shape, `Buffers`, `mix`, `project`, `top_tokens`, with their
   inline tests and one `checkAllAllocationFailures` row over the head run's allocation; register
   the file in `src/model.zig`. Check: `zig build test` green, and `grep -c '^test '` on the new
   file is at least 6.
2. `ops/compare.zig:softmax_kl` and its tests. Check: green, and the identical-array case answers
   `0` exactly.
3. `reference.zig:logits_name`; `report.zig`'s `Logits`, `print_logits`, the new `write_report`
   parameter, and the doc comment. Existing needles keep `logits missing` because the fixture
   capture holds no logits file. Check: `zig build test` green with the same test count as the base.
4. `cli/forward.zig`: `model_path` corrected, `reference_token`, `Runs.head`, `head_pass`, and the
   logits comparison wired into `check_model`. Check: the fixture capture gains a
   `result_output.bin` and one new test pins a logits line with numbers, in text and as JSON.
5. Run mode: `run.zig` parsing + usage, `cli/forward.zig:print_top_tokens`, and its tests.
   Check: `app forward --check` prints byte-identical output to step 4's run on the fixture.
6. Real model, the acceptance clause: `zig build --prefix "$TMPDIR/zig-out"` then
   `timeout 800 "$TMPDIR/zig-out/bin/app" forward --check ~/.local/share/factory/reference/m3 --json`,
   cold and warm, each with `/proc/<pid>/status` `VmHWM` polled while it runs. Then the same
   without `--check` for the top 10. These runs give §8's numbers and the report's table.
7. `zig fmt src build.zig`, `fitness/run.sh`, `mutate.sh` over the diff since the task base, then
   kill every survivor.

## 7. Tests

In `src/model/output_head.zig`:
- `the head's mix has the layer's shape and no inject` -- a fixture wide row of two streams of two
  values, `down` and `up` whose products differ per stream, asserting each of the four outputs
  (`gamma`-normed row, `low`, `act`, `gate`) and the mixed row element by element; the negative
  space is a `wide` of the wrong width, which answers `ShapeMismatch` before any buffer is written.
- `a head mix with a zero gate answers the mean of the streams` -- the gate row all zeros, so the
  mixed row is the grouped mean, and a fixture whose streams differ in their first value pins
  which value the mean took.
- `the projection reads every row of the output tensor` -- a small `output` of three rows of two
  values and a known row: the three logits by hand; a `logits` buffer of another length answers
  `RowOutOfRange`/`VectorLengthMismatch` from `matvec`, and a `row` of another width answers
  `VectorLengthMismatch`.
- `top_tokens answers the k largest, in order, ties by index` -- a fixture whose largest values are
  at the ends and equal in the middle, asserting the id order and the values; the negative space
  is `want == 0` (nothing written, no panic) and `want == logits.len` (a total order).
- `a top_tokens call over an unsorted row never reports a smaller value first` -- the same fixture
  reversed, which a scan that stopped at the first maximum would get wrong.
- `every allocation of a head run failing is reported, and none of them leaks` --
  `std.testing.checkAllAllocationFailures` over the head run's carve.

In `src/ops/compare.zig`:
- `two identical logits rows diverge by nothing` -- `softmax_kl(x, x) == 0` exactly.
- `the divergence of two shifted rows is the same as of the rows themselves` -- softmax is shift
  invariant: `{1,2}` and `{101,102}` answer one number, and that number is the one the fixture's
  probabilities give by hand.
- `the divergence is not symmetric` -- `kl(a,b) != kl(b,a)` for a fixture where they differ, which
  pins which array is `P`.
- `a NaN, an infinity and a length mismatch refuse the divergence` -- the three guards, each with
  the input that trips it and no other.

In `src/cli/forward_test.zig`:
- `a capture that holds logits compares them` -- the two-block image with a `result_output.bin`
  whose row is known; the text line and the JSON line, including `kl` and `top1`, and the
  `differ` verdict when the product's top-1 id is not the capture's. The negative space: the
  capture with no logits file keeps `logits missing` (already pinned by the present needles).
- `app forward without a capture prints the top rows` -- the run mode over the synthetic shard:
  the ten (or fewer, when the fixture's vocabulary is smaller) rows, their ids and logits, and the
  JSON form. Negative space: a vocabulary smaller than `want` prints the whole vocabulary and
  nothing else.
- `app forward` argument shapes: the bare command, `--json`, `--check dir`, `--check dir --json`,
  and that `--json --check dir` is still usage.

## 8. Fitness risks

Base measured by `fitness/run.sh . "$TMPDIR/fitness-base"` in this worktree at task start (the
fence below is that run's `.metrics` object). Rows name the declaration each change lengthens.

- `function-length` (fn_lines_max `<= 70`, base 65): the longest new function is
  `output_head.mix`, kept under 40 lines by the sequence `layer.mix` already uses;
  `check_model` gains only the logits read and one argument. Predicted `<= 70`, measured in the
  final run.
- `assertion-density` (`>= 2`, base 2.007017543859649): `mix`, `project`, `top_tokens`,
  `softmax_kl`, `print_logits` and `Buffers.from_slice` carry the asserts listed in §4; the
  prediction is that density does not fall below the base, measured after the last edit.
- `comment-ratio` (`<= 0.307`, base 0.303): the new file is written at house density (a doc
  comment per declaration, a `why` on the norm-and-gate lines). If the final run pushes it past
  0.307, whole clauses come out of my own new comments -- not the existing ones.
- `tests` (`no_decrease`, base 784) and `fuzz_tests` (base 6, untouched): new blocks only.
- `allocation-failure-tests` (`<= 0`, base 0): `output_head.zig` allocates, so it carries the
  `checkAllAllocationFailures` row named in §7; `cli/forward.zig` grows its allocations and keeps
  its existing row.
- `explicit-int-sizes` (`usize_count` no_increase, base 0): every index is written `u64`/`u32`.
- `line-citations-never-grow` (base 100) and `symbols-never-grow` (base 0): no `file:NN` citation;
  the reference is named as `src/models/qwen4exp.cpp` and `build_hc_mix` once, and neither new
  symbol name is a ggml symbol the symbols gate greps for.
- `pub-documented` (`pub_undocumented` no_increase, base 20): every new `pub` declaration gets a
  doc comment.
- `real-model-inspect`, `forward-check-runs-gate`, `forward-layers-never-shrink`,
  `golden-regen`: `run.sh` measures them only when its own `$model` path exists, and it does not
  on this machine (§2), so all four stay unmeasured by the runner -- `not run` in the table below.
  The M3 acceptance clause is measured by step 6's own command, whose numbers go in the report.
- `no-surviving-mutants`: step 7's `mutate.sh` over the diff since `f1ad185`; the offsets walked
  to the end.

```fitness-prediction
{
  "files": 88,
  "functions": 730,
  "tests": 799,
  "loc": 44105,
  "fn_lines_max": 69,
  "line_length_max": 100,
  "asserts": 1216,
  "assert_density": 2.0170068027210886,
  "density_asserts": 1186,
  "density_functions": 588,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 28,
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
  "inspect_real_ok": null,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 846,
  "golden_regen_ok": null,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.303,
  "pub_undocumented": 20,
  "forward_ok": null,
  "forward_layers": null,
  "forward_rel_l2_layer0": null,
  "forward_routes_matched": null
}
```

## 9. Out of scope

- No greedy sampling, no KV or DeltaNet state for a second token, no tokenizer, no chat template
  (M4). The run mode prints logits for the one reference token only.
- `fitness/` is not touched: `run.sh`'s stale `$model`, `capture.sh`'s stale model and llama.cpp
  paths, and the `logits` tolerance line in `fitness/holistic/m3/README.md` stay as the humans
  left them; the report carries the numbers for them to fix.
- No `result_norm` checkpoint: the capture's `index.tsv` holds no `result_norm.bin`, so the head
  mix's row is compared only through the logits.
- No second-token or batched projection, no quantization of the `output` tensor's input row beyond
  what `ops/matvec.zig` already does, no change to the 48 block checkpoints or the node capture.
