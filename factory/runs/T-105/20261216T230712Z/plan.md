PLAN
## T-105: The output head: logits for the first token

## 1. Goal

Port the model's output head — the final hyper-connection mix over `hc_head_*`, which is also the
output norm, and the projection through `output` to one logit per vocabulary row — so that
`app forward --check` compares the logits with the M3 capture and `app forward` without `--check`
prints the top 10 tokens and their logits.

## 2. Assumptions

- **The change is inherited, not new.** `factory/runs/T-105/guidance.md` resumes the attempt on
  `factory/T-105-20261214T054930Z` (three REVISE rounds, product changes in 9 files) and says to
  start from them. Its product files are taken as they stand, and round 3's failing
  `cli.forward_test` tests are this round's to fix. `git apply --3way` cannot run here (the
  worktree's `.git` is read-only), so the branch's version of each file is written over the tree
  and the one line main changed since that branch's base — `model_path` in `cli/forward.zig` — is
  taken from main. `git diff --stat f1ad1856 HEAD -- src tests` prints `src/cli/forward.zig` and
  `tests/golden/gen/run.sh` as the only files main moved.
- **Round 3 left its own probe in the run-mode walk.** `print_tokens_model` walked
  `while (block < 1)`, a plant its report describes as a measurement, so the run mode stepped only
  block 0 and three tests failed. The walk is over every block the model declares, each skipped
  unless `runs_mixer` says this build runs a mixer over it — the same shape `block_diffs` uses.
- **The head mix has no inject.** The reference graph constructor passes null for both inject
  tensors. Verified in Strata's current tree, which no longer holds `src/models/qwen4exp.cpp`:
  `engine/include/strata/kernels/gr.hpp` documents `gr_read`'s `w_inject` as "null for the FINAL
  mixer, which has no write-back to gate", and `lm_head_mix` of `engine/src/core/layer.cpp` passes
  `nullptr` in that slot. So the head runs norm, `down`, the low-rank activation, `up` and the
  gated mean, no combine, and `mixed` — `embedding_length` values — is what the projection reads.
- **One epsilon.** The head's norm takes `layer_norm_rms_epsilon` (1e-6 here), the value every
  other norm in this build takes; the checkpoint holds no separate output epsilon.
- **Vocabulary 248,320 is read, not written.** It is `output.weight`'s row count, and
  `weights.Binder.bind_model` already ties `output` to `token_embd` when the file holds no
  `output.weight`. This checkpoint holds `output.weight`, so nothing is tied here.
- **The token `app forward` answers is 760**, the id the M3 capture's `tokens.txt` holds, in a
  named constant beside `model_path`. Without `--check` there is no capture to read an id from.
- **No tokenizer exists**, so "top 10 tokens" is the ten vocabulary ids and their logits.
- **The logits tolerance is the humans' to fix, and this plan proposes one.**
  `fitness/holistic/m3/README.md` ends with "The logits' tolerance (T-105) is set when T-105 is
  planned", and `fitness/` is outside the paths I may change. The report carries the measured
  `max_abs`, `rel_l2` and KL and the two top-1 ids; nothing in the product judges the logits line.

## 3. Files

- `src/model/output_head.zig` (new) — the head: its run shape and scratch carve, the mix with no
  inject, the projection through `output`, and the top-`k` selection the CLI prints.
- `src/model.zig` — the area's test block imports the new file, so its tests run.
- `src/ops/compare.zig` — `softmax_kl`, the third number of a checkpoint comparison.
- `src/model/reference.zig` — `logits_name`, the capture's own name for its logits file.
- `src/cli/report.zig` — the `logits` line carries the two distances, the KL and the two top-1 ids
  instead of `missing`; its doc comment stops saying the head is a task after this one.
- `src/cli/forward.zig` — `reference_token`, `top_count`, `Tokens_request`, the head's run inside
  `Runs`, `head_pass`, the logits checkpoint inside `walk_and_report`, the `route_window` helper,
  and the run mode `print_tokens` / `print_tokens_model`.
- `src/cli/run.zig` — `app forward` and `app forward --json` parse to the run mode; the usage text
  gains the line.
- `src/cli/forward_test.zig` — the run-mode fixtures (a synthetic shard, and a second with a PLE
  mix), the logits line through a synthetic capture, and the run mode's printed rows.
- `tests/equivalent_mutants.jsonl` — one claim: the `errdefer gpa.free(scratch);` of `head_run`.

## 4. Design

`src/model/output_head.zig`:

- `pub const Shape = struct { embd, streams, hc_dim, hc_lr, row_elements, total_elements: u64 }`,
  from `pub fn shape(derived: *const model_weights.Derived) Shape`. `hc_dim = embd * streams`
  (10,240 here), `hc_lr` is `hyper_connection_low_rank` (320), `row_elements = @max(hc_dim, hc_lr)`
  is the widest input row of the head's two projections. Asserts: `hc_dim == embd * streams`,
  `streams <= maxInt(u32)`, the running part sum never wraps, `total_elements > row_elements`.
- `pub const Error = error{ NoMemory, BufferLengthMismatch };`
- `pub const Buffers = struct { gamma, xn, low, act, gate, mixed, input_row: []f32 }` with
  `pub fn from_slice(memory: []f32, s: *const Shape) Error!Buffers`, the `Cursor` carve of
  `model/layer.zig`; `parts_of` returns one length per field in declaration order, and the asserts
  are `total == s.total_elements`, the carve ends at the slice's end, `mixed.len == embd`,
  `xn.len == hc_dim`, `input_row.len >= hc_dim`.
- `pub fn mix(b: *Buffers, s: *const Shape, norm, down, up: Tensor, wide: []const f32, eps: f32) !void`
  — `dequantize_rows` of the norm weight, `ops_hyper.grouped_norm`, `matvec` of `down`,
  `ops_hyper.low_rank_activation`, `matvec` of `up`, `ops_hyper.gate_and_mean`, in that order.
  Asserts: `wide.len == hc_dim`, `norm.info.dimensions` `{hc_dim, 1}`, `up`'s `{hc_lr, hc_dim}`,
  `input_row` wide enough for either projection's row, and on the way out `mixed.len == embd` and
  `gate.len == hc_dim`. No inject, and that is stated once in the doc comment.
- `pub fn project(logits: []f32, output: Tensor, row: []const f32, scratch: []u8) !void` —
  asserts `scratch.len >= project_scratch_elements(output) * 4` and, after `matvec`,
  `logits.len <= output.info.dimensions[1]`; every refusal is `ops/matvec.zig`'s own.
  `pub fn project_scratch_elements(output: Tensor) u64` is `dimensions[0]`, four bytes an element.
- `pub fn top_tokens(logits: []const f32, want: u64, ids: []u32, values: []f32) void` —
  `ids.len` scans of the row, strictly-greater comparison so equal logits come out in index order.
  Asserts: `ids.len == values.len`, `ids.len <= want <= logits.len`, the winner is an index of the
  row, and at the end each adjacent pair of values and each value against `logits[ids[rank]]`.
- `src/ops/compare.zig: softmax_kl(expected, given: []const f32) Error!f64` —
  `sum P * ln(P / Q)` with `P` the softmax of `expected` and `Q` that of `given`, each shifted by
  its own array's maximum. Reuses `compare`'s `Error` set; a zero `Q` where `P` is positive answers
  `NotFinite`, a zero `P` contributes nothing. Asserts: both sums are positive, the total is never
  negative.
- `src/model/reference.zig: pub const logits_name: []const u8 = "result_output.bin";` — the name in
  the capture's own `index.tsv` row, `f32` `248320`.
- `src/cli/report.zig: pub const Logits = struct { diff, kl: f64, top1: u32, expected_top1: u32 }`,
  `print_logits(out, json, ?Logits)`, and one more `?Logits` argument to `write_report`. Text:
  `logits max_abs <e> rel_l2 <e> kl <e> top1 <id> reference_top1 <id> match|differ`; JSON the same
  under `max_abs`, `rel_l2`, `kl`, `top1`, `reference_top1`, `verdict`. A null keeps the present
  `logits missing` bytes. Asserts: `kl >= 0`, `max_abs >= 0`, and the verdict word is `match`
  exactly when the two ids agree.
- `src/cli/forward.zig`: `reference_token: u64 = 760`, `top_count: u64 = 10`, `Tokens_request`,
  `Head_run` (the head's carve, the two logit rows, the two rank lists, the projection's input-row
  scratch, `ranks = @min(top_count, rows)`, `epsilon`) inside `Runs`, `head_pass` (mix then project
  then select), `logits_checkpoint` (read `logits_name` unless the digest list names no such file,
  then `compare` and `softmax_kl` and the capture's own top id), and `print_tokens_model` — open,
  bind, init the wide residual at `reference_token`, gather the PLE rows, step every block
  `runs_mixer` allows, `head_pass`, print `ranks` rows. `route_window(ids, block, used)` is the one
  place a block's slice of the route-id list is built, with the stride as its assert.

## 5. Template

`src/model/layer.zig:mix` and `layer.Buffers.from_slice`/`parts_of` for the mix sequence and the
scratch carve; `src/model/ffn.zig:route` for one `matvec` over a whole tensor;
`src/cli/forward.zig:check_model` for the open-bind-walk-report shape of the run mode;
`src/cli/report.zig:print_route` for a checkpoint line with a verdict word.

## 6. Steps

1. Take the branch's files (`git show <branch>:<path>`), keep main's `model_path`, and run
   `zig build test`. Check: the three `cli.forward_test` run-mode tests fail, as the feedback says.
2. Fix the walk: `while (block < blocks)` in `print_tokens_model`. Check: `zig build test` exits 0,
   with the three tests' pinned rows now reached.
3. Sweep the inherited hunks' claims against the reference and the code beside them — the head's
   doc comment against `gr.hpp`/`lm_head_mix` (no inject, the mixed row's formula), the capture
   file names against the capture itself, and every count against the code that prints it. Check:
   `grep -n` of each named file in the reference checkout, and `cat tokens.txt` of the capture.
4. Real model, the acceptance clause: build to `$TMPDIR/zig-out`, then
   `app forward --check <m3> --json` and `app forward --json`, each timed with `/usr/bin/time -v`
   for wall time and peak memory, once cold and once warm. These give the report's numbers and the
   proposed tolerance.
5. `zig fmt src build.zig`, the base metrics from the analyzer at the task base, then
   `fitness/run.sh` on the edited tree; fix every gate.
6. `mutate.sh` over the diff since the task base, one slice per call with the `MUTANTS_OFFSET=` it
   names until a pass reaches the last mutant; kill every survivor or claim a true equivalence.
7. Re-paste §8's fence from the last `run.sh`, then the report.

## 7. Tests

`src/model/output_head.zig`:
- `the head's mix runs the norm, the two projections and the gated mean` — two streams of two
  values, an all-ones norm weight, a `down` that picks one element per stream and an all-zero `up`:
  each stream normed on its own, every gate zero, `mixed` the mean of the streams times
  `sigmoid(0)`.
- `the head's gate comes from the low-rank row, not from the wide row` — one non-zero row of `up`,
  so only wide element 0 is gated: `gate[0] == act[0]`, the rest zero, and `mixed[0]` above the
  ungated mean while `mixed[1]` keeps it.
- `a down projection with fewer rows than the low-rank row is refused` — a `down` of one row answers
  `RowOutOfRange`, and a mixed row prefilled with NaN is still all NaN afterwards.
- `the projection reads every row of the output tensor` — three rows of two values against the row
  `{2, 3}` answers `{5, 10, 11}`; a `row` one value wider answers `VectorLengthMismatch` and a
  `logits` list longer than the vocabulary answers `RowOutOfRange`, one on each side of each
  comparison. `project_scratch_elements` answers the row width, 2.
- `top_tokens answers the largest values in order, ties by the smaller index` — `{9,4,7,7,-2,11}`
  for three ranks answers ids `{5,0,2}` and values `{11,9,7}`, the tie taken at its lower index.
- `top_tokens over the same row reversed never reports a smaller value first` — `{1..5}` with
  `want == logits.len` answers ids `{4,3,2,1,0}`; `want == 0` writes nothing and a `want` above the
  list length fills it entirely.
- `the head's shape and its carve price one layout` — `shape` over a `Derived` of the fixture
  counts, and `from_slice` refuses an empty slice with `NoMemory` and a four-value slice with
  `BufferLengthMismatch`, one guard each.
- `every allocation of a head run failing is reported, and none of them leaks` —
  `checkAllAllocationFailures` over the carve.

`src/ops/compare.zig`:
- `two rows that hold the same values diverge by nothing` — `softmax_kl(x, x)` is exactly `0`.
- `each softmax is shifted by its own maximum, not by zero` — `{1000,1000}`/`{1000,1001}` answers
  the same number as `{0,0}`/`{0,1}`, `0.12011450695827758`; taken from zero the exponentials are
  infinities.
- `the expected row is the first operand of the divergence, not the second` — the same pair the
  other way answers `0.11094407167172735`, which pins which side is `P`.
- `a reference probability of zero contributes nothing to the divergence` — `{0,-800}` against
  `{0,0}` answers `ln 2`; without the skip the term is a NaN.
- `a product probability of zero where the reference is not diverges to infinity` — the pair
  swapped answers `NotFinite`.
- `each softmax is shifted by its own largest value, never its smallest` — three rows that span
  `f64`'s exponential range, pinning one of the three ways a wrong shift shows: a number of its
  own, and two refusals.
- `a NaN, an infinity and a row of another length refuse the divergence` — each guard with the
  input that trips it and no other, on both sides of the length comparison.

`src/cli/forward_test.zig`:
- `the head's answer for the token the command names reaches a file, biggest rank first` — the run
  mode over a synthetic shard whose vocabulary is 762 rows of two values: ten rows, biggest first,
  pinned as printed text.
- `the same rows as one JSON object per rank, with no report record at all` — the same walk with
  `json` set, and no `checkpoint` record anywhere in the output.
- `the head's answer carries the PLE injection of the block that declares one` — a second shard
  whose metadata declares a PLE table: its ten rows differ from the PLE-free shard's, which pins
  the walk's per-block PLE gate and the route-id stride (`used` ids per block, two here).
- `the head's answer frees everything it allocated when one of those allocations fails` —
  `checkAllAllocationFailures` over the run mode.
- `a capture that recorded the head's row measures it, and a match is the top ids alike` — a
  synthetic capture with a `result_output.bin`; the text line's numbers, and `match` when the two
  top ids agree.
- `the same walk, with the capture's largest logit at the other end of the row, says differ` — the
  reversed row answers `differ`, the negative space of the verdict.
- `the same logits line as one JSON record, with the verdict under its own key`, and
  `the JSON record of a head whose top id is not the capture's` — the JSON form both ways.

`src/cli/run.zig`:
- `a forward line with no mode asks for the head's top tokens, with or without the JSON flag` —
  `forward` and `forward --json` parse to the run mode, while `forward --check` and
  `forward --json --check` stay usage.
- `the usage answer is every command line, in full` and the buffer-length pin of the usage file are
  extended to the new line.

Existing needles keep `logits missing` where the capture fixture holds no logits file.

## 8. Fitness risks

Base is the task base `9ce572f`; its analyzer metrics come from the analyzer of
`/home/erik/factory/fitness/analyzer` run over a copy of that revision, and every after value from
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` on the edited tree. Rows name the
declaration each change lengthens.

Revised during the build: the two rows that said "base not run" now carry the measured pair, and
the function at the length ceiling is not `top_tokens` but `print_tokens_model`.

- `function-length` (`fn_lines_max <= 70`): base 65 (`model/reference.zig:open_into`,
  `ops/attention.zig:attention`); the edited tree measures 69, and the function at that length is
  `cli/forward.zig:print_tokens_model`, the run-mode walk of step 2. It is one line under the gate,
  so a later edit to that function splits it first. The longest new function is `mix` (30).
- `assertion-density` (`>= 2`): base 1144 asserts over 570 functions, 2.007017543859649; the
  edited tree 1189 over 594, 2.0016835016835017. `shape`, `from_slice`, `mix`, `project`,
  `top_tokens`, `softmax_kl`, `print_logits`, `route_window` and `head_run` carry those asserts.
- `comment-ratio` (`<= 0.307`): 0.303 at the base, 0.302 on the edited tree, both from `run.sh`'s
  own `comment_ratio` function over the two trees.
- `tests` (`no_decrease`): 784 at the base, 808 now, new blocks only. `fuzz_tests` 6 in both.
- `allocation-failure-tests` (`alloc_untested_files <= 0`): 0 in both; `output_head.zig` allocates
  and carries its `checkAllAllocationFailures` row, and the run mode carries one in
  `cli/forward_test.zig`.
- `allocation-sites` (track): 21 at the base, 28 now.
- `explicit-int-sizes` (`usize_count` no_increase): 0 in both; every index is `u64`/`u32`.
- `line-citations-never-grow`, `citations-bad`, `symbols-never-grow`: 100, 0 and 0 on the edited
  tree, unchanged from the base; no `file:NN` citation is added.
- `pub-documented` (`pub_undocumented` no_increase): 20 on the edited tree. `run.sh`'s
  `pub_undocumented` awk, run with a `find` file list over both trees, counts 28 there and 28 here.
- `real-model-inspect` (1), `forward-check-runs-gate` (1), `forward-layers-never-shrink` (36, the
  same as the base), `golden-regen` (1) and `fuzz` (1, 841 edges): the head adds one line after the
  node lines and changes no other reported checkpoint.
- `size` (track): 43130 lines at the base, 44586 now.
- `no-surviving-mutants`: step 6's `mutate.sh` over the diff since `9ce572f`, four slices at
  `MUTANTS_OFFSET=` 0, 36, 70 and 104: 121 mutants, 100 killed, 21 did not compile, 0 survived, and
  1 claimed equivalent (`head_run`'s `errdefer gpa.free(scratch);`).

```fitness-prediction
{
  "files": 88,
  "functions": 737,
  "tests": 808,
  "loc": 44586,
  "fn_lines_max": 69,
  "line_length_max": 100,
  "asserts": 1219,
  "assert_density": 2.0016835016835017,
  "density_asserts": 1189,
  "density_functions": 594,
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
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 841,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.302,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.8104485826178E-8,
  "forward_routes_matched": 3
}
```

## 9. Out of scope

- No greedy sampling, no KV or DeltaNet state for a second token, no tokenizer, no chat template
  (M4). The run mode prints logits for the one reference token only.
- `fitness/` is not touched: `capture.sh`'s paths and the logits tolerance line in
  `fitness/holistic/m3/README.md` stay as the humans left them; the report carries the numbers.
- No `result_norm` checkpoint: the capture's `index.tsv` holds no such file, so the head's mixed
  row is compared only through the logits.
- No second-token or batched projection, no change to the 48 block checkpoints, the node capture
  or the route lines.
