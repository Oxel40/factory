VERDICT: REVISE

The injection is in the right place and the code I read is correct: `src/model/ple.zig:297-300`
broadcasts one value row over the streams with `stream * s.embd + element` and indexes that
stream's gate, not the element's; the conv's newest tap is the kernel's last column, which is the
column `k = kern-1` of `ggml_view_2d(... k * ple_conv1d->nb[0])` in `build_ple` of
`third_party/strata-llama/src/models/qwen4exp.cpp`; `@memset(b.conv_state, 0)`
(`src/model/ple.zig:313`) runs inside every `inject`, so no conv history leaks between the blocks
that re-use one run. Round 2's abort is fixed and pinned. What is not acceptable is the state of
the plan's steps, the acceptance evidence, and one false causal claim in the record.

1. **The task's acceptance against the capture is not met, and the report's cause for it is
   false.** `fitness/holistic/m3/README.md:74-77` sets the bar from T-138 on: "Every layer
   checkpoint passes at `rel_l2 <= 1e-3`, and every route must `match` in order. A task that
   cannot reach this asks the humans, with the numbers it measured. It does not propose a looser
   bound itself." My own run of this tree (`$TMPDIR/pi-eval-out/bin/app forward --check
   /home/erik/.local/share/factory/reference/m3 --json`, exit 0): layer 0 `rel_l2 7.955551070242233e-8`,
   layer 1 `1.1942177019980756e-3`, layer 2 `3.3145187907724985e-3`, layer 4 `0.16227196557151158`;
   of 48 `ffn` route records 3 are `match` (blocks 0, 1, 2), 30 `differ`, 3 `reordered`, and 12
   carry no verdict at all. Layers 1 and 2 miss 1e-3. `round-3/implementer.md` attributes the gap
   to "`fitness/holistic/m3/README.md` measures that gap at 2.7 %-9.4 % per row" — that sentence
   is README:60-68, the regime *before* T-138 ("T-134 to T-138 port ggml's arithmetic", then
   README:73 "From T-138 on, the product computes what this reference computes"), and this very
   round measures layer 0 at 7.96e-8 through the same `src/ops/matvec.zig`. Do: narrow the gap by
   measurement, not by argument — block 1 is the only block with PLE tensors (`app dequantize
   <first shard> blk.N.ple_key.weight 0` answers the row for N=1 and `TensorNotFound` for N=0, 2,
   3, 5, which agrees with `qwen4exp.ple.layers: [i32; 1] = 1`), block 0's residual is exact to
   8e-8, and block 2 has no stage to inject, so the 1.19e-3 is introduced by block 1's PLE path
   and chains to 3.31e-3. Name which part: the real config is `ngram_size 3`,
   `heads_per_ngram 8`, `head_count 24`, `conv_kernel 4`, `eos_token_id 248044`, three
   `layer_multipliers`, 16 `head_offsets`/`head_vocab_sizes` — check the 24 row indices this walk
   computes land in their own head's `[offset, offset+vocab)` window, and check whether `@exp` in
   `hyper.silu` (plan.md:31-33 records that "the recorded `ggml_silu` is the `ggml_v_expf`
   polynomial") moves the conv term by that much. If it cannot be closed, report the numbers to
   the humans as README:76-77 instructs; do not loosen anything, and correct the stale
   2.7 %-9.4 % sentence in the report either way.
2. **`src/ops/ple_conv.zig` — a whole plan step, neither built nor declared.** plan.md:43 (§3),
   plan.md:156-157 (§6 step 2: "`src/ops/ple_conv.zig` + its tests; register both new ops in
   `src/ops.zig`"), plan.md:110-118 (§4 dictates `kernel_taps_max` and
   `conv_newest_tap`), plan.md:211-220 (§7 names its four tests). The diff has no such file;
   `src/model/ple.zig:312-315` calls `ops/conv1d.zig` instead. I checked the substitution and it
   is behaviourally right: `conv1d`'s newest tap is `kernel[tap_base + state_columns]` =
   `kernel[c*taps + taps-1]`, the file's `[conv_kernel, hc_dim]` row-major order is the same
   `c*taps + k` the graph's view computes, and `assert(mix.conv.info.dimensions[0] == s.taps)`
   (`src/model/ple.zig:278`) holds on the real model at `conv_kernel 4`. So do not add the file —
   put the deviation and that argument in the report's `## Deviations from the plan`, which today
   lists four items and never mentions the omitted step. An undeclared substitution of a dictated
   step is indistinguishable from forgetting it.
3. **`src/ops/ple_rows.zig` is untouched.** plan.md:45 (§3: "two tests for the one-token case (no
   predecessors), and a doc line for what the model hands it"), plan.md:158-159 (§6 step 3),
   plan.md:222-229 (§7 names both tests and their expected arithmetic). Add
   `one token with no predecessors hashes its own id into the unigram heads` and
   `the longer n-gram heads of a first token read the padded zero row`, with each expected value
   written as that head's own offset, multiplier and vocab size, and the doc line naming what
   `model/ple.zig:row_indices` hands the op.
4. **`a refused block takes no PLE injection` is missing** (plan.md:256-257, §7). The behaviour is
   correct — `src/model/layer.zig:215-217` answers `MixerNotBuilt` before the assert and before
   `model_ple.inject` at line 226 — and nothing pins it. Add the test in `src/model/layer.zig`: an
   `.attention` block carrying `layer.ple = ple_mix` and a run, `step` answers
   `error.MixerNotBuilt`, and `wide` is byte-identical to what the caller filled (prefill it with
   the all-ones NaN pattern the other fixtures use, so an unwritten or half-written row cannot
   match by luck).
5. **Two more `ple_test.zig` tests the plan named are absent**: `the shape prices one PLE stage`
   (plan.md:214-216: `total_elements` against the parts, `emb.len == heads * head_width`, the row
   scratch at least `embd`) and the allocation-failure test over `Buffers.from_slice`
   (plan.md:248-249, and §8 plan.md:280 promises "`ple_run` and `Buffers.from_slice` get the
   checker"). `src/model/ple_test.zig:220-230` only answers the two refusals, and
   `src/cli/forward_test.zig:1932` checks `ple_run`, not `from_slice`, in this area. Add the shape
   test and the `checkAllAllocationFailures` run over `from_slice`, or declare the substitute in
   the report.
6. **The claimed equivalent mutant is real but recorded under the wrong function.** I planted the
   deletion of `errdefer gpa.free(memory);` at `src/cli/forward.zig:355` (inside `ple_run`) in a
   copy: `zig build test` printed `31/31 steps succeeded; 893/893 tests passed`, exit 0 — it does
   survive. The equivalence argument holds for this site: the only fallible statement after the
   `errdefer` is `Buffers.from_slice`, which needs `memory.len == 0` for `NoMemory` (impossible:
   `model_ple.shape` asserts `total > row_elements` at `src/model/ple.zig:115` and
   `row_elements >= taps >= 1` at :84) and `memory.len != total` for `BufferLengthMismatch`
   (impossible: both sides come from the same `parts_of` walk). But the entry that made the gate
   accept it predates this task — `tests/equivalent_mutants.jsonl` line 31 matches on the identical
   statement text and argues about `mixer_run` — and the task diff adds nothing to that file.
   Append a claim naming `ple_run` at `src/cli/forward.zig:355` (`cat >>`, do not rewrite the
   file), as the plan itself says at plan.md:60.
7. **Two asserts in `ple_run` can never fire.** `src/cli/forward.zig:363-364`
   (`run.run.buffers.emb.len == shape.gathered`, `.gate.len == shape.streams`) restate the two
   postcondition asserts `Buffers.from_slice` already makes at `src/model/ple.zig:193-194`; no
   edit above them reaches these. Delete them, or pin something `from_slice` does not (this
   round's `fitness.json` records `density_asserts 1032` over `density_functions 514` = 2.0078;
   deleting both gives 2.0039, still over the 2 floor, so the density gate is not the reason to
   keep them).

## Evidence I measured this session

- Copy of `src tests build.zig build.zig.zon` in `$TMPDIR/t103-plant` with its own
  `ZIG_{GLOBAL,LOCAL}_CACHE_DIR`: baseline `31/31 steps succeeded; 893/893 tests passed`, exit 0.
- Hand plants the mutation tool cannot reach, one build each, all in that copy:
  `const block_ple ... = ple` (round 2's bug put back) → `566/567 (1 crashed)`, killed by
  `cli.forward_test.test.the walk gathers the token's PLE rows and injects them`; injection moved
  after the first mix in `src/model/layer.zig` → killed by
  `model.layer.test.a PLE block injects ahead of its first mix`; `sign` dropped from
  `src/ops/ple_gate.zig:31` → killed at three levels (4 `ops.ple_gate` tests,
  `model.ple_test.test.the injection leaves the exact stream...`, the walk test);
  `@memset(b.conv_state, 0)` deleted → killed by the injection test; the `errdefer` of item 6 →
  survived, equivalence accepted above. 4 killed, 1 surviving and claimed.
- The round-3 fixture change works: my swap of `norm_key` and `norm_query` in
  `src/model/ple.zig:287-290` is caught (it was not, in round 2, where all three norm weights were
  ones).
- Real model, this tree: the route and layer numbers in item 1, `ple.layers [1]`,
  `ngram_size 3`, `heads_per_ngram 8`, `head_count 24`, `conv_kernel 4`, `eos_token_id 248044`,
  and PLE tensors at `blk.1` only.

## Nits (non-blocking)

- None

## Notes

- The plan's own acceptance line is one task stale: plan.md:187 measures the change "inside the
  README's 2e-2", but `fitness/holistic/m3/README.md:70` applies 2e-2 only "Until T-138 is done"
  and README:74 replaces it with 1e-3 from T-138 on — and the task base is T-138 merged
  (`fitness/history.jsonl` last line is T-138). I judged item 1 against 1e-3.
- "Every route must `match`" (README:76) cannot be satisfied by any change in this task's scope:
  measured, 12 of the 48 `ffn` records carry no verdict at all, because this build runs no
  attention mixer (`forward_layers 36` of 48 blocks). Only the human can reconcile that with the
  plan; the implementer's and my numbers agree that the PLE-touched blocks 1 and 2 do turn to
  `match`.
- `forward_routes_matched` is vacuous, and so is the advisory line: `fitness/run.sh:163` and
  `:173` select `.match == true or .match == "match"` while the product emits
  `"verdict":"match"`, so the tracked metric prints 0 however many routes match. It is
  `gate: false, op: track` (`fitness/manifest.json:285-288`), so nothing was gamed, and `fitness/`
  is outside both roles' writable paths — this needs a human edit to `run.sh`, not a product field
  added to please a grep. The report's Deviation 3 states this correctly.
- Two gates now sit by single units: `fn_lines_max 69` against a threshold of 70
  (`model.ple.inject`), and `comment_ratio 0.306` against a 0.307 ceiling. I am not asking for
  `inject` to be split — splitting a coherent stage to leave room is the metric gaming the
  contract forbids — but the next task that touches either will fail on arrival.
- The end-to-end walk fixture pins the gather, the value broadcast and a gate of exactly one half;
  its `ple_key` and `ple_conv1d` rows are all zeros and its three norm weights are ones, so the
  tap mapping, the norms and the gate magnitude ride on `ple_test.zig` and `conv1d.zig` — which
  my plants show do hold them.
- The report's "from 1 matching route to 3" is consistent with my measured 3 (blocks 0, 1, 2); I
  did not build the base to verify the 1, and the tracked metric could not have shown either way.
- The round's mutation pass planted 66+1 mutants over the changed lines and 16 did not compile, so
  its green `mutation_score` covers less than the count suggests; the hand plants above are the
  evidence for the call-arity, ordering and sign behaviour it cannot reach.
