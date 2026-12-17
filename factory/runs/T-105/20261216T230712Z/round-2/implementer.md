# T-105 round 2 — implementer

## Summary

Round 2 writes two doc comments and measures the half of the acceptance bullet round 1 left
unmeasured. No behaviour changed: the head, `softmax_kl`, the logits line and the run mode are as
round 1 shipped them.

* `src/model/reference.zig` — `logits_name`'s comment no longer says the name comes from the
  capture's `index.tsv` row. It names the digest list the read actually walks, and keeps the size
  fact (`993280` bytes = `248320` f32). Measured in this session:
  `wc -l ~/.local/share/factory/reference/m3/nodes/index.tsv` → `106`,
  `grep -c result_output` of that file → `0`, and
  `grep -n result_output ~/.local/share/factory/reference/m3/SHA256SUMS` →
  `302:59d99ec755c31cec2c496401ebf5b194e1a4e608d502a581ba4fb29e405d87f2  ./result_output.bin`
  (`wc -l` of that list: `302`). `stat -c '%s'` of the logits file: `993280`.
* `src/model/output_head.zig` — the file header no longer rests on
  `src/models/qwen4exp.cpp` (no such file in the checkout:
  `find /home/erik/Documents/gits/Strata/source -name 'qwen4exp*'` prints only
  `engine/third_party/strata-gguf-py/converter/conversion/qwen4exp.py`). It cites what is there:
  `lm_head_mix` and `lm_head` of `engine/src/core/layer.cpp`
  (`gr_read(bb.R, wn->data, wd->data, wu->data, nullptr, RMS_EPS, gs, bb.gr, bb.mixed, bb.inject,
  stream)` — `nullptr` in the `w_inject` slot), `engine/include/strata/kernels/gr.hpp`
  (`w_inject (hc, hc*n_embd)      null for the FINAL mixer, which has no write-back to gate`), and
  `engine/src/split/src/model.cpp`
  (`gs[NL].names = {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
  "output.weight"}`). `lm_head` calls `lm_head_mix`, quantizes `bb.mixed` and GEMVs `output.weight`
  — no norm between them. `mix`'s own doc comment lost the false half of it ("passes `nullptr` for
  both inject tensors"): the current `gr_read` takes one inject *weight*, and that slot is the null
  one. No `file:NN` citation was added.
* Cold and warm wall time and peak memory of one forward pass, both commands, under the same
  `VmHWM` poller as round 1, with the shards evicted by
  `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` (no root). Binary:
  `$TMPDIR/zig-out/bin/app`, built from this tree in the default mode.

  | command | cache | exit | wall s | peak `VmHWM` kB |
  |---|---|---|---|---|
  | `forward --check <m3> --json` | cold (both shards evicted) | 0 | 152.3 | 2299244 |
  | `forward --check <m3> --json` | warm (immediate repeat) | 0 | 150.1 | 3964628 |
  | `forward --json` | cold (both shards evicted) | 0 | 150.3 | 2449452 |
  | `forward --json` | warm (immediate repeat) | 0 | 148.3 | 4064228 |

  What "cold" is here, measured rather than assumed. The two shards are
  `54817524224` + `28800138432` bytes and `free -g` prints `61` total, with another process
  (`strata-host`, RSS `55656292` kB per `ps -eo rss`) holding most of it, so the page cache holds
  about 5 GB and no run is fully warm. Before the first evict:
  `MemAvailable: 5460080 kB Cached: 5349960 kB`; the evict returned in 0.01 s and left
  `MemAvailable: 5462428 kB Cached: 5344244 kB` — that cache held only 5 716 kB the fadvise could
  drop. Before the second evict: `MemAvailable: 5814548 kB Cached: 5895500 kB`; the evict took
  0.22 s and left `MemAvailable: 5829440 kB Cached: 1732596 kB`, i.e. it dropped
  4 162 904 kB — the pages the previous run had left. So cold means the shard pages the walk needs
  are re-read from disk, and the cold/warm gap is 2.2 s on the `--check` pass and 2.0 s on the run
  mode, out of ~150 s. The peak is the number the poller saw; the warm runs' peaks are the higher
  pair and this round did not chase why (see Concerns).
* The logits record, as measured in this session, with no invented tolerance: no logits tolerance
  exists anywhere in `task.md`, `plan.md`, `fitness/holistic/m3/README.md` or
  `factory/runs/T-105/guidance.md`, and nothing in the product judges this line. Last line of
  `app forward --check ~/.local/share/factory/reference/m3 --json`, identical in the cold and the
  warm run:

  ```json
  {"checkpoint":"logits","max_abs":7.698652029037476e0,"rel_l2":6.459219603396198e-1,"kl":9.915977834360061e-1,"top1":220,"reference_top1":220,"verdict":"match"}
  ```

  The bound is the humans', which is what `fitness/holistic/m3/README.md` instructs ("A task that
  cannot reach this asks the humans, with the numbers it measured. It does not propose a looser
  bound itself."). Round 1's sentence about "0.01 relative and 0.1 nats" is not repeated here.
* `app forward --json` (no `--check`) prints the same ten rows cold and warm, first row
  `{"rank":0,"token":220,"logit":1.0361344e1}`, then `2614`, `20438`, `1414`, `7308`, `2972`,
  `3049`, `27647`, `19918`, `35990`.

`zig build test` answers `Build Summary: 31/31 steps succeeded` with exit 0; every gate passes;
all 121 mutants of the diff since the task base ran, none survived, one claimed equivalent.

## Files changed

Round 2's own change, `git diff --numstat 4dfeecd -- src tests` (comment lines only):

```text
10	9	src/model/output_head.zig
3	2	src/model/reference.zig
```

The task as a whole, `git diff --numstat 9ce572f -- src tests bench build.zig` (round 1's nine
files, unchanged in count; `output_head.zig` is 511 → 512 lines and `reference.zig` 4 → 5 added):

```text
270	10	src/cli/forward.zig
460	0	src/cli/forward_test.zig
57	3	src/cli/report.zig
50	11	src/cli/run.zig
1	0	src/model.zig
512	0	src/model/output_head.zig
5	0	src/model/reference.zig
126	0	src/ops/compare.zig
1	0	tests/equivalent_mutants.jsonl
```

No file outside `src/` changed this round; `tests/equivalent_mutants.jsonl` keeps round 1's single
claim for `src/cli/forward.zig:259`, unchanged, and this round's mutation pass re-confirmed it.

## Deviations from the plan

1. plan.md:131-132 dictates the timing harness: "`app forward --check <m3> --json` and `app forward
   --json`, each timed with `/usr/bin/time -v`" / "for wall time and peak memory, once cold and once
   warm." `/usr/bin/time` is not installed here, so wall time comes from `date +%s.%N` around the
   process and peak memory from `VmHWM` polled out of `/proc/<pid>/status` (a kernel high-water
   mark, so polling cannot miss it). Cold is real this round: `$TMPDIR/evict.sh` runs
   `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` over both shards, as the feedback's item 1
   describes, with the poller and evictor scripts and all their outputs under `$TMPDIR`
   (`$TMPDIR/timed.sh`, `$TMPDIR/evict.sh`, `$TMPDIR/*.json`, `$TMPDIR/*.txt`) — nothing was written
   in the worktree.
2. plan.md:40 states "**The logits tolerance is the humans' to fix, and this plan proposes one.**"
   The plan proposes no number anywhere in it, so nothing to carry; this report states the measured
   record and leaves the bound to the humans. Not fixed in `fitness/` — that is outside the round's
   paths, as plan §9 says.
3. plan.md:96-97 is the sentence behind feedback item 3: "-
   `src/model/reference.zig: pub const logits_name: []const u8 = "result_output.bin";` — the name in
   the capture's own `index.tsv` row, `f32` `248320`." The capture's `nodes/index.tsv` holds 106 rows
   and `grep -c result_output` there answers `0`; the name is recorded in the top-level `SHA256SUMS`
   at row 302. The code was already right, so the fix is the comment, not the plan file.
4. Round 1's deviations 1, 3 and 4 still stand as written (no `/usr/bin/time`, plan §4's
   `top_tokens` signature rewritten during the build, `tokens.tsv` → `tokens.txt`). Round 1's
   deviation 2 ("only warm was measured") is withdrawn: cold is measured above. Round 1's deviation
   5 explained the absent `qwen4exp.cpp`; feedback item 4 asked the comment itself to stop leaning
   on it, and it now does not.

## Feedback addressed

1. **Cold half of the acceptance bullet.** Done as the item prescribes: evict both shards with
   `posix_fadvise(POSIX_FADV_DONTNEED)`, run `app forward --check <m3> --json` and
   `app forward --json` immediately under the same `VmHWM` poller, and put the cold pair next to the
   warm pair — the table above, with the `Cached` deltas the eviction produced
   (5 716 kB the first time, 4 162 904 kB the second) and the shards/RAM sizes that bound the gap.
   The item's charge that round 1 skipped this is answered; the "read-only `/proc/sys/vm/drop_caches`"
   excuse is gone.
2. **The invented tolerance.** Gone. The report states the record instead: no logits tolerance
   exists, and the measured answer is `max_abs 7.698652029037476e0`,
   `rel_l2 6.459219603396198e-1`, `kl 9.915977834360061e-1`, `top1 220 == reference_top1 220`,
   verdict `match`. No replacement number is proposed. The related plan error is recorded under
   Deviations 2 rather than fixed in `fitness/`.
3. **`reference.zig`'s false name source.** Rewritten to the digest list, keeping the size fact:
   `result_output.bin`, `248320` f32 values in `993280` bytes, one per vocabulary row, recorded in
   the capture's top-level `SHA256SUMS` (the list `row_of` → `row_in(self.sums, …)` reads), with
   `nodes/index.tsv` named as holding no row for it. The greps that pin each clause are in Summary.
   Plan-side sentence recorded under Deviations 3.
4. **`output_head.zig`'s citation to a file that is not in the checkout.** Rewritten to the three
   files that are there and that the feedback names, file and function only, no `line_citations`
   cost: `lm_head_mix` / `lm_head` of `engine/src/core/layer.cpp`, `gr_read`'s `w_inject` slot as
   documented by `engine/include/strata/kernels/gr.hpp`, and the head group's four names bound by
   `engine/src/split/src/model.cpp`. `mix`'s "both inject tensors" claim went with it. The gate
   rows confirm nothing grew: `line_citations 100` (`no_increase`, previous 100), `citations_bad 0`,
   `symbols_bad 0`.

## Fitness

`zig build test` → `Build Summary: 31/31 steps succeeded`, exit 0. `zig fmt` needed no change: the
`format` gate below is `fmt_ok 1`. `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` ran after
the last edit to `src/` (the only files this round touched) and exited 0:

### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0016835016835017 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 808 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.8104485826178E-8 | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 3 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 844 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 8 | no | pass |
| mutants-planted | mutants_planted | - | track - | 94 | no | pass |
| mutants-generated | mutants_generated | - | track - | 102 | no | pass |
| size | loc | 44588 | track - | 43130 | no | pass |

The three mutation rows print `-` because that run had no `FITNESS_MUTATION_BASE`; the pass below
is the one that ran them.

### Mutation

Four slices of the prompt's command, each to the `MUTANTS_OFFSET=` the previous one named, so every
mutant of the diff since the task base ran. Verbatim footers:

```text
### Mutation: 28 of 29 mutants killed (lines changed since `794e57917fee`)
2 did not compile and count for nothing; 606 s. 113 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 93, `src/model/output_head.zig` 20): only a hand plant tests them. Only the first 31 of 121 ran. Run the same command with `MUTANTS_OFFSET=31` for the rest.
No mutant survived.

### Mutation: 27 of 27 mutants killed (lines changed since `794e57917fee`)
9 did not compile and count for nothing; 604 s. ... Only mutants 32 to 67 of 121 ran. Run the same command with `MUTANTS_OFFSET=67` for the rest.
No mutant survived.

### Mutation: 26 of 26 mutants killed (lines changed since `794e57917fee`)
7 did not compile and count for nothing; 602 s. ... Only mutants 68 to 100 of 121 ran. Run the same command with `MUTANTS_OFFSET=100` for the rest.
No mutant survived.

### Mutation: 18 of 18 mutants killed (lines changed since `794e57917fee`)
3 did not compile and count for nothing; 410 s. ... Only mutants 101 to 121 of 121 ran.
No mutant survived.
```

121 mutants generated: 99 killed, 21 did not compile, 0 survived, and 1 claimed equivalent — the
first slice printed it under "Claimed equivalent (the evaluator judges each reason)", for
`src/cli/forward.zig:259` `statement-delete` of `errdefer gpa.free(scratch);` (the claim line in
`tests/equivalent_mutants.jsonl` is round 1's, unedited, and its reasoning is about code this round
did not touch). No survivor to kill: this round's diff is comments, which the tool plants nothing
in, and the surrounding lines are the ones round 1's hand plants already answered.

## Concerns

- The cold/warm gap (2.0-2.2 s of ~150 s) says the pass is not page-fault-bound on this machine, but
  the peaks are odd and I did not explain them: cold 2299244 kB and 2449452 kB against warm
  3964628 kB and 4064228 kB. The claim above is only that the poller saw those peaks; no gate
  depends on them and this round spent no time on the cause.
- The measurement conditions are crowded: `ps -eo rss` shows `strata-host` at `55656292` kB, and
  `/proc/meminfo` gave `MemAvailable: 5460080 kB` before the first evict. Another session on this
  host will see different numbers; the table names both, so they are at least comparable to each
  other.
- The logits tolerance is still unset, and nothing in the tree judges that line. `top1 220 ==
  reference_top1 220` with `rel_l2 0.65` and `kl 0.99` is the record the humans have to rule on; the
  same capture's per-block lines drift to `rel_l2 0.33` before the head is reached (round 1's
  measurement), so a bound fixed today judges the walk's compounding, not only the head.
- `fitness/holistic/m3/README.md` still says "The logits' tolerance (T-105) is set when T-105 is
  planned" while `fitness/` is out of a round's paths; that sentence is now stale in a file nobody
  in this loop may edit.
- `print_tokens_model` is at 69 of the 70-line ceiling (`fn_lines_max 69`), and this round's
  `doc_lines_deleted` row prints `-` because no `FITNESS_MUTATION_BASE` was set for the gate run, so
  a later edit to either header comment needs the `file:NN`-free phrasing kept: `line_citations` is
  pinned at 100 by a `no_increase` gate.
- The mutation pass repeats its own warning: 113 of the changed lines sit in `/// Test helper`
  bodies it never mutates, so a green 99-of-99 covers no test-helper code. Round 1's five hand
  plants are the evidence for those lines; this round changed none of them.
