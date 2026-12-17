VERDICT: REVISE

1. **The cold half of the acceptance bullet is unmeasured, and the stated blocker is only half
   true.** `task.md` ("The plan states the wall time and peak memory of one forward pass, cold and
   warm") and plan §6 step 4 ("once cold and once warm") are both only half met:
   `round-1/implementer.md:63-65` measured warm twice. Deviation 2's reason — "dropping the page
   cache needs root, `/proc/sys/vm/drop_caches` is read-only" — is true for that knob
   (`-w------- 1 nobody nobody /proc/sys/vm/drop_caches`) but not for eviction of the model's own
   pages, which needs no root. Measured in this session, as this role, on the two real shards
   (54 817 524 224 + 28 800 138 432 bytes): `/usr/bin/python3` with
   `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` over both returned in 0.1 s and dropped
   `/proc/meminfo` `Cached` from `7276344 kB` to `6593796 kB`. Do: evict both shards that way,
   immediately run `app forward --check <m3> --json` and `app forward --json` under the same
   `VmHWM` poller, and put the cold pair next to the warm pair in the report. Say what cold means
   here rather than assuming it is ~nothing: the shards are 83.6 GB against 61 GB of RAM
   (`free -g` prints `61` total), so no run is fully warm and the cold/warm gap is bounded by what
   the cache can hold — that is a measurement to paste, not a reason to skip it.

2. **`round-1/implementer.md:42-43` states a tolerance the task never gave.** "The task's 0.01
   relative and 0.1 nats are both exceeded" cites numbers that appear nowhere the implementer was
   given: `grep -rn nats` over `factory/runs/T-105/` hits only that report line, and `0.01`/`0.1`
   appear in no tolerance sense in `task.md`, `plan.md`, `fitness/holistic/m3/README.md`,
   `docs/ROADMAP.md` or `factory/runs/T-105/guidance.md`. Write instead what the record should
   hold: no logits tolerance exists; the measured answer is `max_abs 7.698652029037476`,
   `rel_l2 6.459219603396198e-1`, `kl 9.915977834360061e-1`, `top1 220 == reference_top1 220`; and
   the humans set the bound, which is what `fitness/holistic/m3/README.md` already instructs
   ("A task that cannot reach this asks the humans, with the numbers it measured. It does not
   propose a looser bound itself."). Do not replace one invented number with another. Related plan
   error to name under Deviations, not to fix in `fitness/`: plan.md:39-40 says "this plan proposes
   one" and proposes no number anywhere.

3. **`src/model/reference.zig:23-25` states where the logits name comes from, and it is wrong.**
   The doc comment says the file is named "under the name its own `index.tsv` row gives it". In the
   capture, `~/.local/share/factory/reference/m3/nodes/index.tsv` has 106 rows and
   `grep -c result_output` in it answers `0`. The name is looked up in the **top-level
   `SHA256SUMS`**, which records it at row 302
   (`59d99ec755c31cec2c496401ebf5b194e1a4e608d502a581ba4fb29e405d87f2  ./result_output.bin`) — the
   list `Reference.residual` reads through `read_bytes` → `row_in(self.sums, …)`. A reader who
   believed the comment would conclude the capture is broken. Rewrite the comment to name the
   digest list, and keep the size fact, which is right and measured: 993 280 bytes ÷ 4 =
   248 320 f32. The same false sentence is authored at `plan.md:96-97` ("the name in the capture's
   own `index.tsv` row") — record that under `## Deviations from the plan`; do not spend the fix on
   the plan.

4. **`src/model/output_head.zig:3-6` rests its design on text that is not in the reference
   checkout.** The comment cites "the `qwen4exp` graph constructor of `src/models/qwen4exp.cpp`" and
   asserts "the comment there says the final mixer is the output norm and there is no separate
   one", plus a 7-argument `build_hc_mix(res_hc, model.hc_head_norm, …, nullptr, nullptr, -1)` call.
   That file is not in `/home/erik/Documents/gits/Strata/source` (`find` finds no
   `qwen4exp.cpp`), and `grep -rn -i "output norm"` over the reference prints one hit,
   `engine/src/core/layer.cpp:349`, which is about a *block's* norm, not the head's. The substance
   is verifiable elsewhere — re-cite to files that are there and drop what is not:
   `lm_head_mix` of `engine/src/core/layer.cpp` passes `nullptr` in `gr_read`'s `w_inject` slot;
   `engine/include/strata/kernels/gr.hpp` documents that slot as "null for the FINAL mixer, which
   has no write-back to gate"; `engine/src/split/src/model.cpp` binds the head group to exactly
   `output_hc_norm.weight`, `output_hc_down.weight`, `output_hc_up.weight`, `output.weight`; and
   `lm_head` reads `bb.R` → `bb.mixed` → the vocabulary GEMV with no norm in between, which is the
   "no separate output norm" fact. Cite file and function only: `line_citations` is 100 against a
   `no_increase` ceiling of 100, so a `file:NN` in new prose costs a gate.

Nothing else blocks. The head itself is right as far as this capture can show: the mix sequence is
`dequantize` → per-stream `grouped_norm` → `matvec down` → `low_rank_activation` → `matvec up` →
`gate_and_mean`, which is `gr_read`'s order in `gr.hpp` and the same stage order
`model/layer.zig` uses, with no inject stage; the projection is one `matvec` over `output`; the
run mode's walk now matches `block_diffs` block for block (bind, PLE gate, `runs_mixer` gate,
`zero_state`, `step`), and its residual is what `logits_checkpoint` mixes.

## Plants run in this session

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (never the worktree).
Fresh `ZIG_LOCAL_CACHE_DIR`: `Build Summary: 31/31 steps succeeded; 960/960 tests passed`, exit 0.
The plants below move only the `cli.forward_test` binary, whose own count is 634.

| plant | result |
|---|---|
| `src/cli/forward.zig:320` `compare(run.expected, run.logits)` → arguments swapped | killed: 4 fail, panics |
| `src/cli/forward.zig:321` `softmax_kl(run.expected, run.logits)` → arguments swapped | killed: 1 fail + 1 crash |
| `src/model/output_head.zig:177` `gate_and_mean(b.mixed, b.xn, b.gate, …)` → `xn`/`gate` swapped | killed: 5 fail |
| `src/cli/forward.zig:587` PLE gate → `if (false) ple_stage else null` | killed: the PLE test crashes |
| `src/cli/forward.zig:586` `if (!runs_mixer(layer.kind)) continue;` deleted | killed: 4 fail (all four run-mode tests) |
| `src/cli/forward.zig:259` `errdefer gpa.free(scratch);` deleted | survives: `634/634 tests passed`, exit 0 |

5 behaviour plants, 5 killed; 1 equivalence plant, survives as claimed. One further `sed` matched
nothing and returned `634/634`, exit 0 — a control that the copy passes untouched and, from the
rows above, can fail.

**The one claimed equivalent mutant is accepted.** `tests/equivalent_mutants.jsonl`'s claim for
`src/cli/forward.zig:259` was re-planted (row above) and read: after the `errdefer` the only
fallible statement is `Buffers.from_slice`, whose whole error set is `NoMemory`
(`memory.len == 0`) and `BufferLengthMismatch` (`memory.len != total`); `memory.len` **is**
`shape.total_elements`, `shape` asserts `total > row_elements` with `row_elements = @max(hc_dim,
hc_lr) >= 1`, and `from_slice` asserts `total == s.total_elements` before comparing lengths. So the
guarded branch is unreachable and no input can tell the two versions apart.

**Mutation coverage of the round.** The pass in `round-1/fitness.md` planted only the first 69 of
121 mutants (its footer: "Only the first 69 of 121 ran"), so the green
`no-surviving-mutants` row there is a partial pass on its own. The implementer's four
`MUTANTS_OFFSET` slices (`implementer.md:191-200`) run all 121: 100 killed, 21 did not compile, 0
survived, 1 claimed equivalent. The footer's warning that 113 changed lines sit in `/// Test
helper` bodies the tool never mutates is real, and is what the hand plants above answer.

## Deviations audited

All five, grepped against `plan.md` and the tree/checkout this session:

1. `/usr/bin/time` — true: `ls /usr/bin/time` prints `No such file`. The poller substitute is sound
   (`VmHWM` is a kernel high-water mark, so polling cannot miss the peak).
2. cold/warm — cited `plan.md:132` correctly, but the justification fails; see item 1.
3. plan §4's `top_tokens` line rewritten — no phantom: `plan.md` is added by the round commit
   `b83793f` (310 new lines), so §4 and the §8 `Revised during the build:` note are in the same
   file the round wrote; the shipped signature matches the code.
4. `tokens.tsv` → `tokens.txt` — true: the capture holds `tokens.txt` and `od -c` answers
   `7 6 0 \n`; `model/reference.zig` reads that name.
5. `gr.hpp` / `lm_head_mix` / `model.cpp` — true at all three: `gr.hpp` documents the null
   `w_inject` for the final mixer, `lm_head_mix` passes `nullptr`, and `model.cpp` binds exactly
   those four head names. The deviation is honest about the absent `qwen4exp.cpp`; item 4 asks for
   the comment to stop leaning on it.

## Acceptance, measured

- Top-1: the product answers `top1 220`; reading `result_output.bin` directly (248 320 f32,
  993 280 bytes) gives top-1 id 220 at logit `12.62877` — equal. The capture's top ten
  (`220 20438 2614 1414 3049 2972 3788 1118 1001 4496`, `12.62877` down to `10.17228`) is what the
  report prints, reproduced here. Six ids in common with the product's ten, in another order; the
  product's row sits lower (top-1 10.36).
- `max_abs`, `rel_l2`, `kl` are all printed, text and JSON, as the bullet asks. No tolerance exists
  to judge them against — see item 2. The gap is consistent with the walk this capture judges: 36
  of 48 blocks run (`forward-check-layers 36`), and the layer lines drift monotonically to
  `rel_l2 0.33` at block 46 before the head is reached, so the head is not where the error is made.
- `app forward` without `--check`: ten rows, `token 220 logit 1.0361344e1` first, pinned in
  `src/cli/forward_test.zig`. `top_count = 10` (`src/cli/forward.zig:42`).
- Wall time and peak memory: warm only. See item 1.

## Plan conformance

Every step of plan §6 that can be done in this tree was done (1: inherited files plus main's
`model_path`; 2: the walk, which my plant 5 proves is now the real one; 3: the sweep, with items 3
and 4 of this list as the claims it missed; 5: all gates pass; 6: all 121 mutants; 7: the §8 fence
re-pasted from the last `run.sh`). Every test §7 names exists, by name, in the file §7 names —
8 in `src/model/output_head.zig`, 7 in `src/ops/compare.zig`, 8 in `src/cli/forward_test.zig`, 1 in
`src/cli/run.zig`, plus the extended usage pin (`211` bytes, four lines) — and each one fails when
the behaviour it names is broken. Nothing was added beyond §3's nine files; `fitness/` is untouched,
as §9 requires.

## TigerStyle

`softmax_kl` is the load-bearing new arithmetic and it holds: each softmax is shifted by its own
maximum, so both sums contain `exp(0) = 1`; a zero `P` is skipped (no `ln 0`); a zero `Q` under a
positive `P` refuses rather than reporting a finite number; and the Gibbs postcondition cannot
round negative on real input, since a near-equal pair has `KL ~ ε²` while the summation's error is
`~ ε · 2⁻⁵³`. The convention (`P` = the capture) is stated once and pinned by its own test, which
my plant 2 kills. No scope creep, no unbounded loop (`top_tokens` is `ranks × vocabulary`), no
unhandled error (`logits_checkpoint` turns `MissingChecksum` into `missing`, and every other
read failure is refused by file name — `Reference.residual` checks the byte count before decoding,
so a logits file of any size but 993 280 bytes refuses rather than leaving `expected` half-filled).
Comment ratio 0.302 against a 0.307 ceiling.

## Nits (non-blocking)

- None

## Notes

- **The redundant asserts are not worth a cycle, and ordering their deletion would be a trap.**
  Several new asserts restate something already guaranteed a line or a function away:
  `src/model/output_head.zig` `top_tokens`'s last `assert(ids.len == values.len)` repeats its first
  line verbatim, `assert(best < logits.len)` is implied by the scan, and
  `src/cli/report.zig:209-210` re-asserts `kl >= 0` and `max_abs >= 0`, which `softmax_kl` and
  `compare` already assert on the way out. They cost nothing at runtime and the analyzer's
  `no-vacuous-asserts` does not see them. But the density floor leaves exactly one spare assert in
  the whole tree: the printed `2.0016835016835017` is `1189/594` to the last digit, so deleting one
  assert lands on `2` and deleting two fails the `>= 2` gate. Any future round that wants margin
  must add asserts as well as remove these.
- The gate row `no-surviving-mutants 0` in `round-1/fitness.md` is a partial pass (69 of 121
  mutants; its footer says so). The report's four slices are the evidence, not that row.
- `Runs.head.expected` (248 320 f32, ~1 MB) is allocated by `head_run` in the run mode too, where
  no capture exists to read into it. Harmless next to the ~4 GB `VmHWM`; not worth a task.
- `print_tokens_model` is 69 lines against the 70-line ceiling, the round's highest metric. The
  next edit to it needs a helper extraction or the gate moves.
- Nothing in this capture pins the head's *mixed* row directly: plan §9 notes the capture holds no
  `result_norm`, so the mix is judged only by unit fixtures plus the aggregate logits line. That is
  a property of the capture, not of this change, and `fitness/` is out of the round's paths.
- The tolerance decision is genuinely the humans', and the round asked rather than inventing —
  except for the invented numbers in item 2. With `top1` equal and `kl 0.99` nats, `rel_l2 0.65`,
  6 of 10 top ids shared, and 12 of 48 blocks still running nowhere, any tolerance fixed today
  would be a statement about the walk's compounding drift as much as about the head.
