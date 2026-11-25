VERDICT: APPROVE

Round 2 of T-082 does what the task and the plan ask, correctly, in TigerStyle. Every check below
was run in this attempt, in copies under `$TMPDIR` or by reading the code; nothing was taken from
the round's own green table alone.

## 1. Plan conformance

- 14 files in `git diff cab39b6f2832984857260f2a57ecd0da94ee669c -- src tests bench build.zig
  build.zig.zon`; no `src/` file touched (plan §9, task "no op in `src/`" ✓).
- Appendices C, D, E, F compared line-by-line against the real diff (`sidediff.py`): the only
  tree-only lines are comment re-wraps and elaborations (6 in `sample.zig`, 10 in `ops_test.zig`,
  4 in the three §E test files); Appendix F (`run.sh`, `build.zig`) matches exactly, 13/11.
- Appendix B is not a byte-copy: `tests/golden/gdn_step_test.zig` is 600 lines against the
  appendix's 539 (net +61). Every one of those additions was disclosed in
  `round-1/implementer.md` (items 1, 2, 4, 8, 9: `walk_all` asserted `counter == 1` for a
  two-case file, the `[_]error{...}` array does not compile, the swapped-key-head test compared
  `o` only, four of its asserts were refused by `no-vacuous-asserts`, one comment by
  `no-history-comments`). The additions are deepening inside tests §7 already names — not new
  tests beyond the plan. No §7 test name is missing.
- Both `## Deviations from the plan` items grepped in `plan.md`, as required:
  - Deviation 1 is real. §7 item 7 dictates verbatim "`assert(worst >= gdn_ulp_max / 2)` says the
    bound is not padded", and with the bound at 4 096 and the mutant at 4 097 both sides halve to
    2048, so that pin cannot kill the mutant. The replacement is what plan.md:39-40 itself says —
    "The bound is the worst difference the scratch tree measures, copied into `gdn_ulp_max`" — so
    the tree follows the plan's own §2 statement over §7's weaker pin. Correct call.
  - Deviation 2 is real: `tests/golden/framing_test.zig` and `tests/golden/gen/conv1d.c` are in
    no §3 row and not in §9's do-not-touch list, which covers only `dequant.c`, the first-framing
    generators and existing `ops/*.bin` (plan.md:361-363). plan.md:30's "`file_bytes_max` is *not*
    raised" is honoured: `framing_test.zig` changed in prose only, and its constant is still
    `1_048_576`.
  - One citation in the plan is quoted loosely by the implementer (they write "§2/§6 step 9" for
    the text at plan.md:39-40, which says §6 step 10); the substance is in the plan.

## 2. Correctness

- Acceptance "run.sh reproduces every file byte for byte" — measured, not trusted. In a copy of
  `src tests build.zig build.zig.zon`, `bash tests/golden/gen/run.sh` ran clean (empty log) and
  `diff -r <tree>/tests/golden <copy>/tests/golden` printed nothing: all 7 `.bin`, the 13 quant
  files and `ops/README.md` are byte-identical (`gdn_step.bin` md5 `c64aa0ece666cc0c045b883cf3f5c5e9`
  both sides).
- The re-derivation was read against the graph, not assumed. Every cited line was pulled from
  `third_party/llama.cpp/src/models/delta-net-base.cpp`: `:319` `const float scale = 1.0f /
  sqrtf(S_k)`, `:321` scale, `:323-325` permutes, `:335/:339/:340` reshape/exp/mul,
  `:344-345` `mul` then `sum_rows`, `:349-350` `sub`/`mul(b)`, `:354` transpose, `:358-361`
  `repeat`/`mul`/`add`, `:365-366` `mul`/`sum_rows`, `:368` permute, `:371` end of the function —
  the same node order as `rederive_head`, and the same summation order (`row` = dim 0 innermost).
  `ulp_order` maps negative f32 by `minInt - signed`, so `-0.0` and `+0.0` agree and the distance
  across zero is right; `apart <= 2 * maxInt(i32)` justifies the `@intCast` to `u32`, it does not
  restate a guard.
- Byte map arithmetic re-derived: 256 + 256 + 768 + 98 304 = 99 584 elements, 12 aux, 768 + 98 304
  = 99 072 outputs; `16 + 398 336 + 2 048 + 396 288 = 794 688`, ×2 = 1 589 376 ✓ = the file, and
  = `op_element_count_max`/`op_output_count_max` exactly. `sample.zig:348-350`'s new comment
  ("no sum of the three sections can exceed 398 336 + 2 048 + 396 288 bytes") is true and the
  products are `u64`.
- The shape claims in the README and generator are enforced by the generator itself:
  `gdn_step.c:123-129` refuses a shard whose `ssm.state_size/group_count/time_step_rank` are not
  128/16/48, so my re-run of `run.sh` re-checked them against the real model rather than trusting
  the prose. `conv1d.c`'s new sentence ("`op_aux_count_max` … 512 — the count the recorded file
  sits exactly at") is true: the README records `{2, 512, 512, 128}` and `sample.zig:292` is 512.

## 3. TigerStyle

Names carry units last and are full words (`op_element_count_max`, `measured_differing`,
`state_block_elements`); the helpers under `/// Test helper:` each state what they judge; comments
explain why (guard order, why the bound is an equality, why case 0's state is exact) rather than
history — `grep` over the added lines of the whole `tests/golden` diff found no task id, round,
mutant or evaluator reference. Negative space is covered: forged op id in both directions, empty
case, empty-and-past junctions, one value past each of the three limits in literals, each limit
through both entry points, cuts inside the input/aux/tail of a case. `function-length` 65, longest
line 100, no allocation in the test path.

## 4. Mutants

The tool's pass this round is informative, not vacuous: 12 generated, 7 planted, **7 killed, 0
survived, 5 rejected by the build** (`round-2/fitness.json`). No `tests/equivalent_mutants.jsonl`
entry is added, so there is no equivalence claim to judge.

Hand plants the operators cannot reach (one bash call each, scratch copies, one shared build
cache): 8 planted, 8 killed, plus 1 control.

| plant | result |
|---|---|
| `gdn_ulp_max: 4_096 → 4_097` (round 1's survivor) | panic at `tests/golden/gdn_step_test.zig:435` `assert(gdn_ulp_max == measured_worst)` |
| delete that assert | `zig build test` green, exit 0 — the assert is what kills the survivor |
| swap `q_base`/`k_base` in `rederive_head` | value test and head-mapping test fail |
| transpose state cell indexing (`row + column * 128` → `column + row * 128`) | fails |
| suppress the state write (stale carry-over) | `gdn_step case 0: 98949 of 99072 elements differ, worst 1066558810 ulps` |
| `differing_elements` counter guard `!= 0 → > 0` | 3 tests fail (`measured_differing` pins 645 / 20 918) |
| swap the two count guards in `sample.zig:347-349` | `mrope_test`, `conv1d_test` and `gdn_step_test` guard-order tests fail |
| flip `.little → .big` for a section read | several tests fail |
| `ops/README.md` digit `398336 → 398337` | `the README section names the step, its source lines and the head mapping` fails (run in a copy with no prior `.zig-cache` and fresh `ZIG_LOCAL/GLOBAL_CACHE_DIR`, so the embedded text really was rebuilt) |

One earlier plant of mine is **not** evidence and is excluded: a `sed 's/names the head mapping/…/'`
that matched nothing in `ops/README.md` while a test still failed for an unrelated reason; the
verified plant is the digit edit above.

## Nits (non-blocking)

- None

## Notes (observations for the retro; no code change follows)

- `assertion-density` now sits exactly on its floor and is load-bearing for weak asserts.
  Deleting seven test-helper preconditions (`gdn_step_test.zig:126, 132, 143, 176, 183, 217, 231`)
  from a copy moves the analyzer from `asserts 455, assert_density 2` to `asserts 448,
  assert_density 1.986`, which fails the `>= 2` gate. Two of the seven are restatements of the
  line above them (`:490` `assert(readInt(other[0..4]) == 2)` after `writeInt(other[0..4], 2)`,
  `:538` `assert(readInt(at_the_bound[4..8]) == 99_584)` after `header_bytes(..., 99_584, ...)`)
  and I did not file them as nits precisely because the gate punishes their removal; with 455
  asserts, removing any single assert in this tree fails the gate.
- The round's mutation gate is thinner than its score suggests: 5 of the 12 mutants the analyzer
  proposed did not compile, so 7 carried the score. Hand plants above are what make the
  value, state, framing and README paths falsifiable.
- `src/models/qwen4exp.cpp:960-964` (README, `gdn_step.c:225-228`, and the needle in
  `gdn_step_test.zig:570`) names the repeat block correctly — both `ggml_repeat_4d` calls are at
  961-962 — but the `if (num_k_heads != num_v_heads && ...)` line the generator quotes is 959, one
  line before the cited range. Noted rather than queued: a cycle for one line number buys nothing.
- Two §7 test names were renamed by the implementer, both to accurate names: §7 item 8's "a swapped
  pair of key heads is refused" → "…and a swapped pair moves the output" (nothing refuses; the
  differences are asserted `> gdn_ulp_max`), and §7 item 14's README test name → "the README
  section names the step, its source lines and the head mapping". §7 item 14 also dictates the
  needle `One case costs 16 + 398336 + 48 + 396288 bytes = 794688 bytes`; the generator prints
  "…, so the file costs 794688 bytes", and the tree needles the printed text. Correct resolution
  of a plan/plan-appendix conflict, verified by my README digit plant.
