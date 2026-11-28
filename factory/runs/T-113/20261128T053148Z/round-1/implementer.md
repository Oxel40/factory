# T-113 round 1 — implementer

## Summary

Comment-only cleanup of the eight files the task names. No byte of code changed: for every one of
them, `sed -E 's#[[:space:]]*//.*##' <file> | grep .` is byte-identical to the same command on the
task base (`3307e141dde4`). Every `path:N` / `path:N-M` citation in those files is gone, each
ported op names its reference file and function once in its doc comment, and comment-only lines
fell from 651 to 300.

```
src/ops.zig            before= 20 after=  8 cites=0 code=same
src/ops/matvec.zig     before=102 after= 46 cites=0 code=same
src/ops/ple_gate.zig   before= 80 after= 34 cites=0 code=same
src/ops/ple_rows.zig   before=171 after= 77 cites=0 code=same
src/ops/rms_norm.zig   before= 34 after= 20 cites=0 code=same
src/ops/rope.zig       before=114 after= 51 cites=0 code=same
src/ops/router.zig     before= 93 after= 42 cites=0 code=same
src/ops/swiglu.zig     before= 37 after= 22 cites=0 code=same
```

`cites` is the task's own grep, `grep -cE '\.(c|cc|cpp|h|hpp|zig|py):[0-9]+' <file>`, and `code`
is the comment-strip diff against the base. Totals: before 651, after 300 (acceptance floor 325,
plan target 302). §3's per-file maxima (8, 46, 34, 78, 20, 52, 42, 22 in that row order) are all
met.

Port citations now read e.g. `Ported from ggml-cpu/ops.cpp, ggml_rope_multi.` (rope),
`Ported from src/models/qwen4exp.cpp, llm_graph_input_ple::set_input,` (ple_rows),
`the arithmetic of exact_dots of tests/golden/gen/ops_common.h` (matvec header), and function
names (`ggml_compute_forward_soft_max_f32`, `ggml_argsort_top_k`, `cmp_argsort`,
`ggml_vec_sum_f32`, `op_neg`, `build_moe_ffn`, `ggml_mrope_cache_init`, `rotate_pairs`) carry no
line numbers. No `test` body, `assert` or fixture was touched: the mutation pass below runs the
same 27 mutants the tree changes plant, and none survived.

## Files changed

`git diff --numstat` (the last line is the orchestrator's own log line, not mine — I wrote no
file outside `src/`):

```
1	0	factory/runs/T-113/20261128T053148Z/orchestrator.md
9	21	src/ops.zig
39	95	src/ops/matvec.zig
37	83	src/ops/ple_gate.zig
66	160	src/ops/ple_rows.zig
15	29	src/ops/rms_norm.zig
63	126	src/ops/rope.zig
35	86	src/ops/router.zig
17	32	src/ops/swiglu.zig
```

## Deviations from the plan

1. **The plan was not applied to the tree, and I applied the appendices myself.** The
   orchestrator's log line says so:
   `- 06:36:48Z plan not applied: it has document problems, so the implementer writes every file`.
   I extracted the six whole-file fences (`grep -n '^## Appendix' plan.md` in this session prints
   `223 A: src/ops.zig`, `310 B: src/ops/rms_norm.zig`, `385 C: src/ops/swiglu.zig`,
   `463 D: src/ops/ple_gate.zig`, `590 E: src/ops/router.zig`, `878 F: src/ops/rope.zig`), checked
   each against the base with the comment-strip diff, and put them in place.
2. **The two files §3 gives no fence for.** §3's table rows read
   `| src/ops/matvec.zig | 1 -> 0; 102 -> 46 | Appendix F |`,
   `| src/ops/rope.zig | 26 -> 0; 114 -> 52 | Appendix G |`,
   `| src/ops/ple_rows.zig | 9 -> 0; 171 -> 78 | Appendix H |`, but the revision on disk holds
   only Appendices A–F and its **F is `src/ops/rope.zig`**; no heading has `G` or `H` (the
   orchestrator's 06:36:44Z line records the same: "cites Appendix G, but no heading has it; cites
   Appendix H, but no heading has it"). So `src/ops/matvec.zig` and `src/ops/ple_rows.zig` had no
   fenced text at all: I rewrote their comments by hand to §3's targets (46 and 78; landed 46 and
   77), keeping every error contract, fixture shape and mutant pin the base comments stated, and
   deleting only restatements of the code. Nothing in those two files is a paraphrase of a fence.
3. **The fences that do exist overshot §7.3.** Measured on the extracted appendix text:
   ops.zig 10, rms_norm 20, swiglu 22, ple_gate 45, router 62, rope 63. §7.3 (plan.md:151) allows
   `8, 20, 22, 34, 42, 46, 52, 78`. I shortened the fence prose for ops.zig (10→8), ple_gate
   (45→34), router (62→42) and rope (63→51) to meet it; each cut removed a sentence that restated
   the line below it or repeated a fact the file's other doc comments already give, and no
   assertion, needle or literal from a fence was dropped.
4. **Three plan-dicated facts are false; I corrected them rather than shipping them.**
   - plan.md:603 (Appendix E) — ``its `expert_groups` is 1 (`tests/golden/ops/README.md`)``.
     `tests/golden/ops/README.md:170` reads
     `expert_group_count: `0` (no metadata key, read as 0); `build_moe_ffn` runs its group path
     only above 1 (src/llama-graph.cpp:2083), so these bytes go from the softmax straight to the
     argsort`, and :169 records that no `ggml_scale` step applies. The header now says "For this
     model there is no scale step and no group path (`tests/golden/ops/README.md`)".
   - plan.md:613 (Appendix E) — ``the `router_sum_minimum` of `tests/golden/gen/ops.c` ``. No
     `tests/golden/gen/ops.c` exists at the task base (`git ls-tree 3307e141dde4 tests/golden/gen/`
     lists conv1d.c, dense_attn.c, dequant.c, gdn_step.c, hc_mix.c, matvec.c, mrope.c,
     ops_common.h, ple_rows.c, rms_norm.c, router.c, run.sh, swiglu.c). The macro is
     `tests/golden/gen/router.c:39`: `#define router_sum_minimum (6.103515625e-5f)`, so the doc's
     "exactly 2^-14" and `sum_minimum: f32 = 0.00006103515625` agree; the citation now names
     `tests/golden/gen/router.c` with no line number.
   - plan.md:372 (Appendix B) — ``// the golden row's width, `hidden_size` of gen/ops.c``, same
     missing file. `hidden_size` is `#define hidden_size 2560u` in `tests/golden/gen/ops_common.h`,
     so the comment now reads ``// the golden row's width, `hidden_size` of ops_common.h``.
5. **One inherited false path in a base comment I rewrote.** `src/ops/matvec.zig` at the base said
   ``tests/golden/gen/ops.c` names that arithmetic `exact_dots` (`tests/golden/gen/ops.c:358`)``.
   `exact_dots` is defined at `tests/golden/gen/ops_common.h:523`
   (`static void exact_dots(const uint8_t * blocks, enum ggml_type type, uint32_t rows,`) and
   called there at :734. The header now cites `exact_dots` of `tests/golden/gen/ops_common.h`, no
   line number.
6. **One base sentence dropped rather than re-derived.** rope's `mrope` doc used to carry
   "for this model exactly `n_rot / 2`, so the extra vision id `positions[3]` turns none of them".
   I did not re-derive that count, so I deleted the sentence instead of rewriting it; which
   position id each pair takes stays pinned by the tests that name the cycle places (the ones
   whose comments read "Place 1 falls past the empty section 1 to 11; place 2 takes 7 stepped
   twice" and "Without the cap on a section claiming no pair, pair 1 would take position 3").
   `Parameters.sections` keeps the model's `11, 11, 10, 0`, which README:134 records.
7. No `tests/equivalent_mutants.jsonl` entry was added: no mutant survived, so nothing needed a
   claim.

## Fitness

`zig build` exit 0; `zig build test` exit 0 (its log prints the golden harness's per-case ulp
lines and the usual `failed command: … test --listen=-` line, and still exits 0);
`zig fmt --check src build.zig` exit 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit"` — exit 0, header line:

```
### Fitness: all gates pass
```

Rows that this task moves or that could break:

```
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0923566878980893 | >= 2 | 2.0923566878980893 | yes | pass |
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 2 | no_increase - | 2 | yes | pass |
| line-citations-never-grow | line_citations | 155 | no_increase - | 251 | yes | pass |
| comment-ratio | comment_ratio | 0.354 | <= 0.38 | 0.363 | yes | pass |
```

`fitness/citations.sh . /home/erik/Documents/gits/Strata` prints `citations 463 bad 0 unresolved
0`; `fitness/symbols.sh` exits 0 and names only the two pre-existing bad symbols listed under
Concerns.

Mutation, the pass my prompt gives, run against the task base:

```
MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mut" 3307e141dde47ef5c24c6d4781304b1d96181db1
### Mutation: 27 of 27 mutants killed (lines changed since `3307e141dde4`)

4 did not compile and count for nothing; 145 s.

No mutant survived.
mutate exit 0
```

Every gate passes; no survivor needed a test, and no equivalent mutant is claimed.

## Concerns

- `symbols_bad` is 2 and the gate is `no_increase` against 2, so it passes, but both hits are
  outside the eight files and pre-date this task:
  `src/cli/inspect.zig:134 dual_hidden_size` and `src/model/testing.zig:248 ple_n_head`. The plan
  scopes neither; they are one grep away from a follow-up task.
- `tests/golden/gen/ops.c` is named by files that still exist and by generated prose —
  `tests/golden/ops/README.md:18`, `tests/golden/gen/run.sh:195` and the printf at
  `tests/golden/gen/ops_common.h:801` ("… the `rng_seed` constant of `tests/golden/gen/ops.c`") —
  for a file no revision of `tests/golden/gen/` holds. I fixed the two uses inside my eight files
  and left the generator and its README alone: regenerating that document is a golden round, not a
  comment sweep.
- Three lines in the eight files are 99 columns: `src/ops.zig:4`, `src/ops/router.zig:143` (a
  `expectEqual` with a trailing comment), `src/ops/ple_rows.zig:70`. The `line-length` gate is
  `<= 100` and passes; §4.2's 98-column aim for plan-written lines is met by every line except
  those three.
- A comment-only diff plants few mutants, so the 27 above are the code lines my diff moved next
  to, not a sweep of the area. The area's real guard against a wrong fact in a comment is the
  evaluator's own reading, plus `citations` / `symbols`, both of which are at 0 for these files.
