# T-113 round 2 — implementer

## Summary

Round 2 is two comment edits, one per item the feedback names, and no code. The task's own
acceptance holds: `path:N` citations are 0 in all eight files, comment-only lines are 651 → 301
(floor 325, plan target 302), and every file's comment-stripped text is byte-identical to the
task base `3307e14`.

**Item 1, `src/ops.zig:5-7`.** The sentence the feedback quotes is not in the tree, and never was:
the round-1 header at `HEAD` (`6fb12f2`) read

```
//! The module root a test module outside `src/ops/` imports: Zig resolves a relative `@import`
//! inside the directory of the importing module's root file, so a test rooted in `tests/golden/`
//! cannot name a file under `src/ops/`. Only names are re-exported, never a new type or table.
//! The test block at the end names every file of the area, so one reaches the build and its tests.
```

and the whole-tree grep for the quoted clause's words prints nothing outside the run journal:

```
$ grep -rn 'flat namespace\|only thing above\|reaches every op' src tests
$                                    (no output)
```

The *facts* the item measures are all true, and were re-measured here:

```
$ sed -n '26,27p' fitness/analyzer/src/layers.zig
/// The product's areas, lowest first. Humans own this list: a new area is placed here.
pub const layers = [_][]const u8{ "gguf", "quant", "ops", "model", "cli", "main" };

$ grep -rn '@import("\.\./ops/\|@import("ops' src | grep -v '^src/ops/'
src/main.zig:26:    _ = @import("ops.zig");                                   (its test block)
src/model/config.zig:25:const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts

$ sed -n '49,50p;95,96p' build.zig
    const ops_module = b.createModule(.{
        .root_source_file = b.path("src/ops.zig"),
    golden_tests.root_module.addImport("ops", ops_module);
    golden_tests.root_module.addImport("quant", ops_module);
```

So the header now states the relation the base stated correctly and the sweep had dropped, and says
nothing about which area sits above or below ops (that is `layers.zig`'s to say, and
`src/ops/rms_norm.zig:4` already carries the one true half of it: "this area sits below `model`, so
the metadata field holding the model's epsilon is its caller's to read"):

```
//! The module root a test module outside `src/ops/` imports: Zig resolves a relative `@import`
//! inside the directory of the importing module's root file, so a test rooted in `tests/golden/`
//! cannot name a file under `src/ops/`. Only names are re-exported: the product reaches an op by
//! path from the file that calls it. The test block at the end registers every file of the area.
```

Four lines, so `src/ops.zig` stays at its §7.3 cap of 8 comment-only lines. Each of its claims is
checked above: re-exports only (`pub const X = mod.X` on every line of the file), one product op
import by path, and the `test { _ = @import(...) }` block at the end naming all 14 files of
`src/ops/` (`ls src/ops | wc -l` = 14).

**Notes item, `src/ops/ple_rows.zig:6`.** The "not this area's to reach" clause is restored, and it
is true at the reference: inside `llm_graph_input_ple::set_input` of
`third_party/llama.cpp/src/models/qwen4exp.cpp`, `mctx->get_prev_tokens(*ubatch, n_prev, prev)`
reads the window's predecessors from the attention cache context, which `src/ops/` cannot reach, so
they arrive here as an argument. The line now reads

```
//! adds its own offset. The window's older slots come from the caller: the reference reads them
//! from its attention cache, which is not this area's to reach.
```

## Files changed

Round 2, two files, comments only:

```
$ git diff --stat HEAD
 src/ops.zig          | 4 ++--
 src/ops/ple_rows.zig | 3 ++-
 2 files changed, 4 insertions(+), 3 deletions(-)
```

Since the task base, the eight §3 files (pasted `git diff --numstat 3307e141dde4 -- src tests bench build.zig build.zig.zon`;
`bench/` does not exist in this tree, and nothing else is touched):

```
9	21	src/ops.zig
39	95	src/ops/matvec.zig
37	83	src/ops/ple_gate.zig
67	160	src/ops/ple_rows.zig
15	29	src/ops/rms_norm.zig
63	126	src/ops/rope.zig
35	86	src/ops/router.zig
17	32	src/ops/swiglu.zig
```

Acceptance, re-measured here after the last edit (`code_diff` = lines of
`diff <(git show 3307e14:$f | sed -E 's#[[:space:]]*//.*##' | grep .) <(sed -E 's#[[:space:]]*//.*##' $f | grep .)`):

```
file                    base_cites after_cites base_clines after_clines code_diff
src/ops.zig                 0          0          20         8          0
src/ops/rms_norm.zig        8          0          34        20          0
src/ops/swiglu.zig         11          0          37        22          0
src/ops/ple_gate.zig       16          0          80        34          0
src/ops/router.zig         22          0          93        42          0
src/ops/matvec.zig          1          0         102        46          0
src/ops/rope.zig           26          0         114        51          0
src/ops/ple_rows.zig        9          0         171        78          0
base_total=651 after_total=301 floor=325 plan_target=302
```

Per-file §7.3 maxima (8, 20, 22, 34, 42, 46, 52, 78): met, ple_rows at its 78 and rope at 51.
Longest line the round wrote is 97 columns.

## Deviations from the plan

- `src/ops.zig`'s header no longer matches plan Appendix A's fence. Appendix A's last header
  sentence ("This is also the area root of `src/ops/`: the test block at the end names every file
  of the area, so one that no other file imports still reaches the build and its tests run") is
  kept in sense — "The test block at the end registers every file of the area" — and the round-1
  text's claim about who reaches an op through this root is replaced by the path-import fact the
  feedback verified. Appendix A's own text also omits that fact, so it could not be copied as is.
  Line count stays at 8, so §7.3 is unmet by nobody.
- Round 1's deviations still stand and are unchanged by this round: §3 cites Appendices F, G and H
  for `matvec.zig`, `rope.zig` and `ple_rows.zig` while the plan holds only A–F and F is
  `src/ops/rope.zig` (so `matvec.zig` and `ple_rows.zig` were written from §4/§7, not copied from a
  fence); the plan's "`expert_groups` is 1" and "`tests/golden/gen/ops.c` writes into the golden's
  generator" are false — `tests/golden/ops/README.md` records `expert_group_count: 0` and no
  `ggml_scale` step, and the sum minimum is `router_sum_minimum` of `tests/golden/gen/router.c`
  (there is no `tests/golden/gen/ops.c`).

## Feedback addressed

1. **`src/ops.zig` header (blocking).** Done as described above: no area-ordering claim, no claim
   that `src/model/` reaches ops through this root, and the true path-import relation is stated.
   The quoted sentence itself was never in the tree — pasted above.
2. **`src/ops/ple_rows.zig:6` wording (Notes).** Done: "which is not this area's to reach" restored,
   verified at `qwen4exp.cpp`'s `llm_graph_input_ple::set_input` / `get_prev_tokens`. Costs one
   comment line: 77 → 78, total 300 → 301.
3. **Nit, `src/model/weights_test.zig:813`.** Not done, deliberately: `task.md` says "No file
   outside the list changes" and plan §9 puts every file outside §3's eight out of scope, and the
   evaluator itself scopes it as "a follow-up, not a round-2 item". A round-2 edit there would have
   widened the diff past the eight files that round 1's `violations.txt` sweep cleared.

## Fitness

```
$ zig build                     exit 0
$ zig fmt --check src build.zig exit 0
$ zig build test --summary all  exit 0
Build Summary: 29/29 steps succeeded; 683/683 tests passed
```

(The log also prints the golden harness's ulp diagnostics and `failed command: …/test --listen=-`
lines for several test binaries; that is pre-existing at the base, and the run ends
`29/29 steps succeeded; 683/683 tests passed` with exit 0.)

```
$ /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r2"
### Fitness: all gates pass
```

The metrics the task moves, from that table: `comment_ratio 0.354` (base 0.363, threshold ≤ 0.38),
`line_citations 155` (base 251, gate no_increase), `citations_bad 0`, `symbols_bad 2` — both still
outside the eight files (`src/cli/inspect.zig:134 dual_hidden_size`,
`src/model/testing.zig:248 ple_n_head`) — `tests 538`, `assert_density 2.0923566878980893`,
`vacuous_asserts 0`, `fn_lines_max 66`, `line_length_max 100`, `usize_count 0`, `history_refs 0`,
`loc 28351`, `golden_regen_ok 1`, `inspect_real_ok 1`. No gate fails.

Mutation pass against the task base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation-r2" 3307e141dde47ef5c24c6d4781304b1d96181db1
### Mutation: 27 of 27 mutants killed (lines changed since `3307e141dde4`)

4 did not compile and count for nothing; 100 s.

No mutant survived.
mutate exit 0
```

No survivor, so nothing to kill and no entry appended to `tests/equivalent_mutants.jsonl`. As the
round-1 evaluation notes, a comment-only diff gives the operators almost nothing to plant: the 27
are code lines adjacent to changed comments. The order/state plants that do bite are the four the
evaluator hand-planted last round (rms_norm multiply order, matvec f64 product order, ple_rows
modulo/offset order, ple_rows predecessor index), and all four were killed there.

## Concerns

- The blocked item quoted a sentence that exists nowhere in the tree, and its `src/ops.zig:5-7`
  line range lands on a blank line and two `@import`s. The measurement under it was right and I
  acted on that, but if the same text reappears in a later round's feedback it is worth checking it
  against the tree before anything is edited from it.
- `src/model/weights_test.zig:813` still cites `src/ops/ple_rows.zig:27`, which this sweep moved.
  `fitness/citations.sh` cannot see it (the line exists), so only a follow-up task fixes it.
- The `mutation_score`/`mutation_runs`/`no-surviving-mutants` rows in the round's own
  `fitness/run.sh` print `-` when `FITNESS_MUTATION_BASE` is unset; the pass above is the one that
  ran, and the round re-runs it with every mutant.
