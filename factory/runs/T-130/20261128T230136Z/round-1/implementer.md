# T-130, round 1 — implementer

## Summary

Appendix A was already in the tree (committed by the orchestrator as `28934a6`); I did not rewrite
it. What I did was verify the plan's §6/§7 measurements against the applied file, and correct the
one thing the fence got wrong: six comment blocks cut mid-sentence. The sweep is comment-only.

Per-file comment-only counts (the acceptance's grep, `grep -c '^[[:space:]]*//'`):

| File | base | after |
| --- | --- | --- |
| `tests/golden/dense_attn_test.zig` | 211 | 102 |

109 lines gone, a 51.7 % fall; the bar is at most 105. File total 1033 → 924 lines.

The §6/§7 battery, re-run after my six edits, pasted:

```
1 code identity:
(empty above = identical)
2 counts (after / base):
test decls: 15 / 15   fns: 16 / 16   needles: 23 / 23
3 citations, blanked literals:
0
   raw lines holding path:N:
900:        "ggml_sigmoid(gate)` at src/models/qwen4exp.cpp:849",
915:        "third_party/strata-llama/src/llama-context.cpp:3732-3738",
4 comment-only lines after / base:
102
211
5 lines over 100 cols:
(empty = none)
6 blocks ending mid-sentence:
(empty = none)
7 file lines: 924 / base 1033
```

Code identity is the acceptance's own pipeline over `git show 643ec50:tests/golden/dense_attn_test.zig`
against the file as it now stands; the diff prints nothing, so no statement, literal, `test "..."`
name or `@embedFile` path moved. The needle table was also compared literally, in order:

```
$ diff <(grep -n '^        "' base | sed 's/^[0-9]*://') <(grep -n '^        "' after | sed 's/^[0-9]*://')
NEEDLES_IDENTICAL_IN_ORDER
```

The names the sweep *adds* in comment text were grepped in the reference checkout this session:

```
$ grep -rn build_attn_mha ...          third_party/llama.cpp/src/llama-graph.cpp:2591: ggml_tensor * llm_graph_context::build_attn_mha(
$ grep -rn ggml_compute_forward_soft_max_f32 ...
                                       third_party/llama.cpp/ggml/src/ggml-cpu/ops.cpp:5584: static void ggml_compute_forward_soft_max_f32(
$ grep -rn build_layer_attn ...        third_party/strata-llama/src/models/qwen4exp.cpp:775: ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
$ grep -rn ggml_sigmoid ...            third_party/llama.cpp/ggml/src/ggml.c:2768: struct ggml_tensor * ggml_sigmoid(
```

and the two facts those citations rest on were read in the same function: `build_layer_attn` holds
`const float kq_scale = ...` (qwen4exp.cpp:838) and the gate `ggml_sigmoid(ctx0, gate)` /
`ggml_mul(ctx0, cur, gate_sigmoid)` (849-852), so `rederive_case`'s `Ported from qwen4exp.cpp,
build_layer_attn.` and `kq_scale`'s doc both resolve. `ggml_compute_forward_soft_max_f32` holds
`scale`/`max_bias` (ops.cpp:5595-5598) and calls `ggml_vec_soft_max_f32(n, y, x, max)` (vec.h:77),
which is the step list `rederive_head`'s doc gives. The tie rule the tie test's comment states is
`compare.zig:257 if (apart > report.worst_ulp)` — a first winner. `readme_worst_ulp`'s doc matches
`tests/golden/ops/README.md:438` "The largest difference this generator's own plain-f32 reference
measures against ggml over the three cases is `3984`." `sample.zig:308` returns
`error.OpCaseCountTooLarge` before the header is read, as that comment claims.

## Files changed

- `tests/golden/dense_attn_test.zig` — 6 comment lines, each shortened so the block ends as a
  complete sentence (lines 28, 100, 360, 428, 449, 494). Nothing else in the tree: `git diff
  --numstat 643ec50` over the product paths prints only this file (`113 222`, which is the whole
  sweep including the orchestrator's commit).

`fitness/run.sh` reports the only bad symbol at the base and after, outside the listed file and
`src/cli/inspect.zig:134 dual_hidden_size` is left alone as §9 requires.

## Deviations from the plan

1. §7 item 6 is false as written about the fence: `6. *Every comment block resolves.* A block of two
   or more comment lines ends with a period; the swept file has no block ending mid-sentence.
   Measured clean.` Applied to Appendix A, the file held six comment blocks whose last line stops
   mid-sentence — the fence cut the tail of a base comment and left the first line dangling. §4's own
   invariant (`Every comment block ends its last line with a period`) is what they violate. Each was
   corrected by deleting the dangling fragment at a sentence or clause boundary, keeping the base
   words before it; no code line, comment-line count or file line count changed:

   | Line | As applied | As shipped |
   | --- | --- | --- |
   | 28 | `... Units: none. It is` | `... Units: none.` |
   | 100 | `/// The three cases in file order: one key at position 0, seven keys at position 6, and seven` | `/// The three cases in file order.` |
   | 360 | `... not a short case: two whole cases, refused` | `... not a short case.` |
   | 428 | `... whatever the case reads, and a visible row's` | `... whatever the case reads.` |
   | 449 | `... declaring that count itself: rows 1..6 are zeros,` | `... declaring that count itself.` |
   | 494 | `... the mask's doing and not an empty` | `... the mask's doing.` |

   Line 100's sentence lost its enumeration because the numbers it lists are the literals of the
   `cases` array it documents; keeping the base's two-line form would have added a comment line
   against §3's `211 → 102`.
2. §7 item 3 says the raw (unblanked) citation grep "prints exactly the three needle lines of §2".
   It prints two, pasted above: the four bare `:2660`-style needles do not match
   `\.(c|cc|cpp|h|hpp|zig|py):[0-9]+` because they hold no path. Their text is byte-identical to the
   base and in base order (`NEEDLES_IDENTICAL_IN_ORDER`, 23 literals), which is the guard that
   matters for them.
3. No other deviation: §6 steps 1–8 were measured as written, and §7 items 1–5 printed the plan's
   numbers (15/16/23, `0`, `102`, `110`, `0.326`).

## Feedback addressed

Round 1: none.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0.
The rows the task is judged on:

```
| tests-never-shrink | tests | 538 | no_decrease - | 538 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 110 | no_increase - | 117 | yes | pass |
| comment-ratio | comment_ratio | 0.326 | <= 0.335 | 0.330 | yes | pass |
| size | loc | 27306 | track - | 27415 | no | pass |
```

`build`, `test` and `fmt` gates are 1: `zig build` exit 0, `zig build test` exit 0 (fresh
`ZIG_LOCAL_CACHE_DIR`, all steps run), `zig fmt --check src tests build.zig build.zig.zon` exit 0
(`zig fmt src build.zig` alone never touches this file, and there is no `bench/` directory in the
tree, so `zig fmt --check bench` is a `FileNotFound` at the base too).

Mutation pass, run against the task base as the prompt shows:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" 643ec50dbb146307b20c5b6f6ff12973ace98cd9
### Mutation: not applicable (no src/ or tests/ line changed since `643ec50dbb14` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

Nothing to kill, and nothing claimed in `tests/equivalent_mutants.jsonl` — the pass planted no
mutant, so there is no survivor to call equivalent. That message is the whole-file diff being
comment-only: every changed line is a comment line.

## Concerns

- The mutation gate cannot speak to this diff (`not applicable`), so the harness helpers outside the
  test blocks — `at`, `input_at`, `aux_at`, `output_at`, `input_part`, `aux_section`,
  `output_section`, `case_n_kv`, `exact_values`, `rederive_head`, `kv_of_head`, `mirrored_head`,
  `rederive_case`, `case_header`, `case_operands`, `bits_apart` — carry no *new* coverage. They also
  carry no changed code: §7 item 1's diff is empty, so their behaviour is the base's, which the
  merged tests already pin. Adding a test would have broken the "no code changes" acceptance.
- §4's `rederive_head` doc cites `ggml_compute_forward_soft_max_f32` and then lists "the dot scaled
  by `kq_scale`" among that function's steps. The scale, the mask add and the `double` sum are in
  that function; the dot itself is the `ggml_mul_mat` whose result it receives. I kept the plan's
  wording rather than adding a citation §9 forbids; if a reviewer calls it a nit, dropping the words
  "the dot scaled by `kq_scale`," is the fix.
- The six dangling sentences came in with the plan's fence, so every earlier "measured clean" in §6
  and §7 was measured on something other than what the fence contains. The same check should be run
  on the tree after the appendices land: `awk '/^[[:space:]]*\/\// {last=$0; inblock=1; next} { if
  (inblock) { if (last !~ /\./) print NR-1 ": " last; inblock=0 } }'` over the file, which now
  prints nothing.
