# T-079 round 1 — implementer

## Summary

Implemented the mRoPE reference op exactly as the plan's Appendices dictate: `src/ops/rope.zig`
(`Parameters`, `mrope`, `rotate_pair`, unit tests) is **byte-identical to Appendix A** — checked by
extracting the fenced block and diffing — and `tests/golden/rope_test.zig` is **byte-identical to
Appendix B**, written from `sed -n '652,903p' plan.md`. Appendix C's `build.zig` hunk went in with
`git apply --include=build.zig`; its `src/ops.zig` hunk was applied by hand in §6 step 2's order.

```
$ sed -n '357,646p' $P > "$TMPDIR/appendix_a.zig" && diff "$TMPDIR/appendix_a.zig" src/ops/rope.zig && echo "A identical"
A identical
$ wc -l src/ops/rope.zig tests/golden/rope_test.zig
  410 src/ops/rope.zig
  252 tests/golden/rope_test.zig
```

`src/ops/rope.zig` is 410 lines, not Appendix A's 290: after the first mutation pass planted 51
mutants and left 8 survivors, I added three tests (120 lines, below Appendix A's last test) to kill
the six that an input can kill. No line of Appendix A was changed, moved or deleted.

The golden comparison is measured, not assumed: `tests/golden/rope_test.zig` asserts per case
`differing_elements` 64 then 6, `worst_ulp` 128 then 2, `worst_index` 20 504 then 1 330, the moved
pair mask `3, 18, 24`, `walked == 2`, and `mrope_ulp_max == worst_of_both`; `zig build test` is
green, so the op's bytes against `tests/golden/ops/mrope.bin` give those numbers. No golden file,
generator or README changed.

## Files changed

```
$ git status --porcelain
 M build.zig
 M src/ops.zig
 M tests/equivalent_mutants.jsonl
?? src/ops/rope.zig
?? tests/golden/rope_test.zig
$ git diff --numstat
15	0	build.zig
4	0	src/ops.zig
2	0	tests/equivalent_mutants.jsonl
```

- `src/ops/rope.zig` — new, 410 lines: Appendix A verbatim (290) plus three tests added for the
  mutation survivors: `the cycle of the interleave counts the fourth section's pairs too`,
  `a section's run of places ends at three per claimed pair, not one place later`,
  `an attention factor other than 1 scales the cosine and the sine of every pair`.
- `tests/golden/rope_test.zig` — new, 252 lines, Appendix B verbatim: §7.5, §7.6, §7.7.
- `src/ops.zig` — `+4`: `rope_module` import, `mrope` and `MropeParameters` re-exports,
  `_ = @import("ops/rope.zig");` in the area's test block.
- `build.zig` — `+15`: the `rope_tests` module rooted at `tests/golden/rope_test.zig`, importing
  `ops` and mapping `quant` to `ops_module`, between `router_tests` and `conv1d_tests`.
- `tests/equivalent_mutants.jsonl` — `+2` claims, the two boundary mutants argued equivalent below.

All seven tests §7 names are present under §7's own names: §7.1–§7.4 in `src/ops/rope.zig`
(`grep -c '^test '` there prints 7, four of them §7's), §7.5–§7.7 in `tests/golden/rope_test.zig`
(3).

## Deviations from the plan

1. **Three tests beyond §7's seven, and the only change to Appendix A's file.** The plan's §8
   predicted the cap and `mscale` comparisons were reached; the first pass of the prompt's mutation
   command said otherwise — 8 survivors, `43 of 51 mutants killed`:

   ```
   - `src/ops/rope.zig:68` arithmetic: `@as(u64, params.sections[2]) + @as(u64, params.sections[3]);` → `... - ...;`
   - `src/ops/rope.zig:101/103/105` boundary: `sector < 3 * claims[k]` → `sector <= 3 * claims[k]`
   - `src/ops/rope.zig:110/111` arithmetic: `@cos(angle) * mscale` → `/ mscale`;  `:110/:111` operand: `@cos(angle) * mscale` → `@cos(angle)` (and the `@sin` pair)
   ```

   Every fixture in §7 has `sections[3] == 0` (so `+ sections[3]` and `- sections[3]` agree) and
   `attn_factor == 1.0` (so `* mscale`, `/ mscale` and no multiply agree). The three added tests
   put the other side of both bounds on the table: `sections .{1, 0, 1, 1}` (cycle of three places,
   not two), `sections .{1, 1, 1, 1}` with `n_rot` 12 (a pair at `sector == 3 * sections[0]`), and
   `attn_factor = 2.0` with the literals `2.0, 10.0, 8.0, 16.0` for the input's `1, 5, 4, 8`. That
   is why `tests` is 345 where §6 step 7 predicted a rise of 7 to 342, and `loc` is 18352 where the
   §8 block predicts 18232. Both metrics still pass their gate; §8's other predicted fields match
   the measured table exactly (`files` 46, `functions` 257, `fn_lines_max` 65, `line_length_max`
   100, `asserts` 412, `assert_density` 2.02, `vacuous_asserts` 0, `usize_count` 0, `todo_count` 0,
   `history_refs` 0, `layer_violations` 0, `unreferenced_files` 0, `unregistered_files` 0).
2. **`tests/equivalent_mutants.jsonl` is a fifth changed file**, though §3 says "No other file
   changes." Two of the eight survivors are provably equivalent and the contract requires a claim
   rather than a test; the claims and their argument are under `## Fitness`.
3. **Appendix C applied in two pieces.** `git apply` of the whole 49-line hunk fails
   (`patch failed: src/ops.zig:23`) once §6 step 2 has been done first, so the `build.zig` hunk went
   through `git apply --include=build.zig` and the `src/ops.zig` lines were made by hand. The
   numstat the plan predicts is what the tree prints: `15	0	build.zig`, `4	0	src/ops.zig`.

Nothing else: no golden file, `tests/golden/gen/*`, `tests/golden/ops/README.md`,
`tests/golden/mrope_test.zig`, `tests/golden/sample.zig`, `tests/golden/compare.zig`, `docs/`,
`fitness/` or `BACKLOG.md` edit; nothing under `src/model/`, `src/cli/` or `src/main.zig` calls
`mrope`.

## Feedback addressed

Round 1: no feedback file was given.

## Fitness

`zig fmt --check src tests build.zig` prints nothing, exit 0. `zig build` exit 0. `zig build test`
exit 0 — read the code, not the `expected 1, found 2` / `usage:` block, which
`src/gguf/fuzz.zig:1514` writes to stderr at the task base too:

```
$ zig build test --summary all 2>&1 | grep -E 'steps'
Build Summary: 23/23 steps succeeded
$ zig build; echo $?
0
$ timeout 600 zig build test >/dev/null 2>&1; echo $?
0
```

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fit2"` — `### Fitness: all gates pass`, every gate
`pass`, no metric at its threshold edge except `line_length_max` 100 (`<= 100`, already 100 at the
base) and `assert_density` 2.02 (`>= 2`):

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 56 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02 | >= 2 | 2.0155440414507773 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 345 | no_decrease - | 335 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 901 | track - | 843 | no | pass |
| mutation-score | mutation_score | - | track - | - | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| size | loc | 18352 | track - | 17684 | no | pass |

Mutation, run three times with the prompt's command and the task base
`0be18f0b21aba0e5ad676d3d90d5fc0c3aad84d3` — never over the whole tree. Pass 1: `43 of 51`, 8
survivors. Pass 2 (after the three tests): 6 killed, only the two `<=` cap mutants left. Pass 3,
with the two claims in `tests/equivalent_mutants.jsonl`:

```
### Mutation: 49 of 51 mutants killed (lines changed since `0be18f0b21ab`)

4 did not compile and count for nothing; 87 s.

No mutant survived.

$ jq '{mutants_planted, mutants_killed, mutants_survived, mutants_equivalent, mutants_invalid, mutation_score}' "$TMPDIR/mutation3.json"
{ "mutants_planted": 51, "mutants_killed": 49, "mutants_survived": 0,
  "mutants_equivalent": 2, "mutants_invalid": 4, "mutation_score": 1 }
```

The two claims (full reasons in `tests/equivalent_mutants.jsonl`, both `boundary` on
`src/ops/rope.zig:101` and `:103`, `sector < 3 * claims[1]` → `<=` and `sector < 3 * claims[2]` →
`<=`): each arm is entered only when `sector % 3 == 1` / `== 2`, and the bound `3 * claims[k]` is a
multiple of 3, so the two sides are never equal and the two readings answer alike for every `sector`
in the cycle `[0, pairs)` and every `claims[k]`. Measured in `$TMPDIR/proof` over all
`(sector, claim)` pairs below 100 000 for each of the three arms — paste of the program's output:

```
guard `sector % 3 == 0`: 33334 of 100000000 (sector, claim) pairs tell `<` from `<=`
guard `sector % 3 == 1`: 0 of 100000000 (sector, claim) pairs tell `<` from `<=`
guard `sector % 3 == 2`: 0 of 100000000 (sector, claim) pairs tell `<` from `<=`
```

The `sector % 3 == 0` arm of line 105 is the one with 33 334 reachable points, and the new
`.{1, 1, 1, 1}` test puts a pair exactly at `sector == 3 * sections[0]` and kills it. The claims also name the input that pins each strict cap
— `.{1, 0, 1, 1}` at `sector == 1` with `claims[1]` 0, and `.{1, 1, 1, 0}` at `sector == 2` with
`claims[2]` 1 — so a dropped conjunct fails a test; only the `<=` weakening is unreachable.

## Concerns

- **The two claims are the whole risk of this round.** They are arithmetic facts about residues, and
  the sweep above is the input side of that argument, but the evaluator may still prefer a test;
  there is no input that can be written for them.
- **The ULP bound is 128, not the task's "three sines of ulp".** §7.5's name keeps the task's
  phrase while `mrope_ulp_max == 128` is what the code asserts, pinned at exactly the measured worst
  of both cases (`mrope_ulp_max == worst_of_both`) and separated from 129 by §7.7's `within_ulp_bound`
  pair. If a later task reorders the arithmetic, that equality is the line to change.
- **`Parameters.beta_fast`, `.beta_slow` and `.n_ctx_orig` are carried but not read.** They feed only
  `ggml_rope_yarn_corr_dims`, which §9 puts out of scope; the op asserts `ext_factor == 0.0` instead
  of returning an error, so a caller that sets it gets a panic, not `error.UnsupportedRope`. That is
  the plan's design (§4), and the later model-area caller is where the refusal should become an
  error.
- **`@memcpy` of the whole operand then rotating 64 of every 256 dimensions** is ggml's shape and the
  copy is pinned by §7.4's `384` of 512, but it is a full operand copy per call. One token per call
  per §2, so no cost was measured; the scalar loop is ~128 f32 per head.
- No caller exists yet, so `mrope`'s asserts are the only thing between a wrong `Parameters` and
  wrong numbers; nothing in `src/model/` builds one yet, which is §9's boundary.
