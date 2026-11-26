# T-094 round 1 — implementer report

## Summary

The plan's three appendices were already in the tree (orchestrator commit `e44d271`), and each one
is byte-for-byte what its fence dictates: extracting the three ```diff fences from `plan.md` and
reverse-applying them against the current tree checks out with no conflict, and their lengths are
the 689 / 393 / 420 lines §3 names.

```
$ awk '/^```diff$/{n++;inb=1;next} /^```$/{inb=0} inb{print > ("$TMPDIR/app" n ".patch")}' factory/runs/T-094/20261126T035058Z/plan.md && wc -l "$TMPDIR"/app*.patch
689 /home/erik/.local/state/factory/tmp/implementer-20261126T043926Z/app1.patch
 393 /home/erik/.local/state/factory/tmp/implementer-20261126T043926Z/app2.patch
 420 /home/erik/.local/state/factory/tmp/implementer-20261126T043926Z/app3.patch
1502 total
$ for p in app1 app2 app3; do git apply -R --check "$TMPDIR/$p.patch"; echo "$p exit=$?"; done
app1 exit=0
app2 exit=0
app3 exit=0
```

(`git apply -R --check` prints nothing when the patch reverses cleanly, so each of the three fences
is present in the tree exactly as written.)

So this round's work was verification plus one small repair. The repair: §4.3's rule "Inert casts
are **deleted**, not kept" is applied by the appendices in `dense_attn_test.zig` (5 sites) and
`gdn_step_test.zig` (3 sites) but not in `hc_mix_test.zig`, where four more sites read
`@as(u32, @intCast(x))` with `x` already `u32` after the change. I deleted those four (§1 Deviation
1) and left the fifth, whose operand is `u64` now and needs the cast.

`usize_count` is 0 — the task's first acceptance branch, no std-forced survivor:

```
$ grep -rn '\busize\b' tests/ src/ build.zig bench/ 2>/dev/null | wc -l
0
$ for f in dense_attn_test gdn_step_test hc_mix_test; do b=$(git show d03f1f76:tests/golden/$f.zig | grep -oE '\busize\b' | wc -l); a=$(grep -oE '\busize\b' tests/golden/$f.zig | wc -l); echo "$f $b -> $a"; done
dense_attn_test 85 -> 0
gdn_step_test 44 -> 0
hc_mix_test 54 -> 0
```

Test count is unchanged, and the suite passes at the same count as the task base. Measured in a copy
of the worktree at `$TMPDIR/basetree` whose three golden files are the `d03f1f76` copies, and in the
worktree, each with a cold `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` (a warm cache reports the
cached run steps instead):

```
base tree:  Build Summary: 27/27 steps succeeded; 549/549 tests passed
this tree:  Build Summary: 27/27 steps succeeded; 549/549 tests passed
```

The analyzer's declaration count is `tests | 439`, equal to the `previous` column the fitness table
prints, and `zig build fuzz` still holds 6 fuzz tests (`fuzz_tests | 6`, `fuzz_ok | 1`).

Golden data did not move: `git diff --stat -- 'tests/golden/*.bin' 'tests/golden/gen'` prints
nothing, and the checksum/ulp expectations the three files hold (`file_checksum
1_611_768_748_236_928_866`, the per-case aux/output checksums, `readme_worst_ulp = 3984`,
`mirrored_worst_index 4_416`, `shifted_gate_worst_index 1_921`, `padded_worst_index 6_010`,
`padded_differing_values 5_127`) all still pass, because no numeric literal in the diff changed —
each `+`/`-` pair differs only in a type annotation, a cast, or a loop-capture rename.

## Files changed

`git diff --numstat d03f1f76038ed4d8767f5d76c0ad7fd79bbd1a57 -- tests/` and `wc -l` at report time:

| path | numstat | `wc -l` | plan §3 numstat | plan §3 `wc -l` |
|---|---|---|---|---|
| `tests/golden/dense_attn_test.zig` | +152 −128 | 1021 | +152 −128 | 1021 |
| `tests/golden/gdn_step_test.zig` | +91 −69 | 703 | +91 −69 | 703 |
| `tests/golden/hc_mix_test.zig` | +95 −77 | 827 | +91 −73 | 827 |

```
$ git status --porcelain
 M tests/golden/hc_mix_test.zig
```

Everything else in the tree is the orchestrator's commit. My only edits are `hc_mix_test.zig:357`,
`:358`, `:359` and `:538`, each of the form:

```zig
-        try expectEqual(@as(u32, @intCast(aux_elements)), found.aux_count);
+        try expectEqual(aux_elements, found.aux_count);
```

No file outside the three of §3 changed; no `test` declaration, assertion, comment number or expected
value changed; `tests/equivalent_mutants.jsonl` was not created or edited.

## Deviations from the plan

1. **Four inert `@as(u32, @intCast(…))` in `hc_mix_test.zig` deleted (§4.3's own rule, miscounted
   site list).** §4.3 says "Inert casts are **deleted**, not kept: 8 sites read
   `@as(u32, @intCast(x))` where `x` is already a `u32` constant after the change (5 in
   `dense_attn_test.zig`, 3 in `gdn_step_test.zig`)". Measured at the task base the pattern exists at
   13 sites, not 8, and Appendix C leaves 5 of them:

   ```
   $ for f in dense_attn_test gdn_step_test hc_mix_test; do printf '%s %s\n' "$f" "$(git show d03f1f76:tests/golden/$f.zig | grep -c '@as(u32, @intCast(')"; done
   dense_attn_test 5
   gdn_step_test 3
   hc_mix_test 5
   ```

   Four of `hc_mix_test.zig`'s five take an operand that is `u32` after the change —
   `expect_case.input_elements`, `aux_elements`, `expect_case.output_elements` (`Case` fields and a
   container constant, both `u32` in Appendix C) at `:357`, `:358`, `:359`, and
   `head_output_elements` at `:538` — so `@intCast` there is an identity cast and `@as` only
   supplies its destination type. I deleted all four, exactly as Appendix A/B delete dense's and
   gdn's, and asserted nothing new. The fifth, `hc_mix_test.zig:594`, reads
   `@as(u32, @intCast((file_bytes - 32) / 4))`; `file_bytes` became `u64` in Appendix C, so that
   operand is a `u64` the narrowing needs and the line stays:

   ```
   $ grep -rn '@as(u32, @intCast(' tests/golden/hc_mix_test.zig
   594:    try expectEqual(@as(u32, @intCast((file_bytes - 32) / 4)), finite);
   ```

   The cost is 4 lines of §3's predicted diff (`+95 −77` against `+91 −73`), all four inside `test`
   blocks, so the mutation pass plants nothing on them: the pass after the edit prints the same
   17 generated / 4 planted / 4 killed / 13 did not compile as before it.
2. **§6 step 6's expected build line does not match what the command prints** — I changed nothing
   about it. The step predicts `27/27 steps succeeded; 53/53 tests passed`. The command prints
   `27/27 steps succeeded; 549/549 tests passed` on a cold cache and
   `27/27 steps succeeded; 27/27 tests passed` when the run steps are cached, and the `53/53` form
   appears in neither tree (the task base prints `549/549` too). `53` is nowhere in the output;
   `tests` is 439 for both trees, so §7 item 1 and the acceptance hold under the number the
   command really prints.
3. **§4.3's per-file `@intCast` counts are off** — I changed nothing except hc's four. Measured with
   `grep -o '@intCast' | wc -l`, base → after this round:
   `dense_attn_test 12 -> 47` (plan: 46), `gdn_step_test 3 -> 26` (plan: 26, matches),
   `hc_mix_test 10 -> 27` (plan: 30; Appendix C alone yields 31, and my four deletions take it to
   27). No `@intCast` wraps a value that a `u32` constant already supplies — the grep
   `@intCast\((\**[a-z_]+)\)` filtered of loop captures prints only the two hc lines this round
   deleted.
4. **§8's predicted `assert_density` prints a different last digit** than the plan's table and
   prediction (`2.080971659919029`): both this tree and the `previous` column from history (the task
   base) print `2.080971659919028`. Unchanged either way, and the gate is `>= 2`.

## Feedback addressed

Round 1 — no prior feedback file.

## Fitness

Every gate passes. `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"` (run after the last
edit) exits 0 and prints `### Fitness: all gates pass`. Rows that matter here, verbatim:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.080971659919028 | >= 2 | 2.080971659919028 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 439 | no_decrease - | 439 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 183 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 887 | track - | 824 | no | pass |
| size | loc | 23334 | track - | 23270 | no | pass |
```

`.metrics` of that run: `usize_count 0`, `tests 439`, `loc 23334`, `asserts 536`, `functions 322`,
`density_functions 247`, `fn_lines_max 65`, `line_length_max 100`, `vacuous_asserts 0`,
`fuzz_tests 6`, `fuzz_ok 1`, `inspect_real_ok 1`, `allocation_sites 3`, `history_refs 0`. Every
prediction in §8's block matches except `assert_density`'s last digit (Deviation 4). The three
mutation rows print `-` in that table because I ran `run.sh` without `FITNESS_MUTATION_BASE` as my
prompt's command says — those gates did not run there; the mutation evidence is the separate
`mutate.sh` pass below.

§6 step checks, at report time:

- step 4: `grep -rn '\busize\b' tests/ src/ build.zig bench/ 2>/dev/null | wc -l` → `0`.
- step 5: `zig fmt --check src build.zig tests/golden/{dense_attn,gdn_step,hc_mix}_test.zig` → exit
  0, no output; `awk 'length>100 {print FILENAME":"FNR": "length}' tests/golden/*.zig` → no output.
- step 8: `git diff --stat -- 'tests/golden/*.bin' 'tests/golden/gen'` → empty;
  `git status --porcelain` → the one modified file of §3.

Mutation pass (the prompt's command, task base `d03f1f76…`):

```
### Mutation: 4 of 4 mutants killed (lines changed since `d03f1f76038e`)

13 did not compile and count for nothing; 9 s.

No mutant survived.
```

`mutation2.json`: `mutants_generated 17`, `mutants_planted 4`, `mutants_killed 4`,
`mutants_survived 0`, `mutants_invalid 13`, `mutants_equivalent 0`, `survivors []` — as §7 item 3
predicts. Nothing is claimed in `tests/equivalent_mutants.jsonl`; there is no survivor.

## Concerns

- The 13 `mutants_invalid` are the container-scope constants whose width the change touched: a
  mutant there breaks the files' own `comptime` layout blocks (`assert(hc_mix_bin.len == file_bytes)`,
  `assert(case_bytes * cases.len == gdn_step_bin.len)`, `assert(mix_case_bytes == 268_852)`), which
  is the anchor §7 item 3 names. It means the mutation pass proves those constants only through
  compilation, not through a test that fails at runtime.
- `line_length_max` is 100 — a limit the base already sat at, and the gate is `<= 100`. Any later
  edit to these three files has no headroom.
- Plan §5 calls `tests/golden/conv1d_test.zig` the `usize`-free template; that file was not touched,
  and no file outside §3's three holds a `usize`, so the metric cannot rise from the untouched
  harnesses either.
