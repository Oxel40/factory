# T-092 round 1 — implementer

## Summary

The plan's code arrived in `HEAD` (`53e47fb T-092: the plan's code, applied by the orchestrator`),
so this round did the rest of §6 and corrected the four places where Appendix A/B dictated a fact
the tree contradicts. Work done, in order:

1. `bash tests/golden/gen/run.sh` in the worktree (exit 0, 24 s): every `.bin` reproduced byte for
   byte and `tests/golden/ops/README.md` not modified.
2. `zig build`, `zig build test`, `zig build fuzz`, `zig fmt --check` — all clean.
3. Prose corrections in `tests/golden/ops_table.zig` and `tests/golden/ops_test.zig` (see
   Deviations): three plan-dictated claims that are false in this tree, and one line that pinned
   nothing.
4. §6 step 7's acceptance greps, re-measured after the last edit.
5. §6 step 8's acceptance probe, re-run in `$TMPDIR/probe2` against the final tree.
6. `mutate.sh` with the task base, plus nine hand-plants in a `$TMPDIR/mut` copy for the lines the
   tool refuses to touch (declarations, test blocks, the `run.sh` total).

`git diff --numstat HEAD` — the whole of this round's change:

```
19	13	tests/golden/ops_table.zig
10	9	tests/golden/ops_test.zig
```

Acceptance, each command run in the worktree at report time.

Every `.bin` byte for byte (`sha256sum tests/golden/ops/*.bin` before and after
`bash tests/golden/gen/run.sh`):

```
f7fd2ca1d77fd4e35794492a952ec9e93f748fdf5bd8036893246381a6c58120  tests/golden/ops/conv1d.bin
5362331961edba3df24e358defe9482712dd5c9f13c1a6a60d429936b13a426a  tests/golden/ops/dense_attn.bin
5902e9b1609ec55b64b84f7222677e327284b058063a60c150fbd88aa30630ad  tests/golden/ops/gdn_step.bin
9b80d3e42637bb3ac4d5eecf34489add5032b0e3a79845249cfff8f188a8ba24  tests/golden/ops/hc_mix.bin
2cf772dcf1a6dec0f42eba8439550cfa746ad2d71e95298a84295686e2a13a98  tests/golden/ops/matvec.bin
3764af5bb948e21e8b3a023ff3780577bb452bce75f0ffea15daac424d517c52  tests/golden/ops/mrope.bin
61c52a2856e2ed7c2e421266c72a561b68977cc4780d0942014aa1812283d260  tests/golden/ops/rms_norm.bin
1ada6839d80edf73c59572aac03c50712c423cad4a5c14fadd62c9800c11413f  tests/golden/ops/router.bin
8864179e6c102499db996e6616e279813122237b2cef9b13d1ae78d91487bdc8  tests/golden/ops/swiglu.bin
GEN_EXIT=0
SHA256_IDENTICAL
```

and after that run `git status --porcelain tests/golden/` prints only the two `.zig` files this
round edited — the README differs from `HEAD` only by the total sentence the orchestrator's
`run.sh` change generated, and not by anything this round did:

```
 M tests/golden/ops_table.zig
 M tests/golden/ops_test.zig
```

One owner for the total (`grep -rn '2 837 244\|2_837_244' tests/`):

```
tests/golden/ops_table.zig:131:    try expectEqual(@as(u64, 2_837_244), total_bytes);
```

`grep -rn '2837244' tests/` -> two lines, the table's own test sentence and the generated
document, as §6 step 7 predicts:

```
tests/golden/ops_table.zig:133:        "The 9 .bin files this run writes cost 2837244 bytes in all.",
tests/golden/ops/README.md:581:The 9 .bin files this run writes cost 2837244 bytes in all.
```

No generator prints a total any more (`grep -rn "bytes in all\|2 837 244\|2837244" tests/golden/gen/`):

```
tests/golden/gen/run.sh:233:printf '\nThe %d .bin files this run writes cost %d bytes in all.\n' "${#ops_gen[@]}" "$bin_bytes" \
```

The probe of §6 step 8, in `$TMPDIR/probe2` (a copy; nothing of it is in the worktree): one row
`.{ .file = "rms_extra.bin", .op_id = null, .file_bytes = 30_737 }` added to `entries`, a
`rms_extra.bin` beside the others, and the name added to `run.sh`'s sum list so the generated
document counts ten files. `grep -rn rms_extra` through that tree, excluding `.git`, the caches and
the run journals, lands in two hand-written places:

```
tests/golden/ops_table.zig:51:        .{ .file = "rms_extra.bin", .op_id = null, .file_bytes = 30_737 },
tests/golden/gen/run.sh:230:for op in "${ops_gen[@]}" rms_extra; do
```

with `git status --porcelain tests/` adding only the generated ones:

```
 M tests/golden/gen/run.sh
 M tests/golden/ops/README.md
 M tests/golden/ops_table.zig
?? tests/golden/ops/rms_extra.bin
```

`diff` of the probe's `ops_test.zig`, `sample.zig` and `rms_norm_test.zig` against this worktree
prints nothing for each (`ops_test.zig: probe adds nothing`, `sample.zig: probe adds nothing`,
`rms_norm_test.zig: probe adds nothing`), so no test file outside the table itself needs an edit.
`zig build test` in the probe fails in two tests and names the edits a real new op makes:

```
       expected 2837244, found 2867981
error: 'ops_table.test.the table holds each file once, at its own length and case kind, and sums them' failed:
error: 'ops_test.test.the README names the tensors, the metadata and the ggml build the run recorded' failed:
```

The first is this file's own pin of the sum (line 131; the pinned sentence a few lines below
compares the typed 9-file sentence with the table's `total_sentence`, which the row changes to 10 —
the expect at line 131 stops the test before it reaches line 132). The second is
`ops_test.zig:553` `try std.testing.expect(std.mem.indexOf(u8, ops_readme, item.file) != null);`:
the probe's fake file has no generator, so the generated README has no section naming it, which is
exactly what putting the name in `ops_gen` with a `.c` generator supplies. `build.zig` needs no row
for it: `build.zig:77-90` keys `golden_modules` on a test file, not on an op.

Test count: `tests 439`, previous `438` (`tests-never-shrink: pass`).

## Files changed

- `tests/golden/ops_table.zig` (19 insertions, 13 deletions; now 149 lines). Module doc: what a new
  op touches, what moves with a row, and which four rows are embedded a second time and why.
  `op_id_absent`'s doc: the sentinel's relation to the reader that refuses an unknown kind. The
  comment above the table's own test: how many readers ask for each kind and for each file's bytes.
- `tests/golden/ops_test.zig` (10 insertions, 9 deletions; now 590 lines). Module doc: which bytes
  the `++` concatenation actually uses. `op_file_bytes_max`'s doc: where the limit is applied. The
  byte-budget test: the limit is applied to `ops_table.total_bytes` instead of a second local sum of
  the same rows.

No other file changed. `build.zig`, `build.zig.zon`, `src/`, `bench/` and every `.bin` are
untouched; `tests/golden/ops/README.md` is byte-identical to `HEAD`.

## Deviations from the plan

1. **A plan-dictated citation to a symbol the tree does not hold.** Appendix A dictated, for
   `op_id_absent`: *"the kinds run up from 0, and `sample.OpCase.max_op_id`, the largest kind the
   case reader accepts at all, is far below it."* `grep -rn max_op_id src/ tests/` prints nothing —
   no such constant exists. Replaced with what the code does, verified at `sample.zig:344-353`
   (`pub fn read_op_case(bytes: []const u8, expected: u32) !OpCaseProgress`, and
   `if (op_id != expected) return error.UnknownOp;`): the sentinel is above every kind the set
   declares, and `read_op_case` answers `UnknownOp` for it.
2. **A plan-dictated count of readers that the grep contradicts.** Appendix A's test comment said
   *"Every file of the second framing is named by exactly one reader: `sample.zig` and the five
   merged op test files ask this table for their case kind and their bytes by name"*. Both halves
   are false: `mrope.bin`, `dense_attn.bin` and `hc_mix.bin` get their kind from `sample.zig`
   (`sample.zig:280,286,292`) while `mrope_test.zig:11` and `dense_attn_test.zig:34` ask the table
   for their *bytes* — two readers, not one — and neither of those two files asks for a kind. The
   replacement states what the grep prints: six kinds asked for by name, three of them by
   `sample.zig` and three by the op's own test file (`router_test.zig`, `gdn_step_test.zig`,
   `conv1d_test.zig`), and the bytes of five of the six files asked the same way.
3. **The plan's second sum of the same rows pinned nothing, so the budget now reads the table's
   sum.** Appendix B kept `var total: u64 = 0;`, `total += item.bytes.len;` and
   `assert(fits_budget(total))` in the byte-budget test, alongside the table's own
   `total_bytes`. Deleting the accumulate line is a compile error rather than a survivor
   (`tests/golden/ops_test.zig:150:9: error: local variable is never mutated`), but weakening it is
   not: with `HEAD`'s file, `total += item.bytes.len;` → `total += 0;` leaves the whole suite green —
   `PLAN_VERSION_total_plus_zero_EXIT=0`. The limit was about the set's size, so it is now applied
   to the sum the table makes and its own test pins:
   `assert(fits_budget(ops_table.total_bytes));`. The off-by-one mutant of that sum,
   `var total: u64 = 0;` → `var total: u64 = 1;` inside `total_bytes`, then fails in three tests:

   ```
   TABLE_total_off_by_one_EXIT=1
          expected 2837244, found 2837245
   error: 'hc_mix_test.test.the README's hyper-connection section states the counts, the order and the cost' failed:
   error: 'ops_table.test.the table holds each file once, at its own length and case kind, and sums them' failed:
   error: 'ops_test.test.the op files fit their budget and each holds what its name says' failed:
   ```

   The third failure is the README tie: `total_sentence` follows the sum, so a sum that moves stops
   matching the generated document's sentence.
4. **Two prose facts about the embeds.** Appendix B's `ops_test.zig` doc said `compare.zig`'s test
   "concatenates their bytes" (the three case-framing files); only the matvec bytes are
   concatenated, at `ops_test.zig:419` (`const six = matvec_bin ++ matvec_bin[0..33_424];`) and
   `:424`. Appendix A's table doc said "The bytes come from `@embedFile` here and nowhere else in
   the area"; `compare.zig:21-23` and `hc_mix_test.zig:28` embed four of them a second time, which
   §9 forbids moving. Both comments now state what the greps show, including why those four stay
   put (`++` needs the array `@embedFile` gives, not the slice the table holds).
5. **What a new op does and does not need.** Appendix A's header said a new op is "a row here, a
   name in `run.sh`'s `ops_gen` list and a row in `build.zig`'s `golden_modules`, and nothing else
   in this area changes". `build.zig:77-90` makes each `golden_modules` entry a *test file*
   (`.{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true }`), so that row is needed only
   once the op has a test file of its own, and this file's own two pins — the sum and the sentence
   that states it — move with the row (measured in the probe). The header now says that.
6. **Line count.** Appendix A's heading says "143 lines"; `wc -l tests/golden/ops_table.zig` now
   prints `149`. The six added lines are the prose corrections above; no assertion, needle or
   literal was dropped: `grep -c` of Appendix A's string literals in the file still finds them all
   (`mrope.bin`, `hc_mix.bin`, `rms_norm.bin`, `no_such_op.bin`, `30_736`, `445_528`, `2_837_244`,
   `The 9 .bin files this run writes cost 2837244 bytes in all.`).

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` -> `### Fitness: all gates pass`
(`FITNESS_EXIT=0`), every gate yes or track, and these values:

```
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.080971659919028 | >= 2 | 2.080971659919028 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 439 | no_decrease - | 438 | yes | pass |
| explicit-int-sizes | usize_count | 183 | no_increase - | 183 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 899 | track - | 842 | no | pass |
| size | loc | 23270 | track - | 23150 | no | pass |
```

(`referenced-files` above is transcribed from the row's value `0`; the table printed
`| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |`.)

Also run: `zig build` exit 0, `zig build test` exit 0, `zig build fuzz` exit 0,
`zig fmt --check tests/ src/ build.zig` silent, and
`awk 'length>100'` over `tests/golden/*.zig src/*.zig src/**/*.zig build.zig` prints nothing
(max 100 in both files this round edited).

### Mutation

`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
2a24c6c640fcd36e7e8b96e74f2c33f2afe84d72`:

```
### Mutation: not applicable (no src/ or tests/ line changed since `2a24c6c640fc` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
MUTATE_EXIT=0
```

So the tool plants nothing, `no-surviving-mutants` is vacuous for this diff, and
`tests/equivalent_mutants.jsonl` was not touched (§9 says not to, and no claim is needed). Because
of that, every lookup, the sum and the `run.sh` total were hand-planted in `$TMPDIR/mut` — a copy of
the tree, each plant restored from a pristine second copy, `diff -r` confirming the copy matches the
worktree afterwards. `zig build test` after each plant:

| plant | result |
|---|---|
| `ops_table.zig` `op_id_of`: `.op_id orelse op_id_absent` → `.op_id orelse 0` | exit 1 — `error: 'ops_table.test.the table holds each file once, at its own length and case kind, and sums them' failed:` |
| `ops_table.zig` `entry_of`: matching row → `return no_row;` | exit 1 — `error: 4 compilation errors` |
| `ops_table.zig` `entry_of`: name match → first row | exit 1 — `error: 1 compilation errors` in three test binaries |
| `ops_table.zig` `total_sentence`: `.{ entries.len, total_bytes }` → `.{ total_bytes, entries.len }` | exit 1 — the `ops_table` test above |
| `ops_table.zig` `total_bytes`: start `0` → `1` | exit 1 — three tests, see Deviation 3 |
| `gen/run.sh`: printed count `${#ops_gen[@]}` → `$(( ${#ops_gen[@]} - 1 ))`, README regenerated | exit 1 — README tail `The 8 .bin files this run writes cost 2837244 bytes in all.`; `hc_mix_test.test.the README's hyper-connection section states the counts, the order and the cost` and `ops_test.test.the op files fit their budget and each holds what its name says` |
| `gen/run.sh`: `wc -c < "$out_ops/$op.bin"` → `wc -c < "$out_ops/rms_norm.bin"` | exit 1 — README `The 9 .bin files this run writes cost 276624 bytes in all.`; the same two tests |
| `HEAD`'s `ops_test.zig`: `total += item.bytes.len;` → `total += 0;` | **exit 0 — survived**; this is what Deviation 3 removed |
| `HEAD`'s `ops_test.zig`: that line deleted | exit 1 by compile error, `tests/golden/ops_test.zig:150:9: error: local variable is never mutated` |

No survivor of my change is left standing; the one survivor listed is the plan's line, and the tree
no longer contains it.

## Concerns

- `mutate.sh` finds nothing mutable here (every changed line is a declaration, comment, assert or
  test body), so the round's `no-surviving-mutants` gate proves nothing on its own. The table above
  is the substitute evidence; if the evaluator wants a plant the tool itself makes, none exists for
  this diff.
- Comments this round kept from the plan still carry today's counts: "all nine files"
  (`ops_test.zig:152`), "The three files of the case framing" and "The six kinds the set declares"
  (`ops_table.zig:113,117`), and the README's generated "The 9 .bin files". A new op moves each of
  them; no gate reads them. I removed one such count where I wrote the sentence myself ("Four of the
  rows are embedded a second time" rather than "Four of the nine rows").
- `ops_table.zig` embeds all nine `.bin` files, and twelve test binaries import it, so each now
  carries those 2 837 244 bytes rather than only its own. Build and test stay well inside the
  session's limits (the full `zig build test` after a table edit takes ~60 s and `zig build fuzz`
  exits 0), so this is a link-size note, not a failure.
- §6 step 8's probe used a padded copy of `rms_norm.bin` rather than a generator, so the probe's
  second failure (`ops_test.zig:553`) is the fake file having no README section. A real op with a
  `.c` generator in `ops_gen` writes that section, and that is the only reason that expect is in
  the failing list.
- The compacted prompt summary that reached me named the report path
  `factory/runs/T-092/20261126T002622Z/round-1/implementer.md`; the prompt's own text and the only
  run directory in the tree give `factory/runs/T-092/20261126T002221Z/round-1/implementer.md`, and
  that is where this file is. Nothing was written under `20261126T002622Z`.
