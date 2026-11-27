# T-096 round 1 — implementer

## Summary

The plan's code was already in the tree and it applied verbatim: Appendices A and B replayed onto
the task base with `patch -p1` in `$TMPDIR/base` are byte-identical to the committed files
(`diff -q $TMPDIR/base/src/model/config.zig src/model/config.zig` and the same for
`src/cli/inspect.zig` printed nothing). I did not rewrite either file. What I did was verify the
change end to end, run the two probes the plan asks for, and repair six sentences and one
hand-typed constant that the appendices got wrong — all of them in `src/model/config.zig`:

- `@setEvalBranchQuota(100_000);` deleted (§9 forbids it; §8 says the cross-check compiles without
  it, and it does — measured with and without the probe).
- `const fixture_header_bytes: u64 = 24;` → `= gguf_header.header_size_bytes` (a second owner of a
  number `src/gguf/header.zig:34` already owns, which is what this task exists to remove), with the
  doc sentence corrected — `gguf/header.zig` writes nothing; its only `pub fn` is `parse`.
- Four comments rewritten because each states a fact the code refutes (items 3–6 under Deviations).
- One base comment's hand-written key count (`the 25 keys`) re-pointed at the table it follows.

Both acceptance criteria hold on the tree I am reporting. Appendix C's probe — the three lines
(`dual_hidden_size` field, `key_reads` row, `fixture_specs` row), nothing else:

```
44	11	src/cli/inspect.zig
235	118	src/model/config.zig        # probe applied: 3 added lines, one file, no print-list row
Build Summary: 29/29 steps succeeded; 610/610 tests passed
```

and after the revert, on the reported tree, the same cold-cache command (`zig build test --summary
all`, fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`) prints the identical line with
`232 118` for that file; `diff -q` against the pre-probe copy is clean and
`grep -c dual_hidden_size src/model/config.zig` is `0`. `app inspect` on the real model is
byte-identical to `fitness/holistic/inspect.expected` (`real-model-inspect | inspect_real_ok | 1 |
== 1 | 1 | yes | pass`).

`zig build test` on the reported tree exits 0 (the usage text some CLI tests print to stderr is
pre-existing and does not change the exit code).

## Files changed

Diff against the task base `6edd856` (`git diff --numstat 6edd856 -- src/`, `wc -l`):

```
44	11	src/cli/inspect.zig
232	118	src/model/config.zig
 1026 src/model/config.zig
  560 src/cli/inspect.zig
```

Diff against the plan commit `477fd1a` (`git diff HEAD --stat`):

```
 src/model/config.zig | 32 +++++++++++++++-----------------
 1 file changed, 15 insertions(+), 17 deletions(-)
```

Only those two `src/` files differ from the task base at all
(`git diff --name-only 6edd856` prints them plus the three files under
`factory/runs/T-096/20261126T231538Z/` that the orchestrator wrote). Nothing in `tests/`,
`bench/`, `build.zig`, `build.zig.zon` or `fitness/` changed; no file was added or deleted;
`tests/equivalent_mutants.jsonl` is untouched (no claim to make).

In `src/model/config.zig`, my 7 hunks: the new `gguf_header` import (line 25), the
postcondition comment (141), `fixture_header_bytes` and its doc (322-326), the `fixture_bytes`
doc (363), the deleted `@setEvalBranchQuota` block (377-382), the `key_reads` pairing test comment
(606-610), the `spec_bytes` price test comment (635-641), that test's `8-byte name` fix (648), and
the guard-order comment at 667-668. `src/cli/inspect.zig` is exactly Appendix B.

## Deviations from the plan

1. **`@setEvalBranchQuota(100_000);` removed** (Appendix A shipped it with a two-line comment).
   §9: "no new file, no new area, no `@setEvalBranchQuota`", and §8 says the cross-check "25x26 at
   the base and 26x27 in the probe, both of which compile (measured)" and that a later, larger
   table "is the place for `@setEvalBranchQuota`". Measured on the reported tree, the 25×26 pair
   walk compiles with no quota at all: `29/29 steps succeeded; 610/610 tests passed`, exit 0 — and
   so does the probe's 26×27 (the `probe2.log` paste above). The appendix contradicts §8 and §9; I
   followed §8/§9.
2. **`fixture_header_bytes` no longer types 24 by hand.** §4 dictates
   `const fixture_header_bytes: u64 = 24;` ("Signatures are exact"); I wrote
   `const fixture_header_bytes: u64 = gguf_header.header_size_bytes;` and added
   `const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width`.
   `src/gguf/header.zig:34` already owns that number — `pub const header_size_bytes: u64 = 4 + 4 +
   8 + 8;`, with `assert(header_size_bytes == 24);` at `:47` — and this task's whole point is one
   owner per count. Same value, so no behaviour moved (`fixture_infos_end` is 1_202 either way,
   which `build_fixture`'s `assert(builder.position == fixture_infos_end);` keeps checking).
3. **Appendix A's postcondition comment was false, so it is rewritten.** It read:
   `// Postcondition: the walk read one key per `Config` field, so a table shorter than the struct
   ends the loop above short and reads as this.` A short table never reaches that assert: deleting
   one `key_reads` row (24 rows, 25 fields) in a scratch copy stops the build —
   ```
   /usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
   src/model/config.zig:378:11: note: called at comptime here
   src/model/config.zig:130:42: error: index 24 outside array of length 24
   src/model/config.zig:612:5: error: non-matching for loop lengths
   error: 3 compilation errors
   ```
   (`zig build test` exit 1). It now states only what the assert means:
   `// Postcondition: the walk read one key for every row of the table, in field order.` The
   assert itself stays as §4 dictates. The same probe confirms `Key_read`'s doc claim "a field with
   no row here is a compile error" (line 130 above).
4. **§7.1's test comment claimed a compile-time check that does not exist.** It read
   "`@field` refuses a row naming no field at compile time". `from_metadata` passes the *struct's*
   name to `@field`, never the row's: `grep -n "read\.field" src/model/config.zig` prints two
   lines, the table's 25 `.field = "…"` literals and the test's
   `expectEqualStrings(read.field, name)`. (`src/cli/inspect.zig`'s matching sentence is true —
   there `@field(config, name)` does take a list row.) Rewritten to: "Nothing at compile time joins
   `Key_read.field` to the struct -- the walk reads `read.key`, never `read.field` -- so these name
   comparisons are what a misnamed or misplaced row trips."
5. **§7.2's test comment named a tag the fixture writes.** It read "The three tags the fixture
   never writes" for the `bool`, `int64` and `string` pins; `fixture_specs`' first row is
   `.{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } }`, and §7.2's own next
   sentence pins that row to `48`. §7.2's plan prose ("Those three tags are the ones
   `fixture_specs` never writes") is false the same way; it is not shipped, so nothing to fix
   there. The comment now names the three prices rather than the tags' absence.
6. **A false byte count in §7.2's comment: `the value a 9-byte name` → `an 8-byte name`.** The
   value is `"qwen4exp"`, 8 bytes, and the same test's `48` pin only adds up as
   8 + 20 + 4 + 8 + 8 — §7.2's own prose says "value the 8-byte name".
7. **One more hand-written key count, not in §2's list of four.** `src/model/config.zig`'s
   guard-order test read `an implementation that read the 25 keys would answer `MissingKey` here`;
   it is the last bare key count in either file (`grep -nE "\b(2[0-9])\b" src/model/config.zig
   src/cli/inspect.zig` now prints only model values — 24 heads, `spec_bytes` widths — and no key
   count). It goes false the moment a field is added, which is the state this task is meant to
   make cheap, so it now reads `an implementation that read every hyperparameter key first would
   answer `MissingKey`, leaving the guard order untested.`
8. **§6 step 1's Check figures are off by three lines for the tree as applied.** The plan says the
   appendix tree prints `235 116` / `wc -l` `1031`, and the probe tree `238 116`. Measured: the
   verbatim appendix tree (my `$TMPDIR/base`) is `232 116` and `1028`/`560`; with the probe it is
   `235 118` (my own comment reflow adds 2 deletions and 3 additions against the base). §9's
   "keeps 25 fields, 25 rows, 25 keys, 26 fixture entries" holds — verified independently:
   the struct's 25 fields, `key_reads`' 25 rows and `config_print_fields`' 25 names are the same
   names in the same order.
9. **§6 step 3's "the test count is lower by the probe's rows" does not hold.** The probe adds no
   test declaration, so both cold-cache runs print `610/610 tests passed`; the paste above shows
   the probe tree and the reported tree agreeing.
10. **§7 item 2 does not pin the 16-bit prong; §7 item 3 does, so no test was added.** §4 says the
    tool "moves a prong (`=> 4` -> `=> 2`) and §7 item 2 catches it", but §7.2's three literals are
    `bool`, `int64` and `string` — no 16-bit value. Hand-planting `.uint16, .int16 => 2` → `=> 4`
    (restore from a `$TMPDIR` copy, not `git checkout`) fails the suite anyway, via the
    `build_fixture` assert §7 item 3 dictates — `zig build test` exit 1:
    ```
    +- run test 298 pass, 3 crash (301 total)
    error: 'model.config.test.an integer key is accepted in every GGUF integer type' … panic:
    reached unreachable code … assert(builder.position - before == spec_bytes(…));
    ```
    Those tests put every integer type into the fixture as a `replacement`, so every prong is
    already priced against the writer. I added nothing, per §9 and the shortest diff.
11. **Where the probes ran.** `task.md` says the scratch probe lives in `$TMPDIR`; §6 step 4 says
    apply Appendix C "in the tree of step 3" and revert it. I followed the plan for Appendix C —
    applied in the tree, cold-cache run, restored from a `$TMPDIR` copy with `diff -q` clean — and
    ran Appendix D's array-field probe entirely in `$TMPDIR`. It reproduces Appendix D's paste, at
    the line numbers of my tree: `src/model/config.zig:142:37: error: expected type '[4]u32',
    found 'u32'` and `src/model/config.zig:381:11: note: called at comptime here`, `error: 2
    compilation errors`, `zig build test` exit 1. (The plan's paste says `:141:37`; my tree has one
    extra import line above it, so 141 → 142.)

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` and, after the final edits,
`"$TMPDIR/fitness2"` — both `### Fitness: all gates pass`. The `fitness2` rows for the numbers this
change moves:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.027027027027027 | >= 2 | 2.035019455252918 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 465 | no_decrease - | 463 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 9 | track - | - | no | pass |
| size | loc | 24778 | track - | 24631 | no | pass |
```

`citations-bad` stays at 9, all in files this change does not touch (the advisory list:
`src/ops/delta_net.zig:43`, `src/ops/hyper.zig:15`, `src/ops/ple_rows.zig:39`,
`src/ops/rope.zig:119`, `tests/golden/gdn_step_test.zig:173`, `tests/golden/gen/dense_attn.c:334`
and `:549`, `tests/golden/gen/gdn_step.c:100`, `tests/golden/ops/README.md:428`). No line in either
changed file exceeds 100 columns (`awk 'length>100'` prints nothing).

Mutation, on the reported tree with the task base:

```
MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" 6edd85665c92bb0699b561a0f90a01d19ff1b1e9
### Mutation: 6 of 6 mutants killed (lines changed since `6edd85665c92`)
3 did not compile and count for nothing; 20 s.
No mutant survived.
```

`mutation2.json`: `mutants_generated 9, mutants_planted 6, mutants_killed 6, mutants_survived 0,
mutants_equivalent 0, mutants_invalid 3, mutation_score 1`. An earlier run on the pre-comment-edit
tree generated 10, planted 7, killed 7, no survivor. No survivor to claim, so
`tests/equivalent_mutants.jsonl` has no new line.

## Concerns

- **The pairing is by index, so a mispaired row is only caught by a test.** §4 says lookup by name
  "was measured to be unreliable here"; I did not reproduce that measurement and kept the index
  pairing exactly as dictated. The consequence: `from_metadata` would happily read a neighbour's
  key into a field if two `key_reads` rows were swapped — the compile-time net catches a *count*
  mismatch (`index 24 outside array of length 24`, paste in Deviation 3) but not a *permutation*,
  and the `assert(info.field_names.len == key_reads.len)` postcondition in `from_metadata` (and the
  matching `expectEqual` at the head of §7.1's test) can never fire in that direction, because the
  walk or the test's `for` fails the build first. They stay because §4 dictates them, and §7.1's
  `expectEqualStrings(read.field, name)` loop is what the design relies on; that is the residual
  hole a later task should close if it wants a compile-time guarantee.
- **`spec_bytes`'s `.array => unreachable` is unreachable by construction** — `write_entry` refuses
  arrays too, and `fixture_specs` cannot hold one. §9 forbids a `@compileError` branch and §4 says
  so explicitly; it is noted only because the mutation tool plants nothing there and no test can
  reach it, so the `array` refusal is carried by two sentences, not by an input.
- `assertion-density` is at 2.0270 against a `>= 2` gate, as §8 predicts; the headroom is two
  asserts, so the next task that adds functions to this file without adding asserts of their own
  will trip it. Nothing here adds a restatement to buy margin.
