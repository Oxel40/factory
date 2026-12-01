# T-100 round 3 — implementer

## Summary

Round 3 changes two files and only the six things the round-2 feedback names: §7's shared-gate
test now pins what its name claims, and five comments that the round-2 wiring made false are
rewritten. No behaviour, no API, no fixture and no golden byte moved — `src/model/ffn.zig`'s
`step`, `route`, `Buffers` and the `ffn` route lines are byte-for-byte the code round 2 shipped.

**Item 1 — §7's `the shared gate's exponential is the reference's expf, not the compiler's`**
(`src/model/ffn.zig:568-585`, renamed from round 2's `the shared gate is the sigmoid of the gate
projection, at the value that is not a round one`). The fixture now puts in expert 3's row the
very logit the reference's exponential is pinned at: `@bitCast(@as(u32, 0x37A8_C017))`, the `-3`
of `sigmoid(x)` in `ops/delta_net_gates.zig`, whose second value is zero so the token `1, 2`
projects the row to it unchanged. Three literals, each measured through `step` by letting the
assert fail on a placeholder and reading the `found` value:

```text
model.ffn.test.the shared gate's exponential is ...expected 1, found 933806103   # b.shared_logit[0]
model.ffn.test.the shared gate's exponential is ...expected 1, found 1056964692  # b.shared_gate[0]
model.ffn.test.the shared gate's exponential is ...expected 1, found 1129316386  # b.out[0]
```

`933806103 = 0x37A8_C017`, `1056964692 = 0x3F00_0054`, `1129316386 = 0x4350_0022`, so the test
asserts the projection's logit, the gate at `0x3F00_0054` (which is `ops/delta_net_gates.zig:146`'s
pinned sigmoid of that input, reached through `shared_expert`'s `beta_gate` call), and the answer.

The pin is the gate's own bits, and that is measured, not argued: a copy of the tree in `$TMPDIR`
with `src/model/ffn.zig:230`'s

```zig
    ops_gates.beta_gate(b.shared_gate, b.shared_logit);
```

replaced by `b.shared_gate[0] = 1.0 / (1.0 + @exp(-b.shared_logit[0]));` — the compiler's `@exp`,
not the pinned reference `expf` — fails the test, and the same copy with only that expected
literal raised to `0x3F00_0055` passes. So `out` is `0x4350_0022` under either exponential (the
sum rounds them together) and the gate bits are what tells them apart:

```text
# control, the tree's line
2/2 model.ffn.test.the shared gate's exponential is the reference's expf, not the compiler's...OK
All 2 tests passed.
# with the inline @exp sigmoid
2/2 model.ffn.test.the shared gate's exponential is the reference's expf, not the compiler's...expected 1056964692, found 1056964693
1 passed; 0 skipped; 1 failed.
```

(`0x3F00_0055 = 1056964693`.) `run_answer_shared` keeps its `assert(shared_logit[0] == -3)` and
`assert(shared_gate[0] == 0.0474258797)`: those hold only while the projection rows and the gate
row stay as the caller wrote them, and they are what let a gate row of `.{-3, 0}` be replaced by a
zero row and two gate weights.

**Items 2-6 — comments.** Old text → new text, quoted in `## Feedback addressed` below. All five
are in `src/cli/forward.zig`; the sixth item's text (`:567-581`, "a sigmoid that took another
input, moves `out`") left with the test that item 1 rewrote.

## Files changed

`git diff --numstat HEAD` (HEAD is round 2's commit `1bd624f T-100: round 2 (REVISE)`):

```
13	11	src/cli/forward.zig
10	7	src/model/ffn.zig
```

`git status --short` after the last edit:

```
M src/cli/forward.zig
M src/model/ffn.zig
```

`tests/`, `build.zig`, the golden `.bin` and `tests/equivalent_mutants.jsonl` are untouched this
round; the whole diff since the task base is still the six §3 files plus that claims file.

## Deviations from the plan

Round 2 left no `round-2/implementer.md`, and the round-2 feedback's own Deviations section says it
lists deviations "as the diff shows them". Nothing was reported in round 3's diff either, so this
section covers the T-100 diff as it now stands, checked against `plan.md` in this session. Items
1-6 were made in round 2 and are unchanged here; item 7 is closed by this round.

1. **§7's golden-test bound cannot be written as spelled.** plan.md:143 asks for "the ten weights
   are each above" ``ops.route.sum_minimum``. That path is a function, not a namespace
   (`src/ops.zig:41` is `pub const route = router_module.route;`), so the plan's expression does
   not compile — `tests/golden/moe_route_test.zig:109` with that text gives
   `error: type 'fn ([]u32, []f32, []const f32, []f32) void' does not support field access`.
   `sum_minimum` is `src/ops/router.zig:18` and `ops.zig` does not re-export it. The test asserts
   `weight > 0 and weight < 1` and, more strictly, bit-for-bit equality with the record's
   `recorded_weights[slot]`; the recorded weights run `0.10171576` down to `0.099232134`, all
   above `sum_minimum = 0.00006103515625`.
2. **§7's test names.** Seven of the nine names §7 prints differ in wording from the names in the
   tree, and one more differs in fixture indices and one in the value it uses. Pairing:
   - `two experts with equal scores pick the lower index` (plan.md:117) →
     `an equal pair at the kept boundary picks the lower index, at both entry points`
   - `the shared expert is added after the experts, scaled by its own gate` →
     `the shared expert is added scaled by the sigmoid of its own gate`
   - `the shared gate's exponential is the reference's expf, not the compiler's` (plan.md:134) →
     **that name now, this round**
   - `the expert sum accumulates in f32 in slot order` (plan.md:124) →
     `the expert sum accumulates in f32 in the order the gating adds them`
   - `an index the tensor does not hold is refused before anything is written` →
     `a row the tensor does not hold is refused, and the answer is left unwritten`
   - `a buffer whose length does not match the run is refused` →
     `the carve wants a run of exactly the length the shape prices`
   - `a model that keeps no expert answers the shared expert alone` →
     `no expert kept answers the shared expert alone`
   The other three §7 names (`the counts of the small model come from the config and the derived
   widths`, `the experts a token routes to, and the weights that scale them`,
   `only the chosen experts' rows are read from the stacks`) are the tree's names. The tests'
   content is what §7 asks for; only the names were reworded.
3. **§7's tie fixture ties different experts.** plan.md:117-118: "experts 1 and 2 hold the same
   logit at the top-`used` boundary". The tree ties experts 0 and 1 (`.{ 0, 0, -1000, -1000 }`),
   with the third kept slot filled by expert 2's zero probability; the lower-index pair still
   straddles the boundary of the kept slots, and both entry points are called.
4. **§7's f32-order fixture uses another pair of values.** plan.md:124-126: "one expert's answer at
   2^24 and the others at 1: the f32 chain answers 4194304.0 exactly and an f64 chain answers
   4194304.5". The tree's fixture is four kept experts with products `2^30` and three of `26`
   (`f32` answers `1073741850.0`, f64 would answer `1073741848.0`), and the test's own comment says
   why: `2^30` plus a whole number of `26` is the form that cannot be a f64 sum of four equal
   quarters. Same property, different witness.
5. **§7's report tests: three route lines, not two, and they are not `0 x 1`.** plan.md:146-148:
   "the existing report tests gain the two `ffn N route 0 x 1` lines (the image model has one
   expert and routes one)". The image fixture declares `image_expert_count = 3` and the walk keeps
   2 (`image_ffn_rows`' own `assert(router.len == image_expert_count * 2)`), so the text report
   carries `ffn 0 route 9x5 x 2` and `ffn 1 route 100x42 x 2`, the walk test adds
   `ffn 0 route 1x0 x 2` and `ffn 1 route 0x2 x 2`, and the JSON shape is asserted as
   `{"checkpoint":"ffn","layer":12,"ids":[9,5,100],"count":3}` by
   `a route line names the block, every id in the gating's order, and their count`. The order
   (§7: after `input`, before `layer`) is asserted at `src/cli/forward.zig:1323-1330`.
6. **§7's buffer-guard wording.** plan.md:137-138: "`from_slice` refuses an empty run and a run one
   element long, and accepts exactly `total_elements`". A run of one element is refused by the
   empty-run guard (`memory.len == 0` answers `NoMemory` first), so the tree refuses `0`,
   `total_elements - 1` and `total_elements + 1` with `BufferLengthMismatch` on the latter two, and
   accepts exactly `total_elements` — a length on each side of the limit and one at it.
7. **§4's field names.** plan.md:55 names the shared expert's three scratch buffers `sh_gate`,
   `sh_up`, `sh_act`; the `Buffers` struct spells them `shared_gate_out`, `shared_up`,
   `shared_act`. Same fields, same order, same counts.

## Feedback addressed

1. *`src/model/ffn.zig:567-581` — the test this task's §7 names is not in the tree under that name,
   and does not pin what its name claims.* Rewritten and renamed to §7's exact name; the logit is
   the pinned `0x37A8_C017`, `shared_logit[0]`, `shared_gate[0]` and `out[0]` are each asserted at
   their measured bits (`0x37A8_C017`, `0x3F00_0054`, `0x4350_0022`), and the compiler-`@exp`
   variant of the same line is killed — pasted in `## Summary`.
2. *`src/model/ffn.zig:568-570` — "a gate read from another tensor, or a sigmoid that took another
   input, moves `out`": it does not.* Gone with that test. The replacement comment states the
   measured fact instead: under the `@exp` variant the gate answers `0x3F00_0055` while `out` stays
   `0x4350_0022`, so "the gate's bits, not the answer's, are what tells the two exponentials apart".
3. *`src/cli/forward.zig:388-390` — the `check_model` doc comment's claim about the model-wide walk
   is false of the code this task changed.* Rewritten:

   ```zig
   /// shard of its own. The digest list and the shards it opens are freed on every path out, the
   /// refusal paths included; a reference that is not the capture -- a file of the wrong size, or
   /// bytes that hash to something else -- refuses before anything prints. The recurrent blocks'
   /// mixers run here, one after the other over the residual, and so does each block's FFN gate,
   /// whose ids the report prints and nothing else reads: the FFN's answer, the two
   /// hyper-connection mixes and the output norm reach nothing the report compares, so a block's
   /// line compares those mixers' answer against a residual the reference reached through all of
   /// them.
   ```

   The sentence names both halves of the plan's acceptance: the gate runs, and the FFN's answer
   still reaches nothing that is compared.
4. *`src/cli/forward.zig:487-488` — "the reference graph routes that same value" is true of the
   reference and not of the value this test sees.* Rewritten to say what is pinned and what is
   recorded:

   ```zig
           // The gate runs before the step below, over the residual this block reads: the capture
           // holds nothing from after a block, so that stream is the only value a gate can be given
           // here, and the ids it picked are what this block's line prints.
   ```
5. *`src/cli/forward.zig:1559` — "the values of one expert's stack" describes three values, not
   twelve.* Rewritten to `// every expert's rows, 2 values each` (the assertion is
   `image_expert_count * image_expert_ff * 2 == 12`, three experts of two rows of two values).
6. *`src/cli/forward.zig:1943` — "the three lines of the smallest walk" counts the walk before this
   task's route line.* Now `the four lines of the smallest walk below`, matching
   `report_lines` = `input`, `ffn 0 route 1x0 x 2`, `layer 0 ...`, `logits missing`.
7. *Same family, not in the list:* `src/cli/forward.zig:1776-1782`, the walk test's own comment,
   said the report "prints one line per block". With the route line that is one *layer* line per
   block plus a route line for every block; rewritten to
   `// layer line per block: ... Every block's route line comes before all of those.` so the
   comment matches the text this test asserts.

## Fitness

```text
$ timeout 120 zig fmt --check src build.zig; echo $?
0
$ timeout 600 zig build; echo $?
0
$ timeout 800 zig build test --summary all
Build Summary: 31/31 steps succeeded; 478/478 tests passed
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" bcc380aac8cef3dd73e8b08696966a5fce3c9bb7
### Mutation: 82 of 84 mutants killed (lines changed since `bcc380aac8ce`)

25 did not compile and count for nothing; 129 s.

No mutant survived.
MUTATE EXIT: 0
$ timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"; echo $?
### Fitness: all gates pass
FITNESS EXIT: 0
```

The task's wiring acceptance, run from this tree:

```text
$ timeout 240 zig build install --prefix "$TMPDIR/zig-out2"; echo $?
0
$ timeout 700 "$TMPDIR/zig-out2/bin/app" forward --check /home/erik/.local/share/factory/reference/m3/ > r.txt 2> r.err; echo $?
0
stderr bytes: 0
lines: 98  ffn: 48
1:input max_abs 0e0 rel_l2 0e0
2:ffn 0 route 481x37x140x417x325x265x343x310x51x26 x 10
3:ffn 1 route 334x298x19x225x157x358x151x499x149x117 x 10
49:ffn 47 route 0x1x2x3x4x5x6x7x8x9 x 10
50:layer 0 max_abs 2.1717673540115356e-1 rel_l2 1.0263686421317644e0
98:logits missing
```

Route lines at 2..49, the `layer` lines from 50, `input` first, `logits missing` last; the `.bin`
records the same ten ids for block 0.

The gate rows of the fitness table, as printed:

```text
build_ok 1 | test_ok 1 | test_releasesafe_ok 1 | fmt_ok 1
fn_lines_max 65 <= 70 | line_length_max 100 <= 100 | assert_density 2.014423076923077 >= 2
recursive_fns 0 | unbounded_loops 0 | swallowed_errors 0 | vacuous_asserts 0
dependencies 0 | parse_errors 0 | tests 646 (previous 630, no_decrease) | usize_count 0 (previous 0)
layer_violations 0 | import_cycles 0 | unlisted_areas 0 | unreferenced_files 0 | unregistered_files 0
history_refs 0 | inspect_real_ok 1 | todo_count 0 | alloc_untested_files 0
fuzz_tests 6 (no_decrease) | fuzz_ok 1 | golden_regen_ok 1
citations_bad 0 | line_citations 100 (no_increase) | symbols_bad 0 (no_increase)
comment_ratio 0.305 <= 0.315 | pub_undocumented 20 | loc 32606
```

That `run.sh` invocation carried no `FITNESS_MUTATION_BASE`, so its rows print
`mutation_ok -`, `mutants_survived -`, `mutants_planted -`; the `mutate.sh` line above, same base,
is the mutation evidence the gate needs.

## Mutation

The pass over all lines changed since the task base planted 84 mutants: 82 killed, none survived,
2 claimed equivalent, 25 invalid (did not compile). The two claims are round 2's, unchanged in
`tests/equivalent_mutants.jsonl`, and both are `statement-delete` on an `errdefer` in
`src/cli/forward.zig` (`errdefer gpa.free(routes);` at 245, `errdefer gpa.free(memory);` at 314);
the file now reads 246 and 315, which is this round's one-line comment growth in that file.
This round's own diff — comments in `src/cli/forward.zig`, one test in `src/model/ffn.zig` — adds
no plantable line: the tool plants nothing in a test body or on an `assert` line, and the changed
`forward.zig` lines are comments.

## Concerns

- **The golden record's provenance is recorded, not re-derived.** `moe_route_hc_init_0.bin`'s 512
  logits were captured from `blk.0.ffn_gate_inp.weight` dequantized over `hc_init.bin`'s first
  stream, and the plan's §2 deliberately makes that input "a recorded input, not a value this build
  recomputes"; the test's header and README sentence say so. Nothing in the tree re-derives those
  logits, so a change to the router projection or to `hc_init.bin` would leave the file silently
  stale — the fixture-scale test `block 0's real route over a one-expert image model` is what
  covers that end, and it is a synthetic model, not the real one.
- **`sigmoid` is pinned at one input here.** The `expf`-versus-`@exp` difference shows only at
  `0x37A8_C017` in this fixture; other gate logits in `ffn.zig`'s tests use `0`, `1` or `-3` as
  floats, where the two exponentials agree after rounding. That is the same single-input pin
  `ops/delta_net_gates.zig` has, not a new gap, but it is one input, not a sweep.
- **Advisory drift, no action:** `comment_ratio` 0.305 (previous 0.304, threshold 0.315) because
  this round's replacement comments run one line longer than what they replace; `fuzz_edges` 844
  against a previous 845, and `mutation_score -` in the non-mutation fitness run.
- `line_citations` sits at 100, exactly the previous value: this round added no `file:line` form and
  removed none. The new comments cite `ops/delta_net_gates.zig` by file and function only.
