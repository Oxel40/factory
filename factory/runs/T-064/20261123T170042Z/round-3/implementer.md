# T-064 round 3 — implementer report

## Summary

Round 3 answers the four items of `round-2/feedback.md`. One file changed,
`tests/golden/router_test.zig` (+73 / −14, `git diff --stat HEAD`); no `src/` line, no golden byte,
no generator line, no limit moved. The README test now pins the four value-bearing records the
generator writes; §7.12's reversed-id header and §7.13's three empty-section headers are back; the
f32 sections are priced by `sample.f32_bytes_per_element` and `id_bytes` is left to the i32 section
with its false comment half dropped; and the tail-gap comment states the 0.02 the bytes hold.
`zig build`, `zig build test`, `zig fmt --check` and the fitness board are green (313 tests, every
gate pass) and the mutation pass with this task's base kills 31 of 31 planted mutants with 0
survivors and no equivalent-mutant claim.

## Files changed

`tests/golden/router_test.zig` only (`git diff --stat HEAD`):

```
 tests/golden/router_test.zig | 87 +++++++++++++++++++++++++++++++++++++-------
 1 file changed, 73 insertions(+), 14 deletions(-)
```

What went in:

- `id_bytes`'s comment rewritten; the six f32 sites (`logit_at`, `weight_at`, `logit_bits`,
  `recorded_weight_sum`, the `comptime` byte map, and the `input.len` asserts at :209, :423, :524)
  now use `sample.f32_bytes_per_element`. `id_bytes` remains only at i32 sites — `:118` (`id_at`),
  `:176` (`aux_to - aux_from == experts_used * id_bytes`), `:228` (`aux.len`), `:359`/`:362` (the
  swapped-i32 buffer), `:525` (`aux.len`) — grep of the file after the change:
  ```
  28:const id_bytes: u64 = 4;
  118:    return std.mem.readInt(i32, aux[at * id_bytes ..][0..4], .little);
  176:        assert(record.aux_to - record.aux_from == experts_used * id_bytes);
  228:    assert(aux.len == experts_used * id_bytes); // the section the header priced
  359:    var swapped: [experts_used * id_bytes]u8 = undefined;
  525:    assert(wide.case.aux.len == @as(u64, aux_at_max) * id_bytes);
  ```
- Four new needles in `the README records the router's parameters and the calls that produced them`
  (and the two bare `qwen4exp.*` needles replaced by the value-bearing forms), a doc comment on
  `logit_bits`, and the tail-gap comment at :306 corrected to `2 x ladder_tail_step` = 0.02.
- New test `a router case with an empty section is refused` (§7.13): the file's own first header
  copied, then one count field zeroed at offset 4, 8 and 12 in turn, each answering
  `EmptyOpCase`, with an `assert(... > 0)` on the file's value at that offset so the fixture is
  pinned to be empty in exactly one field. Test declarations in the file: 19 (was 18).
- In `a header that is not a router case is refused before its counts are measured` (§7.12): the
  reversed-id header (`0x0100_0000` written little-endian into the id field, with the two byte
  asserts that show which end the `1` sits at) answered `UnknownOp`, plus the file's own 16-byte
  header asked for by `sample.op_id_mrope`, plus the same refusal through `OpCases.next()`.
- In `a cut router file is refused before any section is sliced`: `OpCases.init("",
  sample.op_id_router)` answers `TruncatedOpCase` (§7.11's second half).

## Deviations from the plan

1. **§7.12's first half cannot be written as the plan dictates.** plan.md:287-289 says
   `OpCases.init(router_bin, sample.op_id_mrope)` answers `UnknownOp` before any count is read.
   `OpCases.init` never reads the id field — `tests/golden/sample.zig:383-385`:
   ```zig
   pub fn init(all: []const u8, expected: u32) !OpCases {
       if (all.len == 0) return error.TruncatedOpCase; // an empty file holds no case
       return .{ .rest = all, .expected = expected, .walked = 0 };
   ```
   so that call succeeds and the refusal comes from the first `next()` (`sample.zig:392-396` calls
   `read_op_case`, whose id guard is `:336-338`). The closest correct thing is what I wrote: the
   refusal is pinned twice, once through the reader on a header-only buffer
   (`read_op_case(router_bin[0..sample.op_header_bytes], sample.op_id_mrope)` → `UnknownOp`; with a
   16-byte buffer any count or length guard answering first would give `TruncatedOpCase`, so this
   also pins the id guard *above* them) and once through the walk
   (`OpCases.init(router_bin, sample.op_id_mrope)` then `.next()` → `UnknownOp`). Measured: with
   the first form only, the round-2 test failed with
   `error: 'router_test.test.a header that is not a router case is refused before its counts are measured' failed`
   and `expected error.UnknownOp, found ...` success.
2. **§7.12's second half uses `sample.op_id_mrope`, not the plan's literal `2`** as the expected id
   of `read_op_case(router_bin[0..16], 2)`. Same refusal (`1 != 0` and `1 != 2` both answer
   `UnknownOp`); the file already names that constant for the other half of the test.
3. **The `expert_group_count` needle is the generated text, not the feedback's quoting.**
   feedback item 1 dictates `` "`expert_group_count`: `0`" `` with a backtick before the key name.
   The generator's line (`tests/golden/ops/README.md:156`, `sed -n '150,156p'`) is
   ```
   expert_group_count: `0` (no metadata key, read as 0); `build_moe_ffn` runs its group path only above 1 (src/llama-graph.cpp:2083), so these bytes go from the softmax straight to the argsort
   ```
   so the needle is `"expert_group_count: `0`"`; the feedback's form matches nothing in the file.
4. **Carried from round 2, unchanged:** §7's 17 test titles are not the file's names (the mapping,
   with round 3's two additions, is under `## Feedback addressed` item 2); §7.14's over-maximum
   counts are the literals `24_577` and `129` the plan asks for, but its at-bound header uses
   `sample.op_element_count_max` / `sample.op_aux_count_max` and `output_count = 10` rather than
   the literal maxima — no mutant can be planted on `sample.zig` guard lines this task does not
   change, and round 2's feedback notes hand-planting `output_count >= op_output_count_max` fails
   the mrope binary, which makes that half harmless. Round 1's §7.17 checksum deviation (one sum
   per case over all three sections) was fixed in round 2: three sums per case plus the file's.

## Feedback addressed

**1. Four README needles.** Added, as the strings appear in the generated file:
`` "`512`, `qwen4exp.expert_count`" ``, `` "`10`, `qwen4exp.expert_used_count`" ``,
`"expert_weights_scale is held by no metadata key"`, `` "expert_group_count: `0`" ``. Measured in a
scratch copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (`$TMPDIR/v`), one edit at a
time, `zig build test --cache-dir "$TMPDIR/vc"` after each, tree restored after each:

```
=== (a) 512 gone ===        sed 's/^expert_count: `512`, /expert_count: /'
error: 'router_test.test.the README records the router's parameters and the calls that produced them' failed:
exit 1
=== (b) scale line gone === sed '/^scale: expert_weights_scale/d'   (grep -c '^scale:' -> 0)
error: 'router_test.test.the README records the router's parameters and the calls that produced them' failed:
exit 1
=== (c) group count line gone === sed '/^expert_group_count:/d'     (grep -c -> 0)
error: 'router_test.test.the README records the router's parameters and the calls that produced them' failed:
exit 1
=== (d) 10 gone ===         sed 's/^expert_used_count: `10`, /expert_used_count: /'
error: 'router_test.test.the README records the router's parameters and the calls that produced them' failed:
exit 1
```

**2. The record, corrected, and the dropped halves restored.** Round 2's Deviation 1 overstated:
§7.9's four value needles, §7.12's reversed-id header and §7.13's `aux_count = 0` /
`output_count = 0` headers were absent. All three are now present, so nothing §7 names is missing.
Full mapping, §7 number → test name in the file (19 declarations):

| §7 | test name |
|---|---|
| 1, 3 | `the file walks as two cases and each section is where the byte map says` |
| 2 | `the two cases hold different logits and the same expert count, each finite`, `the model case's ids are not the ladder's and its logits are not either` |
| 4 | `every kept id is an expert, kept once, and the id bytes are the table's ids` |
| 5 | `the kept experts are the ten highest logits of their own case`, `the weight bytes are the table's weights, in the order the gating puts them` |
| 6 | `the sum of each case's weights is the sum its README prints`, `each case's weights follow from that case's own logits and ids` |
| 7 | `the crafted case's logits are the ladder its README describes`, `the crafted case's tie: one of the pair is kept, the other is dropped` |
| 8 | `each case's weights follow from that case's own logits and ids`, `keeping the other tied expert of the crafted case would give the same last weight` |
| 9 | `the README records the router's parameters and the calls that produced them` (all needles, round 3) |
| 10 | `the README's slot lines and tie paragraph name the experts the bytes hold` |
| 11 | `a cut router file is refused before any section is sliced` (15-byte read, and `init("")` round 3) |
| 12 | `a header that is not a router case is refused before its counts are measured` (`as_mrope`, the file's header by the rope id, `0x01000000` reversed-id, round 3) |
| 13 | `a router case with an empty section is refused` (offsets 4, 8, 12; new round 3) |
| 14 | `a router header trips the guard that comes first when it trips two` (`24_577`/`129`/`24_577` headers and the at-bound header) |
| 15 | the same test (`empty`+`200,200`; `24_577`+`129`; `512,129,24_577`) |
| 16 | `a router file with a case after the last one is refused` |
| 17 | `the file and each case's three sections carry the checksums they were measured from` |

The duplication the feedback names is real and deliberate: `mrope_test.zig:386-399` zeroes each of
the three count fields of *its* header and `:401-419` walks each named maximum plus one, so the
shared reader was already pinned there. The router file repeats those inputs with the router's own
counts (512 logits, 10 ids, 10 weights) so that a refusal of *this* file is witnessed by
*router_test.zig*, and its empty-section header is copied from `router_bin` rather than typed — the
`assert(std.mem.readInt(u32, head[at..][0..4], .little) > 0)` beside each write is what makes the
fixture's "empty in exactly one field" claim checkable. Both new refusal paths were hand-planted in
the scratch copy, each its own build, `tests/golden/sample.zig` restored after:
```
=== empty guard missing two terms ===  `element_count == 0 or aux_count == 0 or output_count == 0` -> `element_count == 0`
error: 'mrope_test.test.a case with an empty section is refused' failed:
error: 'mrope_test.test.a header that trips two guards answers the guard that comes first' failed:
error: 'router_test.test.a router case with an empty section is refused' failed:
=== id guard read big-endian ===       `std.mem.readInt(u32, bytes[0..4], .little)` -> `.big`
error: 'mrope_test.test.a case declaring a nonzero op id is read as the little-endian number it is' failed:
error: 'router_test.test.the file walks as two cases and each section is where the byte map says' failed:
error: 'router_test.test.the two cases hold different logits and the same expert count, each finite' failed:
error: 'router_test.test.every kept id is an expert, kept once, and the id bytes are the table's ids' failed:
(+ 3 more router tests)
```

**3. `id_bytes`.** The f32 sites now read `sample.f32_bytes_per_element` (`sample.zig:26`, public);
`id_bytes` keeps only the i32 sites. Comment, dropping the false half and naming the private copy
it is one:
```zig
/// Bytes of one `i32` of the expert id section. Units: bytes. The two f32 sections of the same
/// case are priced by `sample.zig`'s public `f32_bytes_per_element`; this width is the copy of the
/// `i32` width that module keeps private.
const id_bytes: u64 = 4;
```
(`sample.zig:291` `const i32_bytes_per_value: u64 = 4;` is the private copy; grep above lists every
remaining `id_bytes` use.) The two byte-map asserts gained named locals `logits_bytes` and
`weights_bytes` so the change stayed inside the 100-column line gate.

**4. The tail-gap comment.** Now
`// The tail keeps its values apart: experts 274 and 276 are two tail indices apart, so their`
`// logits differ by 2 x `ladder_tail_step` = 0.02 and hold different bit patterns.`
`ladder_tail_step` is `0.01` (`router_test.zig:38`), `2 × 0.01 = 0.02`; the pair is kept because
the assert on `logit_bits` (bit patterns, not decimals) is the one thing the value loop at :295-298
does not give: that loop allows the two logits to be equal, this one does not. `logit_bits` gained
the doc comment it lacked.

## Fitness

`zig build` exit 0; `zig build test` exit 0; `zig fmt --check src build.zig tests/golden/router_test.zig` exit 0.
`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`:

```
### Fitness: all gates pass
build 1 | tests 1 | format 1 | fn_lines_max 48 (<=70) | line_length_max 100 (<=100)
assert_density 2.012121212121212 (>=2) | recursive_fns 0 | unbounded_loops 0
swallowed_errors 0 | vacuous_asserts 0 | dependencies 0 | parse_errors 0
tests 313 (no_decrease, previous 294) | usize_count 0 | allocation_sites 3
layer_violations 0 | import_cycles 0 | unlisted_areas 0 | unreferenced_files 0
unregistered_files 0 | history_refs 0 | inspect_real_ok 1 | todo_count 0
alloc_untested_files 0 | fuzz_tests 5 | fuzz_ok 1 | fuzz_edges 693 | loc 15830
fitness exit 0
```

`tests` is 313, up 1 from round 2's 312 (the new `a router case with an empty section is refused`);
`assert_density` fell from 2.0309 to 2.0121 and stays above the 2.0 threshold — no restatement
assert was written to hold it. The three mutation rows read `-` in that table because that run had
no `FITNESS_MUTATION_BASE`; the mutation pass ran separately:

```
MUTATION_BUDGET_S=600 timeout 840 fitness/mutate.sh . "$TMPDIR/mutation" fc2b9e6e07d97f31a834321dffc402fa388da4e1
### Mutation: 31 of 31 mutants killed (lines changed since `fc2b9e6e07d9`)
16 did not compile and count for nothing; 24 s.
No mutant survived.
mutate exit 0
```

Same 31 planted as round 2: every round-3 edit sits inside a `test` block or a comment, which the
tool does not plant on. No survivor, so `tests/equivalent_mutants.jsonl` is untouched and no claim
is made.

Acceptance item 1 (byte-for-byte regeneration) was re-measured this round rather than carried: the
scratch copy's `tests/golden/gen/run.sh` exited 0 with an empty log (0 bytes), and `cmp` over every
file under `tests/golden/` found no difference — `files: 38` (23 `.bin`, 10 `.zig`, 2 `.md`, 2 `.c`,
1 `.sh`; this includes round 2's 25, the 23 `.bin` and both READMEs), `every file byte-identical to
the committed tree`, with `router.bin` and `ops/README.md` agreeing by sha256:
```
1ada6839d80edf73c59572aac03c50712c423cad4a5c14fadd62c9800c11413f  tests/golden/ops/router.bin
8bff32bfc92053818afb2fd2e10070f998f92fe4b316805586c19ef82f7beef4  tests/golden/ops/README.md
```
(scratch and committed lines each printed once, side by side.)

## Concerns

- `assert_density` (2.0121 against a 2.0 floor) is the only gate that moved toward its threshold;
  another test added without an `assert` inside could cross it. Nothing in this task's remaining
  scope needs one.
- §7.12's wording is a plan error, not a preference: an implementer who followed it literally would
  write a passing call to `OpCases.init` and no refusal at all. The plan revision this task's retro
  reads may want `read_op_case(router_bin[0..16], sample.op_id_mrope)` and `walk.next()` in its
  place, so the next §7 does not re-dictate the same impossible call.
- The reversed-id test pins the *reader's* byte order, which this task does not change and the
  mutation tool cannot plant on (the `.little` → `.big` mutant of `sample.zig:331` sits on an
  untouched line); the big-endian hand plant above is the evidence that it bites.
- Nothing stays in the worktree but the one test file: no probe, no scratch file, no
  `tests/golden/gen/` change. All diagnostics ran in `$TMPDIR/v`.
