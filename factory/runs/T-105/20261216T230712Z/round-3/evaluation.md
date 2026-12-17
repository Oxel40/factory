VERDICT: APPROVE

# T-105 round 3 — evaluator

## The round's change, and round-2 item 1

`git diff b3bffe8 b465eeb` is two lines, `src/cli/forward_test.zig:3037` and `:3045`: the logits
stage file and its `SHA256SUMS` row are now written under the literal `"result_output.bin"` instead
of `model_reference.logits_name`. That is item 1 as written — same two sites, the literal the item
named, the other fixture names (`residual_first_name`, `token_list_name`) left on their constants,
every assertion kept. Nothing else moved: no product line, no assert, no new test.

The name is the capture's own, re-measured here: `grep -n result_output
~/.local/share/factory/reference/m3/SHA256SUMS` → `302:59d99ec7…  ./result_output.bin`;
`stat -c '%s'` → `993280` (= 248 320 × 4); `grep -c result_output .../nodes/index.tsv` → `0`;
`fitness/holistic/m3/README.md:52` records `` | `result_output.bin` | f32 | 248320 | the logits | ``.
So plan §96-97's "`index.tsv` row" is indeed false and the constant is right; the helper's doc
comment at `src/cli/forward_test.zig:3014-3018` ("`expected_row` is written as `result_output.bin`,
eight values") is now true of the code — the fixture writes eight f32 LE values and the walk's
vocabulary is 8 rows, which is why `compare` lines up and the line prints `max_abs 8e0 rel_l2 1e0`.

## Plants, this session

One copy of `src tests build.zig build.zig.zon` at `$TMPDIR/t105r3eval`, one
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` pair reused, fresh at the start, one plant per bash
call. Baseline forced run: `Build Summary: 31/31 steps succeeded`, exit 0.

| plant | result |
|---|---|
| `src/model/reference.zig:26` value → `"logits_other.bin"`, fixture untouched (round-2 item 1's plant) | **killed**, 4 tests, `630/634`, exit 1 — the four that read that fixture, each printing `logits missing` where it pins its `logits …` line. The implementer's four names and its line-8 diff reproduce exactly |
| this round's two lines reverted to `model_reference.logits_name`, constant still renamed (i.e. the round-2 fixture) | survives: `31/31 steps succeeded; 634/634 tests passed`, exit 0. The hole was real, and these two lines are what close it |
| `src/cli/forward.zig:321` `softmax_kl(run.expected, run.logits)` → arguments swapped | killed, 2 tests, `632/634`, exit 1 (the two pinned `kl` numbers) |
| `sed -i '259d' src/cli/forward.zig` — the claimed equivalent mutant, `errdefer gpa.free(scratch);` | survives, `31/31; 634/634`, exit 0 — **claim accepted**: `head_run`'s only fallible statement after it is `Buffers.from_slice(memory, &shape)` over the same `Shape`, and `shape()` asserts `total > row_elements >= 1`, so neither `NoMemory` nor `BufferLengthMismatch` is reachable and the free never runs |

The pinned KL literal is real, not restated: for the fixture's `{8,7,6,5,4,3,2,1}` against the
product's eight zeros (softmax = uniform over 8), `sum P ln(P/Q)` computes to `1.0418098099382345`,
the number both the text and the JSON record pin. That also explains why the `differ` fixture pins
the two ids and the verdict but not the KL: reversing the row permutes the same distribution, so
that KL is identical either way and pinning it would tell nothing.

## Plan conformance and the deviations

Round 3 adds nothing beyond the feedback item, and the task's §3 file list and §7 test names are
unchanged in shape (`tests 808`, `fn_lines_max 69`, `assert_density 2.0016835016835017` — no assert
added or removed, matching the round-2 values the item told the implementer to protect). The walk
step of §6.2 is still `while (block < blocks)` with `runs_mixer` as the per-block gate
(`src/cli/forward.zig:584-600`), and `reference_token = 760` matches the capture's `tokens.txt`
(`cat` → `760`).

All four deviations grepped. Deviation 1 quotes `plan.md:130-132` verbatim, and `/usr/bin/time` is
genuinely absent (`ls /usr/bin/time` → `No such file or directory`). Deviation 2's citation is
corrected and re-measured: the bold "this plan proposes one" sentence is at `plan.md:39`, and
`grep -n tolerance plan.md` returns 39, 40, 133, 305 with no number anywhere — the tolerance really
is not in the plan, so there is nothing to carry. Deviation 3's `plan.md:96-97` quote is verbatim
and its three capture greps reproduce (above). Deviation 4 is a pointer, not a claim about this
diff; see Notes for its off-by-one.

## Nits (non-blocking)

- `src/model/output_head.zig:378` — the test comment says "a head row of 2 and 3: the logits are
  4, 8, 11", and the assertion three lines below pins `{5, 10, 11}`, which is what the fixture's
  rows give: rows `{1,1}`, `{2,2}`, `{1,3}` against `{2,3}` are `1*2+1*3=5`, `2*2+2*3=10`,
  `1*2+3*3=11`, and plan §7 says `{5, 10, 11}`. Restate the comment as `{5, 10, 11}` or drop the
  numbers and keep the sentence about the fixture.
- `src/model/output_head.zig:58` — `total += part; // 32 000 for the real model, nowhere near
  maxInt(u64)`. Measured on this tree: `app inspect <shard1> --metadata` prints
  `embedding_length = 2560`, `hyper_connection_count = 4`, `hyper_connection_low_rank = 320`, so
  `hc_dim = 10240`, `row_elements = 10240`, and `parts_of` (`gamma, xn, low, act, gate, mixed,
  input_row`) sums `10240+10240+320+320+10240+2560+10240` = `44160` (`python3` printed `44160`),
  not `32 000`. Write `44 160` or delete the figure — the sentence's point (nowhere near
  `maxInt(u64)`) needs no number.

## Notes

**The gate's mutation row carried no information about this round's change, and the report says so
itself.** `round-3/fitness.md:185-189` ran only the first 67 of 121 mutants ("55 of 56 killed … Only
the first 67 of 121 ran"), and its footer names the region this round edited as never mutated ("113
of the lines are in `/// Test helper` functions … `src/cli/forward_test.zig` 93"). So a green
`no-surviving-mutants 0` proves only that the product lines still pass the old mutants; the evidence
for these two lines is plant 1 and plant 2 above. I did not re-run the 121-mutant pass: the diff
this round is two string literals inside a test helper, which no operator reaches, and the
implementer's four pasted slices are arithmetically self-consistent (34+35+33+19 = 121 generated;
99 killed, 21 non-compiling, 1 claimed).

**Facts re-measured here, not copied.** The capture greps (row 302, 993280, index.tsv 0),
`/usr/bin/time` absent, `tokens.txt` = 760, the config triple above, the `44160` part sum, the KL
literal, and the three plants. What I did not re-measure is the real-model forward pass itself
(~150 s per run): the acceptance line was run by round 2's evaluator on a tree whose product files
are byte-identical to this one (`git diff b3bffe8 b465eeb` touches no product line), and this
round's `fitness.md` advisory section prints the same `logits max_abs 7.698652029037476 rel_l2
0.6459219603396198`.

**Report-only citation slip, no cycle cost.** Round 3's Deviation 4 says round 1's "deviations 2 and
4" are the `top_tokens` signature rewrite and the `tokens.txt` fix. In `round-1/implementer.md`
those are deviations 3 and 4; round 1's deviation 2 is "only warm was measured", which round 2
withdrew (cold is measured in `round-2/implementer.md`). Both facts Deviation 4 names do exist in
round 1's list, and the plan already reads `tokens.txt` at `plan.md:36` and `:129` (it was revised
during the build), so nothing in the tree is affected — a run report is the only file that carries
it, and the implementer's fix there would be a report edit, not a `src/ tests/` change.

**Two gaps neither the round nor a nit can reach, for the retro rather than the backlog.**
(a) The logits tolerance the task's first acceptance clause names is still unset:
`fitness/holistic/m3/README.md:117` still says "The logits' tolerance (T-105) is set when T-105 is
planned", the plan proposes none (`grep -n tolerance` → no number), and `fitness/` is outside every
role's writable paths, so no round can set it. The measured line
(`max_abs 7.699`, `rel_l2 0.646`, `kl 0.992`, `top1 220`, `reference_top1 220`, `match`) is what the
record carries. (b) `fitness/run.sh:159-165` derives its four M3 metrics from `layer`, `ffn` and
exit status only, so a run that printed `{"checkpoint":"logits","missing":true}` would keep
`forward_ok`, `forward_layers`, `forward_rel_l2_layer0` and `forward_routes_matched` exactly as
they are. The four unit tests are therefore the whole pin of the logits read — which is why closing
item 1 mattered, and why a name drift between the fixture literal and the real capture would be
caught by no gate.
`src/cli/report.zig:210` `assert(numbers.diff.max_abs >= 0)` stays dead (compare.zig:41 takes
`@abs` before the running worst, and `compare` already asserts `worst >= 0`), and it must stay:
`density_asserts 1189 / density_functions 594` = 2.0017 over a `>= 2` floor, so deleting one assert
answers 1188/594 = 1.9983 and fails the gate.
