VERDICT: REVISE

The round-2 gate failures are all fixed and verified independently (`zig fmt --check src tests
build.zig` exits 0; no line over 100 columns in the touched Zig files; `vacuous_asserts 0`; my own
`fitness/mutate.sh` run in a scratch copy: 12 of 12 killed, 8 rejected by the build, 10 s). The
test file is strong: the refusal test pins every limit one past it with literals and asserts the
walk counters, and the round-2 survivor is gone because the threshold it mutated was deleted.

What is missing is the half of the plan that registers the new golden file beside the other
seven. Round 1's feedback item 1 named it; rounds 2 and 3 never mention `tests/golden/ops_test.zig`,
and `git diff --numstat 3aa3e3e0c33a` over `src tests bench build.zig build.zig.zon` still lists no
change to that file.

1. **`tests/golden/ops_test.zig` is untouched, so the new golden file enters no length assert, no
   byte budget and no needle.** Plan §3 (`plan.md:74`, "`tests/golden/ops_test.zig` | `+5 -3` |
   `@embedFile("ops/dense_attn.bin")`, its length assert, the total-budget line and the new README
   needles, as that file already does for the other six"), §7 item 11 (`plan.md:374-377`: "its
   length assert gains `assert(dense_attn_bin.len == 307_380);`, its total gains
   `total += dense_attn_bin.len;` and its needles gain `"dense_attn.bin"`;
   `assert(total < op_file_bytes_max)` then holds at `2 391 716 < 4 194 304`") and Appendix C
   (`plan.md:711-718`) all require it. Do:
   - `const dense_attn_bin: []const u8 = @embedFile("ops/dense_attn.bin");` beside `gdn_step_bin`
     at `tests/golden/ops_test.zig:41`;
   - `assert(dense_attn_bin.len == 307_380);` in the `comptime` block after the `gdn_step_bin` one
     at `tests/golden/ops_test.zig:70`;
   - `total += dense_attn_bin.len;` at `tests/golden/ops_test.zig:179`, and fix the two comments
     that are now false about the tree: `:172-175` ("the fourth, fifth, sixth and seventh files
     add … 2 084 336 in all") and `:180` (`// the seven files together, against the budget that
     holds them`). Measured consequence: `fits_budget(total)` at `:180` today sums 2 084 336 bytes
     over seven of the eight `.bin` files now in `tests/golden/ops/`, so the byte-budget guard
     under-counts the golden set by 307 380 bytes while its comment claims to cover them all.
   - needles `"dense_attn.bin"` and `"Dense attention"` in the `named` array at
     `tests/golden/ops_test.zig:526-557`.
2. **The section-order pin of §7 item 10 is absent everywhere.** `plan.md:369-372`: "Order is
   pinned by offsets, the way `ops_test.zig` does: `rope_section < step_section < attn_section`, so
   moving the new program along `run.sh`'s loop moves the last assert", and Appendix C
   (`plan.md:717-718`) puts that assert in `ops_test.zig`. Today
   `tests/golden/ops_test.zig:569-577` stops at `assert(rope_section < step_section);` and the
   README test in `tests/golden/dense_attn_test.zig:739-770` has no offset assert at all, so
   moving `dense_attn` earlier in `tests/golden/gen/run.sh:221` fails nothing. Add
   `const attn_section = std.mem.indexOf(u8, ops_readme, "## Dense attention (the second framing's
   fifth case kind)") orelse return error.TestUnexpectedResult;` beside `:571` and extend `:577` to
   `rope_section < step_section and step_section < attn_section`; correct the comment at `:563`
   ("the order `run.sh` appends the seven programs' stdout in") and at `:577` ("the step section
   the seventh program appends comes last"): `run.sh:216-223` appends nine stdouts from eight
   programs, and the dense-attention section (`tests/golden/ops/README.md:358`) is the last one.
   In the same §7 item 10, add the case-table-row needle `| dense_attn.bin |`
   (`plan.md:370`; the row exists at `tests/golden/ops/README.md:468,474,479`) to the needles at
   `tests/golden/dense_attn_test.zig:740-763` — it is the only §7 item 10 needle besides the exp
   heading that is missing, and the section's per-case table is what records `n_kv` and
   `query_pos`.

## Nits (non-blocking)

- `tests/golden/dense_attn_test.zig:680-704`: the recompute test prints `report.exact_values` for
  every case and asserts nothing about it. Measured plant in a copy of `src tests build.zig
  build.zig.zon`: flipping one byte of `tests/golden/ops/dense_attn.bin` at offset 150000 (the
  least significant byte of a gate value, case 1's input element 11881) leaves `zig build test`
  exiting 0 with all 19 tests OK, and only the printed line moves — "case 1: 3652 of 6144 values
  exact" where the committed file prints `3653`. Add `const case_exact_values = [_]u32{ 5910,
  3653, 4115 };` beside `case_worst_ulp` (`:113`) and
  `try expectEqual(case_exact_values[index], report.exact_values);` in that loop, so a golden byte
  that shifts one value inside the 3 985-ulp bound still fails a test instead of only a print.

## Notes

- The mutation gate was **not** vacuous this round: 20 mutants generated on the lines changed since
  `3aa3e3e0c33a`, 12 compiled and were checked, 12 killed, 8 rejected by the build; my own re-run in
  a scratch copy reproduced "12 of 12" in 10 s. `tests/equivalent_mutants.jsonl` is unchanged by
  this diff (`git diff --stat` empty for it), so there is no claim to judge.
- Twelve hand plants in a scratch copy whose control plant (`dense_attn_ulp_max` 3 985 → 3 986)
  fails with `expected 3986, found 3985`, proving the copy can fail. Killed: `>` → `>=` in
  `worst_ulp_difference:289` (by the new tie test, `expected 0, found 1`); `minInt(i32) - signed` →
  `+ signed` in `ulp_order:247` (panic); K/V section swap in `rederive_head:320`; `@exp(-gate)` →
  `@exp(gate)`; deleting `for (0..n_kv) |row| weights[row] *= reciprocal;` (`:344`); dropping the
  mask term at `:329`; `kv_of_head(head)` → `mirrored_head(head)` in the per-head loop (`:627`,
  `expected 256, found 0`); widening the maximum scan to `for (0..rows)` (`:334`, the `inf` fill's
  stated purpose, so round-3 Deviation 3's mechanism is true); flipping the aux `query_pos` byte of
  case 2 in the golden file (killed by "each case declares the heads, the rows and the position it
  is run at", `expected 3, found 0.75`). Survived: the golden byte at 150000 (the nit above) and
  `ulp_order:246`'s `signed >= 0` → `signed > 0`, which changes only the order of exactly `0.0f`;
  no compared value in the file is `0.0f` (counted over the committed `.bin`: 0 of 6144 output
  values in each case are zero, ~3 100 per case are negative), so no test can tell that one apart
  and the tool does not plant inside `/// Test helper` bodies anyway.
- Deviations audited against the plan by grep, all four: `grep -c wrong_mapping plan.md` is 0, so
  Deviation 1's claim is true; the §6 step 4 sentence it quotes is verbatim at `plan.md:360`; the
  §7 item 6 text it quotes is at `plan.md:348-353`; plan.md contains no `score[row]` or
  `n_kv..rows` line, so Deviation 3 changes a line the plan does not dictate; §7 item 8
  (`plan.md:359-362`) does dictate only `assert(worst == dense_attn_ulp_max)`, so Deviation 4's
  index pins are additions beyond the plan, disclosed, and they are what kills the `>=` plant —
  accepted. Deviation 2 (the new tie test) is likewise an addition beyond §7, disclosed, and
  kills a real weakening.
- Plan literals that are wrong, implementation right: §7 item 10's needle `"llama-graph.cpp:2660"`
  (`plan.md:370`) does not occur in the regenerated README, which writes `:2660`; the test's
  needle "`ggml_mul_mat(k, q)` at :2660" is the form that exists. Likewise plan §4.3's node list
  omits `ggml_cont(ggml_transpose(v))`; the README and generator cite it at `llama-graph.cpp:2700`,
  which is inside the non-flash branch (`if (!v_trans)`), so the generator is faithful and the
  plan's list was incomplete.
- README citations re-checked against the pinned Strata tree: `llama-graph.cpp` 2591, 2609-2611,
  2632, 2660, 2665, 2694, 2700, 2704, 2713, 2716, 2733; `models/qwen4exp.cpp` 783, 786, 812, 816,
  838, 849, 852; `llama-context.cpp` 3661, 3672-3673, 3732-3738; `generate.cpp` 3731, 4718-4731;
  `strata-iq3_s.json` `"--kv", "int8"` with `"backend": "hip"` at `:37`; `strata-iq3_s.log:7`.
  Every one holds. The `Q`/gate/`K`/`V` offset and section-count sentences the test comments cite at
  `README.md:402-410` are there (403, 406, 410).
- Not findings, recorded so nobody spends a cycle: `assert(report.worst_index < made.len)` (`:289`)
  and `assert(report.exact_values + report.differing_values == made.len)` (`:293`) restate the loop
  just above them; the sigmoid expression is written three times (`rederive_case:379`, and test
  bodies at `:632` and `:655-657`); `dense_attn.c:157,411` cite plan "§4.1"/"§4.2" without a path,
  so a reader of the generator cannot resolve them; `dense_attn_test.zig` is 771 lines against
  plan §3's "~330", the growth being the pins §7 item 8 and round-2's feedback asked for, with
  `fn_lines_max` 65 ≤ 70 so nothing was split to dodge the length gate; `usize_count 123` against a
  previous 44 is a `warn` metric, not a gate.
