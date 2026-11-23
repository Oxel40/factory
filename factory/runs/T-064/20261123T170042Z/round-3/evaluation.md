VERDICT: APPROVE

The four items of `round-2/feedback.md` are in, each measured to bite; nothing §7 of the plan names
is missing any more; scope is the eight files plan §3 lists.

## Round-2 feedback, re-measured this session

All measurements ran in a copy of `src tests build.zig build.zig.zon` at `$TMPDIR/t064e` with one
warm `$TMPDIR/vc` cache, one plant per command, the file restored after each. Baseline in that copy:
exit 0, the nine test binaries run (26 in the router binary: 19 of `router_test.zig` plus 7 of
`sample.zig`).

1. **The four README needles** (`router_test.zig:556-571`). Four needles added:
   `` "`512`, `qwen4exp.expert_count`" ``, `` "`10`, `qwen4exp.expert_used_count`" ``,
   `"expert_weights_scale is held by no metadata key"`, `` "expert_group_count: `0`" ``. Five plants,
   five kills of `the README records the router's parameters and the calls that produced them`:
   (a) `expert_count: \`512\`,` → value gone; (b) whole `scale:` line deleted; (c) whole
   `expert_group_count:` line deleted; (d) `expert_used_count: \`10\`,` → value gone;
   (e) `expert_group_count: \`0\`` → `` `2` `` — the *recorded value* is pinned, not just the key.
2. **§7.12 and §7.13 restored.** Four plants on `tests/golden/sample.zig`, lines this task does not
   change, so the mutation tool cannot reach them:
   - `element_count == 0 or aux_count == 0 or output_count == 0` → `element_count == 0` kills the new
     `a router case with an empty section is refused` (and two mrope tests): the `aux_count = 0` and
     `output_count = 0` halves are load-bearing.
   - `OpCases.init`'s `if (all.len == 0) return error.TruncatedOpCase;` deleted kills the new
     `init("", …)` half of `a cut router file is refused before any section is sliced`.
   - `read_op_case`'s op_id field read `.little` → `.big` kills 11 router tests including the new
     reversed-id header; the same flip on the `aux_count` field kills 12 (planted by accident, kept
     as evidence).
   - `if (op_id != expected)` → `if (op_id != expected and op_id != 1)` (accept the router id under
     any expected id) is killed *only* by `router_test.zig`'s round-3 half — round 2's version of
     that test (the `as_mrope` header alone) passes it. The addition earns its place.
   - The record itself: `round-3/implementer.md` "Feedback addressed" §2 maps all 17 §7 numbers onto
     the file's 19 declarations, and every half it now claims is present in the file.
3. **`id_bytes`** (`:25-28`): now i32-only. Grep of the file after the change leaves it at `:118`
   (`id_at`), `:176` (the aux section of the byte map), `:228`, `:359`, `:362`, `:525` — all i32
   sites — and the six f32 sites use `sample.f32_bytes_per_element` (`sample.zig:26`, public). The
   comment's false half is gone and it names the private copy it mirrors (`sample.zig:291`).
   Equivalent-by-construction at the f32 sites (both widths are 4), so no mutant distinguishes the
   edit; the claim it fixes was the *name*, which is what feedback item 3 was about.
4. **The tail-gap comment** (`:306-307`): experts 274 and 276 of the ladder the same test pins hold
   `7.5 - 263*0.01 = 4.87` and `7.5 - 265*0.01 = 4.85`, i.e. `2 × ladder_tail_step` = 0.02. True.

## Deviations audited against plan.md (all four grepped)

- **Dev 1 is real and the plan is wrong, not the implementer.** plan.md:311-312 dictates
  `OpCases.init(router_bin, sample.op_id_mrope)` answers `UnknownOp`, and plan.md:1410-1413
  (Appendix B) dictates that as a passing `expectError`. `sample.zig:384-386` —
  `init` returns `TruncatedOpCase` only for `all.len == 0` and otherwise always succeeds — so the
  dictated call cannot fail and the dictated test could never have been written as planned. The
  replacement (reader on the 16-byte header by the rope id, plus `next()`) is the closest correct
  form and, per the id-guard plant above, kills a weakening nothing else here kills.
- **Dev 2** (plan.md:313's literal `2` vs `sample.op_id_mrope`): both refuse the file's id `1`.
  Harmless.
- **Dev 3**: the feedback's `` "`expert_group_count`: `0`" `` matches nothing; `README.md:156` reads
  `expert_group_count: \`0\` (no metadata key, read as 0)` with no backtick before the key. The
  implemented needle is the generated text, and plant (e) shows it bites.
- **Dev 4** (carried, §7.14's at-bound header with `output_count = 10`): the output bound is pinned
  by the `24_577` refusal beside it, and round 2 measured that weakening
  `output_count > op_output_count_max` fails the mrope binary. Still harmless.

## Plan conformance, correctness, acceptance

- Diff is exactly the eight files of §3; nothing under `src/`, the first framing
  (`case_spec`, `cases[]`, `read_case`, `Cases`, `case_count_max`, `compare.files`) untouched, and
  `op_element_count_max`, `op_aux_count_max`, `op_output_count_max`, `op_case_count`,
  `op_case_count_max` unmoved as §9 requires. `build.zig` gains the one `router_tests` module, so
  the new file is both registered and referenced.
- **Acceptance 1, measured here:** `tests/golden/gen/run.sh` in the scratch copy exits 0 in 22 s with
  no output, and `diff -rq tests/golden <worktree>/tests/golden` reports no difference — every `.bin`
  (including `router.bin`, sha256 `1ada6839…1413f` on both sides), the tables and both READMEs.
- **Acceptance 2:** `README.md:140-156` records expert count 512 with its key and three source cites,
  experts used 10 likewise, the softmax gating, `ggml_argsort_top_k` + `ggml_get_rows`, the `norm_w`
  normalization with the clamp minimum `6.10351562e-05`, the scale (`is held by no metadata key`),
  and `expert_group_count: \`0\``; the tie paragraph names kept `9` / dropped `10`, cross-pinned by
  the bytes. The `2083` cite (not the plan's `2055`) is what the reference checkout's group path
  sits at, as round 2 verified.
- **Acceptance 3:** every value `write_router_file` writes is ggml's — case 0's logits from
  `graph_matvec` (`ops.c:1167`, `ggml_mul_mat` of the whole bf16 tensor read at :1120), and
  `write_router_case`'s ids, probabilities and weights from `ggml_soft_max` /
  `ggml_argsort_top_k` / `ggml_get_rows` / `ggml_div` via `compute_graph`. Case 1's logits are
  crafted by the task's own design; its outputs are ggml's. `-UNDEBUG` (`run.sh:70-72`) keeps
  `check_router_case`'s assertions live.
- Mutation gate not vacuous: `round-3/fitness.json` records 47 generated, 31 planted, 31 killed,
  0 survived, 0 equivalent, 16 invalid ("did not compile", not "nothing compiled").
  `tests/equivalent_mutants.jsonl` is untouched by this diff, so there is no claim to judge. Twelve
  hand plants on top, all killed (list above), including two golden-byte plants in `router.bin`:
  case 0's slot-9 id `417 → 416` fails 5 router tests (one by `ABRT` inside the top-10 selection
  assert), and case 1's slot-9 id `9 → 10` fails 6, covering the README tie paragraph.

## Nits (non-blocking)

- `tests/golden/router_test.zig:260` — `assert(is_kept(ids, id));` sits inside `for (ids) |id|`, so
  `id` is one of the array `is_kept` scans: the assert cannot ever fire, and its comment ("each id
  of the section is one of the ten") reads like a check. `tests/golden/router_test.zig:268` —
  `assert(id_at(got.aux, 0) != id_at(got.aux, experts_used - 1)); // not ten of one expert` is
  entailed by the pairwise-distinct loop three lines above (`:263`). Delete both: `is_kept` stays
  for its two real uses (`:391` and the tie test's `!is_kept(ids, tied_second)`), and the range and
  distinctness pins at `:257-258` and `:262-264` carry this test's negative space.

## Notes

- The one §7 item still absent from the file is §7.3's / §4.3's literal
  `output_count != element_count`. Nothing is left unpinned without it: the test asserts
  `element_count == 512` and `output_count == 10` for the same two cases (`:218-223`), which entails
  the inequality and refuses a reader that swapped the two fields. I planted no mutant that the
  missing assert would catch and the six `expectEqual`s would not.
- plan §3 asks for `sample.zig`'s `op_output_count_max` and `op_case_count` doc comments to be
  "extended to the second file of the framing", but Appendix C's `sample.zig` hunk (the diff the
  implementer applied verbatim) contains only `op_id_router`. The plan contradicts itself; the
  result is that `op_case_count`'s comment names only "the rope file" now that two files hold two
  cases each. True as written, so no cycle spent on it.
- Retro-facing: plan §7.12 and Appendix B both dictate
  `expectError(error.UnknownOp, sample.OpCases.init(bytes, other_id))`, which cannot fail with
  `OpCases.init` as written (`sample.zig:384-386` refuses only an empty buffer). A future §7 that
  re-dictates that call hands the next implementer an unfalsifiable test; the forms that work are
  `read_op_case(header_only, other_id)` and `walk.next()`.
- `write_router_file` is 120 lines of C against the 70-line guideline. The `function-length` gate
  parses Zig only (`fitness/analyzer/src/main.zig` takes `*.zig`), and the generator's own
  `main` was already 321 lines at the task base, so this is in family with the file, not a new
  break; the plan dictated the block.
- `fuzz_edges` 699 against 638 is tracked only, and this change adds no fuzz test.
- `assert_density` 2.0121 over the 2.0 floor: the new test declares 6 assertions, so the floor has
  ~0.012 of headroom; the nit above, if followed, moves it down slightly and stays clear.
