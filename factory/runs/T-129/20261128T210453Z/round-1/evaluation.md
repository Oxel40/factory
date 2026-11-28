VERDICT: APPROVE

## What I re-measured (own commands, this session)

Acceptance, `5e0ef74` → working tree, three files:

- **Code unchanged (the load-bearing check).** For each file
  `sed -E 's#[[:space:]]*//.*##' <f> | grep .` then `cmp` against the same transform of
  `git show 5e0ef74:tests/golden/<f>`: `ops_test.zig`, `conv1d_test.zig`, `gdn_step_test.zig` all
  byte-identical. Independently, extracting every string literal
  (`grep -oE '"(\\.|[^"\\])*"'`) differs only in `ops_test.zig`, and only by two literals that sat
  *inside deleted comments* (`"at most what is left"`, `"it fits"`) — so every README needle
  literal is byte-for-byte the base's.
- **No line citation in a comment.** The acceptance form (literals blanked) prints 0 for all three
  after-files (base: `ops_test` 0, `conv1d_test` 2, `gdn_step_test` 3). Remaining `path:N`
  occurrences anywhere in the three files: 3 + 3 + 3 = 9, all inside the README needle literals
  (`ops_test.zig:445-447`, `conv1d_test.zig:616,619-620`, `gdn_step_test.zig:496,501,503`).
- **Comment-only lines.** `grep -c '^[[:space:]]*//'`: 165→65, 82→38, 126→76; sums 373→179, a fall
  of 194, over half. Matches the report (the plan's 40/181 is superseded by deviation 3; the
  report states the real 38/179).
- **Scope.** `git diff --stat 5e0ef74`: only the three listed files plus `factory/runs/…`. No
  `src/`, `bench/`, `build.zig`, `ops/README.md`, no `.bin`, `tests/equivalent_mutants.jsonl`
  untouched. `test "..."` blocks per file 14/22/14 before and after.
- `zig fmt --check` on the three files: exit 0 (so all three still parse). `awk 'length > 100'`:
  no output. `bash fitness/symbols.sh . …/Strata`: `symbols 885 bad 1`, the one bad name
  `src/cli/inspect.zig:134 dual_hidden_size` — outside this task's list, the base's, so the task's
  "fix every name symbols.sh lists in these files" has nothing to fix here.

## Citations the sweep wrote — verified in the reference tree

- `ggml_compute_forward_ssm_conv_f32` (`conv1d_test.zig:74-75`): defined and called in
  `…/ggml/src/ggml-cpu/ops.cpp`. The kept claim "summing taps 0..3 in tap order with
  `float sumf = 0.0f`" matches that function's loop (`sumf += s[i0 + i1*ncs] * c[i0 + i1*nc]`).
- `llm_build_delta_net_base::build_delta_net_autoregressive` and
  `ggml_compute_forward_sum_rows_f32` (`gdn_step_test.zig:136-138`): both exist
  (`src/models/delta-net-base.cpp`, `src/models/models.h`; `ggml-cpu/ops.cpp`). The shortened
  claim at `:158-159` ("the sum runs over dimension 0 of the state, so `column` indexes dimension
  1 and `row` the other") matches `ggml_compute_forward_sum_rows_f32` (it sums `ne00` per `i1`)
  and the code's own indexing `state_base + row + column * head_size`. `:170`'s graph text
  matches `s = add(s, mul(repeat(k), transpose(d)))` then `sum_rows(mul(s, q))` in that function.
- `gdn_step_test.zig:57` "The step scale the reference graph multiplies `q` by, `1/sqrt(head_size)`":
  `build_delta_net_autoregressive` has `const float scale = 1.0f / sqrtf(S_k); q = ggml_scale(q, scale);`,
  and the file uses `step_scale` only at `:179` on `q`.
- `gdn_step_test.zig:60` "the worst the two cases measure, reached by case 1 in its state section":
  `measured_ulp = {8, 4_096}`, `measured_index = {202, 80_049}`, `state_out_at = 768` — case 1's
  worst is in the state section. True, and it drops the plan's false "11 ulps".

## Deviations audited against plan.md (all four, grepped)

1. `ops_test.zig:11` "byte budget" → "byte total": `tests/golden/ops_table.zig` holds
   `total_bytes` (`:83`) and `total_sentence` (`:91`) and no budget constant; the budget
   `op_file_bytes_max` is defined in `ops_test.zig:36`. The fence's text
   (`plan.md:186`) was false; the correction is true.
2. `ops_test.zig:461` "nine programs' ten stdouts" → "ten programs' eleven stdouts":
   `tests/golden/gen/run.sh:124` lists 10 generators; stdout is appended at `:272` (loop over
   `rms_norm matvec swiglu`, 3), `:275` (`matvec --accuracy`, 1) and `:278` (loop over
   `mrope router conv1d gdn_step dense_attn hc_mix ple_rows`, 7) = 11. Corrected from the false
   fence text (`plan.md:636`), and the number is measured, not recalled.
3. `conv1d_test.zig` header sentence deleted: of the four tests that call `ops.conv1d`
   (`:362, :386, :427, :452` — my `grep -n` agrees with the report), the one at `:411` fills only
   `section(1, …)` (case 1, not "the same two cases") and asserts `agreed == 0` (it does not
   compare "with that record"). The base sentence was false as a whole; the task orders deletion
   or correction, not rewording. The file still says it exercises the op, at `:110`.
4. `gdn_step_test.zig:21` trailing `// the three the shared harness holds` dropped: a cut, allowed.

The report's three "plan is wrong, not acted on" records also check out: `git grep -nE 'bin:[0-9]'
5e0ef74 -- tests/golden` prints nothing (plan §7 item 4's `rms_norm.bin:27-32`, `q4_0.bin:54`,
`q4_K_65536.bin:11500-11505`, `ops/conv1d.bin:26`, `ops/conv1d.bin:21` exist nowhere, at base or
now); plan §4.2's "four copies" is really five `// 4 097, one past …` comments in two wordings
(`5e0ef74` lines 312, 319, 326, 369, 404), of which the after-file keeps one of each (`:250`,
`:255`); plan §4.3's "11 ulps" contradicts the file's own `measured_ulp`.

## Mutation / negative checks

The tool planted nothing (`mutants_planted 0`, "no src/ or tests/ line changed"), which is correct
for a comment-only diff — no survivor to kill, nothing to claim. Because that gate carries no
information here, I confirmed by hand that the check which *does* carry it can fail. In a scratch
copy of the three after-files, the comment-strip `cmp` against the base flagged all three plants:
a flipped `file_checksum` literal (exit 1), a changed README needle `"qwen4exp.cpp:920"` →
`:921` (exit 1), and a deleted `const decay = @exp(…)` statement (exit 1). Nothing in the tree's
code differs from the base, so no behavioural mutant exists to plant.

## Nits (non-blocking)

- None

## Notes

- The round's gates `no-surviving-mutants` (vacuous: 0 planted) and the count gates carry no
  evidence by themselves; the evidence for this change is the comment-strip identity, reproduced
  above and shown to fail on plants.
- Two sentences the cut left with a dangling referent — wording only, both true, so no cycle is
  worth spending on them: `gdn_step_test.zig:238-239` "…and neither reads a second case" (three
  cuts are tested, no antecedent for "neither", inherited from the base's longer sentence) and
  `ops_test.zig:7-8` "the case tables and comparison helpers **those files** share" (the base's
  "those files" named `rms_norm_test.zig`/`swiglu_test.zig`/`matvec_test.zig`, which the cut
  removed). Also inherited and imprecise rather than false: `ops_test.zig:283` "`>` and not `>=`
  on both" — the input below pins the element bound; the row bound at 16 is pinned by the
  `matvec.bin` walks earlier in the same file (`compare.zig:99-135`, `row_count = 16`).
- The report's Deviation 3 wording is loose: test `:352` asserts every slot *agrees*
  (`moved == 0`), not "no slot agrees". Its conclusion still holds on test `:411`.
- The implementer's own Concerns are backlog material, not findings here: 17 comment citations
  remain in the sibling golden test files (T-116's/T-115's halves), and the 9 surviving needle
  literals in these three files have no gate that says they must move with a generator's printed
  citation — `line_citations` only tracks the count.
