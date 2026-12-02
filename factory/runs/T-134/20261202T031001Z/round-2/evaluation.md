VERDICT: REVISE

The Zig side is finished and the golden data is real: 13 matvec cases, one per format the model
uses, each with the `vec_dot` section its header names. What is wrong is the prose the round left
behind when it changed how operand b is drawn, and one plan-named pin that was not shipped.

1. `tests/golden/gen/ops_common.h:855-858` (`print_model_metadata`) writes a sentence that this
   round made false, and it is in the committed `tests/golden/ops/README.md:119-121`: "`rng_seed +
   case_index + case_count` for operand b, where `case_index` is the 0-based row of the case table
   above". This round replaced that rule with the row's `vector_stream` field
   (`ops_common.h:132`, used at `ops_common.h:735`), and all 13 matvec rows hold `8u`
   (`tests/golden/gen/matvec.c:29-41`). I parsed the committed `matvec.bin`: all 13 operand-b
   sections are byte-identical, and the README's formula would name streams 9…20 for rows 2…13. So
   the sentence is false for 11 of the 15 first-framing rows, and it hides the one fact a reader of
   this file needs: the 13 formats are all dotted with the *same* input vector. Rewrite the heredoc
   to the layout the code has — operand a from `rng_seed + case_index` (only the SwiGLU row draws
   it), operand b from `rng_seed + 7` for the RMSNorm row, `rng_seed + 8` shared by the 13 matvec
   rows, `rng_seed + 13` for the SwiGLU row — and regenerate (`bash tests/golden/gen/run.sh`).
2. `tests/golden/ops_test.zig:487-489` pins 3 rows of the accuracy table; plan §7 dictates 13 ("the
   accuracy table's 13 needles"). Measured: in a copy of `src tests build.zig build.zig.zon`,
   deleting the other 10 row texts (`| matvec.bin | iq3_s | \`16\` | \`2560\` | q8_K |
   \`0.0740405\` |` and nine more) from `tests/golden/ops/README.md` left `zig build test` at
   `827/827 tests passed`, exit 0. No test checksums the README, so ten of the 13 figures the task
   promises in the table are unpinned — a generator that printed another format's difference into
   any of those ten rows would go unnoticed. Add the 10 needles, exactly as `matvec.c` prints them.
3. `tests/golden/ops_test.zig:471-475`: five comments name the format of the *next* fixture, not
   their own. `blk.0.ffn_down_shexp.weight` is the iq4_nl case (comment says q5_K),
   `blk.0.ffn_gate_exps.weight` is iq3_xxs (says iq4_nl), `blk.1.ffn_gate_exps.weight` is iq2_s
   (says iq3_xxs), `blk.1.ffn_down_exps.weight` is q2_0 (says iq2_s), and
   `blk.4.ffn_up_shexp.weight` is q5_K (says q2_0) — the order `tests/golden/gen/matvec.c:29-41`
   and README:99-103 give. Relabel the five.
4. `tests/golden/gen/ops_common.h:124`: the `case_index` comment says "the first framing's table of
   `first_framing_case_count` rows". That constant is 7 and is now only the stream base; the table
   has `first_framing_row_count` = 15 rows and `case_index` runs to 13 (`ops_common.h:142,145,641`).
   Name the right constant.
5. Nothing pins the shared-vector layout the README will claim after item 1. In
   `tests/golden/matvec_test.zig:417` (`the quantized input vector is not the vector itself, …`)
   the file's 13 operand-b sections are walked already: compare them and pin `13 equal`, and pin
   that they differ from the RMSNorm and SwiGLU operand-b sections (`rms_norm.bin`, `swiglu.bin`).
   `compare.zig`'s whole-file checksums catch a *change* to those bytes; nothing states the
   equality, and `fitness/mutate.sh` plants nothing in `.c`/`.h`, so no gate covers it.
6. Record what the round actually chose, in `## Deviations from the plan`: plan §2 (lines 30-32)
   and §3 (line 46) dictate `first_framing_case_count` defined from `matvec_format_count` as
   `1 + 13 + 1 = 15`, and §9 says the second- and third-framing files' bytes move because their
   streams are numbered from it. The shipped design freezes it at `7u`, adds
   `first_framing_row_count`, gives the matvec rows one shared `vector_stream`, and leaves the seven
   second-framing files untouched (`tests/golden/ops_table.zig`: only `rms_norm.bin`, `matvec.bin`
   and `swiglu.bin` change length). The choice is defensible and is argued in code at
   `ops_common.h:136-141`; it is not in the report's list of five deviations.

## Nits (non-blocking)

- None

## Notes

Mutation and plants. `fitness.md:98-102`: 25 planted, 25 killed, 6 did not compile — informative,
including the 9 `golden-byte` mutants over the three changed `.bin` files. No new lines in
`tests/equivalent_mutants.jsonl` (35 lines, unchanged), so no equivalence claim to judge. Hand
plants of my own in a copy under `$TMPDIR` (baseline there: `31/31 steps succeeded; 827/827 tests
passed`, exit 0; the `failed command:` lines and the `expected this output` block come from
`src/model/testing.zig`'s `probe_aborts` children and appear in a green tree):

- swapped the two `[]const f32` arguments at `tests/golden/matvec_test.zig:165` → 1 test failed.
- checked the F16 `vec_dot` section with the BF16 top-16-bits rule (`matvec_test.zig:396`) → failed.
- Q8_K `bsums` grouped over 15 quants instead of 16 (`matvec_test.zig:349`) → the `stored == sum`
  assert panics, so the 16-quant grouping and the 292-byte block layout are pinned.
- dropped `vec_dot_bytes` from `consumed` in `tests/golden/sample.zig:205` → 15 failed, 3 crashed:
  the framing test really reads the new section (task acceptance item 3).
- removed the 10 unpinned accuracy rows from the copy's README → survived (item 2).

Acceptance items. "Every format the model uses": `app inspect` on shard 1, built from my copy this
session, prints exactly 13 types (`iq4_nl, iq3_xxs, iq2_s, iq3_s, q2_0, q6_k, bf16, iq4_xs, q5_k,
q4_k, f32, q8_0, f16`), matching the 13 case rows and the 13 accuracy rows. Byte-for-byte
regeneration is the `golden-regen` gate's own work (`fitness/run.sh:232-270`: `run.sh --out` into a
scratch dir, `diff -rq` of `ops/` and `quant/`, README compared apart from its `Strata commit:`
line), and it passed this round; my own re-run was impossible in the sandbox — `mktemp` for the
build stage under the shared `$TMPDIR` failed with `Read-only file system`. Existing
`matvec_test.zig` passes and is now 13-format.

Deviations audited: all five grepped. Item 1 is real — `UnknownTensorType` appears nowhere in `src`
or `tests`, and `src/gguf/tensor_type.zig:105` answers `UnsupportedTensorType`, as the report says.
Items 2 and 3 are real: neither `the case framing prices the quantized input vector` nor `matvec
per-format bounds` exists in `tests/`; their content is pinned at `ops_test.zig:113-124` and
`matvec_test.zig:32-44`. Item 4 is real: `src/gguf/tensor_type.zig` holds no id 15. Item 5 is
wording about the plan's negative-space sentence; both halves are pinned
(`matvec_test.zig:389, 432`).

Judged and left alone: `check_q8_section`'s tolerances (`miss <= 0.53`, `scale_miss <= 0.001`) are
not slack bounds — the measured worst (`0.524447`, `3.77459e-4`) is pinned by equality at
`matvec_test.zig:413-414`. The `widened 10 / narrowed 3` and `kept 1 / rewritten 12` counters pin
the `vec_dot_type` distribution and the F32 identity. The three checks over one bound
(`BoundTooLoose`, `widened`/`narrowed`, `expectApproxEqAbs`) are redundant but all true, so they
cost a line, not correctness.
