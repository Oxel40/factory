VERDICT: REVISE

1. **The generated README misstates the conv case's own header.** `tests/golden/gen/ops.c:1486`
   passes `conv_head_channels` for `element_count`, so `print_conv_readme` writes
   "`{op_id, element_count, aux_count, output_count} = {2, 128, 512, 128}`" into
   `tests/golden/ops/README.md` (committed file, `tests/golden/ops/README.md:232-233`). The file's header is
   `{2, 512, 512, 128}` — I read the bytes (`16 + 512·4 + 512·4 + 128·4 = 4 624` per case), as do
   `tests/golden/conv1d_test.zig:110-112` and the plan's own byte map (plan.md:61
   "`element_count` | `u32` | `512` - the window: 4 columns x 128 channels", plan.md:251, plan.md:309
   "header is `(2, 512, 512, 128)`"). The same sentence then says the first section holds 512
   values, so the paragraph contradicts itself. Fix: the second printf argument at `ops.c:1486` is
   `conv_window_elements`, not `conv_head_channels`; re-run `tests/golden/gen/run.sh` so the README
   is regenerated (the committed README is currently the output of the wrong argument — I verified
   that by re-running it). This is a REVISE item and not a nit because acceptance item 3 is "the
   README names … every parameter's value", nothing in the suite reads that paragraph, and the
   mutation tool cannot reach C code: the defect survives every gate.
2. **Pin the tuple with a needle, so the fix cannot silently regress.**
   `tests/golden/conv1d_test.zig:497-504` (`the README names the sources and every parameter the
   case is built from`) checks only source paths, ggml call names and metadata keys; a wrong value
   in the README passes it. Add `"element_count, aux_count, output_count} = {2, 512, 512, 128}"` to
   that needle list — the string the fixed generator must print — alongside item 1.
3. **A false fixture comment left by the moved limit.** `tests/golden/mrope_test.zig:431` reads
   "128 positions at 4 bytes each" for the `at_limit` buffer whose header at :435 declares 512
   positions; `16 + 4 + 512·4 + 4 = 2 072` only closes with 512. This is Appendix C.3's own text
   (plan line 1462), so the plan carries the error too — change the comment to "512 positions".

## What I measured (all in scratch copies under `$TMPDIR`, base `b77349c45453`)

- **Acceptance item 1, verified independently:** `bash tests/golden/gen/run.sh` in a copy of the
  tree compiled `ops.c` and reproduced all six op goldens byte for byte: `conv1d.bin`
  `f7fd2ca1d77fd4e3…a6c58120`, and `rms_norm`, `matvec`, `swiglu`, `mrope`, `router` unchanged from
  the committed files. The regenerated `tests/golden/ops/README.md` is byte-identical to the
  committed one, so the README's conv prose *is* the output of the committed C.
- **Plan conformance:** every appendix diff applied cleanly to the base, and the tree matches them
  exactly for `sample.zig` (C.2), `mrope_test.zig` (C.3), `router_test.zig` (C.4), `ops_test.zig`
  (C.5) and `build.zig` (C.6) — `diff` of appendix-applied base vs tree is empty for those five.
  Only `run.sh` and `sample.zig`'s module doc differ, which are Deviations 2/3/5. `ops.c` is
  Appendix A.1 plus the one extra `print_conv_readme` paragraph (Deviation 3) and one rewrap.
  Nothing outside the plan's file list changed; no `src/` or `bench/` line moved.
- **Deviation audit (all five grepped, none skipped):** Deviation 1 (A.1 verbatim) holds modulo
  Deviation 3. Deviation 2 (the extra `blank == 0` pair) is real — `grep -c blank` over Appendix
  A.1/C.1 is 0 — and both claims it adds are true (of the 512 kernel words exactly 5 have zero low
  23 bits, 0 are all-zero; I recounted from the bytes). Deviation 3 (extra README paragraph) is
  real out-of-plan prose and is where item 1's wrong number came from. **Deviation 4 is not a
  deviation:** the budget line is in the plan (§2 line 44, §3 step 4 line 236, and C.5 line
  `+ total += conv1d_bin.len;`); its citation "plan.md:527" points inside Appendix A.1's C source,
  and Deviation 3's "plan.md:1331-1332" points inside C.5's needle list. Wrong citations in the
  record, not in the code. Deviation 5's two extra `run.sh` table rows are true corrections: the
  router's second section is indeed "the 10 i32 expert ids" (README's own router section), so the
  base row "`int32_t` positions of a rope or router case, tokens x 4" was already false, and the
  new `element_count` row is true for all three kinds.
- **Every citation re-read from the pinned Strata worktree** (`c77572806996349b…`, which is what the
  regenerated README prints): `src/models/qwen4exp.cpp:33-37, 232, 869-872, 908, 911, 913-914,
  920, 923, 1131, 1146, 1154, 1157, 1167, 1169-1172, 1179`, `src/llama-hparams.h:189`,
  `src/llama-arch.cpp:488`, `ggml/src/ggml.c:5659-5683`, `ggml/src/ggml-cpu/ops.cpp:9703,
  9741-9750, 9748, 9743`. Paths are all relative to `third_party/llama.cpp`, the root the README
  declares for `ggml/src/...`, so the paths are consistent, not the (nonexistent)
  `Strata/src/models/...`. `10 240 = 128·16·2 + 128·48` ✓; kernel tensor `4·10 240·4 = 163 840` ✓;
  rng streams `17`/`18` = `2·case_count+3` with `case_count == 7` (asserted at `ops.c:1652`) and no
  collision with the case table's `0..13`, rope's `14..15` or router's `16` ✓.
- **Mutants.** The tool: 18 generated, 12 planted, 12 killed, 0 claimed equivalent, and 6 of the 18
  did not compile. It plants only outside `test` blocks, so almost none of `conv1d_test.zig`'s 515
  lines were plantable — that file's evidence is hand plants. Eight I ran this session, all killed:
  `conv_dot` window index `(column+1-taps)+tap` → `column+tap` (ABRT, out of bounds); `conv_dot`
  kernel stride → window stride (ABRT); `section()` dropping `number * case_bytes` (3 tests fail);
  `word()` `.little` → `.big` (3 tests fail); test 5's reversed tap order → forward order (fails, so
  `backward == 0` is a live pin); the future column read as the recorded column (fails); the head
  band read as the tail band in test 8 (fails); and one **C plant** the tool cannot reach —
  `ops.c:1388` view offset `first` → `0` — which aborts `assert(carried == conv_state_elements)`
  and fails `run.sh`, so the README's "refuses a tail that is not the window's last three columns"
  is true and the state-after claim is pinned in the generator, not only in the test.
- **Golden bytes:** one hand flip inside case 1's *output* section (byte 8 750, a mantissa bit no
  header sees) fails both the checksum test and `the recorded output is the f32 dot of the four
  window columns that end at the token` — the tests assert behaviour, not only digests.
- **Limits pinned on both sides:** the moved `op_aux_count_max` is exercised at 512 (reads, `aux.len
  == 2_048`) and 513 (`TooManyOpAuxValues`) with literals in `conv1d_test.zig:449-460` and
  `mrope_test.zig:434-452`; `op_case_count_max` at 3 (walks) and 4 (`OpCaseCountTooLarge`); guard
  chains have three two-guard inputs naming the earlier error. Budget `494 960 < 1 048 576` ✓
  (268 272 + 213 152 + 4 288 + 9 248, recomputed).
- **Anchor / vacuity:** `conv1d_test.zig` is its own `addTest` artifact (`build.zig:171-177`), so it
  is compiled and run — my plants failing proves it. `no-vacuous-asserts` 0, and the
  `comptime { assert(...) }` block at :27-33 tiles the file from the header bytes, which is the
  independent shape claim the section tests then judge.

## Nits (non-blocking)

- None

## Notes

- The `no-surviving-mutants` gate is thin for this diff by construction (test-only Zig changes plus
  C plus a golden): 6 of its 18 mutants were rejected by the build and the tool plants nothing
  inside test blocks. The verdict above therefore rests on the eight hand plants and the `run.sh`
  re-run, not on `mutation_score 1`.
- Test 7's `same == channel_count` half is close to a restatement of test 5's forward dot: `conv_dot`
  with `column = 3` never reads column 4, so filling it with case 1's token or with 1e30 cannot
  change `held`. It is still the causal-alignment reading the acceptance item asks for, and the
  non-vacuous companions in the same test carry the claim — `next_differs == 128` (the future column
  *is* read by the next token), and my plant turning `later` into `held` fails it. Causality of the
  golden proper is pinned independently by test 6 (`token × tap 3` for all 128 channels, `first_tap
  == 0`), which uses no `conv_dot` at all.
- Pre-existing, not caused by this change: `run.sh:124` still says "Every f32 value in them is what
  ggml made", which is loose for recorded operands including the conv's window and kernel; the conv
  section corrects it locally ("the window the conv read … the output the conv wrote"), and line 145
  carves out the matvec exact dots. `run.sh:127` is now 142 columns where the rest of that heredoc
  wraps near 90; the README has no line-length gate, so it is cosmetic.
- The mutation tool's golden-byte mutants (3, killed) and my byte flip agree; `tests/equivalent_mutants.jsonl`
  was not touched, so there was no equivalence claim to judge this round.
