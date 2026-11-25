VERDICT: REVISE

The diff is two files: `tests/golden/gen/dense_attn.c` (new, 738 lines) and `tests/golden/gen/run.sh`
(`+15 -11`). The generator does not run to completion, and nothing in the repository reads what it
would write. Both acceptance items of the task fail: `run.sh` aborts (and destroys the committed
golden README on the way), and the README section it would print contains citations that are wrong.

1. **The change produces no golden data and no test.** `git diff --stat 3aa3e3e` over `src tests
   bench build.zig` lists only the `.c` and `run.sh`: there is no `tests/golden/ops/dense_attn.bin`,
   `tests/golden/ops/README.md` is untouched (still says "the four kinds this framing holds" at
   `tests/golden/ops/README.md:65` while `run.sh`'s heredoc now prints "five kinds"), there is no
   `tests/golden/dense_attn_test.zig`, and `tests/golden/ops_test.zig` gained no
   `@embedFile`, length assert, budget line or needle. `fitness.json` confirms it: `tests` is still
   387, `zig_files_changed 0`, `mutants_planted 0`. Write the missing half: the `.bin` and
   regenerated README (item 2's run), the test (item 8), and the `ops_test.zig` pair of asserts
   beside `gdn_step_bin` (`tests/golden/ops_test.zig:40-46, 62-70, 172-180`).

2. **`tests/golden/gen/dense_attn.c` aborts; running `run.sh` now truncates the golden README and
   dies.** I compiled it with `run.sh`'s exact flags (objects built in `$TMPDIR`, the tree untouched)
   and ran it on the two shards. Three aborts, in order, none of them reaching `write_attn_file`:
   - `ggml.c:5513 GGML_ASSERT(mask->type == GGML_TYPE_F16) failed` — `dense_attn.c:456` passes the
     f32 `mask_t` to `ggml_flash_attn_ext`, which insists on f16 (verified in
     `third_party/llama.cpp/ggml/src/ggml.c:5511-5513`).
   - `ggml.c:3730 GGML_ASSERT(ggml_nelements(a) == ne0*ne1) failed` — `dense_attn.c:460` reshapes the
     flash node to `[6144, 1]`, but `ggml_flash_attn_ext` returns `{v->ne[0], q->ne[2], q->ne[1],
     q->ne[3]}` (`ggml.c:5526`) and the `ggml_transpose(v_p)` at `:453` makes `v->ne[0] == n_kv`, so
     the node holds 168 elements.
   - `ggml.c:2264 GGML_ASSERT(ggml_can_repeat(b, a)) failed` — this one is **the op itself**:
     `dense_attn.c:176-177` builds the gate as `[256, 24]` and `ggml_mul` of `[6144, 1]` by `[256, 24]`
     is refused. Plan §2/§4.3 is right and the code is wrong: make it
     `ggml_new_tensor_2d(ctx, GGML_TYPE_F32, attn_q_values, 1)`, which is what the `ggml_cont_2d` of
     `qwen4exp.cpp:816` hands the model, so `ggml_mul` needs no broadcast.
   The first two are inside the flash-graph listing, which plan §2 never asked for (the generator
   builds the nodes of the `else` branch only) and whose kernel is not even linked by `run.sh`'s
   compile lists — delete that listing (`dense_attn.c:445-470`, `print_node_table`'s second call,
   `:583-590`) rather than fixing it, and keep the prose about the flash route. Then verify
   `bash tests/golden/gen/run.sh` exits 0 and reproduces every byte: note that `run.sh:211`
   truncates `"$out_ops/README.md"` *before* the generator loop, so a failing run leaves the tree
   with a partial README and missing `.bin` files — never run it until the generator exits 0, and
   check `git status --short tests/golden/ops/` afterwards.

3. **The third case records no mask at all — the task's "one case where a mask hides the later
   tokens" is missing.** `dense_attn.c:665` sets `tokens = n_kv - 1` for every case, and
   `fill_causal_mask` (`dense_attn.c:288-294`) writes `column <= tokens ? 0.0f : -INFINITY`, so with
   `tokens == n_kv - 1` every column is visible; the `-INFINITY` branch is dead in all three cases.
   With items 2 fixed, the run prints, for the case the table labels `causal`:
   "The causal mask hides 0 of its `7` columns". `check_case` (`dense_attn.c:318-341`) cannot catch
   it because it accepts `hides == 0`. Do what plan §4.2 says: put the query at position 3 of the 7
   rows so mask rows 4..6 are `-INFINITY`, record that position where a reader can see it (item 7),
   and make `check_case` refuse `hides == 0` for the masked case.

4. **The head mapping — the thing this file exists to record — is asserted in prose, not measured.**
   Plan §4.4 asks for `measure_head_map`: one probe run (K all `0.0f`, mask all `0.0f`, gate all
   `1.0f`, V of kv head 0 all `1.0f` and of kv head 1 all `2.0f`), classify each head's 256 values
   with `same_values`, and print the 24 `reads[]` plus the line
   `head 0..11 -> kv 0, head 12..23 -> kv 1`. The file prints only the ggml rule
   (`dense_attn.c:497-509`); no `measure_head_map` exists.

5. **Facts printed into the README are wrong.** Plan §6 step 5 (`sed -n 'Np'` for every `file:line`)
   was never run. Each of these is what the grep or `sed` in this tree actually prints:
   - `dense_attn.c:518` `strata-iq3_s.json:28`: line 28 is ` ]`; `"--kv"` is line 24 and `"int8"`
     line 25.
   - `dense_attn.c:503-504` "`i02 = i12 / r2` and `i03 = i13 / r3` (:1237-1238 … mmq.cpp:1045-1046
     and repack.cpp:2265)": grep finds them at `ggml-cpu/ggml-cpu.c:1220-1221` and
     `ggml-cpu/repack.cpp:4226`; `mmq.cpp` has no such line at all (`:1186-1187` for `r2`/`r3` is
     correct).
   - `dense_attn.c:229, 556-557` `ggml_mul_mat(v, kq)` "of :2705", the permute "of :2711", the
     `ggml_cont_2d` "of :2714": in `llama-graph.cpp` they are :2704, :2713 and :2716 (:2705 is the
     `cb`, :2711 a `}`, :2714 blank).
   - `dense_attn.c:553` "`ggml_nrows(k_inp)` of :747": `qwen4exp.cpp:747` is
     `zeros = ggml_fill(ctx0, zeros, 0.0f);`, and `ggml_nrows(k_inp)` does not appear in that file.
   - `dense_attn.c:570-575` `ops.cpp:5621-5630` ("skips a row whose scores are all `-INFINITY`"),
     ":5649" ("scales the row only when the scale is not 1.0f"), ":5657" ("takes the row maximum"),
     ":5679-5681" ("scales the row by `1/sum`"): `:5621` is the `wp` declaration, `:5649` is
     `if (use_f16) {`, `:5657` is `}` and `:5679` is a sinks line; the real ones are `:5647`
     (`ggml_vec_scale_f32(ne00, wp, scale)`), `:5667-5668` (`ggml_vec_max_f32`), `:5682`
     (`sum = 1.0/sum`) and `:5683` (`ggml_vec_scale_f32(ne00, dp, sum)`).
   - `dense_attn.c:500, 506, 525` cite this repository: `src/ops/dequantize.zig` does not exist (the
     file is `src/quant/dequantize.zig`); `src/ops/router.zig` is 314 lines, so `:493-500` cannot
     exist; `src/model/config.zig:155-162` is `check_architecture` — the head-count refusal is
     `src/model/config.zig:227`.
   Re-derive every `file:line` from the file with `sed -n 'Np'` and paste the line, as plan §6 step 5
   says, or drop the citation. (`ggml.h:2506-2509`, `ggml.c:3333/3348/4152/4157/4167/4169`,
   `ggml-cpu.c:1186-1187`, `vec.cpp:11, 531, 553`, `vec.h:1278-1306`, `llama-arch.cpp:255-277`,
   `llama-hparams.h:224`, `llama-context.cpp:229-230, 3661, 3732-3734`, `generate.cpp:3731, 4719,
   4723`, `layer.cpp:205, 833-834`, `kv_q8.hpp:22`, `llama-graph.cpp:29, 39, 41, 760, 772, 786` and
   `qwen4exp.cpp:783, 794, 808, 812-816, 819, 838, 843-845, 849, 852, 855, 412, 682` all check out —
   fix the six above and re-check the rest.)

6. **The file's own byte arithmetic is a false claim.** `dense_attn.c:28` says "the three cases cost
   247 792 bytes"; with the counts the file declares the cases cost `78 036 + 103 788 + 103 788`, and
   after the item-2 fixes the run writes **285 612 bytes** (`wc -c dense_attn.bin`). The same
   comment's per-case figure `16 + 77 824 + 28 + 25 920 = 103 788` cannot give 247 792. Because the
   per-case counts now vary, `tests/golden/ops_test.zig`'s budget comment
   (`:50-55, 172-176`, currently "2 084 336 in all", "the seven files") must gain this file's real
   length.

7. **The block map departs from plan §4.1 and that hides item 3.** The aux section holds only the
   mask (no head counts, no `n_kv`, no query position — `dense_attn.c:277-283`), and the elements and
   output sections change length per case (`attn_input_elements_at`, `attn_output_elements_at` at
   `:67-71`), with the scores and softmax weights added to the output section. That is legal for
   `read_op_case` (it prices each header on its own), but it drops plan §4.1's `query_pos`, which is
   the only record of *which position* a case stands for — exactly the number whose absence makes the
   mask of case 2 a no-op. Either restore plan §4.1's map (four scalars plus the mask in aux, fixed
   7 rows, output = the 6 144 gated values), or keep this map and record the query position, and say
   in the round report which of the two was chosen and why; either way `run.sh:197-200`'s three
   framing rows must then describe what is really recorded.

8. **The test must pin behaviour, not restate the header.** Write `tests/golden/dense_attn_test.zig`
   with plan §7's items, and note that plan §3's "build.zig unchanged" is false: `build.zig:77-88`
   lists every golden module by hand, so add
   `.{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = false }` (no product attention exists
   — §9 forbids `src/ops/attention.zig` — so the test carries its own Zig recompute). The ulp bound
   must be pinned by equality to the measured worst (`assert(worst == dense_attn_ulp_max)`, never a
   slack), the mask must be pinned from all three sides (1 visible, 4 visible, 7 visible), the head
   map must be pinned elementwise against both the right kv head and the wrong one, and the framing's
   refusals must be built in the test's own buffer (`UnknownOp` for `op_id 5`, `EmptyOpCase` at
   `aux_count = 0`, `TooManyOpElements` at `99_585`, `TooManyOpAuxValues` at `513`,
   `OpCaseCountTooLarge` for four cases against `op_case_count_max = 3`). Keep the case counts as
   literals, and the container-scope offsets and `dense_attn_ulp_max` as literals too — those are the
   lines the round's mutation pass can plant in once a `.zig` file changes.

9. **The rng stream comment is false and the base collides.** `dense_attn.c:79` sets
   `attn_stream_base = 2*first_framing_case_count + 6 = 20`, and its comment (`:76-78`) lists "the
   recurrent pair's 19 and 20" then says "Case 0 draws 20" — `gdn_step.c:71` is
   `step_stream_base = 2u*first_framing_case_count + 5u` = 19 and its second case draws `+1` = 20
   (`gdn_step.c:454`). Use 21 for the base (so "after every earlier generator's" is true), or state
   the reuse.

## Nits (non-blocking)

- None

## Notes

- The round's `no-surviving-mutants` gate was vacuous, not evidence: `fitness.json` records
  `zig_files_changed 0`, `mutants_generated 0`, `mutants_planted 0`, and `fitness.md` prints
  "Mutation: not applicable". The analyzer counts `.zig` only, so `loc 20429` and
  `line_length_max 100` are unchanged by the 738-line C file as well.
- Measurements in this evaluation came from a scratch build in `$TMPDIR` (the tree was not written):
  the ggml objects of `run.sh:44-77` built in ~19 s; `zig cc <run.sh cpu flags> -UNDEBUG
  tests/golden/gen/dense_attn.c $build/*.o $build/cpu/*.o -o $build/dense_attn -lm -lc++
  -Wl,--gc-sections` compiles clean; the unmodified binary aborts at `ggml.c:5513` having written
  nothing. After the two scratch-only fixes in item 2 (f16 mask for the flash listing, `flash` used
  unreshaped) plus the gate-shape fix, the run exits 0, writes 285 612 bytes, and is byte-identical
  across two runs (`ea5041af…` twice) — so the dense node sequence and the byte determinism are
  sound; the mask case is not.
- No `round-1/implementer.md` exists (the orchestrator logged "round 1: implementer timed out"), so
  the layout deviation of item 7 is unrecorded.
- Plan-side, not the implementer's: plan §3's `build.zig | unchanged` and `tests 397` are wrong
  (modules are listed by hand at `build.zig:77-88`; the count comes from `test` declarations, and
  the C file adds none), and Appendix C's `op_id_*` constants in `sample.zig` contradict the file —
  the existing ids are constants of their own test files (`conv1d_test.zig:22`), and
  `sample.zig:277-281` says so; the only `sample.zig` line this task can touch is that comment,
  whose "four case kinds" becomes five.
