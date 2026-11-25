# T-086 round 1 — implementer

## Summary

The golden data for the hyper-connection mix, combine and final mixer is in the tree: a new
generator (`tests/golden/gen/hc_mix.c`) builds the non-fused ggml graph of
`llama_model_qwen4exp::graph::build_hc_mix` (`src/models/qwen4exp.cpp:267-321`), its
`build_hc_combine` (`:323-351`) and the final mixer (`:446-448`) on two cases, writes
`tests/golden/ops/hc_mix.bin` and prints the README section; a new golden test
(`tests/golden/hc_mix_test.zig`, 12 `test` declarations, all 12 of plan §7 items 1-12 by name)
walks both cases through `sample.zig`'s second framing and re-derives the norm, the `silu`, the
mixed stream and the combine in f32. The wiring is the five planned patches: `op_id_hc_mix = 5` in
`sample.zig`, the test module in `build.zig`, the byte budget and section order in `ops_test.zig`,
`hc_mix` in `run.sh`'s generator and README loops, and the total in `gdn_step.c`. Nothing under
`src/` changed.

Commands, all run after the last edit:

```
$ zig fmt src build.zig tests/ ; echo $?      0
$ zig build ; echo $?                         0
$ zig build test ; echo $?                    0
$ bash tests/golden/gen/run.sh ; echo $?      0
$ sha256sum tests/golden/ops/hc_mix.bin
9b80d3e42637bb3ac4d5eecf34489add5032b0e3a79845249cfff8f188a8ba24  tests/golden/ops/hc_mix.bin
$ cat tests/golden/ops/*.bin | wc -c
2837244
```

`run.sh` was run twice in a row; the `.bin` keeps the sha above, and `git status --short
tests/golden/ops/` after the second run prints only ` M tests/golden/ops/README.md` and
`?? tests/golden/ops/hc_mix.bin` — no other `.bin` changed byte for byte.

```
### Mutation: 11 of 11 mutants killed (lines changed since `ca7a1704906b`)

4 did not compile and count for nothing; 13 s.

No mutant survived.
```

(`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation"
ca7a1704906b32e8e9c2a629b987b5fdbc17d975`.) Nothing was claimed in
`tests/equivalent_mutants.jsonl`; that file is untouched.

## Files changed

`git diff --numstat` plus the three new files:

```
1	0	build.zig
2	2	tests/golden/gen/gdn_step.c
16	15	tests/golden/gen/run.sh
107	10	tests/golden/ops/README.md
32	15	tests/golden/ops_test.zig
13	6	tests/golden/sample.zig
?? tests/golden/gen/hc_mix.c
?? tests/golden/hc_mix_test.zig
?? tests/golden/ops/hc_mix.bin
```

- `tests/golden/gen/hc_mix.c` — new, 737 lines (plan Appendix A: 726).
- `tests/golden/hc_mix_test.zig` — new, 667 lines (plan Appendix B: 664).
- `tests/golden/ops/hc_mix.bin` — new, 445 528 bytes, sha256 `9b80d3e4…ba24`, exactly as §3
  dictates; two cases, counts `{5, 33280, 5, 33924}` and `{5, 20480, 5, 23680}`.
- `tests/golden/ops/README.md` — regenerated whole by `run.sh`: 43 252 bytes, sha256
  `69dff4bf4ee5b8020c7c9992f54d3b0e5c0762de1598bcd42e06b6d78e1d98cf` (§3 predicted 42 884 bytes /
  `d0cd4584…`; see Deviations). Its hyper-connection section heading is line 486,
  `## Hyper-connections (the second framing's sixth case kind)`, and it states the summation order
  `((gated[0*2560 + e] + gated[1*2560 + e]) + gated[2*2560 + e]) + gated[3*2560 + e]` and the
  combine's `residual + block*w`.
- `tests/golden/gen/run.sh` — `hc_mix` in `ops_gen` and in the second-framing loop; "nine
  generators", "nine programs", "six second-framing programs"; the file list and the op-per-family
  list in the README heredoc; the framing table's four rows now name the sixth kind.
- `tests/golden/gen/gdn_step.c` — "the nine .bin files this run writes cost 2 837 244 bytes in all".
- `tests/golden/sample.zig` — `pub const op_id_hc_mix: u32 = 5;` and the six-kind prose.
- `tests/golden/ops_test.zig` — `@embedFile("ops/hc_mix.bin")`, `assert(hc_mix_bin.len == 445_528)`,
  `expectEqual(@as(u64, 2_837_244), total)`, `"hc_mix.bin"` in the named-string list, and
  `assert(attn_section < hc_section)`.
- `build.zig` — `.{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = false }`.

## Deviations from the plan

Appendix A and Appendix B were copied and then every claim they dictate about a boundary, a count,
a citation or a set was re-derived against this tree. Six of the plan's claims came out false and
were rewritten; the code, the assertions and the literals are the appendix's.

1. **`:446-449` → `:446-448`** (Appendix A, twice). `sed -n '446,449p' qwen4exp.cpp` prints the
   three call lines and then a blank line, so the call occupies 446-448.
2. **"the highest of those is the dense-attention generator's `attn_stream_base +
   attn_case_count`"** was printed as 17 in the appendix; it is 24. `dense_attn.c:87` defines
   `attn_stream_base (2u * first_framing_case_count + 7u)` and `ops_common.h:131` defines
   `first_framing_case_count 7u`, so 2·7+7 = 21, and `attn_case_count 3u` (`dense_attn.c:78`) gives
   24 — under this file's `hc_stream_base` of 2·7+16 = 30.
3. **"the squares of 10 240 of them sum to under …"** → 2 560. The norm reduces over one stream
   (`qwen4exp.cpp:281` `ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps)` on the `[n_embd, hc, nt, 1]`
   view), so each group is `hc_width` = 2 560 elements, not `hc_dim`. The README sentence now prints
   `the squares of 2560 of them sum to under 2.56e+09`, which is what the drawn stream (absmax
   999.99994) gives.
4. **The fused-node justification.** Appendix A wrote that `ggml_dsv4_hc_pre_gated` /
   `ggml_dsv4_hc_post` have "no reference in this repository to port from". They do: `grep -rn
   dsv4_hc ggml/src/ggml-cpu/` prints 23 lines, including `ggml_compute_forward_dsv4_hc_pre_f32` at
   `ggml-cpu/ops.cpp:11248` and its dispatch at `ggml-cpu/ggml-cpu.c:2106`. The reason this file
   records the plain graph is different and now stated: each fused branch sits behind
   `cparams.fused_dsv4_hc_* && il >= 0` (`:291`, `:336`) — case 1 hands `il = -1`, closing its branch
   by that alone — and each takes the streams and its gate whole and writes one tensor, leaving no
   stage boundary between the gate, the stream mean and the add to record.
5. **silu vs sigmoid code path.** The appendix said both go "through the vectorised path". They do
   not: silu has an `__SSE2__` branch at `ggml-cpu/vec.cpp:390-393` calling `ggml_v_silu`
   (four values through `ggml_v_expf`), while sigmoid is the scalar `op_sigmoid` of the unary
   template, `return 1.f / (1.f + expf(-x));` at `ggml-cpu/unary-ops.cpp:31-33`, reached by
   `unary_op<op_sigmoid>` at `:265-267`. The README sentence and the reference's comment say that.
6. **The per-case README sentence** "every gate of its sigmoid steps is inside the range a `sigmoid`
   returns" is false — the gates run from -13.440826 to 23.037706, and a sigmoid returns values in
   (0,1). It now states what the test checks: every recorded value of the case is finite. Related:
   §7 item 10's alternative weighting `sigmoid(2*inject)/4` does not match the fixture, which
   computes `sigmoid(2*inject/4)`; the test comment now reads `sigmoid(2*inject/4)`, as §7's own
   item 10 sentence says.
7. **Counts §3 dictates, re-measured here:** Appendix A 726 → 737 lines, Appendix B 664 → 667
   (the rewrites above), and the README 35 984 → 43 252 bytes rather than 42 884. `hc_mix.bin` is
   445 528 bytes with the §3 sha256 unchanged, so the byte budget, `2 837 244` and every checksum in
   the tests are the plan's.
8. **Three count/ownership claims outside the appendices, fixed because this change makes them
   false** (same grep the lesson prescribes, `grep -rnE 'eight|first five'`):
   - `ops_test.zig:80` "the widest of the eight" → "of the nine" (the ninth file exists now;
     `gdn_step.bin`'s 1 589 376 is still the widest, which the assert pins).
   - `sample.zig`'s "The first five of those ids are constants of those test files" is false:
     `op_id_mrope` (0) and `op_id_dense_attn` (4) are constants of `sample.zig` itself
     (`sample.zig:284`, `:289`), while `op_id_router`, `op_id_conv1d` and `gdn_op_id` are in
     `router_test.zig:24`, `conv1d_test.zig:22` and `gdn_step_test.zig:26`. Rewritten to name each.
   - `sample.zig`'s new id comment said the input section holds "the block output … for the mix
     case"; case 1's input holds the block output too (its 2 560 values end the section at
     `block_at`), so the sentence now says the streams, the gamma row and the block output, and the
     residual streams only for the mix case.
   Also re-wrapped the two README heredoc paragraphs in `run.sh` that Appendix C.2 left with
   orphan lines ("the / outputs that the / ops of M2, which"), and completed its op-per-family list
   with `ggml_reshape_2d` and `ggml_reshape_3d`, which the graph does use.
9. **Left as the plan wrote it:** Appendix B's `assert(finite <= item.last_byte - item.first_byte)`.
   Strengthening it to `finite * 4 <= …` panics, because `finite` accumulates across both cases
   (67 209 + 44 165 = 111 374 values against one case's 176 676-byte span); the pin that carries the
   fact is the same test's `expectEqual((file_bytes - 32) / 4, finite)`. See Concerns.

## Feedback addressed

Round 1 — none.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` after the last edit:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02755905511811 | >= 2 | 2.0418410041841004 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 420 | no_decrease - | 408 | yes | pass |
| explicit-int-sizes | usize_count | 189 | no_increase - | 135 | no | warn |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-coverage | fuzz_edges | 875 | track - | 842 | no | pass |
| size | loc | 22670 | track - | 21978 | no | pass |
```

The remaining rows (recursion, bounded loops, swallowed errors, dependencies, parse errors,
layering, import cycles, listed areas, real-model inspect, todo markers, allocation-failure tests,
fuzz tests, fuzz, allocation sites) each read 0 or 1 in the passing direction; the run printed
`all gates pass`. `line_length_max = 100` equals the previous value, so no line of this change
pushed it. Mutation: `11 of 11 mutants killed`, `4 did not compile and count for nothing`,
`No mutant survived.`

## Concerns

- `usize_count` rose 135 → 189. It is a `warn`, not a gate; all 54 are `usize` loop indices and
  widths inside the new test file, where the framing's offsets are `usize` by construction
  (`section_of` returns slices indexed from byte offsets). Narrowing them to `u32` would need casts
  at every slice index.
- `assert_density` is 2.0276 against a threshold of 2, down from 2.0418. The new file is dense
  (12 tests, ~90 asserts) but the `worst_ulp_difference` loops add lines; a later task that adds
  long helper code without asserts will trip it.
- Appendix B's `assert(finite <= item.last_byte - item.first_byte)` is a byte-vs-value restatement
  (`finite` is a count of f32 values, the right side a byte span, so it holds by arithmetic alone).
  It is not flagged by `no-vacuous-asserts` and the meaningful count pin is in the same test
  (`expectEqual((file_bytes - 32) / 4, finite)`); deleting it would drop `assert_density` further,
  so it was left as the plan wrote it rather than changed unilaterally.
- `run.sh`'s README heredoc and the framing table rows are long lines in the generated
  `ops/README.md`. That matches the file's pre-existing style and the `line-length` gate measures
  Zig, but the longest line grew from 344 columns at the base to 454: the `output_count` row at
  `tests/golden/ops/README.md:73`, one of the four rows this change rewrites.
- The measured ulp constants are pinned by equality (`measured_ulp`, `measured_combine_ulp = 8 192`,
  `divided_first_differing`, `silu_step_differing`, `gamma_not_one`), so a different ggml build —
  a different `-march`, or AVX-512 silu — will fail these tests. That is intentional (the file
  records the SSE2 baseline this `run.sh` compiles), but it means the suite is not portable to
  another machine without regenerating the golden bytes.
