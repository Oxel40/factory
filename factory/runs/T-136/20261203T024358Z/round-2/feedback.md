VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0020964360587 | >= 2 | 2.008695652173913 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 711 | no_decrease - | 691 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 36 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 36 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 0.010235526084745088 | track - | 0.010235526084745088 | no | pass |
| forward-check-routes | forward_routes_matched | 0 | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 845 | track - | 844 | no | pass |
| mutation-score | mutation_score | 0.993 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 3 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 47 | track - | 21 | no | pass |
| mutants-planted | mutants_planted | 151 | track - | 69 | no | pass |
| size | loc | 36735 | track - | 35617 | no | pass |

**no-surviving-mutants** offenders:
- `src/ops/vec_dot_k_quants.zig:311 limit survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 0.0013507455587387085 rel_l2 0.010235526084745088
layer 1 max_abs 0.24715515226125717 rel_l2 0.44245398798302865
layer 2 max_abs 0.2467614896595478 rel_l2 0.3694771612947334
layer 4 max_abs 0.24594102427363396 rel_l2 0.38899183648394353
layer 5 max_abs 0.31037235260009766 rel_l2 0.20251590523301227
layer 6 max_abs 0.31266355514526367 rel_l2 0.20454924159618923
layer 8 max_abs 0.28136491775512695 rel_l2 0.2868621969450045
layer 9 max_abs 0.28132009506225586 rel_l2 0.2859258630133625
layer 10 max_abs 0.2806670665740967 rel_l2 0.2768381884119749
layer 12 max_abs 0.22938651964068413 rel_l2 0.304393554523756
layer 13 max_abs 0.2293892540037632 rel_l2 0.3028485584456454
layer 14 max_abs 0.22935841605067253 rel_l2 0.2837125936035797
layer 16 max_abs 0.22885344550013542 rel_l2 0.2943894380338331
layer 17 max_abs 0.22862711548805237 rel_l2 0.2926477213498882
layer 18 max_abs 0.22863229736685753 rel_l2 0.29214284245204497
layer 20 max_abs 0.2473132610321045 rel_l2 0.29393895686467086
layer 21 max_abs 0.27858689427375793 rel_l2 0.29422202984854695
layer 22 max_abs 0.3071167767047882 rel_l2 0.2934630330479663
layer 24 max_abs 0.40244269371032715 rel_l2 0.2884059467278098
layer 25 max_abs 0.4068305492401123 rel_l2 0.29058525948722386
layer 26 max_abs 0.6091155409812927 rel_l2 0.2726559528191996
layer 28 max_abs 0.4929565191268921 rel_l2 0.3308820973608335
layer 29 max_abs 0.5738076269626617 rel_l2 0.33841910517111373
layer 30 max_abs 0.571570634841919 rel_l2 0.3215849929984337
layer 32 max_abs 0.6847457885742188 rel_l2 0.39750688604808565
layer 33 max_abs 0.7098541259765625 rel_l2 0.4074479429914737
layer 34 max_abs 0.711150050163269 rel_l2 0.4091699798499955
layer 36 max_abs 1.2877111434936523 rel_l2 0.38745521789187354
layer 37 max_abs 1.4405428171157837 rel_l2 0.3866987999976459
layer 38 max_abs 1.6019870042800903 rel_l2 0.42307200956383034
layer 40 max_abs 1.6240301132202148 rel_l2 0.49303455109266325
layer 41 max_abs 1.580674648284912 rel_l2 0.4880211815961351
layer 42 max_abs 1.5890446901321411 rel_l2 0.49007765116221463
layer 44 max_abs 3.73551607131958 rel_l2 0.4088370555457296
layer 45 max_abs 3.7374768257141113 rel_l2 0.4178145950519366
layer 46 max_abs 3.9277634620666504 rel_l2 0.4443072293711429
routes: 48, matching the capture in order: 0
```
### Mutation: 147 of 151 mutants killed (lines changed since `797251a97c4b`)

47 did not compile and count for nothing; 1205 s. 42 of the lines are in `/// Test helper` functions, which are never mutated (`src/ops/vec_dot_float.zig` 10, `src/ops/vec_dot_k_quants.zig` 14, `src/ops/vec_dot_q8_0.zig` 18): only a hand plant tests them. Only the first 198 of 226 ran.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/ops/vec_dot_k_quants.zig:311` limit: `const f16_zero: u16 = 0x0000; // f16 0.0` → `const f16_zero: u16 = 1; // f16 0.0`

Claimed equivalent (the evaluator judges each reason):

- `src/ops/vec_dot_k_quants.zig:147` arithmetic: `const quant_byte = row[at + q6_ql_at + half * 64 + (quarter % 2) * 32 + position];` → `const quant_byte = row[at - q6_ql_at + half * 64 + (quarter % 2) * 32 + position];`: q6_ql_at is 0: the ql run starts the Q6_K block, so at + q6_ql_at and at - q6_ql_at are the same offset as at, and every input reads the same byte.
- `src/ops/vec_dot_k_quants.zig:147` operand: `const quant_byte = row[at + q6_ql_at + half * 64 + (quarter % 2) * 32 + position];` → `const quant_byte = row[at + half * 64 + (quarter % 2) * 32 + position];`: q6_ql_at is 0, so dropping the operand leaves the same offset; every input reads the same byte.
- `src/ops/vec_dot_k_quants.zig:69` limit: `const q6_scale_max: i32 = 127;` → `const q6_scale_max: i32 = 128;`: The scale is read as @as(i8, @bitCast(byte)), so it is in -128..127 for every input and the guard's upper bound cannot be crossed; 127 and 128 answer the same for all inputs.

## Still to address, from the evaluation of round 1

The evaluator did not run this round, so its items stand. Fix the gates above and these too:

> VERDICT: REVISE
> 
> The eight ports are correct: I read all of them against the C kernels and the block structs
> (`ggml-common.h`, `ggml-cpu/quants.c`) and they match field-for-field and step-for-step, and 128
> golden rows come out bit for bit. What is missing is the unit-test half of the task's acceptance
> line and two of plan §7's test rows.
> 
> 1. `src/ops/vec_dot_k_quants.zig:294` - the file has **one** test block, and it asserts two
>    constants, not behaviour. Plan §7 (`plan.md:139` "Unit, in each new `src/ops/` file:", `:141`
>    one block, `:144` the last block of a row, `:147-150` "for the K-quants a fixture where only
>    the 8-lane split of `sums`/`aux32` gives the recorded value") asks for per-file fixtures, and
>    the task's acceptance line ("Unit tests cover one block, the last block of a row, and a row of
>    several blocks") is unmet for 3 of the 8 ports. The implementer's Deviation 3 says §7's unit
>    list "is written for Q8_0/Q2_0 and the floats only" - it is not: `plan.md:139` says *each* new
>    file. Write, in `src/ops/vec_dot_k_quants.zig`: a hand-built Q4_K (and Q5_K, Q6_K) block with
>    scales of 1.0 against a hand-built Q8_K block, asserting the exact `f32`; a row whose only
>    non-zero weight block is the last one, answering that block's value and not 0; three blocks
>    with different scales asserting the exact total; and the §7 lane fixture - one where a single
>    accumulator carried across blocks instead of `aux32` reset per block and `sums` kept across
>    blocks answers something else. (My plant of `sums[lane] += ...` -> `sums[0] += ...` is caught
>    only by the golden test today: it failed
>    `matvec_test.test.the eight vec_dot ports write ggml's half of their matvec cases bit for bit`
>    and nothing else, `854/855 tests passed`.)
> 2. Plan §7's `sizes` row (`plan.md:151-153`) is unwritten for all three new files, so no input
>    reaches the ten size asserts. Measured in a scratch copy: replacing every one of them
>    (`src/ops/vec_dot_float.zig` 4, `src/ops/vec_dot_q8_0.zig` 4, `src/ops/vec_dot_k_quants.zig` 2)
>    with `if (true) {} else assert(...)` gives `Build Summary: 31/31 steps succeeded; 855/855 tests
>    passed` - the mutation tool plants nothing on `assert` lines, so a wrong guard is invisible.
>    Add `std.testing.expectPanics` cases per dot: a row one byte short of a block, and an `input`
>    with one Q8_K/Q8_0 block too few and one too many (`dot_q2_0`'s two-blocks-per-block relation
>    and the floats' `row.len == input.len` included). Do **not** delete asserts to make room:
>    `assert_density` is 2.0021 against a floor of 2.0.
> 3. `tests/golden/matvec_test.zig` - plan §7's second golden test, `no matvec vec_dot row equals
>    the exact dot of the same row` (`plan.md:132-136`), is not written (Deviation 2 admits it). The
>    argument that the bit-for-bit comparison against `at.ggml` already covers the negative space is
>    true - I read the golden's Q8_K sections and their `bsums` are 160/160 non-zero, so the `dmin`
>    term is exercised - but the plan's own assertion is not in the tree. Write it: for each of the
>    eight ports at least one row's bits differ from `at.exact` (`matvec_sections` already returns
>    both halves, `tests/golden/matvec_test.zig:108-109`), with the per-format count asserted.
> 4. `round-1/implementer.md:76-80` (Deviation 5) - fix in the round-2 report. It corrects "three
>    §7/§4 fixture expectations" that the plan never wrote: `grep -nE "75|14\.0|140\.0|4200|120\.0|70
>    quants" plan.md` prints nothing. The plan's real wrong fixture arithmetic is
>    `plan.md:155` ("the row of codes `00 01 10 11` sums to 3 quants; a bias of 8 ... answers -10"),
>    which the shipped test answers `2.0` and `-64.0` (`src/ops/vec_dot_q8_0.zig:189,195`) - name
>    that line instead, or record `Deviations from the plan` for it.
> 
> ## Nits (non-blocking)
> 
> - `src/ops/vec_dot_float.zig:103-105` - the comment claims the byte order is pinned and then
>   repeats the *identical* call and expectation from line 100 (`dot_f16(&.{0x00,0x40},
>   &.{0x00,0x3C})` == 2.0 twice), so the second assert pins nothing. Either drop lines 103-105, or
>   make the claim a test: `dot_f16(&.{0x40,0x00}, &.{0x3C,0x00})` answers
>   `0x2D70_0000` = `1.3642420526593924e-11` (measured with the cast, not by arithmetic), which is
>   what the comment says the reversed read gives.
> - `src/ops/vec_dot_k_quants.zig:2-3` - "`ops/matvec.zig`'s caller hands these a row of the input
>   quantized by `quant/q8_k.zig`" names a caller that is not in the tree: `grep -rn "dot_q4_k" src/`
>   reaches only `src/ops.zig:70` (the re-export) and the golden test, and plan §2 puts the model
>   layer's dispatch at T-138. Reword to name the producer without asserting a caller ("a caller
>   would hand these a row quantized by `quant/q8_k.zig`"), or drop the clause.
> 
> ## Notes
> 
> - Plan conformance was grepped, not remembered. Deviations 1 (`plan.md:66` "two of them per Q2_0
>   block"), 2 (`plan.md:132`), 3 (`plan.md:151`) and 4 (`block_lanes` appears nowhere in plan.md)
>   cite real plan text; Deviation 5 does not (item 4 above). Deviation 4's split is legitimate:
>   `fn_lines_max` is 65 against a 70 gate.
> - Mutation gate was informative this round, unlike a comment-only diff: `mutants_planted 156,
>   153 killed, 0 survivors, 3 claimed equivalent, 61 invalid`, and all three claims hold when
>   checked against the structs - `q6_ql_at` is 0 (`block_q6_K` puts `ql` first: `ggml-common.h`
>   `uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; ggml_half d;`, matching
>   `q6_ql_at = 0`, `q6_qh_at = 128`, `q6_scales_at = 192`, `q6_d_at = 208`), and `q6_scale_max`
>   127 -> 128 is unreachable because the scale is read `@as(i8, @bitCast(byte))`, in -128..127, and
>   that assert is its only reader.
> - Hand plants I ran in a scratch copy (`src tests build.zig build.zig.zon`, own
>   `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`): clean tree `31/31 steps succeeded`; K-quant lane
>   collapse -> 1 failure (the new golden test), `854/855`; ten size asserts neutered -> 0 failures,
>   `855/855` (item 2); one bit flipped in the ggml half of `tests/golden/ops/matvec.bin` (byte
>   36220, q4_k case) with `.zig-cache` and both caches removed -> 3 failures, `852/855`, the new
>   test among them, so the new test does read the golden bytes and fails when they move. The value
>   at that offset is `-0.30913808941841125`, the Q4_K number the implementer's report quotes.
> - Faithfulness I checked line by line against the reference, since no mutant reaches it:
>   `block_q8_K` is `{float d; int8_t qs[256]; int16_t bsums[16];}` -> `q8k_scale_bytes = 4`,
>   `q8k_quants_at = 4`, `q8k_sums_at = 260` are right, and the golden's stored `bsums` equal the
>   group sums of its `qs` for all 160 fields; `sumi += bsums[j] * mins[j/2]`, `d = f16(x.d) * y.d`,
>   `sums[l] += d * aux32[l]`, `sumf -= dmin * sumi` per block and `sumf += sums[l]` after the loop
>   match `ggml_vec_dot_q4_K_q8_K_generic` and `_q5_K_` exactly, with no min term for Q6_K;
>   Q2_0 matches `ggml_vec_dot_q2_0_q8_0_generic`'s `qs[k*8 + b]`, `qy[b*4 + c]`, bias 1, `sumi +=
>   d1 * sumi_block`, `sumf += d0 * sumi`; Q6_K's `ql`/`qh` indexing (`half*64 + (quarter%2)*32`,
>   shift `2*quarter`, bias -32) matches the repack loop; Q5_K's 16's bit is bit `index/32` of
>   `qh[index%32]`, matching `m` doubling per sub-block.
> - The ten "cannot fire for any well-formed block" bound asserts (`scale <= 63`, `code <=
>   weight_max(kind)`, `aux32[lane] <= k_aux32_max`, ...) are the pattern `src/quant/` already uses
>   and are the reason `assert_density` sits at 2.0021; they stay.
