### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 69 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0016835016835017 | >= 2 | 2.007017543859649 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 808 | no_decrease - | 784 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 28 | track - | 21 | no | pass |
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
| forward-check-layer0 | forward_rel_l2_layer0 | 7.8104485826178E-8 | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | 3 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.302 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 13 | track - | 42 | no | pass |
| fuzz-coverage | fuzz_edges | 843 | track - | 843 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 11 | track - | 8 | no | pass |
| mutants-planted | mutants_planted | 58 | track - | 94 | no | pass |
| mutants-generated | mutants_generated | 121 | track - | 102 | no | pass |
| size | loc | 44588 | track - | 43130 | no | pass |

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.8104485826178E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.001194217504342637
layer 2 max_abs 0.000526154413819313 rel_l2 0.003314519530684321
layer 4 max_abs 0.042750462889671326 rel_l2 0.1622719682842368
layer 5 max_abs 0.07721972465515137 rel_l2 0.07790823878969177
layer 6 max_abs 0.07837677001953125 rel_l2 0.07731497861025824
layer 8 max_abs 0.14161565899848938 rel_l2 0.2129091882728552
layer 9 max_abs 0.14047659933567047 rel_l2 0.2117970325613322
layer 10 max_abs 0.13971079885959625 rel_l2 0.2042171566591596
layer 12 max_abs 0.14547841995954514 rel_l2 0.2428974387387365
layer 13 max_abs 0.14510266482830048 rel_l2 0.24047073873846167
layer 14 max_abs 0.14519018679857254 rel_l2 0.22434776828105635
layer 16 max_abs 0.16402240097522736 rel_l2 0.2395391195556401
layer 17 max_abs 0.16561900079250336 rel_l2 0.23539808708416982
layer 18 max_abs 0.16568413376808167 rel_l2 0.23440238435836505
layer 20 max_abs 0.2157886028289795 rel_l2 0.24326036718149743
layer 21 max_abs 0.21619904041290283 rel_l2 0.24199873368515482
layer 22 max_abs 0.2162175178527832 rel_l2 0.23837599797246858
layer 24 max_abs 0.27361398935317993 rel_l2 0.23145783568263684
layer 25 max_abs 0.27969956398010254 rel_l2 0.23316352260905607
layer 26 max_abs 0.4332997798919678 rel_l2 0.21665762100511332
layer 28 max_abs 0.3315156102180481 rel_l2 0.28202068571323663
layer 29 max_abs 0.3972262144088745 rel_l2 0.28501127720034386
layer 30 max_abs 0.3960382342338562 rel_l2 0.26965120982183904
layer 32 max_abs 0.5326194763183594 rel_l2 0.3334130357014061
layer 33 max_abs 0.5554986000061035 rel_l2 0.3371705861607845
layer 34 max_abs 0.5573146343231201 rel_l2 0.3366245236956362
layer 36 max_abs 1.230423927307129 rel_l2 0.3353119739213541
layer 37 max_abs 1.2878942489624023 rel_l2 0.32198130975513584
layer 38 max_abs 1.2942461967468262 rel_l2 0.32631330662638225
layer 40 max_abs 1.3963907957077026 rel_l2 0.4120291996013483
layer 41 max_abs 1.4380157589912415 rel_l2 0.4053872366579386
layer 42 max_abs 1.4490830898284912 rel_l2 0.3953924696962603
layer 44 max_abs 3.6737098693847656 rel_l2 0.34966775877462475
layer 45 max_abs 3.678621292114258 rel_l2 0.3411907830912865
layer 46 max_abs 3.7610464096069336 rel_l2 0.3260648822623959
ple_embd max_abs 0 rel_l2 0
ple_key-1 max_abs 0 rel_l2 0
ple_value-1 max_abs 0 rel_l2 0
ple_key_normed-1 max_abs 0 rel_l2 0
ple_query_normed-1 max_abs 9.5367431640625E-7 rel_l2 1.0325577856297772E-7
ple_gate-1 max_abs 0 rel_l2 0
ple_gated_value-1 max_abs 0 rel_l2 0
ple_conv_in-1 max_abs 0 rel_l2 0
ple_conv_out-1 max_abs 0 rel_l2 0
ple_out-1 max_abs 1.4901161193847656E-8 rel_l2 7.429789106784446E-8
0000-hc_norm-0.bin max_abs 0 rel_l2 0
0001-hc_gate-0.bin max_abs 0 rel_l2 0
0002-hc_mixed-0.bin max_abs 0 rel_l2 0
0004-linear_attn_qkv_mixed-0.bin max_abs 0 rel_l2 0
0006-conv_output_silu-0.bin max_abs 2.384185791015625E-7 rel_l2 3.575652698213046E-8
0007-q_conv-0.bin max_abs 5.960464477539063E-8 rel_l2 3.283158866057378E-8
0008-q_conv_predelta-0.bin max_abs 1.1920928955078125E-7 rel_l2 6.234422791719383E-8
0009-k_conv-0.bin max_abs 1.1920928955078125E-7 rel_l2 6.288475648523303E-8
0010-k_conv_predelta-0.bin max_abs 5.960464477539063E-8 rel_l2 6.480439824553602E-8
0011-v_conv_predelta-0.bin max_abs 2.384185791015625E-7 rel_l2 3.42241338583209E-8
0012-alpha-0.bin max_abs 0 rel_l2 0
0014-gate-0.bin max_abs 1.1920928955078125E-7 rel_l2 1.3266618282863565E-9
0015-beta-0.bin max_abs 0 rel_l2 0
0016-beta_sigmoid-0.bin max_abs 0 rel_l2 0
0018-new_state-0.bin max_abs 1.1920928955078125E-7 rel_l2 7.780073280429875E-8
0019-attn_output-0.bin max_abs 7.450580596923828E-9 rel_l2 8.428704849718601E-8
0021-z-0.bin max_abs 0 rel_l2 0
0022-final_output-0.bin max_abs 3.5762786865234375E-7 rel_l2 1.4125730103907282E-7
0023-linear_attn_out-0.bin max_abs 1.1920928955078125E-7 rel_l2 1.3305930148638374E-7
0024-hc_inject-0.bin max_abs 0 rel_l2 0
0025-hc_combine-0.bin max_abs 1.4901161193847656E-8 rel_l2 1.400896230702242E-7
0026-hc_norm-0.bin max_abs 0.000002384185791015625 rel_l2 1.6678628008438333E-7
0027-hc_gate-0.bin max_abs 0 rel_l2 0
0028-hc_mixed-0.bin max_abs 4.76837158203125E-7 rel_l2 1.726010464911403E-7
0029-ffn_moe_logits-0.bin max_abs 0 rel_l2 0
0034-ffn_moe_weights_norm-0.bin max_abs 0 rel_l2 0
0040-ffn_moe_out-0.bin max_abs 0 rel_l2 0
0042-ffn_gate-0.bin max_abs 2.384185791015625E-7 rel_l2 9.527139285532373E-8
0043-ffn_up-0.bin max_abs 2.384185791015625E-7 rel_l2 4.141991489424666E-8
0044-ffn_swiglu-0.bin max_abs 1.4901161193847656E-7 rel_l2 5.8966553267603424E-8
0045-ffn_shexp-0.bin max_abs 0 rel_l2 0
0046-shared_expert_gate-0.bin max_abs 0 rel_l2 0
0047-shared_expert_gate_sigmoid-0.bin max_abs 0 rel_l2 0
0049-ffn_out-0.bin max_abs 0 rel_l2 0
0050-hc_inject-0.bin max_abs 0 rel_l2 0
0051-l_last-0.bin max_abs 1.4901161193847656E-8 rel_l2 7.8104485826178E-8
0052-ple_gate-1.bin max_abs 0 rel_l2 0
0053-ple_gated_value-1.bin max_abs 0 rel_l2 0
0054-ple_conv_out-1.bin max_abs 0 rel_l2 0
0055-hc_norm-1.bin max_abs 0.00000286102294921875 rel_l2 1.1153898100455841E-7
0056-hc_gate-1.bin max_abs 0.00048828125 rel_l2 0.000008335663374033286
0057-hc_mixed-1.bin max_abs 0.000028133392333984375 rel_l2 0.000006527179820813778
0059-linear_attn_qkv_mixed-1.bin max_abs 0.000019073486328125 rel_l2 0.0000018310498271873772
0061-conv_output_silu-1.bin max_abs 4.172325134277344E-7 rel_l2 0.0000013923385175820294
0062-q_conv-1.bin max_abs 2.3283064365386963E-7 rel_l2 0.0000018331880683874676
0063-q_conv_predelta-1.bin max_abs 0.0000012689270079135895 rel_l2 0.000002135356176050029
0064-k_conv-1.bin max_abs 3.2782554626464844E-7 rel_l2 0.0000017490607031579238
0065-k_conv_predelta-1.bin max_abs 0.000003248453140258789 rel_l2 0.000002078902621938822
0066-v_conv_predelta-1.bin max_abs 4.172325134277344E-7 rel_l2 0.0000011347943412902761
0067-alpha-1.bin max_abs 0.00005626678466796875 rel_l2 0.000010929438993971935
0069-gate-1.bin max_abs 0.00008797645568847656 rel_l2 0.00001953401873489347
0070-beta-1.bin max_abs 0.00006097555160522461 rel_l2 0.00001276565367031675
0071-beta_sigmoid-1.bin max_abs 0.00001385807991027832 rel_l2 0.0000053147559972797765
0073-new_state-1.bin max_abs 0.0000012516975402832031 rel_l2 0.000005379193315480985
0074-attn_output-1.bin max_abs 8.009374141693115E-8 rel_l2 0.000004218880192256586
0076-z-1.bin max_abs 0.000013828277587890625 rel_l2 0.00000152560578224795
0077-final_output-1.bin max_abs 0.000006079673767089844 rel_l2 0.00000360260435422473
0078-linear_attn_out-1.bin max_abs 0.0000018775463104248047 rel_l2 0.0000029012720479098756
0079-hc_inject-1.bin max_abs 0.00009918212890625 rel_l2 0.000001974709780487307
0080-hc_combine-1.bin max_abs 1.4901161193847656E-7 rel_l2 7.615365445337093E-7
0081-hc_norm-1.bin max_abs 0.000035762786865234375 rel_l2 0.000002307689376932253
0082-hc_gate-1.bin max_abs 0.00001537799835205078 rel_l2 3.164759314593913E-7
0083-hc_mixed-1.bin max_abs 0.000009059906005859375 rel_l2 0.0000024036260547027888
0084-ffn_moe_logits-1.bin max_abs 0.00026702880859375 rel_l2 0.000011586512231340393
0089-ffn_moe_weights_norm-1.bin max_abs 0.000013232231140136719 rel_l2 0.00005331947646434546
0095-ffn_moe_out-1.bin max_abs 0.0002382919192314148 rel_l2 0.0033908409875629364
0096-ffn_gate-1.bin max_abs 0.00044280290603637695 rel_l2 0.00032307077351059006
0097-ffn_up-1.bin max_abs 0.0005365610122680664 rel_l2 0.0005998172680596885
0098-ffn_swiglu-1.bin max_abs 0.00014525651931762695 rel_l2 0.0005120096931448755
0099-ffn_shexp-1.bin max_abs 0.0003055557608604431 rel_l2 0.003249773931791966
0100-shared_expert_gate-1.bin max_abs 0.000029087066650390625 rel_l2 0.000019216279780213012
0101-shared_expert_gate_sigmoid-1.bin max_abs 0.000004291534423828125 rel_l2 0.000023789541853073145
0103-ffn_out-1.bin max_abs 0.00024104490876197815 rel_l2 0.0033045404846327926
0104-hc_inject-1.bin max_abs 0.000064849853515625 rel_l2 0.000002444228089943949
0105-l_last-1.bin max_abs 0.000161806121468544 rel_l2 0.001194217504342637
logits max_abs 7.698652029037476 rel_l2 0.6459219603396198
routes: 48, matching the capture in order: 3
```
### Mutation: 57 of 58 mutants killed (lines changed since `794e57917fee`)

11 did not compile and count for nothing; 1226 s. 113 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 93, `src/model/output_head.zig` 20): only a hand plant tests them. Only the first 69 of 121 ran. Run the same command with `MUTANTS_OFFSET=69` for the rest.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/cli/forward.zig:259` statement-delete: `errdefer gpa.free(scratch);` → ``: `head_run` allocates `scratch` of `project_scratch_elements(bound.output) * 4` bytes on the three lines above, and the only fallible statement after that `errdefer` is `model_output_head.Buffers.from_slice(memory, &shape)`, three lines below, whose whole error set is `NoMemory`, returned when `memory.len == 0`, and `BufferLengthMismatch`, returned when `memory.len` is other than the sum of `parts_of(s)`. `memory` is `gpa.alloc(f32, @intCast(shape.total_elements))` at the top of the function, and `model_output_head.shape` sets that field from the sum of the same `parts_of(&s)` walk and asserts the sum exceeds `row_elements`, which is `@max(hc_dim, hc_lr)` and so at least 1, so the run is never of no elements and `NoMemory` is unreachable; `from_slice` asserts `total == s.total_elements` before it compares the two lengths, and `memory.len` is that same field, so `BufferLengthMismatch` is unreachable too. An allocating `gpa.alloc` of `scratch` that fails returns before the `errdefer` is armed. No input reaches the error branch the `errdefer` guards, and no test can tell the deleted free from the written one. Measured on this tree: `sed -i '259d' src/cli/forward.zig` removed that line and `zig build test --summary all` answered `Build Summary: 31/31 steps succeeded; 634/634 tests passed` with exit 0, the same line and exit code as the unwritten file.
