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
| assertion-density | assert_density | 2.007029876977153 | >= 2 | 2.014787430683919 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 778 | no_decrease - | 761 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 21 | track - | 16 | no | pass |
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
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | 7.955551070242233E-8 | no | pass |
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
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.305 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 11 | track - | 16 | no | pass |
| fuzz-coverage | fuzz_edges | 842 | track - | 840 | no | pass |
| mutation-score | mutation_score | 0.988 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 1 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 15 | track - | 14 | no | pass |
| mutants-planted | mutants_planted | 81 | track - | 39 | no | pass |
| mutants-generated | mutants_generated | 105 | track - | 53 | no | pass |
| size | loc | 42906 | track - | 41145 | no | pass |

**no-surviving-mutants** offenders:
- `src/model/reference.zig:640 guard-swap survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
layer 2 max_abs 0.000526154413819313 rel_l2 0.0033145187907724985
layer 4 max_abs 0.04275045916438103 rel_l2 0.16227196557151158
layer 5 max_abs 0.07721972465515137 rel_l2 0.0779082367446481
layer 6 max_abs 0.07837677001953125 rel_l2 0.07731497540832807
layer 8 max_abs 0.14161565899848938 rel_l2 0.21290919078325604
layer 9 max_abs 0.1404741108417511 rel_l2 0.21179745450168255
layer 10 max_abs 0.13968441635370255 rel_l2 0.20420839603726287
layer 12 max_abs 0.14533447474241257 rel_l2 0.24289326610031192
layer 13 max_abs 0.144971564412117 rel_l2 0.24046557627995496
layer 14 max_abs 0.14504747092723846 rel_l2 0.2243418941730861
layer 16 max_abs 0.16368789970874786 rel_l2 0.23956783444458268
layer 17 max_abs 0.1651691049337387 rel_l2 0.23540548369219846
layer 18 max_abs 0.16518712043762207 rel_l2 0.2343980172050532
layer 20 max_abs 0.21504878997802734 rel_l2 0.24324215413582417
layer 21 max_abs 0.21531152725219727 rel_l2 0.24199765473991125
layer 22 max_abs 0.21533167362213135 rel_l2 0.23838625314217615
layer 24 max_abs 0.2744976282119751 rel_l2 0.23150264444883234
layer 25 max_abs 0.27870607376098633 rel_l2 0.23308039447653922
layer 26 max_abs 0.43477535247802734 rel_l2 0.2166079174090336
layer 28 max_abs 0.33114415407180786 rel_l2 0.28200574998459926
layer 29 max_abs 0.3978772759437561 rel_l2 0.285075869321741
layer 30 max_abs 0.39672529697418213 rel_l2 0.26968634521449153
layer 32 max_abs 0.5329095125198364 rel_l2 0.3330195080543807
layer 33 max_abs 0.5563763380050659 rel_l2 0.3368740673962828
layer 34 max_abs 0.5581756830215454 rel_l2 0.33627020618232556
layer 36 max_abs 1.2171621322631836 rel_l2 0.33498436210957744
layer 37 max_abs 1.2737879753112793 rel_l2 0.3214375129054156
layer 38 max_abs 1.280083179473877 rel_l2 0.32485953358579045
layer 40 max_abs 1.39972722530365 rel_l2 0.41077794994221045
layer 41 max_abs 1.44205904006958 rel_l2 0.40431184979499657
layer 42 max_abs 1.4532749652862549 rel_l2 0.3937970003254528
layer 44 max_abs 3.6415348052978516 rel_l2 0.34823485890806394
layer 45 max_abs 3.650381565093994 rel_l2 0.33968542525836837
layer 46 max_abs 3.744593620300293 rel_l2 0.32680701784728605
ple_embd max_abs 0 rel_l2 0
ple_key-1 max_abs 0 rel_l2 0
ple_value-1 max_abs 0 rel_l2 0
ple_key_normed-1 max_abs 0 rel_l2 0
ple_query_normed-1 max_abs 9.5367431640625E-7 rel_l2 1.0420741858877392E-7
ple_gate-1 max_abs 0 rel_l2 0
ple_gated_value-1 max_abs 0 rel_l2 0
ple_conv_in-1 max_abs 0 rel_l2 0
ple_conv_out-1 max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
ple_out-1 max_abs 2.9802322387695312E-8 rel_l2 8.26171618001804E-8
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
0034-ffn_moe_weights_norm-0.bin max_abs 7.450580596923828E-9 rel_l2 4.510142480659456E-8
0040-ffn_moe_out-0.bin max_abs 7.450580596923828E-9 rel_l2 5.982529164891114E-8
0042-ffn_gate-0.bin max_abs 2.384185791015625E-7 rel_l2 9.527139285532373E-8
0043-ffn_up-0.bin max_abs 2.384185791015625E-7 rel_l2 4.141991489424666E-8
0044-ffn_swiglu-0.bin max_abs 2.384185791015625E-7 rel_l2 8.100377624395918E-8
0045-ffn_shexp-0.bin max_abs 0 rel_l2 0
0046-shared_expert_gate-0.bin max_abs 0 rel_l2 0
0047-shared_expert_gate_sigmoid-0.bin max_abs 0 rel_l2 0
0049-ffn_out-0.bin max_abs 1.4901161193847656E-8 rel_l2 2.4542250346111062E-8
0050-hc_inject-0.bin max_abs 0 rel_l2 0
0051-l_last-0.bin max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
0052-ple_gate-1.bin max_abs 0 rel_l2 0
0053-ple_gated_value-1.bin max_abs 0 rel_l2 0
0054-ple_conv_out-1.bin max_abs 2.9802322387695312E-8 rel_l2 9.703632351821787E-8
0055-hc_norm-1.bin max_abs 0.00000286102294921875 rel_l2 1.1430152597919937E-7
0056-hc_gate-1.bin max_abs 0.00048828125 rel_l2 0.000008335663374033286
0057-hc_mixed-1.bin max_abs 0.000028133392333984375 rel_l2 0.000006527049245658071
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
0080-hc_combine-1.bin max_abs 1.4901161193847656E-7 rel_l2 7.622791337797658E-7
0081-hc_norm-1.bin max_abs 0.000035762786865234375 rel_l2 0.000002307938689970087
0082-hc_gate-1.bin max_abs 0.00001537799835205078 rel_l2 3.164759314593913E-7
0083-hc_mixed-1.bin max_abs 0.000009059906005859375 rel_l2 0.0000024033590012786886
0084-ffn_moe_logits-1.bin max_abs 0.00026702880859375 rel_l2 0.000011586512231340393
0089-ffn_moe_weights_norm-1.bin max_abs 0.000013232231140136719 rel_l2 0.000053309275406918436
0095-ffn_moe_out-1.bin max_abs 0.0002382919192314148 rel_l2 0.0033908411403069526
0096-ffn_gate-1.bin max_abs 0.00044280290603637695 rel_l2 0.00032307077351059006
0097-ffn_up-1.bin max_abs 0.0005365610122680664 rel_l2 0.0005998172680596885
0098-ffn_swiglu-1.bin max_abs 0.0001452416181564331 rel_l2 0.0005120090745640949
0099-ffn_shexp-1.bin max_abs 0.0003055557608604431 rel_l2 0.003249773931791966
0100-shared_expert_gate-1.bin max_abs 0.000029087066650390625 rel_l2 0.000019216279780213012
0101-shared_expert_gate_sigmoid-1.bin max_abs 0.000004291534423828125 rel_l2 0.000023789541853073145
0103-ffn_out-1.bin max_abs 0.00024104490876197815 rel_l2 0.003304540519137357
0104-hc_inject-1.bin max_abs 0.000064849853515625 rel_l2 0.000002444228089943949
0105-l_last-1.bin max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
routes: 48, matching the capture in order: 3
```
### Mutation: 79 of 81 mutants killed (lines changed since `7848971c846a`)

15 did not compile and count for nothing; 1206 s. 179 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_test.zig` 98, `src/model/reference.zig` 81): only a hand plant tests them. Only the first 96 of 105 ran. Run the same command with `MUTANTS_OFFSET=96` for the rest.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/model/reference.zig:640` guard-swap: `if (err == error.FileNotFound) return null; // the capture holds no such file ⏎ if (err == error.StreamTooLong) return error.SizeMismatch; // one bound, as the other lists` → `if (err == error.StreamTooLong) return error.SizeMismatch; // one bound, as the other lists ⏎ if (err == error.FileNotFound) return null; // the capture holds no such file`

Claimed equivalent (the evaluator judges each reason):

- `src/model/reference.zig:544` guard-delete: `if (std.mem.indexOfScalar(u8, rest, '\t') != null) return null; // a seventh field` → `if (std.mem.indexOfScalar(u8, rest, '\t') != null) {} // a seventh field`: `split_fields` cuts the first five tabs and hands the rest of the row to the sixth field, so a row of seven fields reaches `parse_index` as a sixth field that still holds a tab. That field is only ever read by `std.fmt.parseInt(u64, extent, 10)`, which takes decimal digits and no other byte, so a field holding a tab fails it and the row is refused with `error.BadIndexList` -- the same answer, from the same row, as the deleted guard gives. There is no row on which the two forms answer differently, because no decimal number of values contains a tab.
