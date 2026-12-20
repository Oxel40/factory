VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 78 | <= 70 | 68 | yes | **FAIL** |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0016207455429496 | >= 2 | 2.0032626427406197 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 856 | no_decrease - | 856 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 38 | track - | 36 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | 1 | no | pass |
| forward-check-layers | forward_layers | 48 | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | 1 | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | 48 | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 7.8104485826178E-8 | track - | 7.8104485826178E-8 | no | pass |
| forward-check-layer0-gate | forward_rel_l2_layer0 | 7.8104485826178E-8 | <= 0.001 | 7.8104485826178E-8 | yes | pass |
| forward-check-routes | forward_routes_matched | 32 | track - | 3 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| dead-declarations | dead_declarations | 6 | track - | 5 | no | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.301 | <= 0.302 | 0.301 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | yes | pass |
| doc-lines-deleted | doc_lines_deleted | 19 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 822 | track - | 841 | no | pass |
| mutation-score | mutation_score | 0.571 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 27 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 0 | no | pass |
| mutants-invalid | mutants_invalid | 4 | track - | 1 | no | pass |
| mutants-planted | mutants_planted | 63 | track - | 7 | no | pass |
| mutants-generated | mutants_generated | 81 | track - | 8 | no | pass |
| mutants-unrun | mutants_unrun | 14 | track - | 0 | no | pass |
| mutants-skipped-lines | mutants_skipped_lines | 68 | track - | 182 | no | pass |
| size | loc | 47057 | track - | 46766 | no | pass |

**function-length** offenders:
- `src/cli/forward.zig:308 check_model() is 74 lines`
- `src/cli/forward.zig:466 block_diffs() is 74 lines`
- `src/model/session.zig:421 init() is 78 lines`

**no-surviving-mutants** offenders:
- `src/model/session.zig:584 boundary survives (Mutation section below)`
- `src/model/reference.zig:34 limit survives (Mutation section below)`
- `src/cli/forward.zig:844 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:326 guard-swap survives (Mutation section below)`
- `src/model/layer.zig:288 statement-delete survives (Mutation section below)`
- `src/model/session.zig:584 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:851 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:847 statement-delete survives (Mutation section below)`
- `src/model/session.zig:589 boundary survives (Mutation section below)`
- `src/cli/forward.zig:841 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:840 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:350 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:852 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:850 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:845 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:849 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:843 statement-delete survives (Mutation section below)`
- `src/model/session.zig:458 boundary survives (Mutation section below)`
- `src/model/reference.zig:208 boundary survives (Mutation section below)`
- `src/cli/forward.zig:853 statement-delete survives (Mutation section below)`
- `src/model/session.zig:121 statement-delete survives (Mutation section below)`
- `src/cli/forward.zig:848 statement-delete survives (Mutation section below)`
- `src/model/layer.zig:326 guard-delete survives (Mutation section below)`
- `src/model/session.zig:589 guard-delete survives (Mutation section below)`
- `src/cli/forward.zig:854 statement-delete survives (Mutation section below)`
- `src/model/session.zig:128 arithmetic survives (Mutation section below)`
- `src/model/layer.zig:327 guard-delete survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.8104485826178E-8
layer 1 max_abs 0.000161806121468544 rel_l2 0.001194217504342637
layer 2 max_abs 0.000526154413819313 rel_l2 0.003314519530684321
layer 3 max_abs 0.0005542784929275513 rel_l2 0.003671942805599687
layer 4 max_abs 0.002321910113096237 rel_l2 0.012348440472922382
layer 5 max_abs 0.005021572113037109 rel_l2 0.008833264144473194
layer 6 max_abs 0.004999399185180664 rel_l2 0.008763003982037713
layer 7 max_abs 0.005181074142456055 rel_l2 0.008749598639448266
layer 8 max_abs 0.00473475456237793 rel_l2 0.008375059401263351
layer 9 max_abs 0.004735708236694336 rel_l2 0.008344395870690203
layer 10 max_abs 0.004486799240112305 rel_l2 0.008077353586753351
layer 11 max_abs 0.004429340362548828 rel_l2 0.008220874768173665
layer 12 max_abs 0.0045855045318603516 rel_l2 0.008104369835024845
layer 13 max_abs 0.004679441452026367 rel_l2 0.008072092395145742
layer 14 max_abs 0.0046558380126953125 rel_l2 0.007557432277410009
layer 15 max_abs 0.004483938217163086 rel_l2 0.007934771047660253
layer 16 max_abs 0.0034137293696403503 rel_l2 0.007412725651168919
layer 17 max_abs 0.0034382790327072144 rel_l2 0.007389077102796606
layer 18 max_abs 0.003252647817134857 rel_l2 0.0074092058352294345
layer 19 max_abs 0.003113687038421631 rel_l2 0.0074271525003706965
layer 20 max_abs 0.0036326125264167786 rel_l2 0.007441921398606056
layer 21 max_abs 0.003661923110485077 rel_l2 0.007379930239858434
layer 22 max_abs 0.0036571547389030457 rel_l2 0.007395883357156316
layer 23 max_abs 0.0036034882068634033 rel_l2 0.007415869968566028
layer 24 max_abs 0.005347728729248047 rel_l2 0.007176272079084703
layer 25 max_abs 0.005250215530395508 rel_l2 0.007227319339862749
layer 26 max_abs 0.009227275848388672 rel_l2 0.006813126943137711
layer 27 max_abs 0.007893562316894531 rel_l2 0.007154719551696105
layer 28 max_abs 0.007272243499755859 rel_l2 0.007234307432069558
layer 29 max_abs 0.006583690643310547 rel_l2 0.007362857720391488
layer 30 max_abs 0.006374835968017578 rel_l2 0.007027372068875599
layer 31 max_abs 0.006192207336425781 rel_l2 0.007901864408826285
layer 32 max_abs 0.005911707878112793 rel_l2 0.0076801539269361115
layer 33 max_abs 0.0058304667472839355 rel_l2 0.007779950504120693
layer 34 max_abs 0.005449533462524414 rel_l2 0.007995906415745057
layer 35 max_abs 0.00688934326171875 rel_l2 0.008549666501899112
layer 36 max_abs 0.09057486057281494 rel_l2 0.012441309808362246
layer 37 max_abs 0.09061110019683838 rel_l2 0.012945394530062188
layer 38 max_abs 0.09066098928451538 rel_l2 0.012725376982997043
layer 39 max_abs 0.09412199258804321 rel_l2 0.01370787621611091
layer 40 max_abs 0.09351301193237305 rel_l2 0.013714965106768198
layer 41 max_abs 0.09309494495391846 rel_l2 0.01387253273229508
layer 42 max_abs 0.09261709451675415 rel_l2 0.013242144383848293
layer 43 max_abs 0.09298521280288696 rel_l2 0.014670841725393801
layer 44 max_abs 0.09382504969835281 rel_l2 0.012700021069342626
layer 45 max_abs 0.09341491758823395 rel_l2 0.01658119643349915
layer 46 max_abs 0.09300446510314941 rel_l2 0.019146342779966363
layer 47 max_abs 0.13268089294433594 rel_l2 0.01537512494451008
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
logits max_abs 0.5131242275238037 rel_l2 0.03531968356910015
routes: 48, matching the capture in order: 32
```
### Mutation: 36 of 63 mutants killed (lines changed since `9d1859b2bad6`)

4 did not compile and count for nothing; 1213 s. 68 of the lines are in `/// Test helper` functions, which are never mutated (`src/cli/forward_fixture.zig` 2, `src/cli/forward_head_test.zig` 5, `src/cli/forward_image.zig` 38, `src/cli/forward_ple_test.zig` 7, `src/cli/forward_walk_test.zig` 14, `src/model/image_writer.zig` 2): only a hand plant tests them. Only the first 67 of 81 ran. Run the same command with `MUTANTS_OFFSET=67` for the rest.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/model/session.zig:584` boundary: `if (slot.slot >= self.delta.len) return error.MixerNotBuilt;` → `if (slot.slot > self.delta.len) return error.MixerNotBuilt;`
- `src/model/reference.zig:34` limit: `pub const block_number_max: u64 = 99_999;` → `pub const block_number_max: u64 = 100000;`
- `src/cli/forward.zig:844` statement-delete: `views.k_predelta = buf.k;` → `(line deleted)`
- `src/model/layer.zig:326` guard-swap: `if ((which == .delta_net) != (blocks.mixer != null)) return error.MixerNotBuilt; ⏎ if (which == .attention and blocks.attention == null) return error.MixerNotBuilt;` → `if (which == .attention and blocks.attention == null) return error.MixerNotBuilt; ⏎ if ((which == .delta_net) != (blocks.mixer != null)) return error.MixerNotBuilt;`
- `src/model/layer.zig:288` statement-delete: `try model_attention.step( ⏎ kit.buffers, ⏎ kit.shape, ⏎ which.attention, ⏎ kit.cache, ⏎ kit.rope, ⏎ kit.position, ⏎ kit.mask, ⏎ kit.scale, ⏎ eps, ⏎ b.mixed, ⏎ );` → `(line deleted)`
- `src/model/session.zig:584` guard-delete: `if (slot.slot >= self.delta.len) return error.MixerNotBuilt;` → `if (slot.slot >= self.delta.len) {}`
- `src/cli/forward.zig:851` statement-delete: `views.attn_output = buf.attn;` → `(line deleted)`
- `src/cli/forward.zig:847` statement-delete: `views.decay = buf.decay;` → `(line deleted)`
- `src/model/session.zig:589` boundary: `if (slot.slot >= self.cache.len) return error.MixerNotBuilt;` → `if (slot.slot > self.cache.len) return error.MixerNotBuilt;`
- `src/cli/forward.zig:841` statement-delete: `views.q_conv = buf.conv_out[0..s.key_dim];` → `(line deleted)`
- `src/cli/forward.zig:840` statement-delete: `views.conv_silu = buf.conv_out;` → `(line deleted)`
- `src/cli/forward.zig:350` statement-delete: `try refused.flush(); // the line is the whole answer of a run that ends here` → `(line deleted)`
- `src/cli/forward.zig:852` statement-delete: `views.z = buf.z;` → `(line deleted)`
- `src/cli/forward.zig:850` statement-delete: `views.new_state = buf.ssm_state;` → `(line deleted)`
- `src/cli/forward.zig:845` statement-delete: `views.v_predelta = buf.conv_out[two_key_rows..];` → `(line deleted)`
- `src/cli/forward.zig:849` statement-delete: `views.beta_sigmoid = buf.strength;` → `(line deleted)`
- `src/cli/forward.zig:843` statement-delete: `views.k_conv = buf.conv_out[s.key_dim..two_key_rows];` → `(line deleted)`
- `src/model/session.zig:458` boundary: `if (caches > 0) { // a model with no attention block carves no run for one` → `if (caches >= 0) { // a model with no attention block carves no run for one`
- `src/model/reference.zig:208` boundary: `while (block <= block_number_max) : (block += 1) {` → `while (block < block_number_max) : (block += 1) {`
- `src/cli/forward.zig:853` statement-delete: `views.final_output = buf.normed;` → `(line deleted)`
- `src/model/session.zig:121` statement-delete: `errdefer gpa.free(mask);` → `(line deleted)`
- `src/cli/forward.zig:848` statement-delete: `views.beta = buf.beta;` → `(line deleted)`
- `src/model/layer.zig:326` guard-delete: `if ((which == .delta_net) != (blocks.mixer != null)) return error.MixerNotBuilt;` → `if ((which == .delta_net) != (blocks.mixer != null)) {}`
- `src/model/session.zig:589` guard-delete: `if (slot.slot >= self.cache.len) return error.MixerNotBuilt;` → `if (slot.slot >= self.cache.len) {}`
- `src/cli/forward.zig:854` statement-delete: `views.linear_attn_out = buf.out;` → `(line deleted)`
- `src/model/session.zig:128` arithmetic: `.scale = 1.0 / @sqrt(@as(f32, @floatFromInt(shape.head_elements))),` → `.scale = 1.0 * @sqrt(@as(f32, @floatFromInt(shape.head_elements))),`
- `src/model/layer.zig:327` guard-delete: `if (which == .attention and blocks.attention == null) return error.MixerNotBuilt;` → `if (which == .attention and blocks.attention == null) {}`
