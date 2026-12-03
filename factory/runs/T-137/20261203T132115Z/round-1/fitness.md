### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.028747433264887 | >= 2 | 2.0020964360587 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 723 | no_decrease - | 713 | yes | pass |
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
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.303 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 1 | track - | 0 | no | pass |
| fuzz-coverage | fuzz_edges | 824 | track - | 845 | no | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 2 | track - | 3 | no | pass |
| mutants-invalid | mutants_invalid | 20 | track - | 47 | no | pass |
| mutants-planted | mutants_planted | 88 | track - | 150 | no | pass |
| size | loc | 37751 | track - | 36821 | no | pass |

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 0.0013507455587387085 rel_l2 0.010235526084745088
layer 1 max_abs 0.24715515226125717 rel_l2 0.44245398798302865
layer 2 max_abs 0.2467614896595478 rel_l2 0.3694771612947334
layer 4 max_abs 0.24605625495314598 rel_l2 0.3890022412303662
layer 5 max_abs 0.3115561008453369 rel_l2 0.20267621722049434
layer 6 max_abs 0.31369709968566895 rel_l2 0.20466330250999815
layer 8 max_abs 0.2821328639984131 rel_l2 0.2874381903953968
layer 9 max_abs 0.2821028232574463 rel_l2 0.2865037242507455
layer 10 max_abs 0.2815210819244385 rel_l2 0.2774002268430469
layer 12 max_abs 0.22941505163908005 rel_l2 0.30486872572979035
layer 13 max_abs 0.22941773757338524 rel_l2 0.303308046482291
layer 14 max_abs 0.22950375452637672 rel_l2 0.28416597495173224
layer 16 max_abs 0.2289975881576538 rel_l2 0.2946218358310734
layer 17 max_abs 0.2287762202322483 rel_l2 0.29284454813977634
layer 18 max_abs 0.22878159955143929 rel_l2 0.29232571715893013
layer 20 max_abs 0.2456502914428711 rel_l2 0.2940495819239912
layer 21 max_abs 0.2776888310909271 rel_l2 0.294286527531549
layer 22 max_abs 0.30631545186042786 rel_l2 0.293584704099887
layer 24 max_abs 0.4027758240699768 rel_l2 0.28868298653332314
layer 25 max_abs 0.4071658253669739 rel_l2 0.29084566112803456
layer 26 max_abs 0.6100655198097229 rel_l2 0.2729278270415741
layer 28 max_abs 0.49361395835876465 rel_l2 0.33111035364875824
layer 29 max_abs 0.5749591886997223 rel_l2 0.33872347474198977
layer 30 max_abs 0.5727283954620361 rel_l2 0.32179802577045713
layer 32 max_abs 0.6825551986694336 rel_l2 0.3978178162047033
layer 33 max_abs 0.7073764801025391 rel_l2 0.4077445675337718
layer 34 max_abs 0.7085093259811401 rel_l2 0.4094851016841913
layer 36 max_abs 1.2889666557312012 rel_l2 0.3883569633496204
layer 37 max_abs 1.4535890817642212 rel_l2 0.3880114193727957
layer 38 max_abs 1.616437554359436 rel_l2 0.42422004511508765
layer 40 max_abs 1.6388168334960938 rel_l2 0.49392075901144417
layer 41 max_abs 1.59401273727417 rel_l2 0.4888575508566399
layer 42 max_abs 1.5951484441757202 rel_l2 0.4907605609983422
layer 44 max_abs 3.814152240753174 rel_l2 0.4095665357821698
layer 45 max_abs 3.812530994415283 rel_l2 0.4178283562768275
layer 46 max_abs 3.8551955223083496 rel_l2 0.4426704425476252
routes: 48, matching the capture in order: 0
```
### Mutation: 86 of 88 mutants killed (lines changed since `7de7e4055cba`)

20 did not compile and count for nothing; 1209 s. Only the first 108 of 300 ran.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/ops/vec_dot_iq.zig:314` arithmetic: `return float.f16_to_f32(std.mem.readInt(u16, row[at + d_at ..][0..half_bytes], .little));` → `return float.f16_to_f32(std.mem.readInt(u16, row[at - d_at ..][0..half_bytes], .little));`: d_at is the declared offset of the f16 d field, `const d_at: u32 = 0;`, so at + d_at and at - d_at are the same u64 byte index for every row and at, and both read the same two bytes.
- `src/ops/vec_dot_iq.zig:314` operand: `return float.f16_to_f32(std.mem.readInt(u16, row[at + d_at ..][0..half_bytes], .little));` → `return float.f16_to_f32(std.mem.readInt(u16, row[at ..][0..half_bytes], .little));`: The dropped operand is the declared offset `const d_at: u32 = 0;`, so at + d_at and at are the same u64 byte index for every row and at, and both read the same two bytes.
