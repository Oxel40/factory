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
| assertion-density | assert_density | 2.0329457364341086 | >= 2 | 2.004024144869215 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 738 | no_decrease - | 726 | yes | pass |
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
| forward-check-layer0 | forward_rel_l2_layer0 | 7.955551070242233E-8 | track - | 7.955551070242233E-8 | no | pass |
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
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 35 | no | pass |
| fuzz-coverage | fuzz_edges | 824 | track - | 842 | no | pass |
| mutation-score | mutation_score | 0.989 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 1 | <= 0 | 0 | yes | **FAIL** |
| equivalent-mutants | mutants_equivalent | 0 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 36 | track - | 20 | no | pass |
| mutants-planted | mutants_planted | 89 | track - | 60 | no | pass |
| mutants-generated | mutants_generated | 141 | track - | 80 | no | pass |
| size | loc | 39278 | track - | 38077 | no | pass |

**no-surviving-mutants** offenders:
- `src/model/attention.zig:394 guard-swap survives (Mutation section below)`

### Real model: `app forward --check` (advisory)

```
input max_abs 0 rel_l2 0
layer 0 max_abs 1.4901161193847656E-8 rel_l2 7.955551070242233E-8
layer 1 max_abs 0.24712564889341593 rel_l2 0.44154735825959807
layer 2 max_abs 0.24673720262944698 rel_l2 0.3699504237558603
layer 4 max_abs 0.24615349620580673 rel_l2 0.3883611064511467
layer 5 max_abs 0.2934455871582031 rel_l2 0.1998630724141653
layer 6 max_abs 0.2952847480773926 rel_l2 0.20163857900683768
layer 8 max_abs 0.2629396915435791 rel_l2 0.28466463423145105
layer 9 max_abs 0.26297640800476074 rel_l2 0.2837263920644793
layer 10 max_abs 0.26172327995300293 rel_l2 0.27467593128306755
layer 12 max_abs 0.22951672226190567 rel_l2 0.30260991258413467
layer 13 max_abs 0.22951942309737206 rel_l2 0.30111889124824015
layer 14 max_abs 0.22978362813591957 rel_l2 0.2819162615527633
layer 16 max_abs 0.22927536070346832 rel_l2 0.2921547606926565
layer 17 max_abs 0.22906285896897316 rel_l2 0.2901901008605738
layer 18 max_abs 0.22906804457306862 rel_l2 0.2897405273132767
layer 20 max_abs 0.2292037196457386 rel_l2 0.2918842048182062
layer 21 max_abs 0.27667129039764404 rel_l2 0.2921666677620855
layer 22 max_abs 0.30552437901496887 rel_l2 0.29154059096109214
layer 24 max_abs 0.40208762884140015 rel_l2 0.28625157684686975
layer 25 max_abs 0.40665751695632935 rel_l2 0.28830360824360846
layer 26 max_abs 0.6132049560546875 rel_l2 0.27037156306956617
layer 28 max_abs 0.495186448097229 rel_l2 0.3290025106426247
layer 29 max_abs 0.5795519053936005 rel_l2 0.33667600091442174
layer 30 max_abs 0.5772222280502319 rel_l2 0.3195618735818713
layer 32 max_abs 0.6652147769927979 rel_l2 0.39567934093101487
layer 33 max_abs 0.6896675825119019 rel_l2 0.40558811493402763
layer 34 max_abs 0.6907041072845459 rel_l2 0.40731471058299523
layer 36 max_abs 1.2707033157348633 rel_l2 0.38661810828175625
layer 37 max_abs 1.438323736190796 rel_l2 0.3856918454956156
layer 38 max_abs 1.600593090057373 rel_l2 0.4220255618617942
layer 40 max_abs 1.6224544048309326 rel_l2 0.4917270952491585
layer 41 max_abs 1.5784295797348022 rel_l2 0.4866204347906165
layer 42 max_abs 1.5763717889785767 rel_l2 0.4884265736331375
layer 44 max_abs 3.790116786956787 rel_l2 0.4080486529779742
layer 45 max_abs 3.7927117347717285 rel_l2 0.4165997125227622
layer 46 max_abs 3.8379292488098145 rel_l2 0.44127727445217324
routes: 48, matching the capture in order: 0
```
### Mutation: 88 of 89 mutants killed (lines changed since `b6391d5b048b`)

36 did not compile and count for nothing; 1207 s. 17 of the lines are in `/// Test helper` functions, which are never mutated (`src/model/attention.zig` 17): only a hand plant tests them. Only the first 125 of 141 ran.

Each survivor fails the `no-surviving-mutants` gate. Add the test that kills it, or, only when no test can tell it apart, claim it in `tests/equivalent_mutants.jsonl` with the reason (see fitness/mutate.sh):

- `src/model/attention.zig:394` guard-swap: `if (@as(u64, mask.len) != cache.rows) return Error.MaskLengthMismatch; // one value per key ⏎ if (cache.written >= cache.rows) return Error.CacheFull; // and one row per token` → `if (cache.written >= cache.rows) return Error.CacheFull; // and one row per token ⏎ if (@as(u64, mask.len) != cache.rows) return Error.MaskLengthMismatch; // one value per key`
