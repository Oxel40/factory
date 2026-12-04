VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests-releasesafe | test_releasesafe_ok | - | == 1 | 1 | yes | pass |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 112 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 2.0236220472440944 | >= 2 | 2.004024144869215 | yes | pass |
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
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | - | track - | 1 | no | pass |
| forward-check-layers | forward_layers | - | track - | 36 | no | pass |
| forward-check-runs-gate | forward_ok | - | == 1 | 1 | yes | pass |
| forward-layers-never-shrink | forward_layers | - | no_decrease - | 36 | yes | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | - | track - | 7.955551070242233E-8 | no | pass |
| forward-check-routes | forward_routes_matched | - | track - | 0 | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | - | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | <= 0 | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.306 | <= 0.307 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 0 | track - | 35 | no | pass |
| fuzz-coverage | fuzz_edges | - | track - | 842 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 20 | no | pass |
| mutants-planted | mutants_planted | - | track - | 60 | no | pass |
| mutants-generated | mutants_generated | - | track - | 80 | no | pass |
| size | loc | 38827 | track - | 38077 | no | pass |

**line-length** offenders:
- `src/model/ple.zig:222 is 112 columns`
- `src/model/ple_test.zig:245 is 102 columns`

**zig build** output (tail):
```
install
+- install app
   +- compile exe app debug native 3 errors
src/model/ple_test.zig:202:26: error: use of undeclared identifier 'table_fixture'
    try model_ple.gather(table_fixture, &want_rows, &emb);
                         ^~~~~~~~~~~~~
src/model/ple_test.zig:232:26: error: use of undeclared identifier 'table_fixture'
    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
                         ^~~~~~~~~~~~~
src/model/ple_test.zig:267:26: error: use of undeclared identifier 'table_fixture'
    try model_ple.gather(table_fixture, &want_rows, run.buffers.emb[0..4]);
                         ^~~~~~~~~~~~~
error: 3 compilation errors
failed command: /usr/bin/zig build-exe -Odebug -Mroot=src/main.zig --cache-dir .zig-cache --global-cache-dir /home/erik/.local/state/factory/zig/global --build-root . --name app --zig-lib-dir /usr/lib/zig/ --listen=-

Build Summary: 0/3 steps succeeded (1 failed)
install transitive failure
+- install app transitive failure
   +- compile exe app debug native 3 errors


```

**zig fmt --check** wants to reformat:
```
src/model/ple_test.zig

```
