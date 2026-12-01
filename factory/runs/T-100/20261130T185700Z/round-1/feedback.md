VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| tests-releasesafe | test_releasesafe_ok | - | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 86 | <= 70 | 65 | yes | **FAIL** |
| line-length | line_length_max | 121 | <= 100 | 100 | yes | **FAIL** |
| assertion-density | assert_density | 1.9634146341463414 | >= 2 | 2.002557544757033 | yes | **FAIL** |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 640 | no_decrease - | 630 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 11 | track - | 9 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | - | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | - | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.304 | <= 0.315 | 0.304 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | 4 | track - | 4 | no | pass |
| fuzz-coverage | fuzz_edges | - | track - | 845 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 30 | no | pass |
| mutants-planted | mutants_planted | - | track - | 72 | no | pass |
| size | loc | 32269 | track - | 31498 | no | pass |

**function-length** offenders:
- `src/cli/forward.zig:294 check_model() is 86 lines`

**line-length** offenders:
- `src/cli/forward.zig:1491 is 101 columns`
- `src/model/ffn.zig:600 is 121 columns`

**assertion-density** offenders:
- `src/cli/dequantize.zig:36 print_row() has 1 assertions`
- `src/cli/dequantize.zig:53 write_row() has 0 assertions`
- `src/cli/dequantize.zig:107 write_row_with_allocator() has 0 assertions`
- `src/cli/forward.zig:87 print_route() has 0 assertions`
- `src/cli/forward.zig:154 read_residual() has 1 assertions`
- `src/cli/forward.zig:190 mixer_run() has 0 assertions`
- `src/cli/forward.zig:217 ffn_run() has 0 assertions`
- `src/cli/forward.zig:242 layer_diff() has 1 assertions`
- `src/cli/forward.zig:279 check() has 0 assertions`
- `src/cli/forward.zig:386 block_diffs() has 1 assertions`
- `src/cli/forward.zig:496 capture() has 1 assertions`
- `src/cli/forward.zig:960 fixture_layer_diffs() has 0 assertions`
- `src/cli/forward.zig:1017 residual_file_bytes() has 1 assertions`
- `src/cli/forward.zig:1026 write_layer_residual() has 1 assertions`
- `src/cli/forward.zig:1046 write_digest_list() has 1 assertions`

**zig build** output (tail):
```
install
+- install app
   +- compile exe app debug native 2 errors
src/cli/forward.zig:346:9: error: local variable is never mutated
    var route_ids: []u32 = try gpa.alloc(u32, @intCast(route_slots));
        ^~~~~~~~~
src/cli/forward.zig:346:9: note: consider using 'const'
/usr/lib/zig/std/Io/Writer.zig:751:13: error: missing opening {
            @compileError("missing opening {");
            ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
referenced by:
    print_route: src/cli/forward.zig:95:22
    write_report: src/cli/forward.zig:133:24
    9 reference(s) hidden; use '-freference-trace=11' to see all references
error: 2 compilation errors
failed command: /usr/bin/zig build-exe -Odebug -Mroot=src/main.zig --cache-dir .zig-cache --global-cache-dir /home/erik/.local/state/factory/zig/global --build-root . --name app --zig-lib-dir /usr/lib/zig/ --listen=-

Build Summary: 0/3 steps succeeded (1 failed)
install transitive failure
+- install app transitive failure
   +- compile exe app debug native 2 errors


```

