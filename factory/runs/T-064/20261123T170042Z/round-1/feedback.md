VERDICT: REVISE

The evaluator did not run: fix these first.

### Fitness: GATES FAILING

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 0 | == 1 | 1 | yes | **FAIL** |
| format | fmt_ok | 0 | == 1 | 1 | yes | **FAIL** |
| function-length | fn_lines_max | 48 | <= 70 | 48 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0308641975308643 | >= 2 | 2.0443037974683542 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 3 | <= 0 | 0 | yes | **FAIL** |
| tests-never-shrink | tests | 312 | no_decrease - | 294 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | no | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 5 | no_decrease - | 5 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| fuzz-coverage | fuzz_edges | 640 | track - | 638 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 0 | no | pass |
| size | loc | 15759 | track - | 15196 | no | pass |

**parse-errors** offenders:
- `tests/golden/router_test.zig`

**zig build test** output (tail):
```
test
+- run test
   +- compile test debug native 1 errors
tests/golden/router_test.zig:522:60: error: expected pointer dereference, optional unwrap, or field access, found 'const'
            assert(std.mem.indexOf(u8, router_readme, line.const()) != null);
                                                           ^~~~~
error: 1 compilation errors
failed command: /usr/bin/zig test -Odebug --dep quant -Mroot=tests/golden/router_test.zig -Odebug -Mquant=src/quant.zig --cache-dir .zig-cache --global-cache-dir /home/erik/.local/state/factory/zig/global --build-root . --name test --zig-lib-dir /usr/lib/zig/ --listen=-

test
+- run test w
usage: app inspect <path-to-first-shard.gguf>
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
usage: app inspect <path-to-first-shard.gguf>
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
usage: app inspect <path-to-first-shard.gguf>
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
usage: app inspect <path-to-first-shard.gguf>
       app dequantize <path-to-first-shard.gguf> <tensor> <row>
failed command: ./.zig-cache/o/21ea0152371660325be5abf18b419647/test --cache-dir=./.zig-cache --seed=0x807e1621 --listen=-

Build Summary: 16/19 steps succeeded (1 failed); 336/336 tests passed
test transitive failure
+- run test transitive failure
   +- compile test debug native 1 errors


```

**zig fmt --check** wants to reformat:
```
tests/golden/router_test.zig:522:60: error: expected pointer dereference, optional unwrap, or field access, found 'const'
            assert(std.mem.indexOf(u8, router_readme, line.const()) != null);
                                                           ^~~~~

```
