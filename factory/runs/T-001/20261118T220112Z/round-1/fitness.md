### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | - | yes | pass |
| tests | test_ok | 1 | == 1 | - | yes | pass |
| format | fmt_ok | 1 | == 1 | - | yes | pass |
| function-length | fn_lines_max | 15 | <= 70 | - | yes | pass |
| line-length | line_length_max | 98 | <= 100 | - | yes | pass |
| assertion-density | assert_density | 2.375 | >= 2.0 | - | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | - | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | - | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | - | yes | pass |
| tests-never-shrink | tests | 12 | no_decrease - | - | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | - | no | pass |
| todo-markers | todo_count | 0 | no_increase - | - | no | pass |
| size | loc | 380 | track - | - | no | pass |

