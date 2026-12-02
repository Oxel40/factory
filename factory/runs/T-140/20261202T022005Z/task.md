## T-140: Replace the asserts that restate a guard
status: in-progress

The fitness row `no-guarded-asserts` (advisory) lists asserts that are the exact complement of an
`if (condition) return ...;` guard just above them, such as `if (count > limit) return
error.TooMany;` then `assert(count <= limit);`. They can never fire, so they test nothing; they
only keep `assert_density` above its floor. On main there were 4: `src/gguf/file.zig`
(`read_alignment`) and `src/model/config_rules.zig` (`validate` twice, `layer_kind`).

For each assert the row lists when this task starts: delete it, or replace it with an assert that
can fire. A good replacement is a postcondition on what the function computes or returns, or a
precondition its caller must keep. Do not swap it for another restatement the analyzer cannot
see (a guard's condition with its operands reworded is still a restatement).

### Acceptance
- `guarded_asserts` is 0, and `assert_density` stays at 2 or above.
- Each replacement assert names, in the plan, an input or state that would make it fire.
- After this task, the humans make `no-guarded-asserts` a gate.

