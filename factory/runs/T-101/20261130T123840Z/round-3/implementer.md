# T-101 round 3 — implementer

Task base `c80206dc4e80e07f9a43004a2e498b156e598f0c`; round-2 HEAD `95f7618`.

## Summary

Round 3 fixed the two failing gates and the two surviving mutants of round 2, and wrote the two
`§7` test cases that no appendix held. Nothing else in the delta moved: `step` and its stage
helpers (`convolve`, `normalize_qk`, `gates`, `recurrence`, `gate_norm`), `shape`, `parts_of`,
`Buffers.from_slice` and `zero_state`, and the CLI walk are as round 2 left them — the diff of this
round over round 2 is comment re-wraps, the one fixture constant, one removed assert, one new
length assert, and the two new tests.

- `line-length`: `line_length_max` 103 → 100.
- `no-vacuous-asserts`: `vacuous_asserts` 1 → 0.
- Mutation: 71 of 72 killed, **no survivor**; one claimed equivalent (the round-2 `errdefer`
  survivor), recorded in `tests/equivalent_mutants.jsonl`.
- `§7` cases 5 and 6 (`q`/`k` unit L2 length per key head; `z` scales the answer) now exist as
  `test "q and k reach the step at unit L2 length, one norm per key head"` and
  `test "the gate projection z scales the answer, and reaches nothing before it"`; the file's test
  count went 628 → 630.

## Files changed

`git diff --numstat c80206dc4e80e07f9a43004a2e498b156e598f0c -- src tests build.zig`

```
1064    36      src/cli/forward.zig
1       0       src/model.zig
803     0       src/model/delta_net.zig
1       1       src/model/reference.zig
1       0       tests/equivalent_mutants.jsonl
```

`git diff --numstat HEAD -- src tests` (what this round added on top of round 2):

```
34      47      src/cli/forward.zig
60      6       src/model/delta_net.zig
1       0       tests/equivalent_mutants.jsonl
```

`git status --short` after the last edit: `M src/cli/forward.zig`, `M src/model/delta_net.zig`,
`M tests/equivalent_mutants.jsonl` — all inside the allowed paths, and no probe or scratch file was
left in the tree.

## Deviations from the plan

1. **A fourth `src/` file.** §3's table names three files; `src/model/reference.zig` is `+1 -1`.
   Appendix B's test `layer_diff refuses a capture whose digest row is malformed` reads
   `model_reference.residual_name_bytes_max`, which one word makes `pub`
   (`src/cli/forward.zig:206` and `:924` are the two readers). Required by the appendix's own text.
2. **§7 cases 5 and 6 had no fence.** Neither test name occurs in `plan.md`
   (`grep -c 'unit L2 length, one norm per key head\|scales the answer, and reaches nothing' plan.md`
   prints 0; §7 lists them only as `q and k reach the step at unit L2 length` and
   `the gate projection z scales the output`), and neither exists in round 2's file
   (`git show 95f7618:src/model/delta_net.zig | grep -c 'unit L2\|scales the answer'` prints 0).
   Written from §7's wording plus §4's signatures: the first
   recomputes each key head's sum of squares from the step's own `b.q` and `b.k` and pins it inside
   1 ± 1e-4 — a norm taken over all of `key_dim` (4 here) leaves each head near one half — and
   asserts `small_shape.head_size == 2`, the per-head width it walks. The second runs the fixture
   twice, with a gate table of all-32s and one of all-0s, and pins `z` at 192 against 0, `normed`
   and `out` at exactly half, and `conv_out`, `attn` and `ssm_state` bit-identical: that is §7's
   "two `z` tensors differ, outputs differ" plus §4's contract that `z` reaches `gate_norm` and
   nothing else. Two new fixture tables (`gate_open_weights`, `gate_silent_weights`) come with them.
3. **`image_file_bytes_max`: 12288 → 7940, plus an exact-length assert.** Appendix B wrote
   `const image_file_bytes_max: u64 = 12288; // Counted with slack: the walk below asserts the exact total`
   and no assert pinned the total, so the §7 fixture-size pin was the fix and the limit mutant
   (`12288 → 12289`) is only killable once the constant is exact. The real count, measured this
   round by a temporary probe inside `image_file` (`std.debug.print`, since deleted; the build
   failed with `expected 12345, found 7940`), is **7940 bytes**, and
   `model image: qwen4exp, two blocks, delta net plus full attention` now asserts
   `expectEqual(@as(u64, image_file_bytes_max), image_bytes) // the buffer is exact`. The doc
   comment now states that it is an exact count.
4. **One assert Appendix B dictated was removed.** The last line of `image_file`'s third walk was
   `assert(used == section_bytes); // the two walks place the same bytes`. It compared the copy
   cursor with `section_bytes`, the total the *first* walk leaves the same variable at, and the copy
   walk computes every `start` with the same `image_data_start(used)` call the pricing walk uses, so
   the two sides are equal by construction of the lines above it. With it gone `vacuous_asserts`
   went 1 → 0 (round-2 `fitness.json` against the run pasted below). The function keeps its other
   two asserts: the per-row `the bytes hold the row`, and `assert(section_bytes <=
   image_data_bytes_max)`, which is the one that fires when the section outgrows the `data` array
   that same walk copies into.
5. **Comment re-wrapping.** The plan's fences arrived with one-word continuation lines
   (`/// four`, `/// of a`, `/// own,`, `/// key`, `// would`, `// hands`, …) and several
   over-long lines. Every comment line in the delta was re-flowed to at most 100 columns without
   changing a word; `zig fmt` reports the tree clean and prints nothing.

## Feedback addressed (round-2/feedback.md)

1. *Split the two lines over 100 columns, both in Appendix B text.* `src/cli/forward.zig` 1229 is
   now 100 columns and the `model image: … two model-level counts differ` assert at old 1634 is
   split across two lines. `awk 'length>100 {…}' src/cli/forward.zig src/model/delta_net.zig
   src/model.zig src/model/reference.zig` prints nothing; the gate row is
   `| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |`.
2. *Remove or replace the vacuous assert.* Removed, per Deviation 4:
   `| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |`.3. *Kill `src/cli/forward.zig:1383` limit (`image_file_bytes_max` 12288 → 12289).* Fixed with the
   exact constant and the exact-length assert (Deviation 3). With 7940 in the source, the planted
   7941 fails `model image: qwen4exp, two blocks, delta net plus full attention`.
4. *Kill or claim `src/cli/forward.zig:164` statement-delete (`errdefer gpa.free(memory)`).*
   Claimed, appended to `tests/equivalent_mutants.jsonl`. The reason: `mixer_run` allocates
   `shape.total_elements` values and hands that run and the same `Shape` to `Buffers.from_slice`,
   whose only refusals are `NoMemory` for `memory.len == 0` and `BufferLengthMismatch` for a length
   other than the sum of `parts_of(s)` that it asserts equals `s.total_elements`; `shape` sets that
   field from the same `parts_of(&s)` walk and asserts it exceeds `row_elements`, which
   `@max(@max(embd, value_dim), conv_taps)` puts at or above `conv_taps`, itself asserted at 1 or
   more. No input runs the `errdefer`, so no test can tell the deleted line from the written one.
   The alternative — a `checkAllAllocationFailures` case — was tried in reasoning and reaches
   nothing: such a case fails on the allocation, not on the free, and `std.testing.allocator`
   cannot see a leak on a path that never runs. The comment on line 164 now states the fact the
   claim rests on (`the carve is the last step, and nothing owns the run before it`).

## Fitness

`zig build` → exit 0; `zig build test` → exit 0; `zig fmt src build.zig` → exit 0, no output.

`FITNESS_MUTATION_BASE=c80206dc4e80e07f9a43004a2e498b156e598f0c MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 700 /home/erik/factory/fitness/run.sh . "$TMPDIR/fit6"` → exit 0

```
### Fitness: all gates pass
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.002557544757033 | >= 2 | 2.0056338028169014 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 2 | no | pass |

### Mutation: 71 of 72 mutants killed (lines changed since `c80206dc4e80`)

30 did not compile and count for nothing; 180 s.

No mutant survived.
```

`jq -r '.pass, .metrics.line_length_max, .metrics.vacuous_asserts, .metrics.tests' "$TMPDIR/fit6.json"`

```
true
100
0
630
```

Other metrics on the final tree: `build_ok 1`, `test_ok 1`, `test_releasesafe_ok 1`, `fmt_ok 1`,
`fn_lines_max 65`, `usize_count 0`, `comment_ratio 0.304`, `pub_undocumented 20`, `loc 31498`,
`allocation_sites 9`, `alloc_untested_files 0`, `symbols_bad 0`, `citations_bad 0`,
`line_citations 100`, `recursive_fns 0`, `unbounded_loops 0`, `swallowed_errors 0`, `todo_count 0`,
`fuzz_tests 6`, `fuzz_ok 1`, `golden_regen_ok 1`, `inspect_real_ok 1`, `unreferenced_files 0`,
`unregistered_files 0`, `layer_violations 0`, `import_cycles 0`.

The standalone mutation pass the prompt gave, on the final tree
(`MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mut4" c80206dc4e80e07f9a43004a2e498b156e598f0c`),
prints the same `71 of 72` and `No mutant survived.`

## Concerns

- `image_file_bytes_max` is now an exact fixture count (7940). Any change to the image's rows or
  metadata fails `model image: qwen4exp, two blocks, delta net plus full attention` instead of
  passing silently. That is the pin the `limit` mutant needed, and whoever edits the fixture next
  has to recount.
- The equivalence claim for line 164 is only as strong as the shape argument above. If a later task
  lets `Shape.total_elements` reach 0, or lets `Buffers.from_slice` refuse for a new reason, the
  claim goes false and a test becomes required; the claim's text names those refusals so the
  evaluator can check them.
- `assert_density` is 2.0026 against a 2.0 floor, and `zig build test` runs 630 test blocks: an
  assert removed from this delta later needs a replacement, not a deletion.
- The `z` fixture relies on `sigmoid(192)` being exactly 1.0 (`expf(-192)` underflows to 0), which
  is what makes the open/silent pair exactly 1 and exactly 1/2. A change to the gate's clamp moves
  the two equalities.
- §7 case 9 (`a row scratch shorter than the widest row is refused`) is pinned through the tensor
  bytes, not the row scratch: the row scratch is sized from `Shape`, so the input that reaches
  `ops.matvec`'s refusal is `qkv` stopped short of its fourteenth row, and the test asserts
  `error.RowOutOfRange` passes through `step`. Same error, same call, one different input.
