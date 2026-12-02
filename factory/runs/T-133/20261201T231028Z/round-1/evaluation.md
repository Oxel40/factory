# Evaluation: T-133 round 1

VERDICT: REVISE

The move itself is clean and provably behaviour-preserving: every hunk in `src/cli/forward.zig`
above the `/// Test helper:` boundary is a `pub` marker (10 new, 5 already `pub`) or the import
comment, so the command's product lines are byte-for-byte the base and `app forward --check`
cannot print different bytes. What is missing is the test plan: the shared writer arrived with no
test of its own, and I measured a non-equivalent survivor in its arithmetic.

1. `src/model/testing.zig` — plan §7 (plan.md:334-343) names two tests for the new writer, and the
   file has none (`grep -c '^test ' src/model/testing.zig` → 0; the implementer's Deviation 4
   admits this). Measured, not assumed: in a copy of `src tests build.zig build.zig.zon` under
   `$TMPDIR`, replacing the body of `image_row_bytes` (`src/model/testing.zig:627-631`) with
   `return @as(u64, row.bytes.len);` — pricing the section and every offset from `bytes.len` and
   deleting the paired dims assert — left the whole tree green (`zig build test` exit 0, 501
   tests). The mutant is **not** equivalent: `add_tensor(row.name, &row.dims, .f32, start)` prices
   the stored `nbytes` from `dims` while placement is priced by that same number, so a row whose
   `bytes` disagree with its four dimensions declares a tensor that runs into the next slot. Add
   both plan tests here: (a) a three-row table with unequal row sizes and one row needing padding,
   written and parsed back with `gguf/file.zig`, asserting each tensor's `offset` is the aligned
   end of the row before it and each `data.len` is that row's own byte count; (b) the same table
   with one row's `bytes` one element shorter, and again one element longer, each asserted to trip
   the byte-count assert on `image_data_bytes` (the writer's answer for the table and the offsets
   `gguf/file.zig` read back from it). Today only `weights_test`'s own `fix_row_bytes`
   (`src/model/weights_test.zig:203`) makes a mismatch panic, and no fixture ever mismatches.
2. `src/model/weights_test.zig:212-229` (`fix_write`) — plan.md:99-103 states this helper's two
   asserts are "the scratch cursor ends at the byte count `image_data_bytes` answers for the same
   table, and every row's bytes end inside `scratch`". The first is not in the code, and the
   implementer's Deviation 2 says it is. Note the plan's literal equality cannot hold at this
   call site: `used` sums *unaligned* widths and the table's `ssm_dt.bias` (`{3,1,1,1}`, 12 bytes)
   is padded to 32, so the cursor and `image_data_bytes` differ by exactly the padding. Do this
   instead, keeping the assert count flat: replace `assert(rows.len <= table.len);` (:215) — which
   no input can trip, since every caller passes a slice of `fix_rows` or of
   `Fix_subset.rows: [fix_rows.len]Fix_row` — with
   `assert(model_testing.image_data_bytes(table[0..rows.len], @intCast(fix_alignment)) <= fix_data_bytes);`,
   which pins the fixture's own pricing against the scratch the writer is handed (its `nbytes`
   arithmetic already agrees with `fix_row_bytes`, because `image_row_bytes:630` asserts each
   row's width). Correct Deviation 2 in the next report.
3. `src/cli/forward_test.zig:1344` — `assert(@as(u64, specs.len) + image_array_specs.len ==
   image_metadata_count)` compares a value with its own definition: `image_metadata_count` is
   defined at :1325 as `image_scalar_specs.len + image_array_specs.len`, and `specs.len` is
   `image_scalar_specs.len` at comptime, so it is `27 + 1 == 27 + 1` and can never fire
   (TigerStyle: no tautologies; the `no-vacuous-asserts` gate missed it because the two sides are
   textually different). Replace it in place — do not just delete it, the tree's margin over the
   2.0 floor is 3 asserts (905/451) — with the fact the base pinned as a literal:
   `assert(image_scalar_specs.len + image_array_specs.len == 28); // units: entries, the count the base pinned`.
4. `src/model/weights.zig:12` — `// test-only: the writer the fixtures build with` sits above
   `const gguf_model_files = @import("../gguf/model_files.zig");`, which is neither test-only (its
   `ModelFiles`/`Tensor` are the binder's product types, used at :16-17 and throughout) nor a
   writer. It is false at the base too (verified in `git show 2723911:src/model/weights.zig`), but
   this change deleted the sentence's true twin from `weights_test.zig`, so the only copy left in
   the tree is the wrong one. Delete the comment, or state what the import is.

## Nits (non-blocking)

- None

## Deviations audited (all five, against plan.md)

- Deviation 1 (`Image` kept, scratch a second argument): plan.md:68 does carry the one-buffer
  signature and plan.md:70-72 the "Revised during the build" note. Real. Justified: the two callers
  size the scratch differently (`forward_test.zig:1357` prices `image_data_bytes_max` at comptime;
  `weights_test.zig:213` uses `fix_data_bytes`), and `finish` copies the data into `buffer`, so a
  stack scratch that dies on return is safe (checked `src/gguf/builder.zig:302,305`).
- Deviation 2 (`fix_write` not `fix_image`): plan.md:96-103. Real; the assert claim in it is wrong
  (item 2).
- Deviation 3 (`forward.zig` keeps one test and a `model/testing.zig` import): plan.md:39 does say
  "product code only … the test-only imports dropped (`…`, `model/testing.zig`)". Real. Justified:
  `fitness/analyzer/src/main.zig:914` (`allocation-sites`) fails any product file that allocates
  with no `checkAllAllocationFailures` in the same file, and `mixer_run` allocates; the tree has
  precedent (`src/gguf/file.zig` 17 tests, `src/model/reference.zig` 21, `src/cli/dequantize.zig`
  7, each with `// test-only` imports). The walk's allocation test survived the move
  (`src/cli/forward_test.zig:1880`).
- Deviation 4 (no tests in `src/model/testing.zig`): real, and it is REVISE item 1.
- Deviation 5 (test counts): the plan's numbers are wrong, the implementer's are right, and I
  measured them at the base: `git show 2723911:src/model/weights_test.zig | grep -c '^test '` = 21
  (plan.md:344 says 19), `git show 2723911:src/cli/forward.zig | grep -c '^test '` = 24
  (plan.md:40, :346 say 26). `src/cli/forward_test.zig` holds those same 24 names, unmodified in
  what they assert, plus one new test (`every allocation of a mixer run failing is reported, and
  none of them leaks`) — so no test body was lost and `tests` 668 → 669.
- No scope creep: the `image_scalar_specs` / `image_array_specs` / `image_specs(count, interval,
  kept)` data table in `forward_test.zig` is exactly what plan.md:46-47 orders, and the two
  "unpinned" claims in that file's comments are false — see the plants below.

## Plants (this session, one bash call each, in a copy at `$TMPDIR/copy` with a reused cache)

Baseline in the copy: 501 tests passed, exit 0 (the fs tests work in a writable copy; they do not
in the read-only worktree).

1. `image.alignment_bytes = 32 → 1` (write the section without rounding): **killed** — sizes
   disagree with every downstream literal (`weights_test:811` expected 8132, found 7416), 5 test
   steps failed.
2. Placement at `scratch[used]` while offsets stay `start` (offsets no longer match placement):
   **killed** — `cli.forward_test.test.two recurrent blocks walk, and each block's own ids meet
   their own capture`.
3. `image_row_bytes` returns `bytes.len` and its dims assert is deleted (the dims↔bytes pairing
   and the two dims guards): **survived**, exit 0, 501 tests. Non-equivalent → item 1.
4. `tiny_mixer.conv_kernel = 2 → 3` (the moved fixture): **killed** at compile time by
   `assert(tiny_shape.total_elements == 56)` (`forward_test.zig:734`).
5. Swapped `kept`/`interval` in `image_specs`' branches (the swapped-argument plant the tool does
   not reach, since it only mutates product code outside `test` blocks): **killed** — the two walk
   tests that read `expert_used_count` and `full_attention_interval`.

Also checked by reading, not planted: `fix_write`'s three asserts are all reachable through
`Fix_subset` (the `at`-drop tests, the two-entry tables, `Fix_keep_all`), and the moved writer's
`assert(scratch.len >= section_bytes)` is what would fire if a weights fixture grew past
`fix_data_bytes`.

## Notes

- The `no-surviving-mutants` gate was near-vacuous for this diff, and should not be read as
  evidence about the new writer: the pass generated 7 mutants and planted 4 (fitness.json reports
  `generated 7, compiled 4, planted 4, killed 4`). `fitness/mutate.sh:284` skips lines inside a
  `/// Test helper:` body, and the writer's `image_file`/`image_data_bytes`/`image_row_bytes`/
  `zero_row`/`tiny_mixer` all carry that doc comment, so nothing was planted in the 140 new lines
  of product code this task created; the 4 that did plant all landed in `forward.zig` guards
  (`runs_mixer`, `image_name` bounds, two `check_model` steps). The mutation footer's
  "0 equivalent mutants claimed" therefore says nothing about the writer — its real gap is item 1.
- The acceptance item "the bytes before and after are identical" holds by construction, and I did
  not re-run the 83 GB command: the product region of `forward.zig` changed only by `pub` markers,
  and the fitness advisory `forward --check` values match plan §6's before capture (stdout and
  stderr `sha256sum` prefixes `2649730b`, 62 928 bytes; `forward_check_files_sha256`
  `5d6299a6`, 2 092 bytes).
- `fuzz_edges` 841 against the base's 845 (`coverage-of-fuzzed-parsers` is tracked, not a gate):
  no product file's inputs changed in this task, so the 4-edge difference is inside the run-to-run
  sampling noise of `std.testing.fuzz`. The plan's `fitness-prediction` block printed 900 for this
  metric, a number the gate has never reported — worth knowing before it is quoted as an expected
  value.
- Two asserts in the moved code restate facts the code already guarantees and can never fire first:
  `zero_row`'s `assert(@as(u64, row.bytes.len) > 0)` (`model/testing.zig:612`) when
  `image_row_bytes` has just asserted the same width is `≥ 4`, and `image_data_bytes`'s
  `assert(used >= tensors.len * image_f32_bytes)` (:656), implied by the per-row assert. Both came
  with the move and I left them alone; they are not over-permissiveness, and replacing them spends
  the 3-assert margin, so I list neither above.
