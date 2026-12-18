VERDICT: APPROVE

The split is what the task and plan ask for, it is a true move, and the acceptance items hold
under my own measurements in this session.

## Plan conformance

`git diff --name-only a09188c` over the owned paths is exactly the six files §3 names —
`src/model/image_writer.zig` (new), `src/model/testing.zig`, `src/model.zig`, `src/cli/forward.zig`,
`src/cli/forward_test.zig`, `src/model/weights_test.zig` — and nothing else in the tree. No test was
written or rewritten (§7), no declaration renamed, `build.zig` untouched as §3 says.

- Move is byte-identical, checked by me, not taken from the report:
  `diff <(git show a09188c:src/model/testing.zig | sed -n '573,891p') <(tail -n +25 src/model/image_writer.zig)`
  prints nothing (319 lines, new file lines 25-343).
- The remainder of `testing.zig` is the base's lines 1-572 except exactly what §3 allows: the four
  image-writer header lines, the `model/weights.zig` import line, `fn write_entry(` → `pub fn
  write_entry(`, and one trailing blank line. `write_entry` is the only visibility change, and it
  already carries a `///` line (`pub_undocumented` 20, unchanged).
- Family separation holds: `grep -cE "build_fixture|expect_config_error|fixture_specs|config_of"
  src/model/image_writer.zig` → 0; no image-writer name survives in `testing.zig` (its only `image`
  is the metadata key `qwen4exp.ple.image_token_id` at `src/model/testing.zig:75`). Both files import
  one way (`image_writer.zig` → `testing.zig`), and `gguf_tensor_info`/`gguf_header` are still used
  in `testing.zig` at lines 191 and 341, so no dead import was left behind.
- §6 step 5: `grep -rn "model/testing.zig" src tests --include='*.zig'` answers two lines
  (`cli/forward_test.zig:17`, `model.zig:20`), and both sentences are about the config fixture's
  metadata entries, not the writer.
- `tiny_mixer`/`tiny_ple` moved with the plan's stated reason (§2: they are `weights.Derived` counts
  whose callers price image rows), which is the choice task item 3 offers.

Deviations: all four grepped against `plan.md` before weighing them (4 items by `grep -c '^[0-9]+\.'`
under that heading). All four are real: §6 step 1 does say "and the base fitness run"; §8 does
predict "every mutant on a changed line dies in the test that moved with it, or is claimed"; the
`src/cli/forward.zig` import really did change position in the block (visible in the diff, and it
keeps that block alphabetical); §6 step 6 does promise "Both outputs pasted below". No deviation is
cited against a heading or step that does not exist, and none opened a file the phantom named. The
two `Revised during the build` notes now in `plan.md` are this factory's convention (11 other runs'
`plan.md` carry one), not an overreach.

## Correctness — what I measured, not what the report says

- **Acceptance item 1 (no behaviour change), reproduced end to end.** In `$TMPDIR`: base tree from
  `git archive a09188c src tests build.zig build.zig.zon` (its `testing.zig` is 891 lines, no
  `image_writer.zig`), after tree from the worktree; `zig build --prefix` for each, then
  `app forward --check /home/erik/.local/share/factory/reference/m3`:
  `base_exit=0 after_exit=0`, stdout 12599 bytes each, stderr 0 bytes each,
  `sha256 7090546c2203f7fadfcb4a4cc2445c5ba20d5a1d99cbcf88db5f33a72c1c61d4` for both, and `cmp`
  between the two files prints nothing. The two binaries differ (`e1396c90…` vs `196df85a…`) and are
  the same size, 19414754 bytes, so the fixture file does not reach the product binary.
- **Test blocks run, and they bite.** Control in a fresh copy of the finished tree
  (`src tests build.zig build.zig.zon`, fresh `ZIG_LOCAL_CACHE_DIR`): `zig build test --summary all`
  exits 0 with `31/31 steps succeeded; 974/974 tests passed`, and the base copy under the same
  conditions answers `974/974` too. Note that the plain `zig build test` I first ran printed `run
  test cached` and exit 0 without running anything; every number below comes from a run with no
  `cached` line in its log.
- **Five hand plants** (the tool reaches almost none of this diff — see Notes), one per build, in a
  scratch copy:
  1. `probe_section_bytes` 148 → 149 (`src/model/image_writer.zig:217`): exit 1,
     `647/648 tests passed (1 failed)`, the failure
     `model.image_writer.test.the section the offsets price is the section the file holds`. The moved
     section test runs and pins the walked length.
  2. `probe_beta_short_bytes: [36]u8` → `[40]u8` (line 209), in isolation: exit 1, `647/648 (1
     crashed)`, `model.image_writer.test.a row whose bytes do not fill its dimensions is refused
     terminated with signal ABRT` — `probe_aborts`' signal guard fires when the row is no longer
     short. The negative case is real, not decoration.
  3. `for (row.dims)` → `for (row.dims[0..2])` in `image_row_bytes` (line 97): exit 1, 4 compilation
     errors, the paired `assert(@as(u64, row.bytes.len) == bytes)` at line 99 firing at comptime
     through `image_data_bytes` from `src/cli/forward_test.zig:1367`. So dimensions 0-2 are pinned.
  4. `for (row.dims)` → `for (row.dims[0..3])`: exit 0, tests actually ran. Survives — see nit 2.
  5. Deleted `const Array_elements = model_testing.Array_elements;` (line 21): exit 0. Provably dead
     — see nit 1.
- Arithmetic and state over time in the moved writer: `image_data_start` rounds up and asserts
  `start >= used`; `image_data_bytes` and `image_file` walk the same offsets and the pair is pinned
  by `assert(used == section_bytes)` plus the test that reads each row back at its own literal
  offset in `probe_offsets`; padding between rows is zeroed and asserted zero, and nothing trails the
  section. No loop is unbounded, no error is swallowed, allocation stays inside
  `probe_parse`/`gguf.parse` under `std.testing.allocator`.
- Cross-file names cited by the moved doc comments all exist: `model/ple.zig:116 pub fn shape`,
  `model/delta_net.zig:66 pub fn shape`, `model/weights.zig:60 pub fn name_of`,
  `gguf/tensor_info.zig:184 pub fn data_start`.
- Report arithmetic checked: `model_image.` uses in `src/cli/forward_test.zig` 16 and
  `model_testing.` 14, `model_image.` in `src/model/weights_test.zig` 3 — the report's counts.
  `grep -rh '^test ' src tests | wc -l` 823 (base 823), fuzz calls 9, `image_writer.zig` 3 blocks,
  `testing.zig` 0; `wc -l` 566 and 343, both under 600. No line exceeds 100 columns.

## Mutants and equivalence claims

No claim was added to `tests/equivalent_mutants.jsonl` (the diff touches only the six files; the
round's run reads `mutants_equivalent 0`), so there is no equivalence verdict of this change to
judge. The surviving mutant the tool could not plant is in nit 2, where I name the input.

## Nits (non-blocking)

- `src/model/image_writer.zig:21` — `const Array_elements = model_testing.Array_elements;` is dead:
  nothing in the file names it (`grep -c "Array_elements" src/model/image_writer.zig` → 1, the alias
  line itself), and deleting the line leaves `zig build test` at exit 0 with the tests run (my plant
  5). §4 asked for five aliases; four are used, this one is not — delete it.
- `src/model/image_writer.zig:97` — `for (row.dims) |dimension| elements *= dimension;` is pinned for
  dimensions 0-2 but not for `dims[3]`: my plant `row.dims[0..2]` fails at comptime (paired assert at
  line 99) while `row.dims[0..3]` passes the whole suite, exit 0, because every `Image_row` in the
  tree has `dims[3] == 1` — pre-existing at the base: `git grep -Fn 'dims = .{' a09188c -- src tests |
  grep -Fv ', 1, 1 }'` lists exactly six rows (`src/cli/forward_test.zig:1219,1234,1239` as
  `.{ 2, 2, 3, 1 }`, `src/model/weights_test.zig:61-63` as `.{ 8, 5, 3, 1 }` / `.{ 5, 8, 3, 1 }`) and
  the same six now. Instead: give one row of `probe_rows` (`src/model/image_writer.zig:190-194`) a
  fourth dimension > 1 — its `bytes` array, `probe_offsets` (line 214) and `probe_section_bytes`
  (line 217) move with it — so `dims[3]` weighs something and the `row.dims[0..3]` mutant dies.
- `src/model/image_writer.zig:53` — `tiny_ple`'s doc comment ends "The walk fixture below declares
  the head these counts stand for." There is no walk fixture below it in this file: what follows is
  `Image_row`, the writers, the `probe_*` fixtures and three tests; the fixture it means is
  `ple_one_head` in `src/cli/forward_test.zig:2060`. False at the base too (the same sentence named
  nothing below it in `testing.zig`), but this round put it in a file whose body it misdescribes.
  Name the file (`cli/forward_test.zig`'s PLE walk fixture) or drop the positional word.

## Notes

- The round's mutation rows are thin by construction, and I did not treat them as evidence:
  `mutants_planted 3`, `mutants_generated 4`, `mutants_invalid 1`, `mutants_survived 0`, with the
  footer recording that 91 changed lines are in `/// Test helper` bodies the tool never mutates
  (`src/model/image_writer.zig` 83, `src/cli/forward_test.zig` 5, `src/model/weights_test.zig` 3).
  A whole-move diff of fixture code plants almost nothing, so the five hand plants above, plus my own
  `forward --check` replay of both revisions, are what the approval rests on. The footer states the
  blind spot rather than hiding it; that is the tool working as designed, not a miss by this change.
- One sentence in the implementer's report is wrong about the tree while its conclusion holds:
  "Every fixture row in the tree has `dims = .{ rows, cols, 1, 1 }`". Six rows are `.{ a, b, 3, 1 }`
  (`src/cli/forward_test.zig:1220,1235,1240`; `src/model/weights_test.zig:61-63`), at the base and
  now. What is true, and what makes the plant survive, is that `dims[3]` is 1 in every row.
- `doc_lines_deleted`: the report's base/finished table says `null | null`, which is right for the two
  runs the implementer ran (both left `FITNESS_MUTATION_BASE` unset), but the round's own run in
  `round-1/fitness.md` prints `doc_lines_deleted 10` (advisory, previous 26) — consistent with the
  deletions §8 lists (four `testing.zig` header lines plus reworded caller comments). Nothing wrong;
  just do not read the report's `null` as the round's number.
- The implementer's Concern about a transient failing CLI test is green-run noise, measured rather
  than assumed: the base copy and the finished copy both print 11 `failed command:`, 4 `usage: app`,
  and 1 `slices differ` line on their way to `974/974 tests passed` with exit 0. Those lines come
  from tests that deliberately exercise a refused command and a bad argv; they appear in a passing
  run of both revisions.
- `fuzz_edges` moved 845 → 867 across the two runs I compared indirectly (the implementer's pair) and
  the round's run prints 842 against 844: advisory coverage wobble, and no fuzz step is touched by
  this diff.
