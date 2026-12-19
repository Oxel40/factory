PLAN
## T-159: Move the tests of `src/model/reference.zig` into their own file

## 1. Goal

Move every `test` block and every test fixture of `src/model/reference.zig` into a new sibling
`src/model/reference_test.zig`, verbatim, with no behaviour change. `reference.zig` keeps only the
product readers; the allocation-failure tests move with the rest because the analyzer now pairs a
product file with its `<name>_test.zig` sibling (human answer 1 to `factory/questions/T-159.md`).

## 2. Assumptions

- The task base is this worktree's HEAD (`16a7904`); the mutation base the orchestrator names is
  `a36b585`. The human answer says to redo the move on main, not to apply the stopped attempt's
  `$TMPDIR` copy, so nothing is inherited from it.
- Shape re-measured on this tree, not the stopped attempt's numbers: `src/model/reference.zig` is
  1796 lines; the test region is lines 672..1796 (1125 lines, 33 `test` blocks, 13 test-helper
  functions and 2 fixture constants); the product region is lines 1..671, ending with the file's
  `comptime` block of constant relations, which stays where it is because it asserts product
  constants against product names.
- Ten private file-scope names appear in the test region's text. Eight are named by code and become
  `pub`; `name_bytes_max` and `token_list_bytes_max` appear only inside comments and stay private.
  The eight: `checksum_list_bytes_max`, `node_index_bytes_max`, `node_type_f32`,
  `node_path_bytes_max`, `f32_bytes`, `routing_id_bytes`, `digest_hex_bytes`,
  `digest_name_separator_bytes`. Each already carries a `///` line, so `pub_undocumented` does not
  move (T-108's rule: a private name the tests need becomes `pub`, and only that).
- The moved text names product declarations unqualified, so the new file aliases each one it uses
  (`const Node = reference.Node;` style), the way `src/model/weights_test.zig` does. The bodies keep
  their own words, so an alias list is the only new prose besides the file's `//!` header.
- No golden file, no `tests/` file, no `build.zig` line changes: `build.zig`'s test step roots
  `src/main.zig`, which reaches `src/model.zig`, which registers the new file.

## 3. Files

- `src/model/reference_test.zig` (new): the `//!` header, the `@import`s, one alias per product name
  the moved text uses, then the 1125 lines of fixtures and 33 test blocks moved verbatim.
- `src/model/reference.zig`: lines 672..1796 deleted; `pub` added to the eight constants named in
  §2. Nothing else.
- `src/model.zig`: one line in its `test {}` block, `_ = @import("model/reference_test.zig");`, the
  line the `registered-files` gate checks.
- `factory/runs/T-159/20261218T140140Z/plan.md`, `round-1/implementer.md`: this plan and the report.

## 4. Design

No new logic. The move's correctness is one equality, checked by a command not by an assertion:

- `moved = sed -n '672,1796p' <base>/src/model/reference.zig` equals the bytes from the new file's
  first `/// Test helper:` line to its last line, and equals the bytes deleted from
  `src/model/reference.zig` (`diff` of the two, exit 0).
- The only other edits in `src/model/reference.zig` are eight lines that gain `pub ` and keep every
  other byte: `git diff --unified=0` for that file prints exactly eight changed lines.
- Names the new file must alias, from the grep of the region against the product file's file-scope
  declarations: `Error`, `ReadError`, `Node`, `Reference`, `parse_index`, `open`, `open_into`,
  `checksum_list_name`, `token_list_name`, `residual_first_name`, `node_index_name`,
  `node_checksum_list_name`, `node_dir_name`, `residual_name_bytes_max`, `routing_name_bytes_max`,
  `ple_stage_name_bytes_max`, plus the eight newly-`pub` constants of §2. A name the region holds
  only in a comment (`logits_name`, `ple_stage_names`, `ple_stage_count`, `Trace`,
  `name_bytes_max`, `token_list_bytes_max`) gets no alias, so no alias is inert.
- Invariant the gates hold: `alloc_untested_files` stays 0 because `reference_test.zig` holds the
  three `checkAllAllocationFailures` calls of `reference.zig` and sits beside it in `src/model/`.
- Invariant of the split point: `reference.zig` holds no `test` block and no line after its
  `comptime` block, so the file ends at the constant-relation asserts (`grep -c '^test ' → 0`).

## 5. Template

`src/model/weights_test.zig`: its `//!` header form, its `const std = @import("std");` plus one
`@import` of the file under test, and its alias block. `src/model/config_test.zig` and
`src/model/ple_test.zig` are the same shape in the same directory; `src/model.zig`'s `test {}` block
is where each is registered.

## 6. Steps

1. Capture the base behaviour: `zig build --prefix "$TMPDIR/zig-out-base"`, then
   `timeout 840 "$TMPDIR/zig-out-base/bin/app" forward --check
   /home/erik/.local/share/factory/reference/m3 --json > "$TMPDIR/forward-base.jsonl"`; record
   `wc -c` and `sha256sum`. Check: exit 0 and a non-empty file.
2. Copy lines 672..1796 into the new file with its header and alias block; write it with the
   product `@import` of `reference.zig`. Check: `grep -c '^test '` is 33 in the new file.
3. Delete lines 672..1796 from `src/model/reference.zig`; add `pub` to the eight constants of §2.
   Check: `grep -c '^test ' src/model/reference.zig` is 0, `grep -c '' src/model/reference.zig` is
   671.
4. `diff` the moved bytes against `sed -n '672,1796p'` of the base file (the equality in §4).
   Check: `diff` prints nothing.
5. Add the `src/model.zig` registration line. Check: `timeout 840 zig build test` exit 0.
6. Count the test blocks before and after: `grep -c '^test '` over `src/` and `tests/`. Check: the
   total is unchanged.
7. Rebuild and re-run the acceptance command into `"$TMPDIR/forward-split.jsonl"`; `cmp` the two.
   Check: `cmp` exit 0, equal `wc -c` and `sha256sum`.
8. `zig fmt src build.zig`, then `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"`; fix what
   fails. Check: `pass: true`.
9. Mutation pass with the orchestrator's base, sliced by `MUTANTS_OFFSET` until a pass reaches the
   last mutant. Check: zero survivors, or a claim in `tests/equivalent_mutants.jsonl`.

## 7. Tests

No test is written or reworded; all 33 move under their own names, and the negative space moves
with them. Named by what they pin, from `grep -n '^test ' src/model/reference.zig`:

- The 16 capture-read blocks (`open_into writes the directory its own call names into the caller's
  reference`, `a capture that hashes reads its token and its first residual`, the two
  size-mismatch blocks on each side of the residual's length, the edited-byte, unlisted-name and
  bad-list blocks, the token-list blocks, both bound blocks, and
  `the trace holds a refused name at the width its buffer is priced at`) — each refusal keeps its
  own fixture and its `expectEqualStrings` of the refused name. The three counts here come from
  `awk '/^test /{n++; if(NR<1064) a++; else if(NR<1377) b++; else c++} END{print a, b, c, n}'` over
  the base file, split at `const fixture_routing` (base line 1064) and `const fixture_nodes` (base
  line 1377): 16, 7, 10, 33.
- The 7 routing blocks, including `a routing file of a different id count than the array is
  refused, naming the file` (short and long both), `a routing id that is negative is refused`, and
  the two name-bound blocks that assert a bound equals the longest name built.
- The 10 node blocks, including `a node index one byte past its bound is refused by name, and one
  at the bound is searched` (both sides of the limit), `a capture with one node list and not the
  other is refused` (the half-list guard), and `a node name as wide as the path the reader builds is
  read, and one wider is refused` (both sides of `node_path_bytes_max`).
- The 3 allocation-failure blocks (`every allocation of a capture / routing / node read is reported,
  and none of them leaks`) move too: the sibling pairing answers `alloc_untested_files` 0 for
  `reference.zig`.
- Negative space for the move itself: `src/model/reference.zig` must answer 0 for `grep -c '^test '`,
  and the moved bytes must `diff` clean against the base region — a moved block whose body changed
  is a behaviour change this task forbids.

Revised during the build: one test line is added, in the block §7 lists second among the capture
blocks (`a digest list written in another shape is refused before it can match`). Its fixture helper
`list_row` is the one line of the moved text that a planted mutant survives: all seven of its callers
hand the reader a malformed row, so appending `_` to the helper's format string leaves every refusal
intact. The added case composes one row in the shape `sha256sum` writes and asserts its whole bytes
against the literals `"  ./hc_init.bin\n"` and the test's own 64-character digest, which is the
helper's shape pinned on both sides. The `buffers` array of that block grows from five rows to six to
hold it. Nothing else in the moved text changes.

## 8. Fitness risks

Base metrics come from `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-base"` on the
unmodified task base, the after numbers from the same script on the finished tree; every row below is
pasted from that JSON, never composed.

Both runs are `/home/erik/factory/fitness/run.sh` in this session: the base on the unmodified task
base (`$TMPDIR/fitness-base.json`, `"pass": true`) and the after run on the finished tree
(`$TMPDIR/fitness.json`, `"pass": true`). Rows are the ones this change can move; every other row of
the two JSONs is equal in both.

| manifest id (op, threshold, gate) | base | after |
| --- | --- | --- |
| `allocation-failure-tests` (<= 0, gate) | 0 | 0 |
| `tests-never-shrink` (no_decrease, gate) | 856 | 856 |
| `allocation-sites` (track) | 36 | 36 |
| `dead-declarations` (track) | 5 | 5 |
| `pub-documented` (no_increase, gate) | 20 | 20 |
| `comment-ratio` (<= 0.302, gate) | 0.301 | 0.301 |
| `referenced-files` (<= 0, gate) | 0 | 0 |
| `registered-files` (<= 0, gate) | 0 | 0 |
| `no-import-cycles` (<= 0, gate) | 0 | 0 |
| `layering` (<= 0, gate) | 0 | 0 |
| `line-citations-never-grow` (no_increase, gate) | 100 | 100 |
| `size` (track) | 46722 | 46766 |
| `assertion-density` (>= 2, gate) | 2.0032626427406197 | 2.0032626427406197 |
| `function-length` (<= 70, gate) | 68 | 68 |
| `line-length` (<= 100, gate) | 100 | 100 |
| `tests` (== 1, gate) | 1 | 1 |
| `tests-releasesafe` (== 1, gate) | 1 | 1 |
| `format` (== 1, gate) | 1 | 1 |
| `fuzz` (== 1, gate) | 1 | 1 |
| `golden-regen` (== 1, gate) | 1 | 1 |
| `real-model-inspect` (== 1, gate) | 1 | 1 |
| `forward-check-runs-gate` (== 1, gate) | 1 | 1 |
| `forward-layers-never-shrink` (no_decrease, gate) | 36 | 36 |
| `forward-check-layer0-gate` (<= 0.001, gate) | 7.8104485826178e-08 | 7.8104485826178e-08 |

`mutation-runs` prints `None` in both runs because `FITNESS_MUTATION_BASE` is set by the
orchestrator, not by these calls; the mutation pass ran separately with the task's base, and its
numbers are in the report: 8 mutants generated from the changed lines of the three changed files, 7
planted, 7 killed, 1 did not compile, 0 survived, 0 unrun, and 182 lines reported as skipped inside
`/// Test helper` bodies. The risk that held was `allocation-failure-tests` (0 at the base, 0 after,
because the analyzer now pairs the sibling); `comment-ratio` sits 0.001 under its threshold in both
runs, so the new header's comment lines did not move it.

## 9. Out of scope

No product logic, name, constant, comment or assertion changes; the `comptime` block of constant
relations stays in `src/model/reference.zig`. No change under `fitness/`, `docs/`, `factory/` (other
than this run's plan and report), `tests/`, `bench/`, `build.zig` or `build.zig.zon`. No split of the
new file, however long it gets, and no re-naming of a test.
