# T-159 round 1 — implementer

## Summary

The tests of `src/model/reference.zig` moved into `src/model/reference_test.zig`, verbatim, with no
behaviour change. `reference.zig` went from 1796 lines to 670 and holds no `test` block and no
fixture; the new file holds 1168 lines and the 33 blocks.

Worktree at the task base `16a7904` (`git rev-parse --short HEAD`), mutation base
`a36b585ca2a985ea76137d0c78577f5da8144010`.

The move is byte-identical. The region is base lines 672..1796 (1125 lines, `grep -c ''` of
`git show a36b585:src/model/reference.zig` = 1796); in the new file it starts at line 39, the first
`/// Test helper:` line, and runs to the end (1130 lines, five of them the added case of Deviation 1):

```
$ git show HEAD:src/model/reference.zig | sed -n '672,1796p' > $TMPDIR/base-region.txt
$ sed -n '39,$p' src/model/reference_test.zig > $TMPDIR/new-region-final.txt
$ diff $TMPDIR/base-region.txt $TMPDIR/new-region-final.txt; echo "diff exit=$?"
187c187
<     var buffers: [5][512]u8 = undefined;
---
>     var buffers: [6][512]u8 = undefined;
202a203,207
>
>     // The row `list_row` composes in the shape `sha256sum` writes, so each row above is refused for
>     // its one bad field and not for the helper's separator, `./` or newline.
>     const composed: []const u8 = list_row(&buffers[5], hex, "  ", "hc_init.bin");
>     try std.testing.expectEqualStrings(hex ++ "  ./hc_init.bin\n", composed);
diff exit=1
```

That is the whole difference: the six `>` lines are Deviation 1, and the 1124 other moved lines carry
no change of any kind, comments included. Before that case was added the same `diff` printed nothing
and exited 0, and it printed nothing again after `zig fmt`. The only other edits to `reference.zig` are eight lines gaining
`pub ` — `git diff --unified=0 -- src/model/reference.zig | grep '^+[^+]'` prints exactly eight lines,
each `pub const` of the base line below it:

```
+pub const checksum_list_bytes_max: u64 = 32_768;
+pub const node_index_bytes_max: u64 = 8_192;
+pub const node_type_f32: []const u8 = "f32";
+pub const node_path_bytes_max: u64 = 64;
+pub const digest_hex_bytes: u64 = 2 * Sha256.digest_length;
+pub const f32_bytes: u64 = 4;
+pub const routing_id_bytes: u64 = 4;
+pub const digest_name_separator_bytes: u64 = 2;
```

Eight, not ten: the region names `name_bytes_max` and `token_list_bytes_max` only inside comments, so
they stay private. The new file's alias block holds 24 names, every one used by the moved text
(a script over the file finds no alias named once). `grep -c '^test ' src/model/reference.zig` is 0,
`grep -c 'testing' src/model/reference.zig` is 0, and the file ends at its `comptime` block of
constant relations, which stayed with the constants it asserts.

Behaviour clause, the acceptance command run on the real model and the M3 capture from two installs,
each exit 0 (`zig build --prefix`, 2m43s and 2m28s of run time):

```
$ "$TMPDIR/zig-out-base/bin/app"  forward --check /home/erik/.local/share/factory/reference/m3 --json > forward-base.jsonl
$ "$TMPDIR/zig-out-split/bin/app" forward --check /home/erik/.local/share/factory/reference/m3 --json > forward-split.jsonl
$ cmp forward-base.jsonl forward-split.jsonl; echo $?
0
$ wc -c forward-base.jsonl forward-split.jsonl
23575 forward-base.jsonl
23575 forward-split.jsonl
$ sha256sum forward-base.jsonl forward-split.jsonl
d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09  forward-base.jsonl
d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09  forward-split.jsonl
```

`forward-base.jsonl` is 214 lines. `zig-out-base` is the task base, built before the first edit;
`zig-out-split` is the finished tree, built after the last edit.

## Files changed

```
$ git diff --numstat a36b585ca2a985ea76137d0c78577f5da8144010 -- src tests bench build.zig build.zig.zon
1	0	src/model.zig
8	1134	src/model/reference.zig
```

plus the new file `src/model/reference_test.zig` (1168 lines, 33 `test` blocks), and this run's
`plan.md` and this report. Nothing under `tests/`, `bench/`, `build.zig` or `build.zig.zon` changed:
`src/model.zig`'s one added line is `_ = @import("model/reference_test.zig");`, which is what the
`registered-files` gate reads.

## Deviations from the plan

1. The plan's §7 opens "No test is written or reworded; all 33 move under their own names, and the
   negative space moves with them." One case was added, and one array in that block grew from five
   buffers to six. The first mutation pass (before the addition) planted 8 mutants on the changed
   lines, killed 6, 1 did not compile, and one survived:

   ```
   - `src/model/reference_test.zig:280` string: `const columns: []const u8 = "{s}{s}./{s}\n";`
     → `const columns: []const u8 = "{s}{s}./{s}\n_";`
   ```

   It is the format string of the fixture helper `list_row`. All five of its callers hand the reader a
   malformed row and expect `BadChecksumList`, so appending `_` to the helper's output leaves every
   one of those refusals intact — no existing input separates it. It is not an equivalent mutant: a
   row `sha256sum` really writes separates it, so the case was added rather than claimed, in
   `test "a digest list written in another shape is refused before it can match"`, after its loop:

   ```zig
   const composed: []const u8 = list_row(&buffers[5], hex, "  ", "hc_init.bin");
   try std.testing.expectEqualStrings(hex ++ "  ./hc_init.bin\n", composed);
   ```

   `hex` is that test's own 64-character literal and the name is spelled `"hc_init.bin"`, not the
   constant the product reads, so the helper's separator, its `./` and its newline are pinned whole.
   The pass after the addition planted the same mutant and killed it (numbers below). The plan carries
   a `Revised during the build:` note for this at §7.
2. §7's three group counts were wrong as drafted: it said "The 13 capture-read blocks", "The 9
   routing blocks", "The 11 node blocks". The measured split of the base file at `const
   fixture_routing` (base line 1064) and `const fixture_nodes` (base line 1377) is 16, 7, 10, total
   33:

   ```
   $ awk '/^test /{n++; if(NR<1064) a++; else if(NR<1377) b++; else c++} END{print a,b,c,n}' $TMPDIR/base-ref.zig
   16 7 10 33
   ```

   §7 now prints the measured numbers and the command; no block moved differently from the plan's
   description of it.
3. The new file's `//!` header is one line shorter than drafted. The draft said "each writes a
   capture directory under `std.testing.tmpDir`", which is false of 8 of the 33 blocks: 25 use
   `std.testing.tmpDir`, and the other 8 call `residual_name`, `routing_name`,
   `ple_stage_name`, `parse_index` or a `Trace` buffer directly (found with an awk over the blocks
   looking for `tmpDir`). The shipped header says "Most write a capture directory …", and names what
   the rest ask directly. Nothing else in the moved text changed.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-final"` after the last edit: exit 0,
`"pass": true`. The base run of the same script on the unmodified task base also printed
`"pass": true`. Rows where the two runs differ, and every gate this change can move:

| manifest id (op, threshold, gate) | base | after |
| --- | --- | --- |
| `allocation-failure-tests` (<= 0, gate) | 0 | 0 |
| `tests-never-shrink` (no_decrease, gate) | 856 | 856 |
| `size` (track) | 46722 | 46766 |
| `comment-ratio` (<= 0.302, gate) | 0.301 | 0.301 |
| `pub-documented` (no_increase, gate) | 20 | 20 |
| `allocation-sites` (track) | 36 | 36 |
| `dead-declarations` (track) | 5 | 5 |
| `registered-files` (<= 0, gate) | 0 | 0 |
| `referenced-files` (<= 0, gate) | 0 | 0 |
| `no-import-cycles` (<= 0, gate) | 0 | 0 |
| `layering` (<= 0, gate) | 0 | 0 |
| `line-citations-never-grow` (no_increase, gate) | 100 | 100 |
| `assertion-density` (>= 2, gate) | 2.0032626427406197 | 2.0032626427406197 |
| `function-length` (<= 70, gate) | 68 | 68 |
| `line-length` (<= 100, gate) | 100 | 100 |
| `build` / `tests` / `tests-releasesafe` / `format` (== 1, gate) | 1 | 1 |
| `fuzz` (== 1, gate), `fuzz-tests-never-shrink` (no_decrease) | 1, 6 | 1, 6 |
| `golden-regen` (== 1, gate) | 1 | 1 |
| `real-model-inspect` (== 1, gate) | 1 | 1 |
| `forward-check-runs-gate` (== 1, gate) | 1 | 1 |
| `forward-layers-never-shrink` (no_decrease, gate) | 36 | 36 |
| `forward-check-layer0-gate` (<= 0.001, gate) | 7.8104485826178e-08 | 7.8104485826178e-08 |

Every other metric of the two runs is equal, including `files` apart from its +1 for the new file
(96 → 97) and `line_length_max`, `fn_lines_max`, `usize_count`, `todo_count`, `history_refs`,
`parse_errors`, `unbounded_loops`, `swallowed_errors`, `vacuous_asserts`, `guarded_asserts`,
`dependencies`, `citations_bad`, `symbols_bad` and `unregistered_files`/`unreferenced_files`.
`doc_lines_deleted` is `null` in both runs, and `mutation_ok` is `null` because `FITNESS_MUTATION_BASE`
is set by the orchestrator, not by these calls. `mutation-runs` therefore did not gate here; the pass
below is the separate `mutate.sh` run.

`zig build test` exit 0 (twice), `zig build` exit 0, `zig fmt src build.zig` clean.

Mutation, the final tree, the task's base:

```
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation-final" a36b585ca2a985ea76137d0c78577f5da8144010
### Mutation: 7 of 7 mutants killed (lines changed since `a36b585ca2a9`)

1 did not compile and count for nothing; 149 s. 182 of the lines are in `/// Test helper` functions,
which are never mutated (`src/model/reference_test.zig` 182): only a hand plant tests them.

No mutant survived.
```

`{"generated":8,"planted":7,"killed":7,"survived":0,"invalid":1,"unrun":0,"skipped":182,"score":1,
"seconds":149}` — one slice reached the last mutant, so no `MUTANTS_OFFSET` pass was needed, and
nothing was appended to `tests/equivalent_mutants.jsonl`. The earlier pass that found the survivor is
`$TMPDIR/mutation.json` (`"survived":1`, `score` 0.857); the killed one is above.

## Concerns

- `comment-ratio` measures 0.301 against a threshold of 0.302 in both the base and the finished tree:
  a margin of 0.001. This change did not move it, but the next task that adds comment lines to this
  tree can fail that gate on a rounding step, and the margin is worth knowing.
- 182 of the new file's lines are `/// Test helper` bodies, which `mutate.sh` reports as never
  mutated, yet the surviving `string` mutant was planted on one of them (`list_row`). The fixtures are
  therefore guarded only where a test asserts a fixture's own bytes; the seven malformed-row rows in
  `list_row`'s one caller still have no positive control beyond the new assert. A hand plant on
  `digest_list`, `routing_digest_list`, `write_nodes` or `append_index` is what would test the rest,
  and no gate does it.
- The new file is 1168 lines, the largest test file in the tree. Nothing gates its size; a later split
  of it is a separate task, and §9 of the plan forbids doing part of one here.
- The one mutation pass ran with `MUTATION_BUDGET_S=600` and finished in 149 s; the round's own pass
  over the same diff should cost the same. `mutants_generated` 8 for a 1142-line diff is small because
  the tool plants nothing on the comment and constant-free lines that make up most of the move.
