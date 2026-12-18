VERDICT: APPROVE

The split is a move. I proved that rather than reading it, and then killed the tests by hand,
because the mutation pass could only reach 11 of the 796+ changed lines.

## 1. Plan conformance

- §3's six files are the six files shipped; names match. §6 steps 1–7 all landed (the mutation
  pass ran over the changed lines against `33e4209bfaea`, `fitness.json` `"base": "33e4209…"`).
- Test blocks: `grep -c '^test '` over the six files is 14 + 14 + 3 + 8 + 1 + 0 = 40 — the base
  file's 39 (`grep -c '^test ' 33e4209:src/cli/forward_test.zig` = 39, `wc -l` = 3185, matching
  §Base, not the task's 1 911 / 32) plus the one fixture block §7's revision adds. Each base test
  name appears exactly once in the new tree (declaration-by-declaration pairing below found no
  `base 1 → new 2` for any `test:` or `fn:` key).
- Per-file line counts 838 / 722 / 792 / 340 / 329 / 283: every file under 1 000, one concern each.
  `src/cli.zig`'s test block names all seven `cli/forward*` modules, so `referenced-files` and
  `registered-files` are real, not reported: the cli test binary runs 649 blocks in my copy.
- Nothing outside `src/` changed: `git diff --name-only 33e4209…` lists only the seven `src/`
  files plus the run's own `plan.md`/`implementer.md`/`orchestrator.md`/`task.md`. `plan.md` is
  writable by a round-1 builder (`factory/iterate.sh:983`, `factory/config.sh:38 PIPELINE=builder`),
  so the three `Revised during the build:` notes are in order.
- No product code touched: `src/cli/forward.zig`, `report.zig`, `tests/` are absent from the diff.

## 2. The move, measured not read

I paired every top-level declaration (brace-depth extraction) of `33e4209:src/cli/forward_test.zig`
with its new home, stripping `pub ` and the `fixture.` / `img.` / `forward_module.` qualifiers, and
separately diffed the multiset of every non-blank line of the base file against the six new files.
46 declarations differ, and every difference is one of: a module qualifier, a `pub `, the
`capture` signature (Deviation 1), the new `capture_with_allocator` + its test, and re-wraps. **No
table value, no numeric literal, no assert and no comparison changed** — including `image_rows`,
the `two_delta_*` hex-float residuals, `image_file_bytes_max 8132`, `image_two_delta_file_bytes_max
11268` and `image_ple_file_bytes_max 12_580`. The 5 `comptime` blocks moved (3 in
`forward_image.zig`, 2 in `forward_ple_test.zig`), which is what keeps the shape/length relations
compiled. The base has no `comptime { _ = forward_module; }` anchor anywhere (grep), so §2's
sentence about anchors describes nothing that existed; registration in `src/cli.zig` is what makes
the new modules compile, and it does.

## 3. Deviations, all four grepped before weighing them

- Deviation 1 cites plan §4 "no new functions, types, constants or signatures…": `plan.md:42` says
  exactly that. It contradicts the shipped `capture(alloc, …)` — real deviation, and necessary:
  `fitness/analyzer/src/main.zig:918-921` counts a file with `allocation_sites > 0` and no
  `checkAllAllocationFailures` in the same file, and `forward_fixture.zig` allocates, so the split
  trips the `allocation-failure-tests` gate unless the writer names its allocator.
- Deviation 2 cites "`forward_fixture.zig` (0 test blocks — writers only…)": `plan.md:80`, verbatim.
- Deviation 3 cites "`function_length` max 80": `plan.md:107`, verbatim; the round's table reads
  `fn_lines_max 70 / previous 70`, so the correction is right.
- Deviation 4 names no plan line; the plan line it contradicts is `plan.md:109`
  "`line_length_max` 100 gate -> unchanged; no line is re-wrapped." I measured the base file: zero
  lines over 100 columns, and the shipped six files also zero. Four moved lines were re-wrapped,
  not three — see Notes; the tokens are unchanged in all four.

## 4. Hand plants (the mutation pass reached 11 lines; these reach the 785 it skipped)

One plant per command, one scratch copy of `src tests build.zig build.zig.zon` under `$TMPDIR`, one
warm cache; every build actually ran (never `run test cached`). All killed:

| plant | what | result |
|---|---|---|
| A | delete `defer printed.deinit(allocator);` in `capture_with_allocator` | compile error (unused mutation) |
| A2 | `deinit` → `clearRetainingCapacity` | `leaked 1 allocations` in the new fixture test — the added test has teeth |
| C | `forward_fixture.zig` `residual_file_bytes` `.little` → `.big` | 11 fail, 1 crash |
| D | `write_routing` `routing_name(…, block)` → `0` | compile error (unused parameter) |
| D2 | same, `block + 1` | 13 fail |
| E | `image_file_bytes_max` 8132 → 8133 (container-scope data, never mutated by the tool) | `the image declares the config numbers…` fails |
| F | delete `try fixture.write_digest_list(…)` in `walk_image_capture` | compile error |
| F2 | same statement, `names[0 .. listed - 1]` | 8 fail |
| G | swap the block-0/block-1 residuals in `walk_two_delta_capture` (a swapped-argument plant) | `two recurrent blocks walk…` fails |
| H | `forward_image.zig` `tensor_bytes` `.little` → `.big` | 15 fail, 1 crash |
| K | swallow the OOM in `capture_with_allocator` (`catch return`) | compile error: the checker requires `OutOfMemory` in the helper's error set, so "failing is reported" cannot be silently neutered |

Ten planted, ten killed. Nothing that moved into `forward_fixture.zig` or `forward_image.zig` lost
its pin by crossing a module boundary: the fixture's writers are pinned from tests in all four test
files, and the image's tables are pinned from the walk and head tests.

`tests/equivalent_mutants.jsonl` gained no entries and the round has no survivors, so there is no
equivalence claim to judge.

## 5. Metric gaming

`tests` 822 → 823 comes from the one gate-forced fixture block, and that block is not padding: A2
kills it. `assert_density` 2.00503 (floor 2) fell only because `density_functions` went 595 → 596
with the new zero-assert helper — the predicted figure exactly. `fn_lines_max`, `line_length_max`,
`usize_count`, `comment_ratio` and `pub_undocumented` are flat. The 38 functions in these files keep
the `/// Test helper:` tag they had at base except `write_routing`, which had no doc comment at all
(untagged at base, `plan.md` §9 forbids deleting helpers) and gained one because it is now `pub`
(`fitness/run.sh:354-358` counts `pub` declarations with no `///` above); the tag is the
convention every other writer in the module carries, and D2 shows its body is still pinned.

## Nits (non-blocking)

- `src/cli/forward_image.zig:17,18` (`const check_model = forward_module.check_model;`,
  `const print_tokens_model = forward_module.print_tokens_model;`),
  `src/cli/forward_fixture.zig:15` (`const write_report = report_module.write_report;`, whose only
  other mention is the doc comment at `:96`), and `src/cli/forward_walk_test.zig:20`
  (`const mixer_run = forward_module.mixer_run;`) are import aliases with no use in their file —
  each name appears only in prose (`forward_image.zig:112,469,676`,
  `forward_walk_test.zig:507`), and `forward_fixture.zig:12`'s `report_module` import exists only
  to feed `:15`. I deleted all five lines in the scratch copy and `zig build test` reported
  `649/649 tests passed` (exit 0): they are dead, and they mislead about what each file does — a
  reader of `forward_image.zig` (which holds no test block) is told by `:15` that "the command every
  test below runs" is used there. Delete the four aliases and `report_module`, and re-comment
  `forward_image.zig:15` to say what that import supplies (`reference_token`, `top_count`).

## Notes

- The report's `Concerns` repeat the plan's `fuzz_edges` number: it says "`fuzz_edges` tracked
  842 -> 846". This round's `round-1/fitness.json` measures **844**, and the round's own table prints
  `844 | track | 842`. The plan's `fitness-prediction` fence differs from the shipped metrics in
  exactly three keys: `doc_lines_deleted` (null → 4), `mutation_ok` (null → 1) and `fuzz_edges`
  (846 → 844); the other 35 match, so the "verified equal" claim held except for that one number.
- Deviation 4 says "three >100-column lines". Four moved lines were re-wrapped. The one it omits is
  the base's `try std.testing.expectEqual(@as(u64, image_file_bytes_max), image_bytes); // the buffer
  is exact`, whose trailing comment moved to its own line above the statement (now
  `src/cli/forward_walk_test.zig:466-467`). The count belongs to the report, not the tree, so it
  files no nit.
- Plan-vs-tree difference I found myself (not a Deviation): §4's invariant "`fixture` and `image`
  import no `cli` file" and §6 step 2's "importing nothing from `cli`" are both contradicted —
  `forward_fixture.zig:12` imports `report.zig` and `forward_image.zig:15` imports `forward.zig`.
  That is what the base file did, and the image tables need `forward.zig`'s `top_count` and
  `reference_token` (`forward_image.zig:606-607`). The invariant that matters holds: the direction
  is one-way among the six test files, `import_cycles` is 0, and the `layering` gate passes.
- The mutation row is thin but not vacuous: 13 generated, 11 planted, 11 killed, 2 invalid, 785
  lines skipped as `/// Test helper` bodies (`fitness.json` `"skipped"`) plus container-scope
  tables. The ten plants above are the evidence for the 785 lines.
- Pre-existing, carried unchanged and out of this task's scope (§9): `closed_bytes`
  (`forward_image.zig:85`) and `open_mixer` (`:110`) are unused at the base and now — `grep -rn`
  finds no reference in either tree — and `write_stage_file` re-encodes the same f32 loop that
  `residual_file_bytes` owns. No action asked: the plan forbids merging or deleting helpers here.
- Everything measured in this session came from a copy of `src tests build.zig build.zig.zon` under
  `$TMPDIR` with its own `ZIG_GLOBAL_CACHE_DIR`/`ZIG_LOCAL_CACHE_DIR`; the read-only worktree was
  never built in.
