## Guidance received 2026-12-18

### T-159: Move the tests of `src/model/reference.zig` into their own file

asked: 2026-12-13T17:27:58Z
reason: the builder needs guidance

Run journal: `factory/runs/T-159/20261213T165133Z` (on main once the retro lands). Branch: `factory/T-159-20261213T165133Z`.

#### Question

> NEEDS_GUIDANCE
> ## T-159: Move the tests of `src/model/reference.zig` into their own file
> 
> The move itself is mechanical and I have measured it green: I made the whole move in a copy of the
> tree under `$TMPDIR` (the worktree still holds nothing but the task base), and in that copy exactly
> **one** fitness gate fails — `allocation-failure-tests`, whose offender is
> `src/model/reference.zig allocates, and no test fails its allocations (checkAllAllocationFailures)`.
> The gate decides per file (`fitness/analyzer/src/main.zig:920`, `fitness/evaluate.jq:61`, manifest
> `allocation-failure-tests`, `<= 0`, gate), and `src/model/reference.zig` keeps its 5 product
> allocation sites after the move while its 3 `checkAllAllocationFailures` tests leave with the rest.
> So the first half of the second acceptance bullet ("`src/model/reference.zig` holds no `test` block
> and no fixture") and its last part ("every gate passes") cannot both hold while that file
> allocates, and `fitness/` is outside the paths I may change. Every number below came from a command
> in this session at the task base `db4e485c35ddda37c5281f0a0a67ab1fc0422e90`.
> 
> ## Measurements behind this
> 
> Two `timeout 840 /home/erik/factory/fitness/run.sh` runs in this session: the worktree at the base
> (`$TMPDIR/fitness-base.json`, `pass: true`) and the copy with the full move
> (`$TMPDIR/fitness-split2.json`, `pass: false`).
> 
> | metric | base | move in the copy | gate |
> | --- | --- | --- | --- |
> | `test_ok`, `build_ok`, `test_releasesafe_ok`, `fmt_ok` | 1 | 1 | pass |
> | `tests` | 780 | 780 | `no_decrease` — pass |
> | `alloc_untested_files` | 0 | **1** | `<= 0` — **FAIL** |
> | `allocation_sites` | 21 | 21 | track — pass |
> | `comment_ratio` | 0.303 | 0.303 | `<= 0.307` — pass |
> | `pub_undocumented` | 20 | 20 | `no_increase` — pass |
> | `line_citations`, `citations_bad`, `symbols_bad` | 100, 0, 0 | 100, 0, 0 | pass |
> | `fn_lines_max`, `line_length_max`, `assert_density` | 65, 100, 2.007029876977153 | 65, 100, 2.007029876977153 | pass |
> | `layer_violations`, `import_cycles`, `unregistered_files`, `unreferenced_files` | 0 | 0 | pass |
> | `loc` | 42968 | 43007 | track |
> | `forward_ok`, `forward_layers`, `forward_rel_l2_layer0`, `forward_routes_matched` | 1, 36, 7.955551070242233E-8, 3 | 1, 36, 7.955551070242233E-8, 3 | pass |
> 
> The file's shape, from `grep -c ''`, `grep -c '^test '` and the analyzer's per-file record:
> 
> | | `src/model/reference.zig` at the base | after the move |
> | --- | --- | --- |
> | lines | 1791 | 666 |
> | `test` blocks | 33 (813 lines) | 0 |
> | fixture/helper lines (312 total) | 312 | 0 |
> | `allocation_sites` / `alloc_failure_tests` | 5 / 3 | 5 / 0 |
> | new `src/model/reference_test.zig` | — | 1163 lines, 33 blocks, `alloc_failure_tests` 3 |
> 
> The 5 counted allocation sites are product lines, not test lines: `readFileAlloc` at 433, 571 and
> 639, `rows.append` at 513 and `rows.toOwnedSlice` at 518. The 3 `checkAllAllocationFailures` calls
> sit at 937, 1307 and 1786, and the blocks that hold them are "every allocation of a capture read is
> reported, and none of them leaks", "every allocation of a routing read is reported, and none of
> them leaks" and "every allocation of a node read is reported, and none of them leaks".
> 
> ## 1. Fix the instrument, or keep the allocating file's tests with it?
> 
> `alloc_untested_files` counts a file when `allocation_sites > 0` and that same file holds no
> `checkAllAllocationFailures` call. That rule was written when every test of a file lived in the
> file; T-108, T-120 and T-126 moved tests out of files that allocate nothing, and this is the first
> move of tests out of a file that does. The only rounds in `factory/runs/` that printed
> `alloc_untested_files` above 0 are T-039 (2), T-040 (2, then 1) and T-052 (2), all dated
> 2026-11-20; T-053 on 2026-11-21 closed the last offender, and every round since prints 0. It blocks
> T-159 and every later "move the tests out" task of an allocating file.
> 
> **Question 1: pair a product file with its `*_test.zig` sibling in the same directory, so an
> allocation-failure test in `src/model/reference_test.zig` covers `src/model/reference.zig`?**
> Recommended: **yes** — it is the layout the tree already has: four sibling pairs sit there today,
> `src/model/config_test.zig`, `src/model/weights_test.zig`, `src/model/ple_test.zig` and
> `src/cli/forward_test.zig`, each next to the file whose tests it holds, and each is registered in
> its area's root file as `AGENTS.md` requires. The change is a few lines of
> `fitness/analyzer/src/main.zig` around line 920 plus the offender list at `fitness/evaluate.jq:61`,
> with the analyzer's own tests at `main.zig:1138` (asserts 1 for a file that allocates with no such
> test) and `main.zig:1169` (asserts 0 for a file that holds its own) extended by the sibling case.
> What stays gated: a file that allocates and has no `*_test.zig` sibling must still hold its own
> `checkAllAllocationFailures`; a sibling that holds none leaves the file failing. The same wall is
> already in front of `src/cli/forward.zig`: the analyzer records it at `allocation_sites` 11 and
> `alloc_failure_tests` 1 while its sibling `src/cli/forward_test.zig` holds 3, so moving that file's
> tests out (the shape T-142 points at) fails the gate the same way. I cannot change any of this —
> `fitness/` is outside `src/ tests/ bench/ build.zig build.zig.zon` — so it is a human edit or a
> retro proposal the humans accept. With it, T-159 ships exactly as measured above and every gate
> passes.
> 
> **Question 2: or relax the first half of that bullet and leave the three allocation-failure tests
> (with the fixtures they need) in `reference.zig`?** Recommended: **no**, because the measured cost is
> nearly the whole task: only 8 of the 33 blocks call no fixture helper, so only 111 of the 1 125 test-region
> lines could leave the product file, and 25 blocks plus all 312 lines of capture fixtures stay. The
> fixtures cannot leave while those tests stay either: `reference_test.zig` imports `reference.zig`,
> so `reference.zig` importing it back answers `import_cycles: 2` (measured with the analyzer over the
> split copy, including the untracked file in its list), and `no-import-cycles` (`<= 0`) then fails.
> If this is nevertheless the choice, `BACKLOG.md`'s entry should be re-scoped to "move the
> fixture-free blocks and the fixtures no kept test needs", since the hotspot the T-157 retro named
> (1 011 lines, ~660 of them tests and fixtures) would barely move.
> 
> **Question 3: confirm the shape of the move to ship once question 1 lands, so the next round is one
> pass?** Recommended: **yes**, as follows.
> 
> ## 2. The move I would ship (unchanged by the answer to 1 or 2 except for what stays behind)
> 
> - Create `src/model/reference_test.zig`: the 33 `test` blocks and the 312 lines of fixtures and
>   helpers of `reference.zig` 667-1791, moved verbatim, with a `//!` header naming what the file
>   holds, `@import`s of `std` and `reference.zig`, and an alias per product name a moved block
>   calls.
> - `src/model/reference.zig`: the test region deleted; eight private constants become `pub` because
>   a moved helper or block names them — `checksum_list_bytes_max`, `node_index_bytes_max`,
>   `node_type_f32`, `node_path_bytes_max`, `f32_bytes`, `routing_id_bytes`, `digest_hex_bytes`,
>   `digest_name_separator_bytes`. T-108's rule: "a private name the tests need becomes `pub`, and
>   only that"; each already carries a `///` line, so `pub_undocumented` stays 20 (measured).
> - `src/model.zig`: one added line, `_ = @import("model/reference_test.zig");`, in the existing
>   `test {}` block, which is what the `registered-files` gate checks.
> - No test body, fixture row, name or comment changes; no product line changes beyond the eight
>   `pub` keywords.
> 
> ### The behaviour clause, already measured for that move
> 
> Two `zig build --prefix` installs and two runs of the acceptance command on the real model and the
> M3 capture (`/home/erik/.local/share/factory/reference/m3`), each `timeout 840`, exit 0:
> 
> ```
> $ "$TMPDIR/zig-out-base/bin/app" forward --check …/m3 --json > forward-base.jsonl   # 214 lines
> $ "$TMPDIR/zig-out-split/bin/app" forward --check …/m3 --json > forward-split.jsonl # 214 lines
> $ cmp forward-base.jsonl forward-split.jsonl; echo $?
> 0
> $ wc -c forward-base.jsonl forward-split.jsonl
> 23633 forward-base.jsonl
> 23633 forward-split.jsonl
> $ sha256sum forward-base.jsonl forward-split.jsonl
> 94f429f167fd22ca3b5173946e81a740df7caa2e34b67da206439a64cd77f8d5  forward-base.jsonl
> 94f429f167fd22ca3b5173946e81a740df7caa2e34b67da206439a64cd77f8d5  forward-split.jsonl
> ```
> 
> `forward-base` is the task base; `forward-split` is the copy with the whole move. The first half of
> acceptance clause 1 holds for the move as measured; `zig-out-base/bin/app` is the binary of this
> round's tree, which is the task base unchanged.
> 
> ## 3. What this round did
> 
> - The worktree is unchanged: `git diff --name-only db4e485c35ddda37c5281f0a0a67ab1fc0422e90 -- src
>   tests bench build.zig build.zig.zon` prints nothing, and the mutation pass answers `### Mutation:
>   not applicable (no `.zig` file under src/ or tests/ changed since db4e485c35dd)`.
> - `zig build` and `fitness/run.sh . "$TMPDIR/fitness-base"` ran on it: exit 0, `pass: true`, every
>   gate green. The fence below is that run's `.metrics` object, piped from
>   `$TMPDIR/fitness-base.json` — the tree this round ships is the task base.
> - The move, the `zig build test` of it and a full `run.sh` of it ran in `$TMPDIR/tree`, a copy. The
>   copy holds the diagnostic; nothing was written in the worktree but this plan and the report.
> 
> ```fitness-prediction
> {"files":87,"functions":710,"tests":780,"loc":42968,"fn_lines_max":65,"line_length_max":100,"asserts":1171,"assert_density":2.007029876977153,"density_asserts":1142,"density_functions":569,"recursive_fns":0,"usize_count":0,"todo_count":0,"history_refs":0,"parse_errors":0,"unbounded_loops":0,"swallowed_errors":0,"allocation_sites":21,"vacuous_asserts":0,"guarded_asserts":0,"layer_violations":0,"import_cycles":0,"unlisted_areas":0,"alloc_untested_files":0,"fuzz_tests":6,"unreferenced_files":0,"unregistered_files":0,"build_ok":1,"test_ok":1,"test_releasesafe_ok":1,"doc_lines_deleted":null,"fmt_ok":1,"dependencies":0,"inspect_real_ok":1,"mutation_ok":null,"fuzz_ok":1,"fuzz_edges":841,"golden_regen_ok":1,"citations_bad":0,"symbols_bad":0,"line_citations":100,"comment_ratio":0.303,"pub_undocumented":20,"forward_ok":1,"forward_layers":36,"forward_rel_l2_layer0":7.955551070242233E-8,"forward_routes_matched":3}
> ```

#### Answer

Answered by the humans on 2026-12-18.

1. **Yes.** The analyzer now pairs a product file with its `<name>_test.zig` sibling in the same
   directory: an allocation-failure test in `src/model/reference_test.zig` covers
   `src/model/reference.zig` (`mark_alloc_untested` in `fitness/analyzer/src/main.zig`; the offender
   line in `fitness/evaluate.jq` names the sibling). A file that allocates with no sibling, or whose
   sibling holds no `checkAllAllocationFailures` test, still fails.
2. **No.** Move all of it, as the answer to question 1 now allows.
3. **Yes**, the move as you measured it: the 33 test blocks and their fixtures verbatim into
   `src/model/reference_test.zig`, the eight constants a moved block names made `pub` and nothing
   else, and one line in `src/model.zig`'s test block. Main has moved since your base (T-105
   changed `src/model/reference.zig`), so redo the move on main and measure again: do not apply the
   copy from `$TMPDIR`.

