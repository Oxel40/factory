PLAN
## T-142: Split the forward tests by concern

Base revision: 33e4209bfaeabb40d1e417ccb70f94846db6785e. `src/cli/forward_test.zig` holds 3 185 lines and 39 test blocks
(the task says 2 642 and 32; measured on this tree with `wc -l` and `grep -c '^test '`, which are the same file and count).

1. Goal: split `src/cli/forward_test.zig` into one file per concern — the report and capture-file tests with their capture
writers, the tables that build the model image, and the tests that walk that image through `check_model` — so no file
exceeds 1 000 lines. No behaviour change: every test body, helper and constant moves verbatim.

2. Assumptions:
   - "One concern" per file, with the 1 000-line cap as the hard constraint. The walk concern alone is ~1 100 lines and
     the head/logits-row tests are a fourth family (`print_tokens_model`, not a block walk), so the split lands on six
     files: report, capture writers, image tables, model walks (with the capture reader's refusals), PLE-injection walk,
     head row.
   - New test-only files live in `src/cli/` named `forward_<concern>.zig`; the capture writers are `forward_fixture.zig`
     because three files import them (the T-131 lesson: a shared test helper in one place, not copies).
   - Helpers and constants move to the file whose tests are their only users (smallest scope); the capture writers and
     the image tables are the two shared fixture modules. `open_mixer` (never called today) moves with the tables it
     reads, unchanged.
   - Doc comments, section comments and the `comptime { _ = forward_module; }` anchors move with their code; each file
     that references `forward.zig` re-anchors it.

3. Files:
   - `src/cli/forward_test.zig` (modified): the report's rows, the command's reads and refusals, the mixer/PLE run
     allocations. Keeps ~850 lines.
   - `src/cli/forward_fixture.zig` (new): the capture writers — `write_capture`, `capture`, `residual_file_bytes`,
     `write_layer_residual`, `write_routing`, `write_digest_list`, `write_node_capture`. ~265 lines.
   - `src/cli/forward_image.zig` (new): the model image — the nine mixer weight tables and their byte forms,
     `tensor_bytes`/`tensor_of`/`fixture_mixer`/`open_mixer`, `image_specs` and the spec/row tables, `two_delta_*`,
     the file-size caps, `image_file`, `image_paths` and the shard writers, the PLE image rows, the run-image rows,
     `run_image_file`/`write_run_shard`/`run_ple_image_file`. ~740 lines.
   - `src/cli/forward_walk_test.zig` (new): the walks through `check_model` — `walk_image_capture`,
     `walk_two_delta_capture`, `check_with_allocator`, the route/residual/PLE-node tests, and the capture reader's
     refusals (`write_refusal_capture`, `capture_path`). ~810 lines.
   - `src/cli/forward_ple_test.zig` (new): the PLE-injection walk — `ple_after_1`, `ple_ids_1`, `ple_stage_lengths`,
     `ple_stage_fixture`, `write_ple_capture`, `walk_ple_capture`, the stage JSON/report constants. ~340 lines.
   - `src/cli/forward_head_test.zig` (new): the head's own answer through `print_tokens_model` and the capture that
     holds its logits row — `run_head`, `run_head_with_allocator`, `walk_logits_capture`, the logits rows. ~355 lines.
   - `src/cli.zig` (modified): its test block imports all six files instead of only `forward_test.zig`.

4. Design: no new functions, types, constants or signatures. Every moved declaration keeps its exact text; only each
file's import list and section headers change. Invariants: the 39 test blocks each appear in exactly one file; no file
over 1 000 lines; imports stay one-directional (`forward_test → {fixture, image}`, `forward_walk_test → {fixture,
image}`, `forward_ple_test → {fixture, image}`, `forward_head_test → {fixture, image}`; `fixture` and `image` import
no `cli` file), so no import cycle. The two assertions the layout needs already exist as comptime blocks and move
with their code (`tiny_shape.total_elements == 56`, `model_forward.residual_elements_max == 32`, the two-delta and
PLE stage-length relations); nothing is added or removed.

Revised during the build: `capture` (item 4 of §3's `forward_fixture.zig` row) takes a leading
`alloc: std.mem.Allocator` and its reserve uses it; its call sites pass `std.testing.allocator`, the allocator it
used before. The `allocation-failure-tests` gate counts a file with allocation sites and no
`checkAllAllocationFailures` call in the same file, and that checker can only starve the allocator instance it
hands its test function, so the shared writer had to name its allocator to be testable under failure.

5. Template: the existing test files' headers — `src/cli/inspect_test.zig` style header doc comment naming the area,
imports, then declarations; and `src/cli/forward_test.zig`'s own section-comment style (`// --- … ---`).

6. Steps (each checked with `zig build test`, exit 0 between steps):
   1. Create `forward_fixture.zig` (lines 41–111, 687–854 with their doc comments) and make `forward_test.zig` import
      it; build green.
   2. Create `forward_image.zig` (855–947, 1159–1539, 2082–2171, 2212–2220, 2738–2867) importing nothing from `cli`;
      `forward_test.zig` imports it; green.
   3. Create `forward_ple_test.zig` (2172–2211, 2221–2483) and `forward_head_test.zig` (2868–3021, 3022–3185);
      remove those regions from `forward_test.zig`; green.
   4. Create `forward_walk_test.zig` (1540–2054, 2485–2736); green.
   5. Trim `forward_test.zig` to the report tests and run-allocation tests (30–38, 112–686, 944–1157, 2055–2080) and
      fix its imports; green.
   6. Update `src/cli.zig`'s test block with all six imports; run the `registered-files` and `referenced-files` gates
      via the analyzer; green.
   7. `wc -l` each new file (< 1 000), `grep -c '^test '` summed = 39, `zig fmt`, then the full fitness run and the
      mutation pass over the five new files plus `forward_test.zig` against the base.

7. Tests: every test block moves verbatim to one new file; no test body changes. The per-test file (39):
   - `forward_test.zig` (14): the report of a two-block model; the same report as one JSON object per line; a capture
     file of the wrong size; the report reaches a file; a capture edited after it was opened; the command frees the
     digest list and the shard; every allocation of the command's read; a block's line carries its numbers; a route
     line names the block; a block whose gating kept no expert; a route no comparison ran; the ids of the experts a
     gate kept; no mixer runs over an attention block; every allocation of a PLE run failing.
   - `forward_fixture.zig` (0 test blocks — writers only; pinned by every test that calls them).

   Revised during the build: `forward_fixture.zig` holds one test block, `every allocation of the capture writer
   failing is reported, and none of it leaks` — `checkAllAllocationFailures` over `capture` through
   `capture_with_allocator`, the §4 revision. The 39 moved blocks are unchanged.
   - `forward_image.zig` (0 test blocks — tables and writers only; pinned by the walk/head tests that read them).
   - `forward_walk_test.zig` (14): two recurrent blocks walk; a block this build runs a layer over … says missing;
     the command walks two blocks; a route … another order says reordered; … other experts says differ; … one expert
     twice says differ; a block whose gate keeps no expert; a routing id … negative; a model whose file stops short;
     the image declares the config numbers; the command's walk frees everything; a capture that recorded nodes; a
     capture the reader stops at; the refusal of a node capture reaches a real file.
   - `forward_ple_test.zig` (3): the walk gathers the token's PLE rows; a capture … no stage of it names every stage
     missing; the walk reports the same PLE stages in JSON.
   - `forward_head_test.zig` (8): the head's answer … reaches a file; the same rows as one JSON object per rank; the
     head's answer frees everything; the head's answer carries the PLE injection; a capture that recorded the head's
     row measures it; … largest logit at the other end … says differ; the same logits line as one JSON record; the
     JSON record of a head whose top id is not the capture's.
   Negative space: the refusals (wrong size, edited capture, negative routing id, reader-stop cases) stay asserted —
   they move inside their files unchanged, so a moved-away import or writer would break them.

8. Fitness risks (base values measured this session with `fitness/run.sh . $TMPDIR/fitness` on the base tree):
   - `tests` 822 -> 823 (39 blocks move, none added or lost, plus the fixture's allocation-failure block); gate
     `tests-never-shrink`.
   - `alloc_untested_files` 0 gate -> the moved capture writers allocate, so `forward_fixture.zig` gained the
     `checkAllAllocationFailures` block above and `capture` takes its allocator.
   - `assert_density` 2.0067226890756302 over `density_functions` 595 -> unchanged (every assert moves verbatim);
     gate ≥ 2.0. This is the tight gate: any assert lost in the move fails it.
   - `function_length` max 80 -> unchanged; longest moved function is `walk_image_capture` (73 lines).
     Revised during the build: the base measured `fn_lines_max` 70 (the gate value), and the shipped tree measures 70.
   - `line_length_max` 100 gate -> unchanged; no line is re-wrapped.
   - `layering`, `registered-files`, `referenced-files`, `no-import-cycles`: pass only after step 6; the new files are
     reached from `src/cli.zig`'s test block and import only `cli` files below/at the same area.
   - `doc_lines_deleted` (advisory): moves are listed apart by the analyzer, not counted as deletions.
   - `mutation`: every function in these files carries a `/// Test helper:` doc comment, which the mutant generator
     skips, and the tables are container-scope data, which it never mutates; a near-empty mutant set is expected and
     the gate then reads vacuous, not failed.

```fitness-prediction
{
  "files": 94,
  "functions": 742,
  "tests": 823,
  "loc": 45414,
  "fn_lines_max": 70,
  "line_length_max": 100,
  "asserts": 1226,
  "assert_density": 2.0050335570469797,
  "density_asserts": 1195,
  "density_functions": 596,
  "recursive_fns": 0,
  "usize_count": 0,
  "todo_count": 0,
  "history_refs": 0,
  "parse_errors": 0,
  "unbounded_loops": 0,
  "swallowed_errors": 0,
  "allocation_sites": 28,
  "vacuous_asserts": 0,
  "guarded_asserts": 0,
  "layer_violations": 0,
  "import_cycles": 0,
  "unlisted_areas": 0,
  "alloc_untested_files": 0,
  "fuzz_tests": 6,
  "unreferenced_files": 0,
  "unregistered_files": 0,
  "build_ok": 1,
  "test_ok": 1,
  "test_releasesafe_ok": 1,
  "doc_lines_deleted": null,
  "fmt_ok": 1,
  "dependencies": 0,
  "inspect_real_ok": 1,
  "mutation_ok": null,
  "fuzz_ok": 1,
  "fuzz_edges": 846,
  "golden_regen_ok": 1,
  "citations_bad": 0,
  "symbols_bad": 0,
  "line_citations": 100,
  "comment_ratio": 0.302,
  "pub_undocumented": 20,
  "forward_ok": 1,
  "forward_layers": 36,
  "forward_rel_l2_layer0": 7.8104485826178E-8,
  "forward_routes_matched": 3
}
```

9. Out of scope: renaming tests, merging or deleting helpers, touching `src/cli/forward.zig`/`report.zig` product code,
   the other 2 300-line files, and `tests/golden/`.
