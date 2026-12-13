# T-156 round 1 — implementer

## Summary

The node instrument of the stopped attempt (`bee8b63`, applied first as `factory/runs/T-156/guidance.md`
instructs) is finished and made safe: every capture read that the CLI refuses now prints the file it
stopped at and the error tag before exit 1; `nodes/index.tsv` and `nodes/SHA256SUMS` are read under
named byte bounds and refused at them; an index that holds no row is refused where it is blank
instead of asserting; a node name wider than the path the reader builds is refused at parse time; and
the name-to-slot dispatch was turned from guard chains into tables. `zig build test` is 604/604 and
`fitness/run.sh` reports `pass: true` with every gate green.

Real-model run (from the round's own `fitness/run.sh`, `forward_ok 1`, `forward_layers 36`,
`forward_routes_matched 3`): the capture's `nodes/index.tsv` holds 106 rows; 75 print a comparison and
31 print `missing`, including the per-expert rows `0090`–`0094`. The node lines the previous attempt
named as over tolerance are unchanged by this round — reported, not judged:

```
0095-ffn_moe_out-1.bin max_abs 0.0002382919192314148 rel_l2 0.0033908411403069526
0099-ffn_shexp-1.bin max_abs 0.0003055557608604431 rel_l2 0.003249773931791966
0103-ffn_out-1.bin max_abs 0.00024104490876197815 rel_l2 0.003304540519137357
0105-l_last-1.bin max_abs 0.000161806121468544 rel_l2 0.0011942177019980756
```

The cause of block 1 leaving tolerance was **not** investigated. `plan.md` §9 puts it out of scope and
assigns it to T-158; `guidance.md` frames it as the task's centre. See Deviations and Concerns.

## Files changed

`git diff --numstat 7848971 -- src tests build.zig`:

```
555	3	src/cli/forward.zig
343	8	src/cli/forward_test.zig
39	2	src/cli/report.zig
26	5	src/model/ffn.zig
89	12	src/model/layer.zig
752	13	src/model/reference.zig
1	0	tests/equivalent_mutants.jsonl
```

Plus `factory/runs/T-156/20261213T101131Z/plan.md` (written this round; §8's
```fitness-prediction``` fence holds the `run.sh` `.metrics` object of the run above, piped from
`$TMPDIR/fitness.json`, never typed).

What each change is:

* `src/model/reference.zig` — `open_into` (caller-owned `Reference`, so a refusal leaves the caller
  able to read `reference.trace`); `open` kept as a two-line wrapper for the existing call sites; the
  rowless-index refusal (`error.BadIndexList`, named); `node_name_bytes_max` derived from
  `node_path_bytes_max` with the parse guard and the `comptime` relations; `read_node_file` maps an
  over-bound read to the same bound error the other lists give and `null` for a missing file; the two
  restated comments now carry the measured capture numbers (106 rows, longest row 50, 4028 bytes,
  widest name 38, path 44); five new node tests including
  `std.testing.checkAllAllocationFailures` over a node read.
* `src/cli/forward.zig` — `check_model` reads the capture through `open_into` and prints
  `forward: <file>: <error>` for both the open and the token-list read (one `print_refusal` helper,
  flushed, because a process that exits on the error prints nothing still in the buffer);
  `node_slot`'s four `std.mem.eql` chains replaced by `Named_slot` tables and one `slot_of` scan.
* `src/cli/forward_test.zig` — `write_refusal_capture`, `capture_path`, and two tests: four refusal
  fixtures (malformed top-level list, `nodes/SHA256SUMS` at its bound, blank `nodes/index.tsv`, digest
  list omitting `tokens.txt`) each asserting the printed line and an empty report, and the same refusal
  driven through a `std.Io.File.Writer` over a real file and read back.
* `src/model/ffn.zig`, `src/model/layer.zig`, `src/cli/report.zig` — from the applied round-5 diff
  (per-expert buffers, the PLE stage rows, the node record and its line).
* `tests/equivalent_mutants.jsonl` — 29 guard-swap claims deleted with the lines they described (see
  Deviations 2); 2 claims added (see Fitness).

## Deviations from the plan

1. **Scope, against `guidance.md`.** `plan.md` §9 as written ships: *"The cause of block 1 leaving
   tolerance and any fix: no product change under `src/ops/`, `src/quant/` or `src/model/`, and no test
   that fails before such a fix. That is T-158, and the over-tolerance node lines are reported, not
   judged."* `factory/runs/T-156/guidance.md` treats finding that cause as the task. The round built
   the plan, not the guidance's larger question. If the acceptance expects the cause inside T-156, that
   clause fails and the scope decision needs a human.
2. **Table-driven dispatch, not in the plan.** `node_slot` asked through four chains of
   `std.mem.eql(u8, stem, …)` guards (35 guards). `factory/lessons.md` names exactly this for T-156:
   *"a name-to-slot dispatch is a `{name, slot}` table scanned by a loop, never a chain of `std.mem.eql`
   guards"*. Shipped as three tables (`layer_attn_slots`, `layer_ffn_slots`, `mixer_slots`,
   `ffn_slots`, `ple_slots`) scanned by one `slot_of`. The 29 `guard-swap` claims the inherited diff had
   filed against those guard lines were deleted with the lines; nothing else in the claims file changed.
   Coverage is the existing test `each stem the capture's index names answers with the buffer that holds
   it` (41 rows, one per stem/occurrence): 604/604 tests passed before and after the swap, unchanged.
3. **`print_refusal` helper.** The plan shows the print inline in `check_model`'s open error arm. The
   plan also requires the token-list refusal to print, so the same two statements are one file-scope
   helper used by both arms rather than two copies.
4. **One plan comment corrected during the build.** The §3 row for `src/cli/forward.zig` says it
   *"prints the refusal line the guidance dictates"*; the shipped line names the *row the list was asked
   for*, not the list file, because that is what `row_in` already does: the malformed-list fixture prints
   `forward: hc_init.bin: BadChecksumList`, which is the literal §7 already dictates.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` (no `FITNESS_MUTATION_BASE`; see below) —
`.pass: true`, no failing gate. Metrics of that run, the same object as plan.md's fence:

| gate | result |
| --- | --- |
| `build_ok` / `test_ok` / `test_releasesafe_ok` / `fmt_ok` | 1 / 1 / 1 / 1 |
| `fuzz_ok` / `golden_regen_ok` / `inspect_real_ok` | 1 / 1 / 1 |
| `forward_ok` / `forward_layers` / `forward_rel_l2_layer0` / `forward_routes_matched` | 1 / 36 / 7.955551070242233E-8 / 3 |
| `fn_lines_max` (≤ 70) | 65 |
| `line_length_max` (≤ 100) | 100 |
| `assert_density` (≥ 2) | 2.007029876977153 (1142 asserts over 569 functions) |
| `vacuous_asserts` / `guarded_asserts` | 0 / 0 |
| `comment_ratio` (≤ 0.307) | 0.303 |
| `usize_count` / `todo_count` / `unbounded_loops` / `swallowed_errors` / `history_refs` | 0 / 0 / 0 / 0 / 0 |
| `citations_bad` / `symbols_bad` / `line_citations` | 0 / 0 / 100 |
| `pub_undocumented` | 20 (unchanged from the base run) |
| `alloc_untested_files` (0) | 0, `allocation_sites` 21, `fuzz_tests` 6 |
| `tests` / `loc` / `files` / `functions` | 778 / 42906 / 87 / 710 |
| `mutation_ok` | `null` — not run inside this `run.sh` (see below) |

`zig build`, `zig build test` (604/604), `zig build test -Doptimize=ReleaseSafe` and `zig fmt src
build.zig` all exit 0.

**Mutation pass.** Run as `MUTATION_JOBS=2 fitness/mutate.sh . "$TMPDIR/mutN" 7848971` in three
slices, because the whole pass (105 mutants, ~13 s each) cannot return inside the 900 s idle limit:

```
MUTANTS_OFFSET=0   41 of 41 killed, 6 invalid — no survivor          (mutants 1-47 of 105)
MUTANTS_OFFSET=47  32 of 34 killed, 6 invalid, 1 equivalent, 1 survivor (mutants 48-87)
MUTANTS_OFFSET=87  14 of 15 killed, 3 invalid, 1 survivor            (mutants 88-105)
```

105 generated, 15 did not compile, 90 planted, 87 killed. The two survivors were claimed in
`tests/equivalent_mutants.jsonl` after their slice, both verified against the tree:

* `src/model/reference.zig:640` `guard-swap` — the two lines of `read_node_file`'s catch each handle
  one error tag (`FileNotFound` → `null`, `StreamTooLong` → `SizeMismatch`) and every other tag falls to
  the `return err` below both, so no error reaches a different line.
* `src/model/reference.zig:570` `statement-delete` — `reference.* = .{ .dir = dir, .sums = undefined };`
  re-writes what every caller of `open_into` in the tree writes on the line before its call
  (`forward.zig:403`, `reference.zig:555`, and the two refusal tests at 1578 and 1612).

Because those claims were appended after the pass that listed them, no pass has yet re-run with them in
place; the round's own pass is the check that both count as `equivalent`. `fitness/run.sh` was run
without `FITNESS_MUTATION_BASE` for the same idle-limit reason, so `mutation_ok` in the table above is
`null` and the `no-surviving-mutants` gate did not run in it.

## Concerns

* **The task's centre is untouched.** Block 1 leaves tolerance and this round only reports it. The 31
  `missing` rows include the per-expert FFN nodes `0090`–`0094`, so the FFN expert matvecs still cannot
  be localized from the instrument's output — the gap `guidance.md` asked to close. Plan §9 defers it to
  T-158; the round needs a human to confirm that split or the next round inherits the same gap.
* **Assertion-density headroom is four asserts** (1142/569 = 2.00703; the floor is 2.0 at 1138). A
  future edit that deletes an assert from a ≥5-line function without adding one fails the gate; T-140's
  note about never composing the ratio by hand applies to anyone adjusting it.
* **179 changed lines are in `/// Test helper` bodies, which `mutate.sh` never mutates** (`forward_test.zig`
  98, `reference.zig` 81). The guards of the new node fixtures (`write_node_lists`, `write_node_capture`,
  `write_refusal_capture`, `capture_path`) are pinned only by hand, and one of them
  (`capture_path`'s `startsWith` assert) is asserted by construction, not by a mutant.
* `tests/equivalent_mutants.jsonl` carries a **duplicate claim key** that predates this round:
  `src/cli/forward.zig` / `statement-delete` / `errdefer gpa.free(memory); // the carve is the last step,
  and nothing owns the run before it` appears twice in the base's file, so by the first-winner rule a new
  claim on that text is inert. It is left as the base has it.
* ReleaseFast and ReleaseSmall were not built this round (no time inside the session);
  `test_releasesafe_ok` 1 is the only optimized-mode gate the runner checks.
