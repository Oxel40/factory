# T-100 round 4 — implementer

## Summary

Round 4 changes one file, `src/cli/forward.zig`, and only the three things the round-3 feedback
names, plus the loose tail its `## Notes` section flagged. No behaviour, no API, no fixture value
and no golden byte moved: the diff is four comment rewrites and one assert in a test helper that
moves an existing row literal under a name so the assert can read it.

**Item 1 — `src/cli/forward.zig:488-490` (the gate comment in `block_diffs`).** The old premise
("the capture holds nothing from after a block") is false, and the new comment says what plan §2
actually gives: the capture holds a residual at every block boundary and none from inside a block.

```zig
        // The gate runs before the step below, over the residual this block steps over. The
        // capture holds one residual per block boundary -- `hc_init.bin` before block 0, and
        // `l_last-N.bin` after block N -- and no residual from inside a block, none between a
        // block's mixer and its FFN. So the gate reads the boundary stream the walk carried this
        // far, the only value a gate can be given here until the real FFN input is fed, and the
        // ids it picked are what this block's line prints.
```

Each clause is measured, not inherited: `model/reference.zig:21` is `residual_first_name =
"hc_init.bin"` and `residual_name` (`:103`) prints `"l_last-{d}.bin"`, which `layer_diff` opens for
every block at `src/cli/forward.zig:367`, so there are 48 post-block residuals and the walk already
reads them; the capture's own record, `fitness/holistic/m3/README.md:36-37`, lists `hc_init.bin` as
"the wide residual before layer 0" and `l_last-N.bin`, N = 0..47, as "the wide residual after layer
N", with no per-block residual between the two. `grep -rn "T-1[0-9][0-9]" src/ tests/` prints
nothing, so the comment says "until the real FFN input is fed" rather than naming the later task:
`narrates_history` (`fitness/analyzer/src/main.zig:796`, through `contains_task_id`) counts a
`T-` id in a comment as a history reference, and `history_refs` is a hard-zero gate.

**Item 2 — `src/cli/forward.zig:1949-1950`.** "the four lines of the smallest walk below" named a
constant 1350 lines away and pointed the wrong way; the assert is a byte count. Now:

```zig
    // The capture holds a model that binds, so the walk answers without refusing: the report holds
    // at least the bytes of `report_lines`, and the refusal sink holds nothing.
    assert(report.fullCount() >= report_lines.len);
```

**Item 3 — `src/cli/forward.zig:1561-1570`.** `assert(image_expert_count * image_expert_ff * 2 ==
12)` compared two local constants with a literal and could not fire. The `ffn_gate_exps.weight` row
is now a named value that the returned array reuses, and the assert reads that row's own
dimensions against the counts the fixture's metadata declares — each dim separately, so swapping
them fires too:

```zig
    const gate_stack: Image_row = .{
        .name = image_name(layer, "ffn_gate_exps.weight"),
        .dims = .{ 2, 2, 3, 1 }, // `expert_ff` rows of `n_embd` values, one plane per expert
        .bytes = &image_zeros(12),
    };
    // the stack's own dimensions, against the counts `add_image_metadata` writes
    assert(gate_stack.dims[1] == image_expert_ff and gate_stack.dims[2] == image_expert_count);
```

The layout is `model/weights.zig`'s: `ffn_gate_exps.weight` is `.{ d.n_embd, d.ff_expert,
d.expert_count, 1 }`, and `Derived.ff_expert` / `Derived.expert_count` are priced from the
`qwen4exp.expert_feed_forward_length` and `qwen4exp.expert_count` metadata that
`add_image_metadata` writes at `src/cli/forward.zig:1687,1689` — the same two numbers the two
constants name. The assert is fireable, measured by a plant: in `$TMPDIR/t100r4b` (a copy of this
tree's `src tests build.zig build.zig.zon`), line 1566's `.{ 2, 2, 3, 1 }` became `.{ 2, 3, 2, 1 }`
and `zig build test` stopped at that assert —

```text
/usr/lib/zig/std/debug.zig:442:14: error: reached unreachable code
src/cli/forward.zig:1570:11: note: called at comptime here
error: 1 compilation errors
Build Summary: 28/31 steps succeeded (1 failed)
```

— while the unedited copy builds and runs `31/31 steps succeeded; 478/478 tests passed`. The
comment sits on the line above the assert because that line is 95 columns
(`awk 'FNR==1570{print FNR": "length}' src/cli/forward.zig` → `1570: 95`) and the `line-length`
gate caps a line at 100.

**Notes item (not ordered).** `check_model`'s doc tail said the captured residual "the reference
reached through all of them", where the list it follows includes the output norm. A block's
captured residual does not come through it: in `qwen4exp.cpp`, `build_layer_ffn`, the two
`build_hc_combine` calls and the `cb(res_hc, "l_last", il)` that names the capture's file sit
together in the block loop (lines 427-442 of `third_party/llama.cpp/src/models/qwen4exp.cpp`), and
its output norm is the last mixer after the loop. The tail now reads "against the residual the
reference's block left, its own mixes and FFN included."

## Files changed

`git diff --numstat HEAD`, with `HEAD` = `59e073a T-100: round 3 (REVISE)`:

```text
16	11	src/cli/forward.zig
```

Four hunks in that file: `check_model`'s doc tail (`:391`), the gate comment in `block_diffs`
(`:488-493`), the fixture assert in `image_ffn_rows` (`:1561-1570`), and the byte-count comment in
`check_with_allocator` (`:1949-1950`). Nothing else in `src/`, `tests/`, `bench/`, `build.zig` or
`build.zig.zon` differs from round 3's tree: `git diff --name-only bcc380aac8ce` still lists the
task's five files (`src/model/ffn.zig`, `src/model.zig`, `src/cli/forward.zig`, `build.zig`, and
under `tests/` the new `golden/moe_route_test.zig`, `golden/moe_route_hc_init_0.bin`,
`equivalent_mutants.jsonl`).

## Deviations from the plan

This round's diff follows the plan and the feedback; it adds no deviation. Round 3's seven items
still stand as it listed them, with two of its numbers corrected here against this tree, because
the round-3 evaluation's `## Notes` flagged them as unmeasured:

- Deviation 1's recorded weights are `0.10165681689977646 … 0.09923607856035233` — the ten f32 the
  tail of `tests/golden/moe_route_hc_init_0.bin` decodes to (its ids are
  `481, 37, 140, 417, 325, 265, 343, 310, 51, 26`), not the `0.10171576 down to 0.099232134` that
  round 3 pasted. `tests/golden/moe_route_test.zig:107-109` pins them bit for bit
  (`weight == recorded_weights[slot]`) and `weight > 0 and weight < 1`.
- Deviation 4's witness is `0x4E80_0000` (1073741824.0) against an exact f64 sum of
  `2^30 + 3*26 = 1073741902`, which narrows to `0x4E80_0080` — the values `src/model/ffn.zig:588-598`
  states and asserts, not the `1073741850.0 / 1073741848.0` round 3 pasted.
- The claim that the two `errdefer` statements "now read 246 and 315" was off by one; they are at
  `src/cli/forward.zig:245` and `:314` (`grep -n "errdefer gpa.free" src/cli/forward.zig`), which
  is where this round's mutation pass planted them.

## Feedback addressed

1. `src/cli/forward.zig:488-490` — rewritten as item 1 of `## Summary`: the comment now says the
   capture holds one residual per block boundary (`hc_init.bin`, `l_last-N.bin`) and none from
   inside a block, and that the boundary stream the walk carries is the only value a gate can be
   given until the real FFN input is fed. No sentence in the file claims there is no post-block
   stream to read; `grep -rn "nothing from after a block" src/` prints nothing.
2. `src/cli/forward.zig:1949-1950` — names `report_lines` and says "bytes", matching the
   `report.fullCount() >= report_lines.len` byte comparison. No claim about a walk below it, and no
   line count, survives: `grep -rn "smallest walk" src/` prints nothing.
3. `src/cli/forward.zig:1561-1570` — the constant-vs-constant assert is gone; the replacement reads
   the returned row's `dims` against the metadata counts, keeps a comment, and is shown firing at
   comptime under a one-line fixture edit (pasted in `## Summary`). The function still holds two
   asserts, so `assert_density` is unchanged at 2.014423076923077.
4. Notes item, taken though not ordered: `check_model`'s doc tail no longer routes a block's
   captured residual through the output norm.

The other Notes items are report-only (round 3's three wrong numbers, answered above) or noise
(`comment_ratio` 0.305, `fuzz_edges`). The T-102 note about the walk chaining its own mixer output
is untouched: §9 keeps the real FFN input out of scope, and no comment here claims the walk's
boundary stream equals the capture's.

## Fitness

```text
$ timeout 120 zig fmt --check src build.zig; echo $?
0
$ timeout 800 zig build && timeout 800 zig build test --summary all
Build Summary: 31/31 steps succeeded; 478/478 tests passed
$ timeout 840 /home/erik/factory/fitness/run.sh . "$TMPDIR/fitness2"; echo $?
### Fitness: all gates pass
FITNESS EXIT: 0
```

The gate rows, as the table printed them:

```text
build_ok 1 | test_ok 1 | test_releasesafe_ok 1 | fmt_ok 1
fn_lines_max 65 <= 70 | line_length_max 100 <= 100 | assert_density 2.014423076923077 >= 2
recursive_fns 0 | unbounded_loops 0 | swallowed_errors 0 | vacuous_asserts 0
dependencies 0 | parse_errors 0 | tests 646 (previous 630, no_decrease) | usize_count 0 (previous 0)
layer_violations 0 | import_cycles 0 | unlisted_areas 0 | unreferenced_files 0 | unregistered_files 0
history_refs 0 | inspect_real_ok 1 | todo_count 0 | alloc_untested_files 0
fuzz_tests 6 (no_decrease) | fuzz_ok 1 | golden_regen_ok 1
citations_bad 0 | line_citations 100 (no_increase) | symbols_bad 0 (no_increase)
comment_ratio 0.305 <= 0.315 | pub_undocumented 20 | loc 32611
```

Advisory rows this round moved: `allocation_sites` 13, `fuzz_edges` 844, `doc_lines_deleted -`
(that run carried no `FITNESS_MUTATION_BASE`; over this round's diff
`git diff HEAD -- src tests | grep -c '^-///'` is 1, the `check_model` tail). The
`mutation_*` rows print `-` for the same reason; the mutation evidence is the `mutate.sh` line
below, and the round re-runs it with the base.

The task's wiring acceptance, re-run from this tree against the real model:

```text
$ timeout 300 zig build install --prefix "$TMPDIR/zig-out"; echo $?
0
$ timeout 780 "$TMPDIR/zig-out/bin/app" forward --check /home/erik/.local/share/factory/reference/m3/ > r.txt 2> r.err; echo $?
0
stderr bytes: 0
lines: 98  ffn: 48
input max_abs 0e0 rel_l2 0e0
ffn 0 route 481x37x140x417x325x265x343x310x51x26 x 10
ffn 1 route 334x298x19x225x157x358x151x499x149x117 x 10
ffn 47 route 0x1x2x3x4x5x6x7x8x9 x 10
layer 0 max_abs 2.1717673540115356e-1 rel_l2 1.0263686421317644e0
layer 1 max_abs 2.3211868194084673e-1 rel_l2 1.020268520237082e0
layer 47 missing
logits missing
```

48 `ffn` lines, after `input` and before the `layer` lines, and block 0's ten ids are the ten the
golden record holds.

## Mutation

```text
$ MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation2" bcc380aac8cef3dd73e8b08696966a5fce3c9bb7
### Mutation: 82 of 84 mutants killed (lines changed since `bcc380aac8ce`)

25 did not compile and count for nothing; 135 s.

No mutant survived.
MUTATE EXIT: 0
```

No survivor, so nothing new was claimed: `tests/equivalent_mutants.jsonl` is unchanged at round 2's
two `statement-delete` entries, `errdefer gpa.free(routes);` (`src/cli/forward.zig:245`) and
`errdefer gpa.free(memory);` (`:314`), both still re-read against this tree — the first guards only
`Buffers.from_slice`, whose `parts_of` carve sums to at least 2 so no run it is handed is empty or
of a refused length, and the second has only a struct literal and two `assert`s after it, so the
error branch it guards has no input. This round's own lines add nothing plantable: three hunks are
comments, and the fourth is inside `image_ffn_rows`, a `/// Test helper` body, on an `assert` line —
places the tool plants nothing. The hand plant in `## Summary` is the evidence for that assert.

## Concerns

- **The fixture assert pins the gate stack, not all three.** `image_ffn_rows` names only
  `ffn_gate_exps.weight`; `ffn_up_exps.weight` and `ffn_down_exps.weight` keep their inline
  `.{ 2, 2, 3, 1 }` / `image_zeros(12)` literals, so a dims edit to those two rows is caught by
  `image_file`'s own `assert(@as(u64, row.bytes.len) == elements * 4)` (`src/cli/forward.zig:1726`)
  and by the binder, not by the new assert. Extending it to the up and down stacks — whose
  `down_exps` layout is the transposed `.{ ff_expert, n_embd, expert_count, 1 }` of
  `model/weights.zig` — would need two more named rows for one more witness; not done.
- **`expert_used_count` of the image model is 2, and §7 spells `x 1` with one expert.** Round 3's
  Deviation 5 stands on that point; the report lines the fixture tests assert are
  `ffn 0 route 9x5 x 2` and `ffn 1 route 100x42 x 2`.
- Nothing in this round touches the two `## Notes` items the evaluation called noise, and no
  product behaviour moved: the real-model `forward` output above is byte-for-byte the lines round 3
  pasted.
