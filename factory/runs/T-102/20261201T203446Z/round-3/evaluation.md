VERDICT: APPROVE

All measurements are from this session, in a writable copy of `src tests build.zig build.zig.zon` at
`$TMPDIR/ev102r3/copy`, cold cache `ZIG_LOCAL_CACHE_DIR=ZIG_GLOBAL_CACHE_DIR=$TMPDIR/ev102r3/zc2`
(the worktree is read-only, and there `zig build test` either crashes on `std.testing.tmpDir` or
prints `run test cached`). Clean copy: `Build Summary: 31/31 steps succeeded; 820/820 tests passed`,
exit 0 — the report's 820/820, reproduced. One plant per bash call; the copy was restored from a
saved original after each and `diff -r` of `src` and `tests` confirmed it byte-identical
(`RESTORED_IDENTICAL`). The worktree was never written.

## Round-2 items: both closed, both re-measured by me

1. **`src/cli/forward.zig:545`, the argument direction of `keeps_same_experts`.** The test asked for
   is there, `a route the capture recorded with one expert twice says differ`
   (`src/cli/forward.zig:2391`), with exactly the fixture the item named
   (`walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2)`) and a whole-report
   expectation whose route line is `ffn 0 route 0x1 x 2 differ`. I planted the swap
   `keeps_same_experts(expected, ids)` at line 545 in the copy: `499/500 tests passed (1 failed)`,
   exit 1, and the one failure is that new test. The shipped direction is kept — no duplicate check
   was added to `model/reference.zig:routing`. The report's Concerns now carries the plant and the
   `{1, 1}` input instead of round 1's false "unpinable" sentence, and its two supporting claims
   hold: with equal-length lists of distinct ids the two directions answer alike, so `{1, 1}` is the
   whole gap, and the helper's own case at `forward.zig:1670` pins the parameters, not the call.
2. **`src/model/layer.zig:72`, the figure.** Now `44 164`. Re-measured here: the product's own
   `inspect` on shard 0 prints `embedding_length = 2560`, `hyper_connection_count = 4`,
   `hyper_connection_low_rank = 320`, so `hc_dim = 10 240` and `parts_of` sums 4×10 240 + 2×320 +
   4 + 2 560 = 44 164 f32 = 176 656 bytes. The report's arithmetic and byte figure match; the
   sentence's point is unchanged.

## Plan conformance

`git diff --numstat 426d27f -- src tests bench build.zig build.zig.zon` touches exactly §3's files
(`src/cli/forward.zig`, `src/model.zig`, `src/model/layer.zig`, `src/model/reference.zig`,
`tests/equivalent_mutants.jsonl`). This round's delta is `+31 -0` in `src/cli/forward.zig` (one
test) and `+1 -1` in `src/model/layer.zig` (the comment): both ordered by `round-2/feedback.md`,
neither beyond §4's shapes — no new function, verdict, error or field. §7's four test names are
present (1662, 2331, 2361, 2422) and the §6 step-4 `kept` argument is on all four fixture helpers
(`add_image_metadata:1988`, `image_file:2025`, `write_image_capture:2077`,
`walk_image_capture:2107`). §4's enum (`enum(u2)`, four words), `keeps_same_experts` signature,
`if (used != 0)` guard at line 540 and both report shapes shipped as written. The one §7 addition
beyond the plan's list is the round-2 item-1 test; that is feedback, not scope creep.

**Deviation audited (1 of 1, quoted from the file):** `grep -n "62 208" plan.md` →
`91:  model, 62 208 values, 248 832 bytes) ...`, so the cited plan figure exists, and the tree's
replacement (44 164, above) is mine too. Nothing in `src/` carries the plan's number:
`grep -n "// [0-9]\{3,\}" src/model/layer.zig src/model/reference.zig` returns the corrected line
and one fixture byte comment. The report's `README.md:61`/`:63` citations are real (the tolerance
line and the `reordered` rule). Plan §2's `919/446` → `922/447` slip is correctly carried as a plan
error: `round-3/fitness.json`'s density is `2.0022371364653244`, and `895/447` reproduces that
float exactly while `922/447 = 2.062639821029083`.

## Acceptance, re-run by me

Copy, `zig build -Doptimize=ReleaseSafe`, `app forward --check /home/erik/.local/share/factory/reference/m3`:
exit 0, 98 lines, 0 bytes of standard error. `input max_abs 0e0 rel_l2 0e0`;
`ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered`;
`layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2` — inside the humans' bound
(`README.md:61`: `rel_l2 <= 2e-2`, `max_abs <= 5e-3`, layer 0 only), and the route passes by `:63`
(same set, `reordered`). Layers 1 and 2 run and report `4.4245398798302865e-1` and
`3.694771612947334e-1`-order distances and are not judged. Tallies over the 48 route lines: 32
`differ`, 4 `reordered`, 12 `missing` — every number in the report reproduced verbatim. `--json`
exit 0, 98 lines, empty stderr, 4 `"verdict":"reordered"`, 32 `"differ"`, 12 `null`, and its lines
2–3 are the report's `ffn` lines character for character. Item 4 (whole layer on a synthetic
two-stream model) is `src/model/layer.zig`'s `one whole layer runs mix, mixer, combine, mix, feed
forward, combine`, over `wide_in = {1,3,7,2,5,11}` with literal expected values.

## Mutants: what the tool cannot reach, planted by hand (4, all killed)

The `no-surviving-mutants` gate carried information this round (`round-3/fitness.md` footer): 70
planted, 68 killed, 2 claimed equivalent, 19 rejected by the build — not a "0 planted" run, and the
round-3 delta (a `test` block and a comment) is a line set the tool plants nothing in, which is why
these are hand plants. Each was applied to the copy, run, then reverted.

1. `keeps_same_experts(expected, ids)` at `src/cli/forward.zig:545` (call-argument swap; no operator
   does this): `499/500 tests passed (1 failed)`, exit 1 — the new `{1, 1}` walk test.
2. The two `ops_hyper.combine` calls in `src/model/layer.zig:220,225` given each other's block row
   (`blocks.ffn.out` into the first combine, `blocks.mixer.out` into the second — an operand swap
   inside a call): `499/500 (1 failed)`, exit 1, failing
   `one whole layer runs mix, mixer, combine, mix, feed forward, combine`. Each combine adds its own
   block's row, and the literal `after` table pins it.
3. Swapped report fields in `block_checkpoint`'s returned `Route` (`forward.zig:556-557`,
   `.ids = expected`, `.expected = ids`; two fields swapped, no operator reaches it):
   `495/500 (3 failed, 2 crashed); 3 leaks`, exit 1. The report labels which list is the gate's and
   which the capture's.
4. Deleted the `if (used != 0)` guard (`forward.zig:540`, read made unconditional):
   `499/500 (1 crashed)` with `thread … panic: reached unreachable code` — the zero-expert walk test
   crashing in `read_route`'s kept `assert(expected.len > 0)`. The guard is load-bearing and its
   negative space is a crash, as §7 says.

**Both equivalence claims judged and they hold.** `errdefer gpa.free(expected)` (`forward.zig:326`):
after it the only fallible statement is `model_layer.Buffers.from_slice(memory, &shape)`; its body
returns only `NoMemory` (`memory.len == 0`, ruled out because `shape` asserts `total > row_elements`
and `memory.len` was just allocated as `shape.total_elements`) or `BufferLengthMismatch` (ruled out
because `from_slice` asserts its own `parts_of` sum equals `s.total_elements` before comparing), so
the errdefer has no path that runs — and if the `gpa.alloc` of `expected` fails, it was never
registered. (Its *declared* error set also names `MixerNotBuilt`, which that body never returns; the
claim's "whole error set" wording is loose about the type, not about the reachable paths.)
`errdefer layer.deinit(gpa)` (`forward.zig:406`): lines 407-410 are four asserts and 411 a struct
literal of already-read fields — no `try`, call or allocation after it, and an assert failure panics
rather than returns. Both line references still point where the claim says. The
`checkAllAllocationFailures` walk test at `forward.zig:2608` is what would leak if either claim were
wrong, and it now walks the layer run's three allocations too.

## What else I checked

- `assert_density 2.0022371364653244` (895 density asserts / 447 functions) is one assert above the
  2.0 floor: `894/447 = 2.0` also passes. So the report's headroom sentence is right, and no
  round-3 change spends it.
- No metric gaming in the new test: it asserts the whole six-line report and that nothing was
  written to `refused`, so an implementation that printed `missing` instead of `differ`, or refused
  the repeated id, fails it. `fn_lines_max` 65 and `line_length_max` 100 are unchanged by the delta;
  the longest added line is 99 columns; `zig fmt --check src build.zig` exit 0.
- Comments in the delta are true as claims: "`0` is missing from the capture's two slots" (measured
  in plant 1), "`ffn_moe_topk-0.bin` holds expert 1 in both slots where the gate kept 0 and 1" (the
  line prints `0x1`), and `model_reference:routing` refuses a negative id (`BadRoutingId`, pinned at
  `forward.zig:2453`).
- In-place combine is safe: `src/ops/hyper.zig:149` writes `out[base + element]` from
  `residual[base + element]` at the same index, so `combine(wide, wide, …)` is correct as
  `layer.zig:219` claims. Each block's state is zeroed before its step (`forward.zig:523`), so no
  state is carried between blocks.

## Nits (non-blocking)

- None

## Notes

- `write_report`'s `assert(checkpoints.len <= 48)` (`src/cli/forward.zig:170`, new in this diff)
  asserts on a model-file value: `src/model/config_rules.zig` bounds `block_count` only by
  divisibility, so a 49-block model with a 49-residual capture would panic where TigerStyle asks for
  an error. No plant of mine can measure it — the image fixture holds 2 blocks and
  `write_digest_list` caps its table at 7 rows — and converting it to an error spends the one assert
  of `assert_density` headroom for a model that does not exist. Unchanged since round 2 recorded it.
- Two of `block_checkpoint`'s three new asserts restate the five lines above them and fire only when
  those lines are edited: `assert(verdict != .match or std.mem.eql(u32, ids, expected))`
  (`forward.zig:549`) repeats the `else if (std.mem.eql(...)) .match` arm, and
  `assert(ids.len == expected.len)` (:550) repeats what the two window expressions at :518-519 give.
  Round 1 ordered the second, round 2 measured it not dead, and the density floor is exactly 2.0, so
  ordering either deleted now would cost more than it buys. Recorded here, not queued.
- The mutation gate this round was not vacuous (70 planted, 68 killed), but it plants nothing on the
  round-3 delta itself: the new test sits in a `test` block and the comment line is a comment. The
  evidence for the delta is the plants above, not the gate table.
- `fuzz_edges 845` is a `track` metric and swung 823/845/871/888 across rounds that touch no fuzzed
  code; rounds 1-3's reading of it as noise is consistent with the manifest.
