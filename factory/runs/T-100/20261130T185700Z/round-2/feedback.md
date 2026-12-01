VERDICT: REVISE

The port is right and the round-1 gate failures are all fixed: `build_ok` 1, `test_ok` 1,
`fn_lines_max` 65, `line_length_max` 100 (`awk 'length>100'` over `src/model/ffn.zig
src/cli/forward.zig tests/golden/moe_route_test.zig build.zig` prints nothing),
`assert_density` 2.0144. I ran the product in a copy (`zig build install`, `app forward --check
/home/erik/.local/share/factory/reference/m3/`): exit 0, stderr empty, 98 report lines with 48
`ffn` lines, block 0 first and last at indices 1 and 48, every `layer` line after them -- the
task's wiring clause holds. The pin's provenance reproduces: with one added dump of block 0's
`ffn.buffers.logits`, `picked` and `ffn.buffers.weights` in the copy, the live run's 533 values are
byte-for-byte `tests/golden/moe_route_hc_init_0.bin` (512 logits, 10 ids `481 37 140 417 325 265
343 310 51 26`, 10 weights, 2128 bytes), and the test's `recorded_weights` literals decode to the
file's f32s. Both `statement-delete` claims hold: `ffn_run`'s `from_slice` cannot refuse (`shape`
sets `total_elements` as the sum of the same `parts_of` walk, ffn.zig:59-62, and the parts include
two 1-element views, so the run is never empty), and `residual_run` (forward.zig:308-325) has no
fallible statement after that `errdefer`. What is missing is one §7 test that pins what its name
claims, and three comments this change made false.

1. `src/model/ffn.zig:567-581` -- §7's `the shared gate's exponential is the reference's expf, not
   the compiler's` is not pinned. Replace the call at `src/model/ffn.zig:230`
   (`ops_gates.beta_gate(b.shared_gate, b.shared_logit);`) with an inline
   `b.shared_gate[0] = 1.0 / (1.0 + @exp(-b.shared_logit[0]));` in a scratch copy and every test
   passes (`zig build test` exit 0; the file's own test block re-runs -- the control plant on the
   same test, an `expectEqual` at :578 with a wrong literal, fails). No operator swaps one call for
   another, so the mutation pass cannot reach this. Do it at the row instead of at the call: at
   :573 change the gate row `.{ -3, 0 }` to one whose projected logit is
   `@bitCast(@as(u32, 0x37A8_C017))` -- the input `src/ops/delta_net_gates.zig:145` pins -- and
   assert `@as(u32, @bitCast(b.shared_gate[0])) == 0x3F00_0054`. Measured in a copy: with
   `beta_gate` that logit answers `0x3F00_0054` (the assert passes) and with the inline `@exp`
   sigmoid it answers `0x3F00_0055` (it fails), which is the difference §7 asks this file to own.
   Re-measure the `out` literal at :580 for the new row.
2. `src/model/ffn.zig:569` -- the comment says `sigmoid` answers `0x3D21_9D83` for the logit -3. It
   answers `0x3D42_41A2` (breaking the assert at :578 prints "expected 3735928559, found
   1027752354"); `0x3D21_9D83` is 0.0395 and sigmoid(-3) is 0.0474, and that pattern appears
   nowhere else in `src/` or `tests/` (`grep -rn 3D21 src tests`). Paste the asserted bits or drop
   the hex and keep the `out` literal's `0.0474259`.
3. `src/cli/forward.zig:389` -- `check_model`'s doc comment still says "the two hyper-connection
   mixes, the mixture-of-experts FFN and the output norm run nowhere in this build". This change
   made it false: `block_diffs` runs `model_ffn.route` for every block (forward.zig:491) and the
   report prints its ids. Say what runs now -- the gate runs over the residual each block reads and
   its ids are printed; the FFN's answer, the two hyper-connection mixes and the output norm reach
   nothing the report compares.
4. `src/cli/forward.zig:487-488` -- "the reference graph routes that same value" is false about the
   reference. In `qwen4exp.cpp`, `build_layer_ffn` routes the `cur` handed to it at the layer's
   `build_hc_mix` output, not the pre-block residual this walk reads; plan §2 says exactly that
   ("which is not that FFN input (the mixer and the hyper-connection mix sit between)"). Drop the
   reference claim and state the local reason: the capture holds nothing after the block, so the
   residual this block reads is the value the gate sees until T-102 feeds the real FFN input.
5. `src/cli/forward.zig:1943` -- "at least the three lines of the smallest walk below":
   `report_lines` (:594) has been extended to four lines (`input`, `ffn 0 route 9 x 1`, `layer 0
   missing`, `logits missing`). Say four, or name the bound as bytes.
6. `src/cli/forward.zig:1559` -- `assert(image_expert_count * image_expert_ff * 2 == 12); // the
   values of one expert's stack`: 12 is the whole stack of all three experts; one expert's rows hold
   four values. Reword to "`expert_count` rows of `expert_ff` f32 pairs, one stack".

## What I measured

Hand plants, one per `zig build test` in `$TMPDIR/t100r2` (a copy of `src tests build.zig
build.zig.zon`, warm `ZIG_LOCAL_CACHE_DIR`; 11 plants, 10 killed, 1 survived -- item 1):

- routing after the mixer step instead of before it (`block_diffs`, the state-over-time plant the
  operators cannot reach): killed by "the command walks two blocks".
- `routes[routed * used ..]` -> `routes[routed ..]` in `write_report`: killed by 4 report tests.
- `down_rows_first = expert * s.embd` -> `expert * s.expert_ff`: killed, 5 tests (the `project`
  post-assert fires).
- `project(b.gate, ffn.gate_exps, ...)` -> `ffn.up_exps` (call-argument swap): killed, 6 tests.
- `ops_swiglu.swiglu(b.act, b.gate, b.up)` with the two operands swapped: killed, 4 tests.
- shared term added with `b.weights[0]` instead of `b.shared_gate[0]`: killed, 3 tests.
- shared gate projected from `ffn.gate_shexp` instead of `ffn.gate_bias`: killed, 6 crashes.
- `id_at`/`logit_at` endianness `.little` -> `.big` in the golden harness: killed, 2 crashes.
- one byte flipped in the `.bin`'s weights section: killed by the checksum assert.
- `Cursor.take` overlap (`.probs = cursor.memory[0..s.expert_count]`, no advance): killed, 12 tests.
- the `@exp` sigmoid for the shared gate: survived -- item 1.
- Controls: an `expectEqual` literal changed in `src/model/ffn.zig` fails, so the copy re-runs the
  edited test binary; `31/31 steps succeeded` on the unedited copy.

Comments judged as claims: the fixture counts I checked are true (`three.row_elements == 3`,
`3 * three.expert_ff == 9`, `3 * three.embd == 6`, `image_file_bytes_max = 8132` pinned by the test
that asserts the buffer is exact, the f32-order test's `0x4E80_0000` against the f64 `1073741902`
which narrows to `0x4E80_0080`, "four checkpoint names" -- four `checkpoint_*` constants). Item 2 is
the one false number.

## Nits (non-blocking)

- None

## Notes

- The `no-surviving-mutants` gate was informative this round, not vacuous: 84 planted, 82 killed, 25
  rejected by the build, footer "No mutant survived". The two claims listed are both judged above
  and hold.
- `fuzz_edges 822` against `previous 845` is noise, not a regression from this change: the tracked
  value in `fitness/history.jsonl` has moved 821-846 over the last twelve merged tasks (T-131 846,
  T-132 821).
- The real-model pin is op-level by the plan's own design (§2, §3, §7): the test re-runs
  `ops.route` over the file's own 512 logits, so it pins ids-and-weights-given-those-logits. No
  test re-derives those logits from `blk.0.ffn_gate_inp.weight` over `hc_init.bin` -- tests never
  read the real model, so the bridge can only be a recorded artifact. I closed it by hand this
  session (byte-identical dump above); the fixture-scale end-to-end pin is forward.zig's
  `ffn 0 route 1x0 x 2` / `ffn 1 route 0x2 x 2` walk test. If the routing input ever moves, the
  walk test fails and the golden file goes stale silently -- worth remembering when T-102 replaces
  the input.
- `ffn_run` keeps a flat `routes` array and `block_diffs` also appends the same ids to
  `Walk.routes` (two copies of 480 bytes for the real model). That is what plan §4 asked for (the
  flat `ArrayList` in the report) plus a stable destination for `route` to write into; the copy is
  pinned through the printed line. Not a finding, just the reason `allocation_sites` moved 9 -> 13.
- The post-carve asserts in `Buffers.from_slice` (`cursor.at == memory.len`, the three
  `len > 0`) restate the carve that just ran, but they are the pattern §5's template
  (`delta_net.zig`) uses and §4 names them, and the ones in `one_expert`/`shared_expert`/`step` do
  carry weight: they check that a caller-supplied `Buffers` and `Shape` agree, which nothing else
  guarantees. No function-split gaming: `check_model`'s extraction is `walk_runs`, a coherent
  allocation group, and it is 65 lines.
- There is no `round-2/implementer.md` (the orchestrator log records the round-2 implementer timing
  out before writing it), so I had no `## Deviations from the plan` to audit. I grepped `plan.md`
  against the diff myself: the §3 file list matches exactly (plus `tests/equivalent_mutants.jsonl`),
  and the deviations I found are all in the fixtures or in names, not in scope -- §7's tie fixture
  ties experts 0/1 and at the kept boundary 2/3 rather than 1/2 (same property, asserted both ways);
  §7's f32-order fixture uses 2^30 and three 26s rather than 2^24 and three 1s (same property); §7's
  report tests were meant to gain `ffn N route 0 x 1` from a one-expert image, and instead the image
  fixture became 3 experts with 2 kept so the ids are non-degenerate (`1x0`, `0x2`) -- strictly
  better than the plan and inside §3's file; §4's `sh_gate`/`sh_up`/`sh_act` are named
  `shared_gate_out`/`shared_up`/`shared_act`; §7's golden test asserts `weight > 0 and weight < 1`
  rather than naming `ops.route.sum_minimum` (the weights are ~0.1 and the sum-to-1 case is pinned
  bit-for-bit by `recorded_weights`). No plan text contradicts an implementation claim.
