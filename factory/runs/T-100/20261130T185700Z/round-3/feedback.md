VERDICT: REVISE

Round 3 is two files and seven changes. Item 1 of the round-2 feedback — the §7 test that named an
exponential pin and did not hold one — is genuinely closed, and I measured that myself. Six of the
seven comment rewrites are true; the seventh, `src/cli/forward.zig:488-490`, replaces one false
sentence with another, and it contradicts the same file's own doc comment 30 lines above it.

1. `src/cli/forward.zig:488-490` — the new comment's premise is false about the capture this very
   command reads. It says "the capture holds nothing from after a block, so that stream is the only
   value a gate can be given here". The capture holds a residual from after **every** block:
   `fitness/holistic/m3/README.md:37` lists `l_last-N.bin`, N = 0..47, as "the wide residual after
   layer N", `factory/questions/T-100.md:49` says "(after the whole of layer N, FFN included)", and
   `layer_diff` reads one — `model_reference.Reference.residual_name(&name_buffer, block)` at
   forward.zig:367 — as `compare`'s first operand for every block. This file's own `Walk` doc says
   so at :458-459: "the comparison of what this build's mixer left in `residual` with the capture's
   residual after that block". The true reason plan §2 gives is that nothing from *inside* a block
   is in the capture — nothing between its mixer and its FFN. Write that: the gate reads the
   residual this block steps over because the capture holds no stream from within a block (block 0
   reads `hc_init.bin`, later blocks what the previous block's step left, which the capture holds
   one block behind as `l_last-(N-1).bin`), so that stream is the only value available until T-102
   feeds the real FFN input. Do not leave a sentence that tells T-102 there is no post-block stream
   to read: there are 48 of them, and the walk already opens them.
2. `src/cli/forward.zig:1945` — "the four lines of the smallest walk below" points the wrong way.
   The count is now right (`report_lines`, :596, is `input`, `ffn 0 route 9 x 1`, `layer 0 missing`,
   `logits missing` — four, asserted as exact text at :823), but nothing is *below*: `report_lines`
   is defined 1350 lines above and the walk under this comment is the two-block image walk, which
   prints six lines. Name the constant — "at least the bytes of `report_lines`" — which is also
   what the assert compares (`report.fullCount() >= report_lines.len` is a byte count, not a line
   count).
3. `src/cli/forward.zig:1561` — this round reworded the comment on an assert that pins nothing:
   `assert(image_expert_count * image_expert_ff * 2 == 12)`. Both operands and the literal are
   local constants (`:1558-1559`, `3` and `2`) used nowhere else in the function; the fixture's
   stacks are written as literal dims `.{ 2, 2, 3, 1 }` and `image_zeros(12)`, so no edit to the
   fixture can make this fire. Replace the comparison with one against the fixture it describes —
   the row this helper returns, e.g. its `dims` product or the length of its `bytes` — and keep the
   comment on that line; do not just delete it (`assert_density` is at 2.014 against a 2.0 gate).

## Round-2 feedback, item by item

1. Closed, and measured below: `src/model/ffn.zig:568-584` is now §7's exact name, the gate row
   carries `0x37A8_C017`, and `shared_logit[0]`, `shared_gate[0]` and `out[0]` are each asserted at
   their bits. `0x37A8_C017`/`0x3F00_0054` are the pair `src/ops/delta_net_gates.zig:145-146` pins
   for `sigmoid` — grep finds that input in only three places, all of them that same pin
   (`norm_gated.zig:144`, `ple_gate.zig:118`, `delta_net_gates.zig:145`) — so the comment's claim
   that the row's first value "is the logit `sigmoid` is pinned at in `ops/delta_net_gates.zig`"
   is true.
2. Closed: `grep -rn 3D21 src tests` prints nothing; the false `0x3D21_9D83` left with the test.
3. Closed and true: `check_model`'s doc (:388-393) now says the gate runs and only the report reads
   its ids. Checked against the code — `block_diffs` calls `model_ffn.route` for every block
   (:493) and `model_ffn.step` is called nowhere in `src/` outside ffn.zig's own tests, so "the
   FFN's answer … reach[es] nothing the report compares" holds.
4. **Not closed** — item 1 above.
5. Closed: "every expert's rows, 2 values each" describes 3 experts × 2 rows × 2 values, which is
   one 12-element stack; the round-2 reading ("one expert's stack") is gone. See item 3 for the
   assert itself.
6. Closed as to the count, wrong as to the direction — item 2 above.
7. The self-found one (:1776-1782, "one layer line per block … every block's route line comes
   before all of those") is true: `write_report` prints the route lines between `input` and the
   `layer` lines, pinned by the exact-text tests at :1844-1845 and :632-637.

## What I measured

One scratch copy (`$TMPDIR/t100r3`, `src tests build.zig build.zig.zon`, one
`ZIG_LOCAL_CACHE_DIR` reused), one plant per `zig build test`. Unedited copy: `31/31 steps
succeeded; 478/478 tests passed`, exit 0. Four plants:

- **control** — the new test's `0x3F00_0054` literal moved to `0x3F00_0053`: fails at
  ffn.zig:581, `expected 1056964691, found 1056964692`. The copy does re-run the edited test.
- **the exponential** (round-2 item 1's plant) — `ops_gates.beta_gate(b.shared_gate,
  b.shared_logit)` at ffn.zig:230 replaced by
  `b.shared_gate[0] = 1.0 / (1.0 + @exp(-b.shared_logit[0]));`: `477/478 tests passed`, and the one
  failure is `the shared gate's exponential is the reference's expf, not the compiler's` at
  ffn.zig:581 with `expected 1056964692, found 1056964693` (`0x3F00_0054` vs `0x3F00_0055`). The
  plant is killed; round 2's survivor is dead.
- **the comment's claim about `out`** — same plant with the expected gate literal raised to
  `0x3F00_0055`: exit 0, so `out[0]` really is `0x4350_0022` under either exponential. The test's
  comment ("the gate answers `0x3F00_0055` while `out` stays `0x4350_0022`: the gate's bits, not
  the answer's, are what tells the two exponentials apart") is measured, and it is the reason the
  `out` literal alone would have pinned nothing.
- **which row the gate logit comes from** — `project(b.shared_logit, ffn.gate_bias, 0, …)` at
  ffn.zig:229 with row 1: `472 pass, 4 fail, 2 crash`, including the new test at :579. The row is
  pinned too, not only the tensor.

Round 3 changed no product behaviour, so round 2's real-model verification still stands for this
tree: every changed line in `src/cli/forward.zig` is a comment except the comment tail of the
assert at :1561 (`git diff HEAD` filtered of `^\s*//` prints only that one line pair), and
`src/model/ffn.zig` changed only inside a test body and its comments. The wiring acceptance (48
`ffn` lines, after `input`, before `layer`) was verified in the copy in round 2 and re-pasted by
the implementer; both still describe this tree.

## Mutation claims

Both `statement-delete` claims in `tests/equivalent_mutants.jsonl` hold, re-read against this tree:
`errdefer gpa.free(routes)` (forward.zig:245) guards a `from_slice` that cannot refuse — the run is
allocated at `shape.total_elements` and the carve prices the same `parts_of` sum, which includes two
1-element views so it is never 0 — and `errdefer gpa.free(memory)` in `residual_run` (:314) has
only a struct literal and two asserts after it, no fallible statement. Neither error branch has an
input, so no test can tell them apart. The `no-surviving-mutants` gate carried information this
round (84 planted, 82 killed, 25 rejected by the build), and the round-3 diff itself adds nothing
plantable — comments and a test body — which is why the hand plants above are the evidence for it.

## Plan conformance

Round 3 touched only files §3 lists, and only what the round-2 feedback named. §7's test name is
now verbatim. All seven `## Deviations from the plan` items were grepped against `plan.md` in this
session and every citation is real and quoted correctly: :143 `ops.route.sum_minimum` (and the
compile claim checks out — `src/ops.zig:41` is `pub const route = router_module.route;`,
`sum_minimum` is `src/ops/router.zig:18` and `ops.zig` does not re-export it), :117-118, :124-126,
:134, :137-138, :146-148, :55. No phantom section, no scope creep in the diff.

## Nits (non-blocking)

- None

## Notes

- Three numbers in the round-3 report are wrong; nothing in the tree is, so no implementer action,
  but the retro should not read them as measured: Deviation 1 gives the recorded weights as
  "0.10171576 down to 0.099232134" where `moe_route_hc_init_0.bin` decodes to
  `0.10165681689977646 … 0.09923607856035233` (sum 0.9999999552965164, non-increasing, all far above
  `sum_minimum`), matching the test's own `recorded_weights` literals; Deviation 4 gives the
  f32-order fixture as "f32 answers 1073741850.0, f64 would answer 1073741848.0" where the tree and
  the arithmetic say f32 answers 2^30 = 1073741824 (`0x4E80_0000`, asserted) and the exact sum
  2^30 + 3×26 = 1073741902 narrows to `0x4E80_0080` (round 2's numbers were right); and the
  Mutation section says the two `errdefer`s "now read 246 and 315" where grep puts them at 245
  and 314.
- `check_model`'s rewritten doc (:391-393) ends "a residual the reference reached through all of
  them" after naming the output norm among the things the report never runs. A block's captured
  residual came through that block's mixer, the hyper-connection mixes and the FFN, not through the
  model's output norm. The tail is inherited from round 2's wording and is at worst loose; I did
  not order a change for it.
- The `comment_ratio` 0.305 and `fuzz_edges` 843 (previous 845) drift is noise, as the implementer
  says: the tracked fuzz value has moved 821-846 across the last twelve merged tasks.
- Worth remembering for T-102, not a finding here: the walk chains its own mixer output into the
  next block, while plan §2 describes the routing input as the capture's `l_last-(N-1).bin`. Both
  are "the residual before the layer"; they differ exactly where this build does not run a block's
  mixer (24 of 48 blocks are full attention here), and §9 puts the real FFN input out of scope.
