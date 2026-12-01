VERDICT: REVISE

1. **`src/cli/forward.zig:389` — `model_delta_net.zero_state(&run.buffers);` is now pinned by no
   test, and this change is what unpinned it.** Measured this session in a fresh copy of `src tests
   build.zig build.zig.zig` under `$TMPDIR` (warm `ZIG_LOCAL_CACHE_DIR`, real run — the step printed
   `run test 480 pass (480 total)`, not `run test cached`): baseline 480/480 pass; delete that one
   line (the per-block re-zero inside `layer_diff`) and the tree still prints
   `31/31 steps succeeded; 480/480 tests passed`, exit 0. The same deletion at the task base
   `2215bc0` (base `src/cli/forward.zig:353`) fails two tests:
   `476/478 tests passed (2 failed)` — `each block steps over stream 0 of the residual, from a state
   of zeros` and `the command walks two blocks: …`. The base test at base:1780 stepped the mixer on
   the same `run` *before* the command walked, so the call was load-bearing; the rewritten test
   (forward.zig:2157) and the two new block tests never dirty the state, so freshly-allocated
   (zero-filled) memory answers what a zeroed state answers and the property — each block starts
   from zeros, which `layer_diff`'s own doc comment at 366-368 states — is unpinned. The mutation
   tool cannot reach it: line 389 is unchanged context in this diff, so it was never planted.
   Close it in the existing live test at forward.zig:1758, no new test: after
   `const live: model_weights.Layer = live_layer(open_mixer);` (1805) add
   `const row: [2]f32 = .{ 1, 2 };` and
   `try model_delta_net.step(&run.buffers, &run.shape, &live.mixer.delta_net, &row, fixture_epsilon);`
   before the `layer_diff` call, and leave the capture `left` (1770-1775) exactly as it is. I ran
   that fixture line both ways: with `zero_state` present the tree prints
   `31/31 steps succeeded; 480/480 tests passed` (the pinned bits still match, so the capture does
   not move), and with the call deleted the test fails
   (`479/480 tests passed (1 failed)`). A hotter row (`{5, 7}`) makes the *carried* state overflow
   `ops/norm_gated.zig:41` and panic instead of differing in bits — a failure either way, but keep
   the mild row so the green case stays clean.
   Then fix the sentence at 1685-1686 of the `a block that mixes nothing …` test:
   "A step that carried block 0's convolution history or state matrices into block 1 … would leave a
   residual these two captures do not hold" is false as measured — the plant that carries it leaves
   exactly those captures (480/480). Either let the live test make the claim true, or drop it.

2. **`src/model/block.zig:210-211` — the anchor is stale.** `comptime { _ = &step; }` with the
   comment "anchored so an unbuilt caller cannot hide a compile error in this file": `layer_diff`
   (`src/cli/forward.zig:390`) has called `step` since round 1, so the comment describes a state of
   the tree that no longer exists and `AGENTS.md` orders the anchor deleted once the caller lands.
   Delete the `comptime` block. (The implementer's Deviation 4 credits that instruction to the plan;
   `grep -n delete plan.md` answers nothing, so the plan never said it — the instruction is real and
   it is in `AGENTS.md`.)

3. **`src/model/block.zig:84-85`** — `for ([_]u64{ @intCast(b.xn.len), @intCast(b.attn_stream.len)
   }) |len| { assert(len > 0); }` asserts two of the eight views and the comment claims
   "postcondition: no view came out empty". Two `assert(@as(u64, b.xn.len) > 0);` /
   `assert(@as(u64, b.attn_stream.len) > 0);` lines, or the comment scoped to the two views it
   checks; a loop over a two-element literal to assert each element is narration of what the code
   plainly does.

## Round-1 feedback items — all three addressed

- `tests-releasesafe` (`test_releasesafe_ok 0`): the cause is gone — `grep -n zero_tensor_bytes
  src/cli/forward.zig` answers nothing, and the fixture tables are now file-scope arrays
  (`live_up_bytes:1408`, `attn_inject_bytes:1416`, `ffn_inject_bytes:1417`, `mix_*_bytes:1277-1280`)
  rather than `&zero_tensor_bytes(...)` temporaries whose addresses dangled. The gate is `pass` in
  `round-2/fitness.md`; my own Debug run in a pristine copy executed 480 tests and passed them all.
- `format` (`fmt_ok 0`): `zig fmt --check src build.zig` exits 0 with no output (run this session).
- `no-surviving-mutants` (`4 survivors`): my own pass against `2215bc0` reproduces
  `19 of 21 mutants killed`, `4 did not compile`, `No mutant survived`, two claims. The three
  `src/model/block.zig` survivors of round 1 (the injection `matvec`, the second `mix`, the second
  `combine`) are now killed: I re-planted them by hand (items P1-P9 below) and each fails a test.

## Plan conformance

Steps 1-5 of plan §6 are all present: `src/model/block.zig` (new) with `Shape`, `Error`, `Buffers`,
`shape`, `step`, private `mix`/`combine`; registered in `src/model.zig`; `Block_run` in
`Runs`/`walk_runs`; `layer_diff` now a whole-block step; route ids taken from `block.step` for a
runnable block and still from `model_ffn.route` over the boundary stream for a full-attention block
(`ffn 1 route 0x2 x 2` in the two-block test proves the skipped-block path). §7's six test items are
covered; §7 bullet 5 is literal in `block.zig` (`BufferLengthMismatch` at `total_elements ± 1`,
`NoMemory` for the empty run). Nothing beyond the plan's §3 file list is touched.

Deviations audited against the plan text (grep, all four): §7's test list is unnumbered bullets, so
"§7.1-§7.4" names no plan label, but each cited property is bullet 1-4 and the mapping holds; §7
bullet 3 does say "saturated (104 and -104) so `silu` and `sigmoid` answer exactly" and the reasoning
for departing is sound (a saturated gate answers a gated mean of zero, which is the zero fixture); §7
bullet 4 does say "the ids of this fixture differ from those the boundary stream would give", and the
deviation's claim held when I tested it — my plant that makes the FFN read residual stream 0 leaves
the live test's `ids` at `2, 1` (it fails on the residual at 1826 instead), while the *zero* fixture
does separate (it is one of the three tests that plant kills). §6 step 1 does write
`comptime { _ = &step; }` but says nothing about deleting it (item 2). The plan's measured
real-model block (§8) is reproduced exactly by my own run of `app forward --check` on
`~/.local/share/factory/reference/m3`: `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10` and
`layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2`, which is the reference's
`ffn_moe_topk-0.bin` row (130/309 in the other order, the tie the plan names). Layers 1-2 and the
rest sit at `2.5e-1`-`2.8e-1` max_abs; layer 1 is where `config_rules.zig:injects_ple` puts the PLE
block (`qwen4exp.ple.layers = 1` in the metadata capture, so exactly layer 1), which T-103 owns.
Task acceptance is met and the numbers are stated for the humans.

## Mutants

Tool pass against `2215bc0` (this session, one call): 21 planted, 19 killed, 0 survived, 4 did not
compile — a thin pass (only 21 landed and 4 were rejected by the build), and both claims are
unreachable-error-path deletions rather than arithmetic. Hand plants the operators cannot reach, each
applied alone in a copy and run (one bash call each):

- swap `combine(…, ffn.out)` for `mixer.out` — killed (1 failed).
- FFN reads `wide[0..embd]` instead of `b.ffn_stream` — killed (3 failed, 1 crashed).
- DeltaNet reads `wide[0..embd]` instead of `b.attn_stream` — killed (3 failed).
- route over the residual after the step instead of the mix row inside it — killed (3 failed).
- swap the `hc_attn` and `hc_ffn` mixes — killed (1 failed).
- swap `gate_and_mean(stream, xn, gate, …)` arguments — killed (1 failed).
- swap `ops_hyper.combine`'s `answer` and `inject` arguments — killed (1 failed, 3 crashed).
- delete `zero_state` per block — **survived** (item 1). 7 of 8 killed.

## Equivalent-mutant claims — both accepted

- `src/cli/forward.zig:230` (`errdefer gpa.free(memory);` in `block_run_new`): equivalent. The only
  fallible call below it is `model_block.Buffers.from_slice`, whose refusals are `NoMemory` (empty
  run) and `BufferLengthMismatch` (length ≠ the sum of the same `parts_of` walk `shape` already
  summed); that sum is `4*hc_dim + low_rank + streams + 2*embd` with `embd, streams >= 1` asserted at
  `block.zig:120`, never 0, so the `errdefer` has no input that runs it and no
  `checkAllAllocationFailures` sequence can reach it. The claim's prose names `mixer_run` and
  `delta_net`'s `row_elements`/`conv_taps` — the wrong function — which the implementer records
  itself under Concerns; the conclusion is right, so I do not order an edit to an inherited entry.
- `src/cli/forward.zig:328` (`errdefer gpa.free(block.memory);` in `walk_runs`): equivalent. Only
  four `assert` calls and the `return` sit below it; `assert` panics, it does not return an error,
  so the error branch the `errdefer` guards is unreachable.

## Notes

- `assert_density` is at `2.0209` against a `>= 2.0` gate — under 1% of headroom. `block.zig:165`
  and `combine`'s "postcondition: every stream was written" (`block.zig:176`) restate a length
  already asserted lines earlier, and that comment overstates what a length can say. I filed no item:
  deleting them is the kind of edit that trips the density gate, and the compound form matches 31
  existing compound asserts in base `src/`.
- The plan (§3, §9) and the implementer's Concerns both speak of `fitness/config.json`'s tolerance as
  if it existed. It is not in the tree: `git ls-files fitness/config.json` answers nothing and
  `ls fitness/config.json` says `No such file or directory` (the only tracked config under `fitness/`
  is `fitness/holistic/agent-replay/configs.json`, which holds nothing for `forward`). So the
  tolerance decision remains wholly with the humans, and the plan's "unchanged, out of scope" is a
  citation to a file the change could not have kept unchanged.
- No gate compiles the test modules in ReleaseFast, so the four pinned bit patterns of the live test
  are unmeasured there. I tried to close it myself: `zig build test -Doptimize=ReleaseFast
  --summary all` in a copy did not finish inside 820 s (LLVM, ReleaseFast, 31 steps). It is outside
  every gate, so nothing is required here — recorded so the next round does not count it as measured.
- The real-model report prints 48 `layer` lines for the 48 blocks — 36 with numbers and 12 `missing`
  (the full-attention blocks this build runs nowhere) — plus `input max_abs 0e0 rel_l2 0e0` and
  `logits missing`.
