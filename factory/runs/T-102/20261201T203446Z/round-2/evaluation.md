VERDICT: REVISE

All measurements are from this session, in a writable copy of `src tests build.zig build.zig.zon` at
`$TMPDIR/ev102/copy` with `ZIG_LOCAL_CACHE_DIR=$TMPDIR/ev102/zcache` (the worktree is read-only, and
there `zig build test` either crashes on `std.testing.tmpDir` or prints `run test cached`). Clean
copy: `Build Summary: 31/31 steps succeeded; 819/819 tests passed`, exit 0 (the `cli.forward` binary
alone holds 499 tests). One plant per bash call; the copy was restored from a saved original after
each, and `diff` against the worktree confirmed it byte-identical. The worktree was never written.

## Items

1. **`src/cli/forward.zig:545` — the argument direction of `keeps_same_experts(ids, expected)` is
   load-bearing and pinned by nothing, and the report's claim that swapping it is provably
   equivalent is false.** Plant `keeps_same_experts(expected, ids)` at line 545 (both parameters are
   `[]const u32`, so it compiles): `Build Summary: 31/31 steps succeeded; 499/499 tests passed`,
   exit 0 — the whole tree is green. An input tells the two apart: a capture whose
   `ffn_moe_topk-0.bin` holds `{1, 1}` against the gate's `{0, 1}`, both length 2 (`used` 2), which
   `src/model/reference.zig:158` accepts because only a *negative* id is refused. The shipped
   direction answers `differ` (0 is not in the recorded list), the swap answers `reordered`: a
   scratch program over the shipped body printed
   `shipped keeps(gate, recorded) = false ; swapped keeps(recorded, gate) = true`. The function's own
   test already treats a repeated recorded id as in scope
   (`src/cli/forward.zig:1670`, `!keeps_same_experts(&.{ 0, 1 }, &.{ 1, 1 })`), so the equivalence
   argument in round 1's Notes and this round's Concerns — "the gating keeps each expert at most
   once … the two lists have equal length, so … answer alike" — holds only for the *gate's* side; the
   capture's list is never checked for distinctness.
   Do: add one walk case in the shape of `a route the capture recorded for other experts says differ`
   (`src/cli/forward.zig:2361`), e.g. a test calling
   `try walk_image_capture(io, alloc, &out, &refused, &[_]u32{ 1, 1 }, 2);` and expecting the whole
   report with `ffn 0 route 0x1 x 2 differ`. I ran that case against the shipped tree (copy, not the
   worktree): `31/31 steps succeeded; 500/500 tests passed`; with the swap planted on top of it:
   `29/31 steps succeeded (1 failed); 499/500 tests passed (1 failed)`, the new test failing on the
   `differ`/`reordered` word. That is the pin the mutation tool cannot plant (no operator swaps one
   call's arguments). Keep the shipped direction — do not refuse duplicate ids at the reader: that
   would be a behaviour change beyond plan §4 and would need its own deviation. In your report's
   Concerns, replace "the call-site argument swap … is unpinable and unclaimed" with the plant and
   the input above; the false sentence is what carries into the approved record otherwise.
2. **`src/model/layer.zig:72` — the comment's number for the real model is wrong.**
   `total += part; // 34 000 for the real model, nowhere near maxInt(u64)` names 34 000;
   `Shape.total_elements` for this model is **44 164**. Measured two ways this session:
   `app inspect` on shard 0 prints `embedding_length = 2560`, `hyper_connection_count = 4`,
   `hyper_connection_low_rank = 320`, and the capture's `hc_init.bin`/`l_last-0.bin` are 40 960 bytes
   (10 240 f32 = `hc_dim`), so `parts_of` sums 4×10 240 + 2×320 + 4 + 2 560; and a test in the copy
   calling the product's own `model_layer.shape` with that `Derived` printed
   `REAL total_elements 44164 row_elements 10240`. Do: correct the number to 44 164 or drop it — the
   sentence's point ("nowhere near `maxInt(u64)`") needs no figure, and a wrong figure in a product
   comment is read as fact by every later round. (plan.md:90-91 prices the same quantity at
   "62 208 values, 248 832 bytes", which is also not 44 164 / 176 656 — the comment was copied from a
   wrong plan figure, not invented; the plan is not yours to edit.)

## What passes (checked, not assumed)

- **Round 1's four items are closed.**
  1. The length guard is now pinned: plant deleting
     `if (ids.len != expected.len) return false;` (`forward.zig:469`) gives
     `29/31 steps succeeded (1 failed); 498/499 tests passed`, the failure being
     `the ids of the experts a gate kept, against the ids the capture recorded`, exit 1; the shipped
     tree is `31/31; 819/819`. The new case at `forward.zig:1671` is what kills it, exactly as the
     item asked.
  2. `assert(ids.len == expected.len);` (`forward.zig:550`) is in place and is not dead: shortening
     the `expected` window one line above (`[0..used - 1]`) gives 3 `reached unreachable code`
     panics whose top frame prints that line, `490/499 tests passed (5 failed, 4 crashed)`. Same
     assert count as the plan's form, so `assert_density` is unchanged at
     `2.0022371364653244` = 895 density asserts / 447 functions (`round-2/fitness.json`:
     `assert_density`, `density_functions 447`, raw `asserts 922`, `functions 550`). The report's
     Concerns now states the headroom correctly (one assert; 894/447 = 2.0 still passes) and calls
     out plan §2/§8's `919/446` and `922/447` slip, which is right (922/447 = 2.0626).
  3. The report's deviations are quoted from the plan it judges: `grep -n "Assertions added with it"
     plan.md` → `82:`, and the three backticked assertions are plan.md:83-85; the helper case list is
     plan.md:130-132. Both quotes in `round-2/implementer.md` match those lines verbatim, and round
     1's three phantom quotes return no hit in `plan.md` (`grep -n "No new product function\|The plan
     writes the guard as a statement\|keeps no expert kept its layer" plan.md` → no output), so they
     are gone from the round-2 record. I audited both of this round's deviations; both are real.
  4. The `missing` doc comment (`forward.zig:88-89`) names all three ways, and each is true:
     no FFN for the block (`runs_mixer(layer.kind)` false, `forward.zig:522`), no routing record
     (`read_route` answers false), and a gate that keeps no expert (`if (used != 0)` at line 540,
     where the capture may hold the file and is never read).
- **Acceptance, re-run by me** in the copy (`zig build -Doptimize=ReleaseSafe`,
  `app forward --check /home/erik/.local/share/factory/reference/m3`, exit 0, 98 lines, 0 bytes of
  standard error): `input max_abs 0e0 rel_l2 0e0`,
  `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 reordered`,
  `layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2` — inside the humans' bound in
  `fitness/holistic/m3/README.md:61` (`rel_l2 <= 2e-2`, `max_abs <= 5e-3`, layer 0 only), and the
  route passes by that README's own rule (`:63`, "the same set as `ffn_moe_topk-N.bin`'s
  (`reordered`)"). `layer 1`/`layer 2` report `4.4245398798302865e-1`/`3.694771612947334e-1` and are
  not judged. Over the 48 route lines: 32 `differ`, 4 `reordered`, 12 `missing`, matching the report.
  `--json` (exit 0, 98 lines, empty stderr) prints 4 `"verdict":"reordered"`, 32 `"differ"`, 12
  `null`, and its line 3 is the report's pasted `ffn` layer 1 line verbatim. Item 4 (a unit test
  running the whole layer on a synthetic two-stream model) is
  `src/model/layer.zig`'s `one whole layer runs mix, mixer, combine, mix, feed forward, combine`,
  with `wide_in = {1,3,7,2,5,11}` over two streams and literal expected values.
- **The guard the task added is load-bearing:** deleting `if (used != 0)` (read unconditional) fails
  the walked step, `28/31 steps succeeded (1 failed)`, exit 1 — the zero-expert walk test crashes on
  `read_route`'s kept `assert(expected.len > 0)`, which is the negative space §7 describes.
- **Plan conformance.** `git diff --numstat 426d27f -- src tests bench build.zig build.zig.zon`
  touches exactly §3's files (`forward.zig`, `model.zig`, `model/layer.zig`, `model/reference.zig`,
  `tests/equivalent_mutants.jsonl`); this round's delta is `4 2` in `forward.zig` only. Every §7
  test name is present (lines 1662, 2331, 2361, 2391 and the three re-worded JSON expectations at
  790, 1480, 1566); §4's helper signature, verdict enum, guard and report shapes shipped as written.
  Nothing beyond §4/§7 is in the diff.
- **Both equivalence claims hold.** For `errdefer gpa.free(expected)` (`forward.zig:326`) I read
  `model_layer.Buffers.from_slice` (`layer.zig:107-119`): its error set is `NoMemory` (needs
  `memory.len == 0`, ruled out by `shape`'s `assert(total > row_elements)`) and
  `BufferLengthMismatch` (needs a length other than the one just allocated, and `from_slice` asserts
  its own sum equals `s.total_elements` before comparing), so no error path reaches the errdefer. For
  `errdefer layer.deinit(gpa)` (`forward.zig:406`) I read the rest of `walk_runs`: lines 407-410 are
  four asserts and line 411 a struct literal — no `try`, call or allocation — and an assert failure
  panics rather than returns.
- **The mutation gate carried information this round** (`round-2/fitness.md` footer): 89 generated,
  70 planted, 68 killed, 2 claimed, 19 rejected by the build — not a "0 planted" run. The gate still
  cannot reach the two things items 1 and 2 are about (call-argument order; a false figure in a
  comment), which is why they are hand plants.
- **Metric claims in the report are the tree's:** `fitness.json` gives `fn_lines_max 65`
  (`block_checkpoint` at `forward.zig:497-560`, five lines under the 70 cap), `line_length_max 100`,
  `tests 667` static and 819 blocks actually run in my copy, `comment_ratio 0.302`,
  `allocation_sites 14`, `pub_undocumented 20`. `fuzz_edges 844` is a `track` metric; the 823/888
  swing across rounds is noise, as round 1 judged.

## Nits (non-blocking)

- None

## Notes

- `write_report`'s `assert(checkpoints.len <= 48)` (`src/cli/forward.zig:170`, new in this diff)
  asserts on a model-file value: `config_rules.zig:163` bounds `block_count` only by divisibility, so
  a model with 49 blocks and a capture that names 49 residuals would panic where TigerStyle asks for
  an error. Unreachable through any fixture (the image holds 2 blocks, and `write_digest_list` caps
  its table at 7 rows), and the whole reference path is priced around the 48-block capture
  (`reference.zig:24`'s 16-byte name bound). Not queued: converting it to an error spends the one
  assert of `assert_density` headroom, which the T-102 guidance round warns against, for a model that
  does not exist.
- The layer's real cost, for whoever prices the next task: `model_layer.shape` for this model is
  44 164 f32 = 176 656 bytes per run, not plan §4's "62 208 values, 248 832 bytes" and not
  `layer.zig:72`'s "34 000". Item 2 fixes the in-tree copy of that number; the plan's is outside the
  paths any role here may write.
- The swapped-arguments plant at item 1 is provably *not* equivalent only when the capture's id list
  repeats an id: with two equal-length lists of distinct ids both directions answer alike, so the
  `{1, 1}` fixture is the whole gap, not a general one. That is also why the shipped direction is the
  right one to keep — `keeps_same_experts`' doc comment (`forward.zig:465-467`) states the reading
  the test pins.
- `block_checkpoint`'s `assert(ids.len == expected.len)` restates what the two window expressions at
  `forward.zig:518-519` give, so it fires only when that arithmetic is edited. That is what round 1's
  item 2 asked it to hold, it pairs with `Layer_run.deinit`'s (`forward.zig:301`) and
  `walk_runs`'s (`forward.zig:410`) length asserts, and my plant shows it is not dead; recorded here
  rather than queued.
