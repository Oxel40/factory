VERDICT: APPROVE

Round 3 fixes both round-2 gate failures and both round-2 surviving mutants, and adds the two §7
cases that no fence held. I measured everything below in this session, in a copy of `src tests
build.zig build.zig.zon` under `$TMPDIR` with fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`
(the read-only worktree cannot run the four `std.testing.tmpDir` tests).

## Plan conformance

- §6 steps 1–5: `shape`, `Buffers`, `from_slice`, `zero_state`, the seven stage helpers, `step`,
  registration in `src/model.zig` (`+1`: `_ = &...` test-block line), and the CLI wiring are all
  present, and the code matches Appendix A's fence — `git diff 5430d4e..HEAD -- src/model/delta_net.zig`
  moves only comments, fixtures and tests plus the two new tests.
- §7 cases 1–11 each map to a test. Ten of the mixer's thirteen tests are Appendix A's own; the
  three the implementer wrote are `q and k reach the step at unit L2 length…` (§7 case 5), `the gate
  projection z scales the answer…` (§7 case 6), and the `expf`-vs-`@exp` pin that kills round 1's
  call-swap survivor. §7 case 9 (`a row scratch shorter than the widest row`) is reached through the
  truncated `qkv` bytes — that substitution is the plan's own fence (`plan.md:908`
  `try expectError(error.RowOutOfRange, failure);`), not an implementer choice: no input can make
  `b.row` short, because `from_slice` carves it from `Shape.row_elements`.
- Step 6 was pasted by no round. I ran it: `zig build -Doptimize=ReleaseSafe` then
  `app forward --check /home/erik/.local/share/factory/reference/m3` → exit 0, 50 lines, 35 DeltaNet
  blocks carrying numbers (`layer 0 max_abs 2.1717673540115356e-1 rel_l2 1.0263686421317644e0`),
  13 blocks and `logits` printing `missing`. `rel_l2 ≈ 1` is expected until T-102/T-103 land the
  hyper-connection mix and FFN, per §9.
- One file outside §3's three: `src/model/reference.zig` +1 −1 (`const` → `pub const
  residual_name_bytes_max`). Required by product code — `src/cli/forward.zig:206` declares
  `var name_buffer: [model_reference.residual_name_bytes_max]u8` — and the smallest change that
  lets it compile. Accepted.
- `src/cli/forward.zig` gained 7 test blocks where §7 case 11 asked for the layer line. The volume
  is not creep past what the plan demands: §8's `allocation-failure-tests` row orders the
  `checkAllAllocationFailures` extension, which needs a shard `check_model` can open, and the
  mutation pass plants ~40 mutants on those changed lines, each of which `no-surviving-mutants`
  requires be killed. Nothing existing covered a tensor-bearing image: at the base
  (`c80206dc4e80`) `forward.zig` had no tensor fixture at all — its report tests drove
  `write_report` directly, and its only model-file test asserted the no-embedding refusal.

## Correctness

Traced the fixture by hand rather than trusting the literals. `qkv_weights` row 13 `2,2,1` against
`token = 1,2,3` is 9, and `qkv_of_token[13] = 9`; the conv weights put all mass on the newest tap,
so `conv_out[c] = silu(qkv[c])`, and `silu(2) = 2/(1+e⁻²) = 1.761594` matches `want_conv[1]`;
head-0 of `q` is `(0.7310586, 1.761594)` with mean square 1.81883, scaled by
`1/sqrt(1.81883+5e-7) · 1/sqrt 2 = 0.524275` → `0.38330197`, matching `want_q[0]`;
`decay[1] = softplus(2+(-1)) · 2 = 1.313262 · 2 = 2.6265233`; `strength[2] = sigmoid(6) =
0.9975274`. The second-token test's conv history is `(0, qkv₁[c], qkv₂[c])` for the row-13 channel
`(0, 9, 24)` — the state hand-over M4 depends on is pinned with integers, not with the code's own
output. No off-by-one in `normalize_qk`'s `head < key_heads` or `gate_norm`'s `head < value_heads`;
`Cursor.take` cannot overrun because `from_slice` refuses any length other than the `parts_of` sum;
`parts_of` is tied to the field list by `part_count = @typeInfo(Buffers).@"struct".field_names.len`,
so a new field without a price is a compile error, not a short buffer.

Comment claims I re-measured: `src/model/delta_net.zig:515`'s sweep numbers are exact — a sweep of
every f32 bit pattern from `0x3f800000` to `0x41200000` (Debug) over
`x/(1+expf(-x))` vs `x/(1+@exp(-x))` printed `first differing input 3f800020 = 1.0000038: expf
answers 3f3b26e3, @exp 3f3b26e4` and `differing bit patterns over [1.0, 10.0]: 177094`.
`add_image_metadata`'s doc says "the 26 `qwen4exp.*` counts … and one entry more": 26 `qwen4exp.*`
adds plus `general.architecture` and `general.name` = `image_metadata_count` 28 ✓. "64 KiB each"
for the residual buffers: `model_forward.residual_elements_max = 16_384` f32 = 65 536 bytes ✓.
`shape`'s `910 240 for the real model` is the value the real-model test asserts ✓.

I checked whether `step`'s `assert(eps > 0.0 and isFinite(eps))` turns file input into a panic: it
does not. Planting `add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 0.0)` in the image fixture
fails 4 tests at `src/model/config.zig:308`, `if (!(number > 0.0) or !std.math.isFinite(number))
return error.OutOfRange;` — the config layer refuses a non-positive or non-finite f32 before the
mixer sees it, so the assert guards only a hand-built caller. No invalid-input panic on this path.

## Mutants

The gate's pass (base `c80206dc4e80`): 72 planted, 30 did not compile, **71 of 72 killed**, one
claimed equivalent. Hand plants in the scratch copy — one build per bash call, all with the warm
cache — 15 plants, 14 killed, 1 survivor matching the claim:

1. control, `want_out[0]` 1.1345408 → 1.1345409 in `delta_net.zig`: 464/466, exit 1 — the copy can fail.
2. `recurrent_step(b.attn, b.ssm_state, b.k, b.q, …)` (q/k swapped): killed, 2 failed.
3. `normalize_qk(b, s, conv_out[key_dim..2*key_dim], conv_out[0..key_dim], eps)`: killed, 2 failed.
4. `conv1d(b.conv_out, b.conv_state, b.conv_out, …)` (token source swapped): killed, 6 failed, 1 crashed.
5. `ops_compare.compare(residual, captured)` (operands swapped in `layer_diff`): killed, 1 failed —
   the doc comment naming `captured` as the side `rel_l2` divides by is pinned.
6. `@memcpy(run.buffers.out, residual[0..row])` (direction reversed): killed, 2 failed.
7. `zero_state(&run.buffers)` deleted from `layer_diff` (state carried across blocks): killed, 2 failed.
8. `tensor_bytes` `.little` → `.big` (test helper, no operator reaches it): killed, 7 failed.
9. `decay_gate(b.decay, b.alpha, b.a, b.dt_bias)` (two same-length args swapped): killed, 2 failed.
10. `image_file_bytes_max` 7940 → 7941 — round 2's surviving limit mutant: **killed**, 1 failed, by
    `expectEqual(@as(u64, image_file_bytes_max), image_bytes) // the buffer is exact`. Round-2
    feedback item 3 is closed.
11. `ops_exp.expf(-x)` → `@exp(-x)` in `silu` (no operator swaps one call for another): **killed** by
    the dedicated pin, crashing in `the convolution's silu takes the reference's expf…`.
12. `gate_norm` feeding `b.z[0..side]` to every head instead of `b.z[start..stop]`: killed, 3 failed, 1 crashed.
13. `image_metadata_count` 28 → 29: killed, 4 crashed.
14. `data: [image_data_bytes_max - 4]u8` — shows the assert kept with Deviation 4 is load-bearing:
    3 crashed on `assert(section_bytes <= image_data_bytes_max)`, not on a slice out of bounds.
15. `errdefer gpa.free(memory);` deleted at `src/cli/forward.zig:164` (the claimed equivalent):
    survives, 775/775 — and the claim is right. `mixer_run` allocates `shape.total_elements` values
    and hands that same run and `Shape` to `from_slice`, whose only refusals are `NoMemory`
    (`memory.len == 0`, impossible: `shape` asserts `total > row_elements ≥ conv_taps ≥ 1`) and
    `BufferLengthMismatch` (impossible: `memory.len == s.total_elements == sum(parts_of(s))`, and
    `from_slice` asserts that equality rather than erroring on it). No input runs the `errdefer`, so
    no test can tell the deleted free from the written one.

## Round-2 feedback

1. Lines over 100 columns: closed. `awk 'length>100'` over the four changed files prints nothing;
   gate row `line_length_max 100 <= 100`.
2. The vacuous assert: closed. `grep "the two walks place the same bytes" src/cli/forward.zig` finds
   nothing; `vacuous_asserts 0`. Reading the two walks confirms it was a restatement — the first and
   third walks advance `used` by the identical `image_data_start(used) + row.bytes.len` recurrence
   over the same rows, so their totals are equal by construction; the surviving bound assert is the
   load-bearing one (plant 14 above).
3. `image_file_bytes_max` limit mutant: closed (plant 10).
4. `errdefer` statement-delete: claimed, and the claim holds (plant 15).

## Deviations from the plan, audited

I grepped `plan.md` for each of the four. Two are accurate, two cite text the plan does not contain:

- **1 (false citation, real change).** "Appendix B's test `layer_diff refuses a capture whose digest
  row is malformed` reads `model_reference.residual_name_bytes_max`": no such test name and no such
  identifier occurs in `plan.md` (`grep -c` → 0 for both), and Appendix B is the 12-line
  `src/model.zig` diff at `plan.md:930`. The `pub` is genuinely needed, by product code at
  `src/cli/forward.zig:206`, not by an appendix.
- **2 (accurate).** Cases 5 and 6 are in §7's prose only (`plan.md:124`, `plan.md:125`) and in no
  fence; both tests were missing from round 2 (`git show 95f7618:src/model/delta_net.zig | grep -c
  'unit L2\|scales the answer'` → 0). Both tests are what §7 asks for.
- **3 (false citation, real fix).** "Appendix B wrote `const image_file_bytes_max: u64 = 12288;`":
  `image_file_bytes_max` occurs nowhere in `plan.md`. The 12288 slack was round 1's own line, so this
  is the implementer correcting its own fixture, not deviating from the plan. The count 7940 is now
  exact and pinned.
- **4 (false citation, real removal).** "One assert Appendix B dictated was removed": the sentence
  `the two walks place the same bytes` occurs nowhere in `plan.md`. It was the implementer's own
  assert, removed for the gate — which is exactly round-2 feedback item 2.
- **5 (accurate).** Comment re-wrapping only. Diffing round 2's committed comments against the tree
  shows two pure insertions in `delta_net.zig` (the new fixtures and the new L2 test) and in
  `forward.zig` four reworded sentences, all at the lines the round touched (the
  `image_file_bytes_max` and `image_data_bytes_max` docs, and the trailing comment of
  `assert(captured.len == residual.len)`). Each new claim is true; no base comment was reworded into
  a falsehood.

## TigerStyle

Loops bounded and named (`part_count`, `key_heads`, `value_heads`, `image_data_bytes_max`,
`residual_elements_max`); errors handled, invalid input answered with errors
(`NoMemory`, `BufferLengthMismatch`, and `error.RowOutOfRange` passing through `step`);
allocation is one `gpa.alloc` at setup, then carved views, per §4's caller-owned layout; names carry
units (`*_elements`, `*_bytes`, `conv_taps`, `value_heads`). Port citations are file+function once
(`build_layer_attn_linear`, `ggml_silu_f32` of `ggml-cpu/vec.h`, `build_gdn_l2_norm`,
`build_norm_gated`), no line numbers. No commented-out code, no task or round history in `src/`.

## Nits (non-blocking)

- None

## Notes

- `assert_density` is 2.0026 against a 2.0 floor because plan §4 dictates "At least two asserts in
  each" helper. Several of those are length postconditions no input can break
  (`convolve`'s `b.conv_out.len == s.conv_columns`, `recurrence`'s `b.ssm_state.len ==
  s.ssm_elements`, `normalize_qk`'s `b.q.len == b.k.len` restating its own precondition two lines up,
  and `zero_state`'s per-value `assert(value.* == 0.0)` after `@memset(..., 0.0)`). They guard
  against a caller rewriting `Buffers`' pub fields rather than against bad input, so they are not
  vacuous in the gate's sense, but the floor is what produces them: deleting three would fail the
  gate, and the implementer's own note says so. The tension is the plan's and the gate's, not the
  implementer's; a future round that wants fewer asserts needs a density floor that counts only
  killable ones.
- The same fence writes compound asserts (`assert(a and b)`) where TigerStyle's Safety section asks
  for `assert(a); assert(b);`. Plan-fenced text (`plan.md:539-541`, `delta_net.zig` preconditions),
  true, and not worth a cycle to split.
- Three synthetic-GGUF writers now exist: `src/model/testing.zig:build_fixture` (metadata only),
  `src/model/weights_test.zig:fix_file` (tensor table, zero metadata entries) and now
  `src/cli/forward.zig:image_file` (both). None could serve the other's need, and the module rule
  keeps `model/weights_test.zig` out of the `cli` test module, so this is forced by layout rather
  than by laziness — but a fourth fixture of the same kind in another area is the point where the
  table belongs in `src/model/testing.zig` beside `build_fixture`.
- §7's fixture prose says "one small head (`group_count` 1, `time_step_rank` 1)"; Appendix A's
  `small` uses two key heads and three value heads, which is better: it is what pins the reference's
  fold of value head 2 onto key head 0. The divergence is inside the plan (prose vs fence), and the
  fence owns the code.
- `image_file_bytes_max` is now exact, so any future edit to the image's rows or metadata fails
  `model image: qwen4exp, two blocks, delta net plus full attention` until someone recounts. That is
  the price of killing the limit mutant and the right trade, recorded here so the next implementer
  reads it as intended rather than as a broken fixture.
