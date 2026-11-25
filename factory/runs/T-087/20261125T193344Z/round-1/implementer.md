# T-087 round 1 — implementer

## Summary

`src/ops/hyper.zig` is new (429 lines): `grouped_norm`, `low_rank_activation`, `gate_and_mean` and
`combine`, one `HyperError`, and 12 unit tests. It is reached through `src/ops.zig` (one
`const hyper_module`, four `pub const`, and `_ = @import("ops/hyper.zig");` in that file's `test`
block), and `build.zig`'s `hc_mix_test.zig` row became `takes_ops = true` so the golden module can
`@import("ops")`. `tests/golden/hc_mix_test.zig` gained `const ops`, the `f32_values` copy helper,
`check_stage`, three per-stage tables and 4 tests.

Acceptance, first bullet — every stage of `tests/golden/ops/hc_mix.bin` compared, per case, with the
measured worst ulp, its element index and the differing-element count pinned **by equality**
(`check_stage`, `tests/golden/hc_mix_test.zig:710-712`):

```zig
const hyper_measured_ulp = [_][4]u32{
    .{ 0, 2, 128, 8_192 }, // case 0: the attn mix and its combine
    .{ 0, 2, 4, 0 }, // case 1: the final mixer, which has no combine
};
const hyper_worst_index = [_][4]u32{ .{ 0, 8, 861, 8_160 }, .{ 0, 27, 1356, 0 } };
const hyper_differing = [_][4]u32{ .{ 0, 90, 207, 1_900 }, .{ 0, 87, 14, 0 } };
```

Stage order: 0 `grouped_norm`, 1 `low_rank_activation`, 2 `gate_and_mean`, 3 `combine`.

The ULP allowance the task names, and its justification: the grouped norm is **bit for bit** — 0
differing elements in both cases — because the op repeats ggml's RMSNorm operation by operation (f32
products summed in `ggml_float`/f64, one narrowing of the mean to f32, `1.0/sqrtf(mean + eps)`,
`(x*scale)*gamma`, the same order `src/ops/rms_norm.zig:40` keeps; `ggml-cpu/ops.cpp:3960,3963,3964`).
Every difference below stage 0 comes from one operation, the `exp` inside `sigmoid` and `silu`:
ggml's `ggml_v_expf` polynomial (`ggml/src/ggml-cpu/vec.h:1046-1048`, `vec.cpp:390-393`) and its
scalar `1.f/(1.f + expf(-x))` (`ggml/src/ggml-cpu/unary-ops.cpp:31-33`) against Zig's `@exp`. That
is worth 2 ulps where `silu` stands alone (stage 1, 90 of 320 elements in case 0); carried through
the products and the four-stream sum it grows to 128 (case 0, element 861) and to 8 192 at element
8 160 of case 0's combined section. Both sit inside `hc_ulp_max` of 20 480, which the existing file
sets and `tests/golden/ops/README.md:560-562` states as "the largest distance between those bytes
and a plain-f32 reference of the same four steps, measured over every recorded value of both cases"
— the reference in that same file measures 17 408 and 20 480 for the mixed stream, so these ops are
inside the tolerance the golden already records, and their norm and `silu` are at or better than the
reference's 16/23 and 2.

Acceptance, second bullet — both named cases exist twice:
`src/ops/hyper.zig:361` "an all-zero inject makes the combine a plain residual add" (two streams,
`inject = 0`, `out == residual + block` in four exact `expectEqual`s) and `:280` "the mean of four
equal streams is that stream gated" (`out[0] == 3`, `out[1] == -6`, exactly `0.75v`); and in the
golden module, "an all-zero inject makes the product combine a plain residual add" (`:786`, 0
elements differ bit-for-bit and 0 ulps against the plain add, with asserts that the recorded inject
row is not already zero) and "four equal recorded streams mix to that stream gated" (`:807`, 0
elements differ against `xn[e] * sigmoid(gate[e])`, plus the negative space: the recorded four gate
rows instead of four copies of one answer a different value in all 2 560 elements).

Gates: all pass (`tests` 420 → 436). Mutation over the changed lines: 69 of 69 killed.

## Files changed

```
$ git diff --numstat 9e467d468b9f714acbda1ec8af51b504be748441 -- src tests build.zig
1	1	build.zig
7	0	src/ops.zig
188	0	tests/golden/hc_mix_test.zig
$ git ls-files --others --exclude-standard
src/ops/hyper.zig
```

`src/ops/hyper.zig` is 429 lines, all new: 216 of product code and 213 of tests (its 12 `test`
blocks start at line 217). `tests/golden/hc_mix_test.zig` is 855 lines and holds 16 `test` blocks
(12 before this task, 4 added).

The plan's §6 checks, run in the tree as it now stands:

```
$ grep -c 'hyper_module' src/ops.zig                     → 5    (plan: 5)
$ grep -c '@import\("ops/hyper.zig"\)' src/ops.zig       → 2    (plan: 2)
$ grep -c '' src/ops.zig                                 → 59   (plan: 66)
$ grep -c '' build.zig                                   → 107  (plan: 107)
$ grep -n 'hc_mix_test' build.zig
89:        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true },
$ wc -l < src/ops/hyper.zig                              → 429  (plan: 420)
$ grep -c '' tests/golden/hc_mix_test.zig                → 855  (plan: 845)
$ git diff --numstat ... tests/golden/hc_mix_test.zig    → 188  0  (plan: 178  0)
$ awk 'length > 100 {print FILENAME":"FNR}' src/ops/hyper.zig tests/golden/hc_mix_test.zig
(no output)
$ zig fmt --check src build.zig                          → exit 0, no output
```

No golden `.bin`, generator, README, `BACKLOG.md` or other `src/` file changed — `git status
--short` prints exactly `M build.zig`, `M src/ops.zig`, `M tests/golden/hc_mix_test.zig`,
`?? src/ops/hyper.zig`.

## Deviations from the plan

1. **§7's fixture values disagree with Appendix A's code; Appendix A shipped.** §7 introduces the
   list with "`src/ops/hyper.zig` (12, all in Appendix A lines 214-420)", so the fence is the
   source; its prose describes different operands for items 1, 2, 4, 5, 7, 9, 10, 11 and 12 — e.g.
   §7.1 says "`x = {3,4,3,4}` … `out[0] == 0.8485281` and `out[2] == 1.1313708`" while the fence
   (plan.md:586) holds `x = { 3, 4, 3000, 4000 }`, whose shipped answers are `0.8485281` and
   `0.84852815`. Every *case* §7 names is present under §7's name; the operands and pins are the
   fence's. §7.11's `0x40B0_8D72` and §7.9's `4.5` belong to operands the fence does not use.
2. **`hyper_bound` (§4, plan.md:156) is not shipped.** Nothing in Appendix B reads it — the fence's
   `check_stage` (plan.md:844) is `try expect(within_ulp_bound(report.worst_ulp)); // the bound the
   README states for this file`, against the file's existing `hc_ulp_max`. A `<= hyper_bound[stage]`
   beside `expectEqual(hyper_measured_ulp[case][stage], …)` would restate the equality pin, which
   §7 itself forbids ("equality, never a slack pin"). The per-stage caps are therefore the tables.
3. **Two §6 predictions the tree contradicts.** `grep -c '' src/ops.zig` prints `59`, not `66`
   (the base file is 52 lines and Appendix C.1 adds 7). Line counts of my own files are in §Files
   above: `hyper.zig` is 429 against the predicted 420 (deviation 5 adds 5 lines, deviations 4 and
   the wrap fixes reflow 4), and the test file is 855 / `188 0` against 845 / `178 0` (deviation 6
   adds 9 lines of bound justification and 1 to a comment).
4. **Plan-dictated comments that are false in this tree, rewritten** — each corrected claim below
   states the line or the measurement that refutes the plan's. The probes are `$TMPDIR/probe.zig`
   (outside the tree), printed with Zig's own `{}` so the digits are the f32 the op produces.
   - plan.md:364 "`The three elementwise stages`" → **four**: the same header enumerates four steps
     (norm, `silu`, gated mean, combine) and says "The recorded stage boundaries of all four are
     `tests/golden/ops/hc_mix.bin`".
   - plan.md:372 "`nodes of 10 240 x 320 bf16`" for "the projections": there are three projections
     and only the down one is that shape — `tests/golden/ops/README.md` records
     `blk.0.hc_attn_down.weight` `[10240 x 320 …]`, `blk.0.hc_attn_up.weight` `[320 x 10240 …]` and
     `blk.0.hc_attn_in.weight` `[10240 x 4 …]`. Shipped: "nodes over the model's bf16 weight rows —
     `blk.0.hc_attn_down.weight` is `10 240 x 320`, the up row `320 x 10 240`".
   - plan.md:372 "…`every function here is one`" made line 10 102 columns, over the `line-length`
     gate's 100; reworded to fit.
   - plan.md:376 "`xn` … is what the graph hands to all three projections": the up projection reads
     the activated row, not `xn` — `third_party/llama.cpp/src/models/qwen4exp.cpp:286`
     `ggml_tensor * gate = build_lora_mm(w_up, lo);`. Shipped names the two that do read it:
     "the down and the inject projections (`qwen4exp.cpp:284` and :316) and what the mean reads back
     (:298)".
   - plan.md:384 "`vec.h:1046-1048)`" — unclosed backtick/paren; now "`vec.h:1046-1048`)`.
   - plan.md:594 "`The stream widths differ by a factor of a thousand`": the widths are equal (2
     elements each, `x.len % stream_count == 0`); it is the *values* that differ, which the same
     test asserts (`x[2] == 1000 * x[0]`). Shipped: "The two streams' values differ …".
   - plan.md:610 "`one row shared by both would answer 0.8485281 and 1.1313708 twice`" — with the
     fixture's `gamma = {2,3,…}` a shared row answers `1.6970562` and `3.3941123` twice
     (`probe.out`: `t2 shared out0=1.6970562 out1=3.3941123 out2=1.6970562 out3=3.3941123`). The
     plan's pair is what a gamma of 1 answers, which is test 1's fixture.
   - plan.md:622 and :774 "`before any length is divided by it`" / "`before out.len is divided by
     anything`": the first use of `stream_count` in both guard chains is a remainder
     (`x.len % stream_count`, `out.len % stream_count`), so the wording is now "taken modulo".
   - plan.md:646 "`one that gated every stream by the same value answers 1.5v`": with one gate value
     shared the mean answers `0.5v` (`2` for `v = 4`) sharing the `0` row and `1.0v` (`4`) sharing
     the `20` row — never `1.5v`. Measured: `t4 shipped=3 unscaled=12`,
     `t4 shared gate0=2 shared gate20=4`.
   - plan.md:693 "`Taking silu first would answer 3.928055 … and no scale at all 0.7310586`" — the
     two are swapped, and `0.7310586` is the *correct* answer (`silu(4 * 1/4) = silu(1)`), so the
     plan's sentence says the right value is what skipping the scale gives. Measured
     (`t7 scale-first 0.7310586 …`, `t7 silu-first 0.98201376 …`, `t7 no scale 3.928055 …`); shipped:
     "Taking `silu` before the scale would answer 0.98201376 … and no scale at all 3.928055."
   - plan.md:763 "`so 1.4621172 bits 4174_8E78 pins the order`": `0x4174_8E78` is `15.284782`, and
     `1.4621172 = 2 * sigmoid(1)` belongs to §7 item 4's fixture, not to this one. Shipped: "so the
     bits 4174_8E78 pin the order" — `t11 out0=15.284782 bits 1098157688`
     (`1098157688 = 0x4174_8E78`).
   - plan.md:864-866 "`The two projections between these stages are the model's own, in a format
     this tree does not read`": this tree does read the format — `src/quant/dequantize.zig:48`
     `.bf16 => float.dequantize_bf16(blocks, out)`, and `src/gguf/tensor_type.zig:31` `bf16 = 30`.
     The real reason the ops take the projections' results as operands is that the golden holds the
     results and not the weights (`tests/golden/ops/README.md`: "The results of those projections
     are recorded, not their bytes"); the shipped comment says that.
5. **§7 item 8's `stream_count == 1` case added** — §7 names it ("`low_rank_activation(&out,
   lo[0..2], 1)` returns `silu` of the value unchanged … the `inverse <= 1.0` boundary") but
   Appendix A's test 8 has no such call. It now lives in
   `src/ops/hyper.zig:346-352`: with `lo[0] == 4` the single-stream answer is `silu(4)`, pinned as
   bits `0x407B_6541`. Hand-plant evidence that it has teeth — `hyper.zig:126`
   `assert(inverse > 0.0 and inverse <= 1.0)` weakened to `<`, `zig build test`:

   ```
   error: 'ops.hyper.test.a zero stream count is refused by the activation, and it writes nothing'
   terminated with signal ABRT with stderr:
          thread 822058 panic: reached unreachable code
              assert(inverse > 0.0 and inverse < 1.0); // the reciprocal of a count of 1 or more
   ```

   (restored from a `$TMPDIR/hyper.zig.orig` copy, not `git checkout`).
6. **§7 item 13's "justification of the bounds, in the test's comment" added**, because Appendix B's
   table doc comments state no reason. The 9 lines above `hyper_measured_ulp` give only what the
   tables and the README pin (stage 0 exact; the `exp` as the single differing operation; 2 ulps in
   the activation; 128 at element 861 and 8 192 at element 8 160; the 20 480 of
   `tests/golden/ops/README.md`).
7. Nothing else: the plan names no report file (`grep -n 'report' plan.md` prints 7 lines, at 260,
   304, 388, 843, 844, 845 and 847, and every one is prose about the scratch run or the `report`
   value of `worst_ulp_difference`), and this is the only report written.

## Feedback addressed

Round 1 — no feedback file preceded this run.

## Fitness

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0.
Every gated row `pass`; the rows worth quoting:

```
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0386100386100385 | >= 2 | 2.02755905511811 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 436 | no_decrease - | 420 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| explicit-int-sizes | usize_count | 189 | no_increase - | 189 | no | pass |
| fuzz-coverage | fuzz_edges | 847 | track - | 843 | no | pass |
| size | loc | 23295 | track - | 22670 | no | pass |
```

`zig build` exit 0; `zig fmt src build.zig` leaves `zig fmt --check src build.zig` silent;
`zig build test` exit 0 (its log prints the usual `failed command: … --listen=-` line because the
CLI tests write to stderr — the exit code is 0).

Mutation, run against the task base:

```
$ MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation" \
      9e467d468b9f714acbda1ec8af51b504be748441
### Mutation: 69 of 69 mutants killed (lines changed since `9e467d468b9f`)

11 did not compile and count for nothing; 223 s.

No mutant survived.
```

No equivalent mutants are claimed, so `tests/equivalent_mutants.jsonl` is untouched (it does not
exist in this tree). The one guard the tool cannot plant on — line 126 holds an `assert(` — was
hand-planted and killed, as pasted above.

## Concerns

- The length preconditions in `hyper.zig` (`out.len == x.len`, `gamma.len == x.len`,
  `xn.len == out.len * stream_count`, `inject.len == stream_count`,
  `block.len * stream_count == out.len`, `out.len == lo.len`) are reached only from the true side: no
  fixture can make them false without panicking the test binary, so a deleted or weakened one is
  invisible to `zig build test` and to the mutation tool (it skips lines holding `assert(`). They are
  the shape `src/ops/conv1d.zig:63-65` and `src/ops/rms_norm.zig:27-31` already use — the plan
  dictates them — but pinning them for real means turning them into error returns, which would add a
  third error to `HyperError` and a per-op call site to the refusal tests.
- `epsilon_model` and `streams_model` in `hyper.zig`'s tests restate values the golden module reads
  from each case's aux section (`shape_of`); they are deliberate literals there so the unit tests stay
  independent of the `.bin`. If a later task changes the model's epsilon, both files move.
- The combine's 8 192 ulps is a third of this golden's whole tolerance. It comes from `@exp` against
  `ggml_v_expf` in the weight `2*sigmoid(inject/4)`, amplified where `residual + block*w` is small
  next to its addends (1 900 of 10 240 combined elements differ). Nothing in this task can tighten
  it; a bit-for-bit combine would need ggml's polynomial ported to Zig, which is a separate op's
  question.
- `src/ops/hyper.zig` allocates nothing, so the allocation-failure gate has nothing to cover there;
  the four ops are `pub` and reached from `src/ops.zig`'s exports and the golden module only — the
  model layer's call sites come with the next task, which is why `ops.zig`'s `test` block
  imports the file.
- The plan's `hyper_bound` constant (§4) is inert in its own appendices; a planner fix would either
  delete it or make `check_stage` assert the table equality against it.
