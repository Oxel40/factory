## Guidance received 2026-12-01

### T-102: One whole layer: hyper-connections around the mixer and the FFN

asked: 2026-12-01T19:48:33Z
reason: the evaluator needs guidance

Run journal: `factory/runs/T-102/20261201T152717Z` (on main once the retro lands). Branch: `factory/T-102-20261201T152717Z`.

#### Question

> VERDICT: NEEDS_GUIDANCE
> 
> The code is good and round 2's five items are all closed. What stops this task is not the code:
> two of the four acceptance items have no criterion that any implementation can meet, because the
> plan never fixed the number the task says the plan would fix, and because the routing item is
> failed by arithmetic this task does not own. Every measurement below is from this session.
> 
> ## Why the acceptance cannot be judged as written
> 
> 1. **`task.md:15-17` ("layer 0 within tolerance … the plan states it") has no tolerance.** The plan
>    promises one at `plan.md:28` — "Tolerance: measured below in §8, and the number proposed to the
>    humans" — and §8 is `## 8. Fitness risks` (a gate table); grepping §8 for `toler`/`measured`
>    returns nothing, and `tolerance` appears once in the whole plan, at line 28. The plan could not
>    have stated it: §6 step 7 puts the real run after the plan is frozen. So acceptance item 1 has
>    no pass/fail condition, and only the humans can supply one.
> 2. **`task.md:18-19` ("the experts layer 0's router picks … equal the reference's routing dump") is
>    not met, and this task's own composition is not the reason.** I reproduced the run myself (copy
>    build `zig build install`, `$TMPDIR/out/bin/app forward --check
>    /home/erik/.local/share/factory/reference/m3/`): exit 0, 98 lines, 51.6 s, and
>    `ffn 0 route 71x215x32x286x130x309x342x160x46x226 x 10 differ`. I read the capture directly
>    (`python3` on `ffn_moe_topk-0.bin`/`ffn_moe_weights-0.bin`): `71 215 32 286 309 130 342 160 46
>    226`, weights `0.0554 … 0.0118`, strictly descending. Same ten ids; positions 4 and 5
>    transposed; both sides list in descending weight, so `std.mem.eql(u32, …)` and
>    `ops/route/topk.zig` are not the bug — which the implementer's probe confirms from our side
>    (our gate's logits put 130 above 309 by 0.0112; the dump puts 309 above 130 by an ln-ratio of
>    0.0181). I then checked the layer's composition line by line against the graph that produced the
>    capture, `/home/erik/Documents/gits/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp`: the
>    loop is mix(hc_attn) → mixer → combine → mix(hc_ffn) → FFN → combine, `inject` is projected from
>    the *normed* wide residual, the mix's low rank goes through `silu(x/hc)` before the up
>    projection, the mean is `mean_s(xn_s * sigmoid(gate_s))`, and combine is
>    `residual + block_out * 2*sigmoid(inject/hc)`. `src/model/layer.zig step` and `mix` match all of
>    it, and every one of those ops is a goldens-pinned M2 op. So the ~1 % relative difference at
>    block 0 (`layer 0 max_abs 1.3507455587387085e-3 rel_l2 1.0235526084745088e-2`, against a capture
>    residual of rms `0.013933`) sits in the ops' arithmetic (T-100/T-101 territory, e.g. the
>    dequantize-then-matvec route against ggml's per-block-scaled quantized dot — a hypothesis, not
>    something I measured), not in anything this task wrote. `plan.md:156-157` (§6 step 7) orders
>    "fix the arithmetic before reporting"; whether that arithmetic is inside T-102's scope is a
>    human decision, not a round-4 one.
> 3. Items 3 and 4 **are** met: layers 1 and 2 report (`4.42e-1`, `3.69e-1`) and are pasted; the
>    synthetic two-stream whole-layer unit test exists and bites (my plant below killed it).
> 
> ## Questions for the humans
> 
> Please answer under `## Answer` (this file becomes `factory/questions/T-102.md`):
> 
> 1. Is `task.md:18-19` met by the same **set** of ten ids, or must the list match position for
>    position? If the latter, block 0's arithmetic has to move by ≥ 0.029353 in gate-logit space
>    (0.011204 + 0.018149), which means a drift-attribution task over T-100/T-101's ops before T-102
>    can pass — do you want that task, or does T-102 pass on set-equality with the route line pinned
>    as `differ`?
> 2. What tolerance do you fix for `layer 0/1/2`'s `max_abs`/`rel_l2`, from these measured numbers:
>    layer 0 `1.3507455587387085e-3 / 1.0235526084745088e-2`, layer 1 `2.4715515226125717e-1 /
>    4.4245398798302865e-1`, layer 2 `2.467614896595478e-1 / 3.694771612947334e-1`, with `input
>    max_abs 0e0 rel_l2 0e0` (the embedding matches exactly) and `layer 3`/`logits` `missing`? Layer
>    1 and 2's size is expected — plan.md:18-20 says the PLE injection at layer 1 is not built
>    (T-103) — so layer 0's 1.02e-2 is the only number that decides item 1.
> 3. Is a `rel_l2` of ~1e-2 at the first layer acceptable for this runtime's arithmetic route
>    (dequantized f32 weights, matvec summation), or must the product match ggml's quantized-dot
>    arithmetic bit-for-bit? That answer decides whether question 1's drift task exists at all.
> 
> ## Carry into the guidance round (code; not the reason for this verdict)
> 
> 1. `src/cli/forward.zig:444` — `assert(expected.len > 0)` in `read_route` turns a config a file may
>    state into a panic. `config_rules.zig:162` refuses `expert_used_count` only *above*
>    `expert_count`, and this file's own test at `src/cli/forward.zig:1575` says "`validate` refuses
>    `expert_used_count` only above `expert_count`, so a model may keep none". Measured: in a copy,
>    with the image fixture's `qwen4exp.expert_used_count` set to 0 at `src/cli/forward.zig:1965`,
>    `zig build test` printed `29/31 steps succeeded (1 failed); 489/496 tests passed (7 crashed)`,
>    with `thread … panic: reached unreachable code` at
>    `src/cli/forward.zig:444:11: in read_route`, reached from `block_checkpoint:521`. The base
>    handled that model (it printed `ffn N route  x 0`). Fix in the caller, not by deleting the
>    assert: in `block_checkpoint`, when `blocks.ffn_shape.used == 0`, skip the routing read and give
>    the empty route its verdict directly — `assert_density` reads exactly `2` against a `>= 2` floor
>    this round, so removing an assert fails a gate that is otherwise green. A walk-level test with
>    `expert_used_count = 0` belongs with the fix: the existing zero-expert case pins only
>    `print_route`.
> 2. `tests/equivalent_mutants.jsonl`, the second claim's reason says "`walk_run` registers this
>    `errdefer`"; the function is `walk_runs` (`src/cli/forward.zig:380`). The claim itself holds;
>    rename the function in the reason.
> 
> ## What I measured (this session)
> 
> Copy of `src tests build.zig build.zig.zon` under `$TMPDIR/evaluator-T-102-20261201T152717Z-3/`,
> one plant per bash call, one shared warm `ZIG_LOCAL_CACHE_DIR=$TMPDIR/zcache`. Clean copy: `31/31
> steps succeeded; 816/816 tests passed` (the walked test binary alone holds 496 tests).
> 
> - `ops_compare.compare(captured, wide)` → `compare(wide, captured)` (`forward.zig:521`) — **killed**
>   (`495/496 tests passed (1 failed)`, "two recurrent blocks walk…"). Round-2 item 4 is genuinely
>   fixed: block 1's pinned `layer 1 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1`
>   names which operand `rel_l2` divides by.
> - delete the negative-id refusal at `src/model/reference.zig:157` — **killed**, 2 tests, including
>   the new CLI-level "a routing id the capture stores as negative stops the command, naming the
>   file". Round-2 item 3's coverage gap is closed at the report level, not just the reader's.
> - `std.mem.readInt(i32, …, .little)` → `.big` (`reference.zig:157`) — **killed**, 5 tests.
> - delete `try ops_hyper.combine(wide, wide, blocks.mixer.out, …)` (`src/model/layer.zig:220`) —
>   **killed**, 2 tests, including "one whole layer runs mix, mixer, combine, mix, feed forward,
>   combine". The `assert(combined == 2)` tripwire does not catch this one (the counter is untouched);
>   the whole-layer test does.
> - image fixture `expert_used_count` 2 → 0 — 7 crashes, panic at `forward.zig:444`: item 1 above.
> - Real run reproduced byte-for-byte: `input max_abs 0e0 rel_l2 0e0`; `ffn 0 route
>   71x215x32x286x130x309x342x160x46x226 x 10 differ`; `layer 0 … 1.0235526084745088e-2`;
>   `layer 1 … 4.4245398798302865e-1`; `layer 2 … 3.694771612947334e-1`; `layer 3 missing`;
>   `logits missing`. The implementer's pasted numbers are real.
> - Capture checked independently: `ffn_moe_topk-0.bin` = `71 215 32 286 309 130 342 160 46 226`,
>   `ffn_moe_weights-0.bin` strictly descending (positions 4/5 = 309 at 0.015031, 130 at 0.014761);
>   `hc_init.bin` rms `0.003194`, `l_last-0.bin` rms `0.013933`/max_abs `0.21711`.
> - Equivalence claims: both **accepted**. `Buffers.from_slice` (`layer.zig:106-115`) has error set
>   `{NoMemory, BufferLengthMismatch}`; `NoMemory` needs `memory.len == 0`, which `shape`'s
>   `total > row_elements` rules out, and `BufferLengthMismatch` needs a length other than the one
>   just allocated — so `errdefer gpa.free(expected)` has no reachable error path. In `walk_runs`,
>   four asserts and a struct literal follow `errdefer layer.deinit(gpa)`: no `try`, so it never
>   runs.
> - Deviations audited against the plan by grep: the report carries **one** deviation, citing
>   `plan.md:21-23`; that quote is real, at `plan.md:22-23`. No phantom anchor. The `BadRoutingId`
>   behaviour it declares is covered at the CLI now.
> - Mutation gate was not vacuous: 82 generated, 63 planted, 61 killed, 19 rejected by the build, 2
>   claimed, 0 survivors — and my four hand plants land in the killed bucket too.
> 
> ## Nits (non-blocking)
> 
> - None
> 
> ## Notes
> 
> - The round-2 feedback told the implementer to "file `factory/questions/T-102.md`". That path is
>   outside the implementer's allowed writes (`factory/agents/implementer.md:9`: `src/`, `tests/`,
>   `bench/`, `build.zig`, `build.zig.zon`, report), so the instruction was not followable; the
>   implementer correctly put the question in its report instead. The orchestrator's own mechanism
>   (`iterate.sh:1220`) turns an evaluation with `NEEDS_GUIDANCE` into that question file, which is
>   where the question belongs.
> - `assert_density` prints `2` this round against a `>= 2` floor (round 2 printed
>   `2.014423076923077`; the analyzer's numerator is the asserts of functions of at least
>   `density_lines_min` lines, over `density_functions`, which reads 446). The margin is gone, so any
>   further assert removal in these files fails a gate that is otherwise green — which is why the item
>   above keeps the assert and guards in the caller.
> - `layer.zig:227`'s comment on `assert(combined == 2)` says "both mixes and both combines ran, in
>   that order". The counter counts combines only: it cannot see a mix, and it cannot see order (my
>   plant deleting a `combine` call left the counter at 2 and was caught only by the test). The
>   assert still earns its keep as a tripwire on `combined += 1`, so this is wording, recorded here
>   rather than queued.
> - `comment_ratio` 0.302 of a 0.315 cap, `fn_lines_max` 65 of 70, `line_length_max` 100 — the new
>   file sits inside every cap without gaming them; no test asserts nothing, and the route tests pin
>   whole report texts, not restated guards.

#### Answer


**Start from the reviewed code.** Round 3's tree on `factory/T-102-20261201T152717Z` is good
(the evaluator said so, and 0 mutants survive). Do not rebuild it: as your first step, apply it
to your worktree with `git diff e9eaa8d 7c0f818 -- src tests build.zig build.zig.zon | git apply`,
and check that `zig build test` passes. Then make only the changes below. Do not restructure
`src/cli/forward.zig` in this task: T-133 splits it next.

1. **Routing: compare the ids as a set.** The item passes when the ten ids our router picks are
   the same set as `ffn_moe_topk-0.bin`'s. Order alone is not a defect at this stage (see 3). The
   route line keeps its shape and its verdict word says which case holds: `match` (same ids, same
   order), `reordered` (same set, other order) or `differ` (another set). Only `differ` fails.
   Pin the three cases in tests.
2. **Tolerance for this task:** layer 0's checkpoint passes at `rel_l2 <= 2e-2` and
   `max_abs <= 5e-3` (measured: 1.02e-2 and 1.35e-3). Layers 1 and 2 are reported, not judged:
   PLE is still missing (T-103). The humans have written these numbers into
   `fitness/holistic/m3/README.md`, under "Tolerance".
3. **Not bit for bit, for now. We think we know the cause, and it is not this task's.**
   `src/ops/matvec.zig` dequantizes each weight row and dots it with `x` exactly, in f64. ggml's
   `vec_dot` for every quantized type first quantizes `x` to Q8_K (IQ3_S, IQ3_XXS, IQ2_S, IQ4_XS
   and the K-quants) or Q8_0 (Q8_0, Q2_0, IQ4_NL), and dots in integers (`ggml-cpu.c`, the
   `vec_dot_type` of each type's traits). That rounding alone plausibly explains ~1 % per layer
   and the 130/309 swap. T-134 ports that arithmetic. After it, the tolerance tightens and the
   route must be `match`. T-102 does no drift work.
4. **The evaluator's two carry items are part of this task:** in `block_checkpoint`, a block whose
   `ffn_shape.used == 0` skips the routing read and gets its empty-route verdict directly (keep the
   assert in `read_route`), with a walk-level test at `expert_used_count = 0`; and the
   equivalent-mutant reason names `walk_runs`, not `walk_run`.
5. **Run `app forward --check` on the real model yourself** and paste its output in your report.

