VERDICT: APPROVE

Base `9af7d5f766b648af9f487767feee69b1998bff31`; the tree under evaluation is the working tree
(the seven `src/ops/` files and `tests/equivalent_mutants.jsonl` are modified but uncommitted at
`07eb26a`, which is how the round ships).

## Acceptance, re-measured in this session

| file | `path:N` citations base -> now | comment-only lines base -> now | code diff after comment strip |
|---|---|---|---|
| `src/ops/attention.zig` | 17 -> 0 | 121 -> 61 | empty |
| `src/ops/conv1d.zig` | 8 -> 0 | 80 -> 41 | empty |
| `src/ops/delta_net.zig` | 9 -> 0 | 104 -> 55 | empty |
| `src/ops/delta_net_gates.zig` | 12 -> 0 | 86 -> 40 | empty |
| `src/ops/hyper.zig` | 9 -> 0 | 166 -> 69 | empty |
| `src/ops/l2_norm.zig` | 19 -> 0 | 86 -> 38 | empty |
| `src/ops/norm_gated.zig` | 21 -> 0 | 92 -> 48 | empty |
| total | 95 -> 0 | 735 -> 352 (floor 367) | 0 lines |

`diff <(git show $B:$p | sed -E 's#[[:space:]]*//.*##' | grep .) <(sed -E 's#[[:space:]]*//.*##' $p |
grep .)` is empty for all seven: not one byte of code, and no test body, moved. `grep -nE ':[0-9]{2,}'`
over the seven files prints nothing, so no bare `:NNN` survived either. `git diff --stat` touches only
the seven files and `tests/equivalent_mutants.jsonl` (a 24 -> 25 line append, never a rewrite).

## Plan conformance

Applied files vs Appendices A–G: `norm_gated` and `hyper` verbatim; five files differ in six places,
exactly the implementer's Deviation 2, and each is the same family the task is about — a `:NNN` left in
a fence (`attention.zig:93` `// scale, then the mask: :5647, :5655`; ten in `delta_net.zig`), or a
fence comment that is false. I grepped every Deviation against `plan.md`:

1. `plan.md:37` reads `121 -> SEEATTN` and `plan.md:41` `166 -> SEEHYP` — unfilled placeholders, so
   §3 cannot be met as written. `plan.md:176-177` (§7.3 item 3) caps "at most 52, 38, 48, 36, 70, 38,
   38 … total at most 320", which contradicts §3 for `delta_net` (55 vs 48), `delta_net_gates` (40 vs
   36) and `norm_gated` (48 vs 38), and is unreachable from the plan's own fences: copying A–G verbatim
   yields 61, 41, 55, 40, 69, 38, 48 = 352. The deviation is real and the choice (ship the fences, meet
   the task's "at least half") is right; the 32-line gap is a plan defect, recorded under Notes.
2. The three fact corrections are each correct, and each fixes a claim the fence had wrong:
   `build_conv_state_at` (`qwen4exp.cpp:1131`) lays out the window and `ggml_ssm_conv` is a separate
   node at `qwen4exp.cpp:920`, so "wraps around ggml_ssm_conv" was false; the softplus guard is
   `x > softplus_linear_min`, so 20.0 takes the logarithm branch, which the two asserts already record;
   `l2_norm` divides epsilon by the row length (`src/ops/l2_norm.zig:27` `mean + epsilon / n`), so the
   old "ulp of any mean" comparison was between the wrong pair.

Nothing was added beyond the plan: no new test, no new declaration, no other file.

## Comment truth (the part the gates cannot check)

I checked the load-bearing claims against the reference checkout and, where a claim is a number, by
measuring it. All hold: `op_sigmoid` `1.f/(1.f + expf(-x))` (unary-ops.cpp:33) and `ggml_vec_sigmoid_f32`
(vec.h:934); `op_softplus` `(x > 20.0f) ? x : logf(1.0f + expf(x))` (unary-ops.cpp:80-82);
`ggml_silu_f32` `x/(1.0f + expf(-x))` (vec.h:1046-1047); `ggml_vec_sum_f32` accumulates in `ggml_float`,
`typedef double ggml_float` (vec.h:15, :1495-1505); `ggml_compute_forward_soft_max_f32` scales before
adding the mask; `// -A_log.exp() * softplus` is verbatim at qwen4exp.cpp:899 with `ssm_a` as the second
operand of `ggml_mul`; `kq_scale = 1.0f / sqrtf(float(n_embd_head))` at qwen4exp.cpp:838 (0.0625 for 256);
the README quotes are literal ("value head h of the file reads key head h mod 2", README:289; the 3984
of README:438; 24/2/256 and "head 0..11 -> kv 0, head 12..23 -> kv 1, group sizes 12 and 12", README:403;
4 streams of 2560 and the `320`-value down projection).

Measured, not traced: `softplus_linear_min`'s doc says log(1+exp(x)) is indistinguishable from x at and
above 20 and that `exp` overflows near 88.7 — over 685 608 f32 samples in [20, 88) at step 1e-4,
`@log(1.0 + @exp(x)) != x` for **0** of them, `@exp(88.0)` = 1.65e+38 finite and `@exp(89.0)` = inf.
`delta_net.zig:13-15` claims the f64 `exp` route matters over the gates the generator draws:
`tests/golden/gen/gdn_step.c:147` draws `g = -((rng_u64() & 0x3ff) / 256.0f)`, exactly 1024 values, and
over all 1024 `@exp(f32)` differs from glibc `expf` on **102** while `@floatCast(@exp(@as(f64, g)))`
differs from `expf` on **0**. The sentence is true, and it is the kind of claim this task usually deletes.
`fitness/symbols.sh` prints `bad 2`, both outside `src/ops/` (`src/cli/inspect.zig:134 dual_hidden_size`,
`src/model/testing.zig:248 ple_n_head`); every function named in the new comments exists in Strata.

## Mutants and plants

`fitness.md`: "52 of 53 mutants killed … 13 did not compile", `mutants_planted 53`, none survived —
not the vacuous row §8 predicted, because the fences changed lines whose neighbouring code is live.
The one equivalence claim added this round (`delta_net_gates.zig:57`, `>` -> `>=`) holds: the two
comparisons differ only at `x == 20.0`, and my own sweep above shows `@log(1.0 + @exp(20.0)) == 20.0`,
so both arms return the same f32; no input separates them.

For what the operators cannot plant I ran one plant in a copy of `src tests build.zig build.zig.zon`
under `$TMPDIR`: replacing `@floatCast(@exp(@as(f64, g[head])))` with `@exp(g[head])` in
`src/ops/delta_net.zig:68` moved `tests/golden/gdn_step_test.zig:649` from "expected 0" to "found 100"
differing bits, so the f64 route is pinned wherever that test is green. In my copies that test is red at
the base too (case 0 645 of 99072 elements differ, worst 8 ulps; case 1 20918 of 99072, worst 4096), and
red identically at `9af7d5f` and at HEAD — the sweep neither caused nor hid it.

## Nits (non-blocking)

- `src/ops/attention.zig:35-36`: the public doc says the op is "bit for bit the reference's", which the
  same comment block contradicts four lines earlier ("a plain-f32 version of it sits up to 3984 ulps
  from ggml's bytes") and which the tree's own golden comparison measures false: `zig build test` prints
  "dense attention op case 0: 5910 of 6144 values exact, worst 3 ulps", "case 1: 3653 of 6144 … worst
  3760 ulps", "case 2: 4115 of 6144 … worst 3985 ulps" for `tests/golden/dense_attn_test.zig:821`, whose
  `attention` is `@import("ops").attention` — this op. The phrase is inherited from `9af7d5f` unchanged,
  so it is the one false claim the sweep did not reach. Replace it with what is true and checkable: the
  op takes the reference's expressions and order (dot in element order, scale then mask, row maximum,
  `ggml_float` sum, `ggml_vec_mad_f32`, sigmoid last), not ggml's bits.

## Notes

- The 352-vs-320 gap is a plan defect, not an implementation one: `plan.md:37`/`:41` carry literal
  `SEEATTN`/`SEEHYP` placeholders and §7.3's per-file caps contradict both §3 and the plan's own
  Appendices, which produce 352 verbatim. The ratchet the manifest wants (`comment_ratio` 0.363 vs the
  0.372 base) moved anyway.
- `tests: 538` and `test_ok 1` carry no information about the gdn_step golden comparison: in a writable
  scratch copy of HEAD, `zig build test` exits 1 with `gdn_step_test.zig:649` failing (worst 8 ulps on
  case 0, 4096 on case 1), and identically in a copy of `9af7d5f` — and a first full run of the same
  copy can exit 0 with 11 `failed command:` lines. Compare a copy at HEAD against a copy at the base;
  never read a copy's failure count against zero.
- Claims I judged and kept as they are: `delta_net_gates.zig:13` "Naming it keeps the guard and the test
  that crosses it on the same number" (the test crosses at 19/20 and 88/89, and 20 is the named
  constant); `hyper.zig:9-13` "only the two activations differ from the recorded bytes" (the only two
  `@exp` uses are `sigmoid` in `gate_and_mean`/`combine` and `silu` in `low_rank_activation`).
- Hand-traced rather than planted: `conv1d`'s "1e8 has an ulp of 8 there … stops at 100000024" against
  its `100000032` f64 pin (three sequential +10 each losing 2 of 8, one narrowing losing 2 upward), and
  `l2_norm`'s epsilon-placement pins (row of ones: `eps/n = 0.25` gives the two scales `1/sqrt(5)`;
  undivided `0.3535534`; `eps*n` gives `0.2236068`). Both self-consistent with their asserts.
