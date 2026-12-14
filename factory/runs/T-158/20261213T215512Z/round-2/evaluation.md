VERDICT: APPROVE

Reviewed `git diff e16780be82090da8624071fffd1bbc615dd8c392 -- src tests bench build.zig build.zig.zon`
in a copy of `src tests build.zig build.zig.zon docs` under `$TMPDIR/t158eval` (Zig 0.17.1). All
measurements below ran in this session, in the copy, never in the worktree.

## 1. Plan conformance

Steps 1-7 of plan §6 are done. Step 6's after state is reproducible: I re-ran the capture probe over
the shipped ops against the M3 node files, and every §2 case is bit-exact:

```
silu   0005->0006: differing 0 of 10240, max_abs 0e0      silu   0060->0061: differing 0 of 10240
swiglu 0042/0043->0044: differing 0 of 640                swiglu 0096/0097->0098: differing 0 of 640
swiglu 0035/0036->0037: differing 0 of 6400               swiglu 0090/0091->0092: differing 0 of 6400
soft_max 0029->0030: differing 0 of 512, max_abs 0e0      soft_max 0084->0085: differing 0 of 512
```

Task step 3 ("keep the scalar `expf` where the graph calls `expf`") is verified from the capture, not
assumed: over the recorded `0015-beta-0 -> 0016-beta_sigmoid-0`, `1/(1+expf(-x))` gives 0 of 48
differing while `1/(1+vec_expf(-x))` gives 3 of 48, and `ggml_vec_sigmoid_f32` (vec.h:936) and
`ggml_vec_exp_f32` (vec.h:956) are scalar `expf` loops. So the scalar/vector split is right in both
directions. `src/ops/attention.zig:99` keeps `@exp` per §9.

Round 1's two failing gates are fixed: `line_length_max 100` (was 103), `symbols_bad 0` and
`citations_bad 0`. I checked the 17 round-2 `src/model`/`src/cli`/`tests/golden/ple_rows_test.zig`
hunks: every one is a backtick removal or one reworded sentence, no token of code (full list in the
`git show 075757c` hunk filter). The reworded `src/model/delta_net.zig` claim "the reference asserts
its head key and value lengths match" is true: `GGML_ASSERT(hparams.n_embd_head_v() ==
hparams.n_embd_head_k())`, qwen4exp.cpp:456.

Deviation audit - all three items in `## Deviations from the plan` grepped:

- Item 1 (reference root has no llama.cpp): substance true, `ls
  /home/erik/Documents/gits/Strata/third_party` -> No such file; the names live in
  `/home/erik/Documents/dev/llm-benchmarks/llama.cpp` (qwen4exp.cpp:456 etc.). Its citation
  `AGENTS.md:66` is wrong: that line is the scratch-probe sentence; the ggml path is the "Reference
  implementations" bullet. Report-only, no code effect.
- Item 2 (the `plan §8` sentence): true that the plan dictated it - `git show b934041:src/ops/exp.zig`
  line 193 reads `/// §8 compares this function against it over all 2^32 inputs.` and plan §8 is
  "Fitness risks", which promises no sweep.
- Item 3 (boundary pinned at |n| = 126 rather than the limit constant): accepted; my own plant of the
  guard `>` -> `>=` at `src/ops/exp.zig:171` dies on the new pins, and no `limit` mutant for that
  constant is generated.

Nothing else was added beyond the plan except one inherited item, recorded below: the `tests/golden/`
ulp tightening (`router_ulp_max 2 -> 0`, `model_moved_slots`/`crafted_moved_slots -> 0`,
`swiglu` worst-ulp -> 0) landed in round 1 (commit `b934041`), and plan §9 lists that tightening as
out of scope. It is a strengthening - it is what makes the group-half mutant die - so I am not
treating it as a defect, but the approved record should not read it as plan-conformant.

## 2. Correctness

`vec_expf` reproduces the reference's SSE2 path. I extracted `ggml_v_expf` from
`Strata/source/engine/third_party/strata-ggml/ggml/src/ggml-cpu/vec.h` into C, built it with
`-O2 -msse2 -mfpmath=sse -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off`, and
compared it with the shipped Zig function:

- over 4 307 891 sampled f32 bit patterns (stride 997) in Debug: C hash `c4c3389607b5cd09`,
  Zig hash `c4c3389607b5cd09`, `nanish 0`, and 368 of the sampled inputs have |n| exactly 192;
- the same in ReleaseSafe: identical;
- all 18 rows of the pin table (`src/ops/exp.zig:275-293`): the C build returns the same bits as the
  Zig call and as the pinned `y` for every row, 18/18, so the table's "Each pair is the SSE2 reference
  build's `ggml_v_expf`" claim is true, and its "two inputs whose `n` is -126" claim is true
  (`c2aeac7e n -126`, `c2af3f64 n -126`).

Arithmetic traced by hand at `0xC2AF_9D27` (-87.80694): `n = -127`, `|n| > 126` so the wide path is
taken, `sign = 0x8200_0000`, `s1 = 2^-126`, `s2 = 2^-1`, and `(s2*series + s2)*s1` returns
`0x004F_F804`, matching the reference. The `!wide` fall-through at 87.3365 (`|n| = 126`) returns the
denormal `0x007F_FFE6`; at 87.5 (`0x42AF_0000`) the same path overflows to `0x7F80_0000`, which is
what the round-2 comment now says (the round-1 comment blaming `s1*s1` for that `inf` was false).
The two guards at `:171` and `:179` are the reference's `_mm_cmpgt_ps` forms, and `assert(e &
0x7F_FFFF == 0)` pins the exponent-bit trick rather than restating an assignment. No unbounded loop,
no reachable overflow: `e +% vec_one_bits` is only reached after `z` is finite-or-inf and `:179`
bounds |n| at or below 192 for everything that falls through.

Tests assert real behaviour: 936/936 pass in the copy (`31/31 steps`), and the pins are load-bearing -
`vec_expf` is referenced by `hyper.zig` and `router.zig`, so it is compiled and analyzed (plants that
change its semantics fail the suite, see §4).

## 3. Mutation - the three claims this change adds

All three are equivalent; I planted each variant myself rather than reading the reason.

- `src/ops/exp.zig:176` `n <= 0.0` -> `n < 0.0`: reachability alone closes it - `if (!wide) return`
  runs first, so any input reaching `:176` has |n| at least 127, never 0.0. Measured too: the C
  reference compiled with `n < 0.0` differs from the written form at 0 of 4 307 891 inputs.
- `src/ops/exp.zig:179` `>` -> `>=`: `-DHUGE_GE` in the C reference gave the same hash over the same
  sweep, and 368 of those inputs are exactly |n| = 192, the only magnitude in question.
- `src/ops/exp.zig:162` `@setFloatMode(.strict);` deleted: the Zig `vec_expf` kept the hash
  `c4c3389607b5cd09`, bit-identical to the C reference, in Debug and ReleaseSafe. (Its reason names
  `expf` where `:162` sits in `vec_expf`; the claim matches on the mutant text, so this is prose only.)

The two boundary claims quote the reworded comments of `:176` and `:179` verbatim, so they still match
the source.

## 4. Plants of my own (what the operators cannot reach)

One scratch copy, one cache dir, one plant per call; `zig build test --summary all` after each.

```
silu: vec_expf(0.0 - x) -> @exp(-x)              exit 1  929/936 passed   KILLED
swiglu: gate/up arguments swapped                exit 1  924/936 passed   KILLED
router group: vec_expf -> expf                   exit 1  935/936 passed   KILLED
router tail:  expf -> @exp                       exit 1  935/936 passed   KILLED
exp range reduction: ln2 high/low swapped        exit 1  931/936 passed   KILLED
exp :171 guard > -> >=                           exit 1  935/936 passed   KILLED
exp :179 guard > -> >=                           exit 0  936/936 passed   equivalent (§3)
exp :182 (s2*series + s2)*s1 with s1 and s2
     exchanged                                    exit 0  936/936 passed   NOT equivalent - nit 1
exp :297 sign-bit assert loop deleted             exit 0  936/936 passed   redundant - nit 2
hyper silu: 0.0 - x -> -x                         exit 0  936/936 passed   equivalent
```

9 planted, 6 killed, 3 survivors (two equivalent, one a real gap). The last line is equivalent and
needs nothing: `0.0 - x` and `-x` are the same f32 except at `x = ±0`, and `vec_expf` returns
`0x3F80_0000` for both zeros, so no input separates them at `silu`. That also refutes plan §7's claim
that "the pair that tells `0.0 - x` from `-x` apart is a `+0.0` input": the `+0.0` row
(`src/ops/hyper.zig:275`) passes under both spellings.

## 5. TigerStyle and gaming

`fn_lines_max 65`, nesting and lengths fine, `line_length_max 100`. The new constants
(`vec_round_bias`, `vec_scale_bits`, `vec_wide_limit`, ...) each carry a units doc comment, so the
plan's suggested names are not needed. No vacuous new assert apart from nit 2: the pin loop asserts
full 32-bit equality against an independent source, and `router_test.zig:777-789` still pins the
bound itself (1 step is refused at `router_ulp_max = 0`), so the tightened comparison cannot be
silently relaxed. `src/ops/swiglu.zig:67-77` and `src/ops/hyper.zig:269-280` do quote capture bytes:
`0xbe44_862e`/`0x3d62_0009`/`0xbb9c_e58b` are element 0 of `0042-ffn_gate-0`,
`0043-ffn_up-0`, `0044-ffn_swiglu-0`, and the second row is element 0 of 0096/0097/0098; the two
`hyper` pairs are element 0 of 0005/0006 and 0060/0061. Plan §7 asked for `0090/0091 -> 0092` and a
7-element router fixture; what shipped is 0042/0096 and a 5-element fixture, and both mutants for the
two softmax halves die on it, so the smaller fixture costs nothing. Comments are few and mostly true;
the false ones are in nits 2-4.

## Nits (non-blocking)

- `src/ops/exp.zig:282` - the wide branch's factor order is unpinned. Hand-planting
  `(s2 * series + s2) * s1` -> `(s1 * series + s1) * s2` at `:182` leaves `936/936 tests passed`,
  and it is not equivalent: in the C build of `vec.h`'s `ggml_v_expf`, exchanging `s1` and `s2`
  differs at 3 464 inputs in `[-89, -87]` alone (sweep of 262 145), first at `0xC2AF_9D27` where the
  reference gives `0x004F_F804` and the exchange gives `0x004F_F805`; the shipped Zig answers
  `0x004F_F804` at that input (measured). Add one pin row, `.{ .x = 0xC2AF_9D27, .y = 0x004F_F804,
  .why = "-87.80694, n of -127, the wide path" }`, so the multiply order the reference writes is
  pinned by a bit pattern and not only by the sweep.
- `src/ops/exp.zig:295-297` - the comment "exp is never negative, so a scale whose sign bit leaked is
  caught here and not by the pairs above alone" is false: deleting the whole `for (pinned) ... assert(
  ... & 0x8000_0000 == 0)` loop leaves `936/936 tests passed`, because `:294` already asserts the full
  32 bits of every one of the same 18 inputs. Either delete the loop and its comment, or keep it and
  drop the "not by the pairs above alone" clause. If the loop goes, re-measure `assert_density`
  (2.007017543859649 against the floor 2); delete no other assert.
- `tests/golden/router_test.zig:695` - the test name says "within 2 ulps of its weights" while the
  bound it enforces is `router_ulp_max: u32 = 0` at `:579`, and `:717` asserts `router_ulp_max ==
  worst_of_both`. Rename the block to say what it now proves (the ids ggml chose, and its weights to
  the last bit); keep every assert and the bound-pinning rows at `:777-789`.
- `tests/golden/moe_route_test.zig:1-5` and `:26-27` - the header says `moe_route_hc_init_0.bin` holds
  "the weights it gives them" and the literals "are the numbers the `ffn 0 route` line of `app
  forward --check` prints". They disagree now: the file's slot 9 (`0x3DCB_3C49` =
  `0.09923607856035233`) is 2 ulps below the literal at `:32` (`0x3DCB_3C4B` = `0.09923609346151352`),
  which is the `soft_max` change; the test never reads that section as data, it only checksums it at
  `:82`. Reword the two comments to say what the file supplies to the test (the 512 logits and the ten
  ids, plus a checksum over the weights section), so no claim in the file is falsified by the ten
  literals at `:28-33`.

## Notes (retro-facing, no action asked of an implementer)

- Three gates were **vacuous this round** and must not be read as evidence: `round-2/fitness.md:28-39`
  reports `inspect_real_ok`, `forward_ok`, `forward_layers`, `forward_rel_l2_layer0`,
  `forward_routes_matched` and `golden_regen_ok` with value `-` (unmeasured: the model shards under
  `/home/erik/Documents/gits/Strata-data/models/IQ3_S/` do not exist in this session, and
  `Strata/third_party/llama.cpp` is gone). They pass because a null passes. So the task's acceptance
  clause "every compared node of block 0 equals the capture bit for bit ... paste the node lines of
  blocks 0 and 1 before and after" was not met by a run this round; §1's eight capture-op lines are
  the substitute evidence, and they are stronger than the forward summary at op level.
- `round-2/implementer.md:126-136` reports those same rows as values (`golden_regen_ok 1`,
  `inspect_real_ok, forward_ok, forward_layers 1, 1, 36`). Those are the *previous* column of
  `round-2/fitness.md`; this round's value is `-`. The report should have said `not run`. It cannot be
  fixed by a nits task (a later implementer may not write another round's report), so it is recorded
  here only.
- The mutation gate was **not** vacuous: `### Mutation: 91 of 94 mutants killed`, 8 did not compile,
  3 claimed equivalent (§3, all three upheld by my own plants). The implementer's own run covered only
  10 of 102 candidates; the fitness run finished the pass, so its `Concerns` bullet about offsets 10-102
  is answered by `round-2/fitness.md`.
- The `symbols-never-grow` fix is backtick removal, not added reference sources. It is honest (the
  names are real in the llama.cpp checkout the gate does not read), but until a human restores
  `Strata/third_party/llama.cpp` or re-points the gate's root, this tree cannot cite any llama.cpp
  symbol in backticks. That is a human decision about the gate and the AGENTS.md path, not a code
  change; `AGENTS.md`'s "Reference implementations" bullet names a directory that does not exist in
  this environment.
- `tests/golden/router_test.zig:605`'s `assert(apart <= router_ulp_max)` with the bound at 0 makes the
  `differing_weights` / `moved_slots` / `worst_ulp` accumulation in `add_weight` unreachable except at
  zero, so `model_moved_slots` and `crafted_moved_slots` (both 0) can no longer fail independently of
  that assert. Not over-permissive - it can only be stricter - just no longer an independent check; I
  am not asking for the machinery to be deleted, since the ulp-bound rows at `:777-789` keep the bound
  itself pinned.
- `assert_density` sits at 2.007017 against a floor of 2. Any assert removed elsewhere in the tree
  tips it; nit 2 names the re-measurement.
