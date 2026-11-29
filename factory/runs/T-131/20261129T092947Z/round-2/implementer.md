# T-131 round 2 — implementer

## Summary

Round 1's code stands; round 2 closes the four feedback items. `src/ops/exp.zig` is now shown
bit-for-bit equal to this host's `libm` `expf` over **every one of the 2^32 `f32` inputs**, with
the binding to `libm` proved in the running process; the three files that were never pinned are;
the three polynomial coefficients are pinned by bit pattern at comptime; and the table comment
states the formula it actually implements.

**The exhaustive sweep, against `libm` bound at run time.** A scratch program in
`$TMPDIR/t131sweep` (never in the tree) resolves the reference through `dlopen`/`dlsym` and prints
where the symbol came from, so it cannot be compiler-rt's `exp.expf` — the failure mode the
feedback names. It compares `src/ops/exp.zig`'s `expf` (a copy of the worktree file, taken again
after the last edit) with the resolved function over all `0x1_0000_0000` bit patterns of `f32`,
counts the loop, and folds both results into a checksum:

```
$ cd "$TMPDIR/t131sweep" && zig build-exe sweep.zig -OReleaseFast -lc -femit-bin=sweep && time ./sweep
reference expf from /usr/lib/libm.so.6
differing inputs = 0 of 4294967296; iterations = 4294967296; checksum = 42d09e2403a7582d

real	0m1.826s
user	0m23.401s
sys	0m0.004s
```

```
$ zig build-exe sweep.zig -lc -femit-bin=sweep_debug && time ./sweep_debug   # asserts live
reference expf from /usr/lib/libm.so.6
differing inputs = 0 of 4294967296; iterations = 4294967296; checksum = 42d09e2403a7582d

real	0m6.555s
user	1m28.687s
sys	0m0.008s
```

`differing inputs = 0`, `iterations = 4294967296`. The sweep is shown not vacuous by planting each
piece of the implementation in a copy and re-running it over the same `2^32` inputs:

```
plant: s/scaled_bits << 47/scaled_bits << 46/
differing inputs = 220102557 of 4294967296; iterations = 4294967296; checksum = 5f02d7230eb92793
plant: s/poly_linear, tail, 1.0/poly_linear, tail, 2.0/
differing inputs = 2239796897 of 4294967296; iterations = 4294967296; checksum = 5d34f18e36887cfa
plant: s/0x1.c6af84b912394p-20/0x1.c6af86b912394p-20/
BUILD_EXIT=1        # it no longer compiles; the comptime pin below catches it
```

**Pinned bit patterns: 29** — `grep -c '.x = 0x' src/ops/exp.zig` prints `29`, unchanged from
round 1; every row was re-verified in round 1 by the `libm` sweep of plan §6 step 4, and the file
itself is now swept again above.

## Files changed

Round 2 only (`git diff --numstat HEAD`, HEAD = `53f1b8f T-131: round 1 (REVISE)`):

```
20	4	src/ops/delta_net_gates.zig
5	1	src/ops/exp.zig
8	0	src/ops/norm_gated.zig
8	0	src/ops/ple_gate.zig
```

No file outside `src/` was touched; no test was deleted or weakened; `tests/equivalent_mutants.jsonl`
is unchanged (no new claim — no mutant survived).

- `src/ops/exp.zig` — three comptime bit-pattern pins for `poly_cubic`, `poly_quadratic`,
  `poly_linear` (feedback 3); the table's doc comment rewritten to the formula it holds
  (feedback 4).
- `src/ops/norm_gated.zig`, `src/ops/ple_gate.zig`, `src/ops/delta_net_gates.zig` — one new test
  each pinning the gate sigmoid's `expf` against a `libm` bit pattern, plus one more in
  `delta_net_gates.zig` for the softplus logarithm branch (feedback 2). `delta_net_gates.zig`'s
  header corrected (round 1's Notes item): it now says the logarithm branch's `expf` is
  `op_softplus`'s and the gate's is `ggml_vec_sigmoid_f32`'s.

## Deviations from the plan

1. Plan §6 step 3 (`plan.md:115-117`) dictates the sweep reference as `extern fn expf`:

   > `same 2^32 inputs against `extern fn expf` and prints its own count and the two counts must`
   > `agree at 0. Not run.`

   Round 1 ran exactly that and the feedback measured what it bound to
   (`call compiler_rt.exp.expf`). The reference is therefore resolved with
   `dlopen("/usr/lib/libm.so.6", RTLD_NOW)` + `dlsym(…, "expf")`, and the sweep prints
   `reference expf from /usr/lib/libm.so.6` from `dladdr` on the resolved pointer. That output
   line, pasted above, is the deviation's evidence.
2. The three coefficient bit-pattern asserts are feedback item 3, not plan §7 item 6, which asks
   only for (`plan.md:165`) "the descending order of the three polynomial coefficients". Both are
   present; the order assert is untouched.
3. The four new `src/ops/` tests are feedback item 2; plan §7 does not name them.

## Feedback addressed

**1 — the sweep was not exhaustive.** Ran as described above on the file that ships: `differing
inputs = 0 of 4294967296; iterations = 4294967296`, in `ReleaseFast` and in `Debug`, with
`reference expf from /usr/lib/libm.so.6` printed by `dladdr` and three plants that move the count
off zero. This closes the item's demand that the report show the count for all `2^32` inputs and
prove the `libm` binding.

**2 — three files not pinned.** `src/ops/norm_gated.zig`, `src/ops/ple_gate.zig` and
`src/ops/delta_net_gates.zig` each get a test whose expected pattern comes from a C program built
with `-lm` and run at load time (never from `ops.expf`), and the pin is shown to discriminate by
putting `@exp` back in a `$TMPDIR` copy of the tree:

```
$ gcc -O2 -o ref ref.c -lm && ldd ./ref | grep -i libm && ./ref
	libm.so.6 => /usr/lib/libm.so.6 (0x00007ff1c9a6f000)
sigmoid(37a8c017) -> 3f000054        # 1.f / (1.f + expf(-x)) of ggml_vec_sigmoid_f32
softplus(36d9ffe0) -> 3f317250       # logf(1.0f + expf(x)) of op_softplus
```

`sigmoid(0x37A8_C017) -> 0x3F00_0054` is pinned in all three files; `softplus(0x36D9_FFE0) ->
0x3F31_7250` in `delta_net_gates.zig`. Planting `@exp` at each call — the revert item 2 asks
about — fails the new test and nothing else:

```
=== ops/norm_gated.zig      (return 1.0 / (1.0 + @exp(-x));)
norm_gated.test.the gate's exponential is the reference's expf, not the compiler's...expected 1056964692, found 1056964693
5 passed; 0 skipped; 1 failed.        exit=1
=== ops/ple_gate.zig
ple_gate.test.the gate's exponential is the reference's expf, not the compiler's...expected 1056964692, found 1056964693
5 passed; 0 skipped; 1 failed.        exit=1
=== ops/delta_net_gates.zig
delta_net_gates.test.the beta gate's exponential is the reference's expf, not the compiler's...expected 1056964692, found 1056964693
12 passed; 0 skipped; 1 failed.       exit=1
=== ops/delta_net_gates.zig (@log(1.0 + @exp(x)); in the logarithm branch)
delta_net_gates.test.the softplus logarithm branch takes the reference's expf...expected 1060205136, found 1060205134
12 passed; 0 skipped; 1 failed.       exit=1
```

With nothing planted, the same four files pass: `All 11 tests passed`, `All 11 tests passed`,
`All 13 tests passed`, and `hyper.zig` `All 17 tests passed`. The softplus pin therefore also
shows, at that one input, that `@log` answers this host's `logf`; the comment still says the two
disagree on a fraction of inputs, which is why the pin is one input and not a range.

Round 1's pins for the other two switched sites still fail when reverted: `hyper.zig`'s
`silu`-vs-sigmoid test and `attention.zig`'s gate test are the ones that report the mismatch, so
the five scalar-`expf` sites named by the plan (`hyper`, `norm_gated`, `ple_gate`,
`delta_net_gates` twice, `attention`) are each pinned by a bit pattern of their own.

**3 — coefficients pinned only by order.** `src/ops/exp.zig:56-58` now assert each coefficient's
`u64` bit pattern (`0x3ebc_6af8_4b91_2394`, `0x3f2e_bfce_50fa_c4f3`,
`0x3f96_2e42_ff0c_52d6`), read from `ggml-cpu/vec.h`'s `GGML_exp_f32` as `expf`'s doc comment
states. Each pattern was computed in this session (`$TMPDIR/t131r2/bits.zig`) and each plant is a
compile failure:

```
=== 0x1.c6af84b912394p-20 -> 0x1.c6af86b912394p-20   error: reached unreachable code
=== 0x1.ebfce50fac4f3p-13 -> 0x1.ebfce6              error: reached unreachable code
=== 0x1.62e42ff0c52d6p-6  -> 0x1.62e42ef0c52d6p-6    error: reached unreachable code
```

```
exp.zig:56:11: note: called at comptime here
    assert(@as(u64, @bitCast(poly_cubic)) == 0x3ebc_6af8_4b91_2394);
```

**4 — table comment.** `src/ops/exp.zig:27-28` now reads "entry i holds
`bits(2^(i/32)) - (i << 47)`, so adding the scaled `k` shifted up by 47 to entry `k % 32` gives
the bits of `2^(k/32)`", which is the formula of `expf`'s doc comment and of the reference's
`exp2f_data.c`. Checked over all 32 entries of the shipped file:

```
entries 32
entries failing tab[i] + (i << 47) == bits(2**(i/32)): []
```

**Extra (round 1's Notes).** `src/ops/delta_net_gates.zig`'s header no longer attributes both
exponentials to `ggml_vec_sigmoid_f32`: the logarithm branch's is `op_softplus`'s, the gate's is
`ggml_vec_sigmoid_f32`'s.

### Every `@exp` in `src` with its verdict (`grep -rn '@exp' src` prints 17 lines)

Nine are calls, all left there because the recorded reference for that op is the SIMD
`ggml_v_expf` polynomial, not scalar `expf` (`tests/golden/ops/README.md`), and none of them was
switched this task: `attention.zig:99` (softmax weights), `attention.zig:212` (a test of the
overflow edge, which `expf` also passes but the test names the route), `router.zig:47-50,58`
(top-k softmax), `hyper.zig:40` (`silu`), `swiglu.zig:29` (SwiGLU gate). Eight are prose lines
naming that choice: `exp.zig:10`, `router.zig:9`, `swiglu.zig:11`, `hyper.zig:10`, and the four
new comment lines in `norm_gated.zig:142`, `ple_gate.zig:116`, `delta_net_gates.zig:143,152`,
which each say what the pin excludes and the pattern `@exp` answers there — both patterns are the
planted runs pasted above (`0x3F00_0055`, `0x3F31_724E`).

## Fitness

`zig fmt src build.zig` → no file reformatted (`FMT=0`). `zig build` → `BUILD=0`.
`zig build test` → `TEST=0`. Shipping modes, in the worktree: `zig build -Doptimize=ReleaseFast`
(9.6 s) and `zig build -Doptimize=ReleaseSmall` (2.0 s) both exit 0.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness-r2"` → `FITNESS=0`:

```
### Fitness: all gates pass
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | - | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.02416918429003 | >= 2 | 2.0304878048780486 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 568 | no_decrease - | 559 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 3 | track - | 3 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 1 | no_increase - | 1 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.310 | <= 0.315 | 0.310 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | - | no | pass |
| fuzz-coverage | fuzz_edges | 899 | track - | 844 | no | pass |
| size | loc | 27881 | track - | 27640 | no | pass |
```

Every gate passes (`all gates pass`); `tests` is 568 (564 after round 1, plus the four new
tests). The one "Cited names that exist nowhere" line is `src/cli/inspect.zig:142 dual_hidden_size`,
the same pre-existing entry as round 1 (`symbols_bad` 1, `no_increase`).

**Mutation** — `MUTATION_JOBS=2 MUTATION_BUDGET_S=600 timeout 840
/home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation-r2"
7ff270ed61c8622c74902f4135bc4cadf83ff4cb`:

```
### Mutation: 38 of 41 mutants killed (lines changed since `7ff270ed61c8622c74902f4135bc4cadf83ff4cb`)

3 did not compile and count for nothing; 207 s.

No mutant survived.
```

followed by the three already-claimed equivalences (round 1's, in `tests/equivalent_mutants.jsonl`,
which the tool re-matched at their new lines):

```
Claimed equivalent (the evaluator judges each reason):

- `src/ops/exp.zig:68` statement-delete: `@setFloatMode(.strict);` → ``: …
- `src/ops/exp.zig:78` statement-delete: `@setFloatMode(.strict);` → ``: …
- `src/ops/exp.zig:102` statement-delete: `@setFloatMode(.strict);` → ``: …
```

No survivor to kill, so no new equivalence claim was added. Note that the mutation tool plants
nothing inside `comptime { … }` blocks or `test` bodies, so the three new coefficient pins and the
four new tests are outside what it can reach; each was hand-planted and the result is pasted above.

## Concerns

- `zig build test` exits 0 while printing `failed command: …` for 11 test steps, together with the
  golden-harness diagnostics (`golden output[0] ffffffff is 3212836864 ulps from 3f800000, 1 of 1
  differ`) and the three pre-existing assertion prints (`expected error.TooManyExperts, found
  void`, `expected 1, found 2`, the `61 a`/`62 b` slice). These bytes are not this task's: the
  same lines are recorded in the `test` field of `factory/runs/T-126/…/round-1/fitness.json`,
  `factory/runs/T-129/…`, `factory/runs/T-119/…` and `factory/runs/T-128/…`, all merged tasks.
  They are informational output from `tests/golden/compare.zig` and untouched tests; the gate
  reads the exit status, which is 0.
- The pins call the private `sigmoid` / `softplus` helpers, so each pins the arithmetic of the
  helper, not the fact that the public op routes through it. The op-level literals from round 1
  still cover that, and the mutation tool's line-level plants on the op bodies kill a change that
  stops calling the helper.
- The softplus pin holds only because `@log` answers this host's `logf` at `1 + expf(x)` for that
  one input; the file's header still states that the two disagree on a fraction of inputs. If a
  future task needs the softplus route exact, the fix is a `logf` of its own, not this pin.
- `git grep -n setFloatMode 7ff270e -- 'src/ops/*.zig'` prints nothing (exit 1): the task base
  holds no `@setFloatMode` in `src/ops/`, so round 1's Deviation 1 description of a base pragma
  sweep has no referent at the task base. The pragma in `src/ops/exp.zig` is this task's own, and
  its three equivalence claims are round 1's, accepted by the evaluator.
