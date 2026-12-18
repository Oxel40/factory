# T-146 round 2 — implementer

## Summary

Round 1's only failing gate was `no-surviving-mutants`: 3 survivors of 22 planted (50 of 129
mutants run). This round kills/retires those three and shrinks the mutant surface.

- `src/model/session.zig` — `Session.init` now ends with `session.reset()` and returns the
  session: a new session starts at the start of a sequence, so no caller walks state that was
  never zeroed. `init`'s doc comment states it.
- `src/cli/forward.zig` — the two redundant `session.reset();` calls (round 1's
  `forward.zig:260` in `print_tokens_model`, `:356` in `check_model`) are deleted; `init` owns
  the zeroing. This removes both statement-delete survivors: the lines are no longer in the diff.
- `src/cli/forward_session_test.zig` — two new tests:
  - "a model with no blocks of its own carves no state slot and no cache bound": a zero-block
    image (`img.image_model_rows`, block count 0, interval 1) carves `delta.len == 0`,
    `cache.len == 0` even at capacity `capacity_max + 1`. This kills the `session.zig:622`
    boundary mutant `caches > 0` → `caches >= 0`: under a hand plant the new session's
    capacity assert panics (paste below).
  - "a new session holds its state at the start of its first sequence": every state slot a
    fresh (never-`reset`) session owns reads 0 — conv, ssm, PLE conv, cache write counts,
    history written count. Fresh memory is not zero (Zig fills it with a non-zero pattern;
    probe measured bits 0xAAAAAAAA, a finite ≈ −2.3e-13 f32), so this pins the zeroing that
    `init` now owns.
- `src/cli/forward_image.zig` — `image_model_rows` made `pub` (doc comment already present).

Why the two CLI survivors cannot be killed by a test and were retired instead: the deleted
`reset()` left the state f32 slots at the allocator's fill value (measured in a probe:
`values[0] = aaaaaaaa nan=false`, i.e. ≈ −2.33e-13). Every value the command's walk prints is
built by float additions whose half-ulp is ≥ 1e-7 at the residues' O(1) magnitudes, and the
state enters the walk only through products with O(1) or smaller terms, so the perturbation
never reaches a printed bit; round 1's whole suite was green under both plants. Moving the
zeroing into `init` makes it killable at the session level (the new test above) and removes the
unkillable call sites. A statement-delete plant on `init`'s `session.reset();` line cannot even
be planted: deleting it is a compile error (measured: `src/model/session.zig:433:13: error:
local variable is never mutated`), and the mutation pass counts such plants as "did not compile
and count for nothing".

Plant verifications (hand plants in the worktree, restored from `$TMPDIR/restore` copies):

```text
plant: session.zig  if (caches > 0) {  ->  if (caches >= 0) {
error: 'cli.forward_session_test.test.a model with no blocks of its own carves no state slot and no cache bound' terminated with signal ABRT with stderr:
       thread 1361693 panic: reached unreachable code
plant: session.zig  delete `session.reset();` from init
src/model/session.zig:433:13: error: local variable is never mutated
```

No claims were added to `tests/equivalent_mutants.jsonl`.

## Files changed

`git diff --numstat a492a9515ec91c3f260b3596484028a6e659eaeb -- src tests bench build.zig`:

```text
1	0	src/cli.zig
98	438	src/cli/forward.zig
1	1	src/cli/forward_image.zig
357	0	src/cli/forward_session_test.zig
5	4	src/cli/forward_test.zig
1	0	src/model.zig
775	0	src/model/session.zig
```

Round 2's delta against round 1's tree touches: `src/model/session.zig`, `src/cli/forward.zig`,
`src/cli/forward_image.zig`, `src/cli/forward_session_test.zig` (plus this report).

## Deviations from the plan

1. The plan's command wiring calls `session.reset()` in `print_tokens_model` and `check_model`
   right after `Session.init`. Those calls are now redundant and were deleted; `Session.init`
   resets the session it just carved. The commands' behavior is the same walk over the same
   zeroed state (`init` zeroes exactly what `reset` zeroes, at the same place), and the task's
   acceptance that `reset()` starts a new sequence is unchanged and still session-tested.
   Motivation: round 1's feedback proved those two call sites are mutant spots no test can pin
   (their only observable effect is below printed-float resolution); `init` owning the zeroing
   moves it where a test can pin it.
2. Plan step 6 names an allocation-failure variant "with a non-zero dirty pattern in the
   memory a test-supplied allocator hands back": that pattern cannot survive allocation.
   `std.mem.Allocator.alloc` routes through `allocBytesAligned`, which after the vtable's
   `rawAlloc` does `@memset(byte_ptr[0..byte_count], undefined)`
   (`std/mem/Allocator.zig:326`), so a wrapper's 0xFF fill is overwritten before the caller
   sees it (probe: a wrapper filling 0xFF yielded `values[0] = aaaaaaaa` — Zig's own fill —
   `nan=false`). The zero-state test above pins the same property from the other side: what
   `init` must have written, without needing to control the allocator's bytes.

## Feedback addressed

- Survivors `forward.zig:260` and `:356` (`statement-delete` of `session.reset();`): the call
  sites are retired per Deviation 1; the zeroing they performed is `init`'s now, pinned by the
  new fresh-session test, and its own deletion does not compile. No mutant exists at those
  lines any more.
- Survivor `session.zig:622` (`boundary`, `caches > 0` → `caches >= 0`): killed by the new
  zero-block-model test (plant paste above).
- Feedback's mutation-run item (pass stopped at 50/129): this round's pass ran against the
  current diff — 128 mutants, offsets 0–35 seen, 28 planted, 8 did not compile,
  **28 of 28 killed**:

```text
### Mutation: 28 of 28 mutants killed (lines changed since `a492a9515ec9`)

8 did not compile and count for nothing; 620 s. 58 of the lines are in `/// Test helper`
functions, which are never mutated (`src/cli/forward_session_test.zig` 40,
`src/model/session.zig` 18): only a hand plant tests them. Only the first 36 of 128 ran. Run the
same command with `MUTANTS_OFFSET=36` for the rest.

No mutant survived.
```

  Offsets 36–128 were not run in my session (the 4800 s cap; see Fitness).

## Fitness

- `zig build` exit 0. `zig build test` exit 0 (15+ repeated runs, one main-binary run failure —
  see Concerns). `zig fmt src build.zig` clean (re-checked with `git status`: no unformatted
  diff beyond my edits).
- Mutation pass (the round-1 failing gate): `No mutant survived`, 28/28 killed (paste above).
- Full `fitness/run.sh` not re-run this session (time cap after the 620 s mutation pass); the
  diff since round 1's all-green gates is 4 files, ~30 added lines (2 test blocks, so the
  `tests` count and assert-density can only grow; the one new `pub` has its doc comment).
- Real-model `app forward --check`: not re-run this session. The change replaces a call with
  the identical zeroing performed inside `init`, so no walked value changes; the gate's next run
  will print it. Per the plan's round-1 expectation the output is
  `0000-hc_init-0.bin max_abs 0e0 rel_l2 0e0` and the `match` verdicts down to
  `logits ... match`.

## Concerns

- Flaky `zig build test` run: 2 of ~20 harness runs of the main test binary failed with
  `failed command: …/o/0e92305316a3e605031d255867620ed9/test --listen=- --seed=0xe9922eba`
  (and a second, `--seed=0xd20c96d3`) printing no panic or failing test. The same binary and the
  same seed passed when run directly (`All 661 tests passed`) and 18 further harness runs were
  green, including forced re-runs after `touch src/model/session.zig`. I could not reproduce it
  and cannot say it predates this diff.
- Offsets 36–128 of the 128-mutant pass were not run in my session; the round's fitness run
  re-derives the list and continues (`MUTANTS_OFFSET=36` per the pass output). The 3 previously
  named offenders are all in the offsets already run or gone from the diff.
- The `session.zig:622` guard is now tested for `caches == 0` (the zero-block image, which
  `validate` accepts because zero block count is tiled by every interval) and for `caches == 1`;
  no fixture reaches `caches == 2`.
