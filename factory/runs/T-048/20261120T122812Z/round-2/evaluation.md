VERDICT: APPROVE

The three `round-1/feedback.md` items are addressed exactly as asked, each with the input the
feedback named and verified here, and nothing else changed. The round-2 diff is +21 lines in
`tests/golden/dequantize_test.zig` and no line anywhere else (`git diff 355fe60 --numstat -- src
bench build.zig build.zig.zon` is empty; `src tests` against the task base is the same seven files
as plan §3, tests now `+89 −21`, the plan's 68 plus these 21).

## Feedback conformance (all measured in this session)

1. `tests/golden/dequantize_test.zig:324-331` — `const quad = samples_q4_k ++ samples_q4_k;` with
   `check_file(quad, .q4_k, true)` expecting `SampleCountTooLarge`. Kills both round-1 survivors:
   `walked.samples > sample_count_max` and `== sample_count_max + 1` each now fail with `expected
   error.SampleCountTooLarge, found .{ .samples = 4, .elements = 16384 }`, the number the new
   comment at `:326-329` states. The six-sample case at `:324` is kept.
2. `:290-294` — `elements = 0` with `byte_count = 8` expects `EmptySample`. Weakens-to-
   `elements == 0 and byte_count == 0` now fails with `found error.ByteCountMismatch`, which is
   what its comment claims; moving that guard below the byte-count guard (`:131`) also fails here.
   The 0/0 pair at `:286-288` is kept, as the feedback required.
3. `:296-302` — 16-byte header, type id 0 (`.f32` per `src/gguf/tensor_type.zig:92`), 0 elements,
   0 bytes, expects `TypeMismatch`. With `if (elements == 0)` moved above `if (kind != expected)`
   the case reports `expected error.TypeMismatch, found error.EmptySample`.

No fourth ordering case was added for the plan's "before the element limit" claim, correctly:
`elements == 0` and `elements > element_count_max` cannot both hold, so that order has no input.

## Correctness

Acceptance holds, re-measured: `zig build test` exits 0 with a **0-line** log, zero
`sample N element M:` lines. Exactly one `check_file` call passes `false` (`:222`, the walk test);
the other 13 pass `true`. `compare_sample` counts before skipping (`:147-149`), and moving the
count below the skip fails two tests — `quiet` suppresses printing only, never the verdict.
Test declarations stay 8; no new `assert`; longest added line 98, the file's only >98 lines are
the pre-existing `:32` and `:218`. Comment facts re-checked: `samples_q4_k ++ samples_q4_k` is
74 816 bytes of 4 samples (comptime asserts `samples_q4_k.len == 37_408`), `2.5*31 − 0.75 = 76.75`
against the mutant's `2.5*15 + 16 − 0.75 = 52.75` (`src/quant/k_quants.zig:569-570`), and the bf16
fixture's sixth stored value really is `0x0001` with `made[5] == 0x0001_0000`
(`src/quant/float.zig:157-163`).

## Mutation

The tool planted nothing: `fitness.md` reads `not applicable (no mutable src/ line changed since
`e57909fb42ed`)`, which I confirmed by mapping every changed `src/` line of the whole task diff to
its declaration — all 41 added lines are comments or sit inside a `test` block. All 23 mutants
below were planted by hand in this session.

**23 planted by hand: 20 killed, 3 survived.**

Killed — `walked.samples == sample_count_max` → `>` / `== sample_count_max + 1` / deleted / removed
from the loop head (4); `elements == 0` → `and byte_count == 0`, deleted, and re-seated after the
byte-count guard (3); `byte_count != block_bytes` → `>` and `>=` (2); `elements > element_count_max`
deleted (panic `index out of bounds: index 4097, len 4096`) and `>=` (2);
`block_bytes + value_bytes >= …` (1); `mismatches += 1` below the quiet skip (1); the type check
deleted (does not compile: `expected` becomes an unused parameter — the *order* mutants above are
the real probes) (1); `scale_bias` → 0 in `src/quant/iq4.zig` (1); the three Q4_K fixtures'
`const scales = blocks[2 * half_bytes ..]` shifted by `half_bytes` (`:385`, `:423`, `:466`) (3);
Q5_K 5th bit added after the multiply by `d1` (1).

Survivors, each judged:

- `tests/golden/dequantize_test.zig:120` — `if (bytes.len < header_bytes) return
  error.TruncatedSample;` deleted: green, exit 0. No input in the suite is shorter than a header.
  Not equivalent: with the guard gone a 15-byte file panics `index out of bounds: index 16, len 15`
  instead of being refused. Missing test — see the nit.
- `tests/golden/dequantize_test.zig:171` — `if (all.len == 0) return error.TruncatedSample;`
  deleted: green. With it gone an empty file answers `.{ .samples = 0, .elements = 0 }`. Missing
  test — same nit.
- `:222` — the walk test's `false` → `true`: green. Equivalent for tests: nothing in the suite can
  read the test binary's own stderr, and the verdict path is the mutant killed at `:147`. No test
  belongs there; the `false` buys diagnostics, not a verdict.

Both real survivors are guards this task did not touch (they came in with T-030) and neither is in
the task's nit list, so they are not blocking here; the guards this task *was* asked to pin are now
pinned on operand, guard-presence and order.

## Nits (non-blocking)

- `tests/golden/dequantize_test.zig:120` and `:171` — two refusals in this harness still have no
  input at all, the class this task exists to close: deleting either guard leaves `zig build test`
  green (verified here, exit 0). Add both to "a file that stops inside a sample is refused, not
  read past its end", e.g. after `:259`:
  `try std.testing.expectError(error.TruncatedSample, check_file(samples_f16[0..15], .f16, true));`
  and
  `const none: [0]u8 = undefined;` / `try std.testing.expectError(error.TruncatedSample, check_file(&none, .f16, true));`,
  with a comment saying the first is refused before any header field is read. Verified in a scratch
  copy of this tree: both pass unmutated, and each kills its guard — without `:120` the 15-byte case
  panics `index out of bounds: index 16, len 15`, without `:171` the empty case returns
  `.{ .samples = 0, .elements = 0 }`.

## Notes (for the retro, not for a task)

- The refusal test's name ("a file that stops inside a sample…") now covers byte-count, empty and
  type-order refusals too; it reads as a general malformed-header test. Wording only — the plan
  forbade new test declarations, so the shape is right.
- `fitness/mutate.sh` correctly reports `not applicable` for a task whose `src/` diff is comments
  and fixtures, while the behavioural guards this task *did* add live in `tests/`. Hand plants
  remain the only coverage for such rounds; a pass over `tests/` diff lines would plant them.
- The implementer's Concern about test-binary size measured as noise: the two new comptime arrays
  add ~173 KB to an 18.6 MB test binary.
- Plan §6 step 6's numstat (`tests +68 −21`) and §6 step 7's `loc` 10559 are stale against this
  round's 21 feedback lines (now +89 −21, loc 10580); the fitness table's own numbers are right.
