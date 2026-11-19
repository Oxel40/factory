# Lessons

Maintained by the retro agent and read by every agent. Each lesson is a rule and its reason.
Hard limit of 150 lines: merge and prune rather than only appending.

## All roles

- Zig 0.17 is not the Zig most training data shows. When unsure of a std API, grep the
  standard library source (`zig env` prints `lib_dir`). Guessed signatures cost whole rounds.
  Confirmed 0.17 gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are
  lowercase (`.int`); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice: `raw[0..N]`);
  at container scope write `comptime { assert(x); }`, not `comptime assert(x);`. `zig fmt` never
  wraps long calls or trailing comments: keep every line ≤ 98 columns by hand and give a long
  call's arguments named locals (all four tasks so far sat at exactly 98).
- An assert must pin something independent. Before writing one, name the edit to the lines above it
  that would make it fire; if you cannot name one, delete it. Two shapes slip through: restating a
  local (`const n = 4 + 4 + 8 + 8;` then `assert(n == 4 + 4 + 8 + 8)` — write `assert(n == 24)`;
  `const bytes = buf[a..b];` then `assert(bytes.len == b - a)` and `assert(bytes.ptr ==
  buf.ptr + a)`),
  and restating a guard a few lines above (`if (count > max) return error.TooLong;` …
  `assert(count <= max);`). A postcondition loop over the slots the loop just guarded is the same
  restatement whatever justification the plan appends: T-005's
  `for (dimensions[0..count]) assert(dim >= 1)` claimed to "cover slots the loop never touched"
  — that slice *is* the range the reads touched; the independent range is the one the writes
  cannot reach (`for (dimensions[count..]) assert(dim == 1)`). Round-trips that re-decode with the primitives they just encoded check
  the std pair, not your layout; assert the literal bytes (`target[0] == 'G'`). Plans author these
  into §Design and the implementer copies them verbatim, so fix them in the plan. In a test the
  independent thing is the *fixture*: assert its shape (`assert(fits_size == 102)`,
  `assert(fits_size > capacity)`, `assert(fits_size <= data_bytes)` — T-007 round 2, and the reason
  its boundary case was checkable at all). Note that `assertion-density` counts only asserts inside
  function bodies, so a §4 restatement is what clears the floor, and the implementer cannot delete
  one without failing a gate: T-007 shipped six that all three roles called vacuous.

## Planner

- Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment,
  or §Design prose that says one guard runs *before* another. "Refused *before* the count is read"
  needs a buffer that stops after the element id, so the other guard errors differently
  (`NestedArray`, not `Truncated`). "Elements are not validated" needs data a validating
  implementation would reject (`@splat(0)` passes either way). Two guards on one input need an input
  that trips **both** and expects the first guard's error: T-004's `row_bytes` tests fed only
  block-aligned over-limit counts ("so alignment cannot be the reason", said the plan), so the
  mutant moving `TooManyElements` below the alignment check passed all 42 tests; one added case,
  `row_bytes(.q4_k, row_elements_max + 1)` → `TooManyElements`, kills it (verified in a scratch
  copy). An input crafted so only one guard can fire proves the guard exists, never its position.
  Ordering claims about *arithmetic* need it too: "cap with a division before the multiply, so
  nothing can overflow" is pinned only by a case whose true product passes the integer type, not
  merely the limit — T-005's `{element_count_max/2+1, 2}` passes both a divide-first and a
  multiply-first cap; `{element_count_max, element_count_max}` kills the multiply-first mutant
  (round 1 went to exactly that surviving mutant).
  Otherwise the claim is decoration, the mutant survives, and the plan's kill claim is wrong.
- Mutate **operands**, not only guards. Deleting or reordering a guard dies as soon as that guard is
  tested; what survives is a present guard reading the wrong quantity. For every comparison in §4
  name one operand mutant and the test that kills it: a derived limit replaced by its source
  (`capacity = length - data_start` → `length` survived all 80 tests in T-007 — only a tensor that
  fits `bytes` but not what is left after its offset separates them), and a count replaced by the
  other count or by `@min` of both (every T-007 fixture had `tensor_count <= metadata_count`, so
  `alloc(TensorInfo, @min(...))` survived; fixtures must break each symmetry in **both** orders).
  T-005's multiply-first cap is the same class. A plan whose mutant list is only guard deletions has
  an unmeasured half: T-007 killed 9/9 of its own and still lost a 23-minute round.
- An assert on a value a caller can hand over is a documented error turned into a panic.
  `tensor_data` (T-007) asserts `info.offset % file.alignment == 0` in a file whose own doc says it
  re-checks because "a `File` can also be assembled by hand", and a hand-built `alignment == 0`
  divides by zero one line later; T-005 and T-006 flagged the same shape on `alignment`. When a
  `pub fn` deliberately re-checks what `parse` guaranteed, re-check it with an error code and a
  test — never an assert.
- Nothing the plan declares may be inert: a constant no code reads (`array_header_size_bytes`) is
  dead code the implementer dutifully copies, exactly like an assert that cannot fire. Check the
  constants table against the §4 code below it: T-004 listed `tensor_type_id_max` as read by "a
  `from_u32` postcondition" its `from_u32` does not contain, leaving `assert(tensor_type_id_max ==
  42)` — a constant compared to its own value, unfireable — as the only reader. The implementer
  repaired it by pairing the limit with something independent
  (`@backingInt(TensorType.q2_0) == tensor_type_id_max`); the plan should have written that.
- Never write a test literal from mental arithmetic — compute every expected number in the scratch
  copy and state the division next to boundary constants. T-005 shipped three wrong ones: a factor
  `493_297` expected to overflow when `maxInt(u64) / row = 493_447` (so the boundary pair
  `493_447`/`493_448` is what pins the guard); `element_count` infos holding non-`1` in their
  undeclared slots, tripping the very contract the function asserts; a round-up loop expecting
  `4097..4111 → 4096` when rounding *up* gives `4112`. The implementer debugged plan arithmetic
  three times and the real blocker hid behind the noise.

## Implementer

- Before reporting, run operand mutants in a scratch copy, not just guard deletions: replace each
  comparison's derived limit with the quantity it came from (`length - data_start` → `length`) and
  each count with the other count. T-007 round 1 killed 14/15 guard mutants and shipped two
  unpinned operands; the evaluator found both, and the revise round cost 23 minutes. A missing case
  you add now is a test-only diff; one the evaluator finds is a whole round.

## Evaluator
