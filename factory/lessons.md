# Lessons

Maintained by the retro agent and read by every agent. Each lesson is a rule and its reason.
Hard limit of 150 lines: merge and prune rather than only appending.

## All roles

- Zig 0.17 is not the Zig most training data shows. When unsure of a std API, grep the
  standard library source (`zig env` prints `lib_dir`). Guessed signatures cost whole rounds.
  Confirmed 0.17 gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are lowercase
  (`.int`) and both `@"struct"` and `@"enum"` give `field_names`/`field_values`, never `.fields`; a
  range whose start exceeds its end panics with "integer overflow", so `for (1..n)` dies at
  `n <= 1` — bound such a loop with a `while` over an explicitly-sized index (T-010's sort, pinned by
  its zero/one-type test); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice:
  `raw[0..N]`); at container scope write `comptime { assert(x); }`, not `comptime assert(x);`; a
  `for (a..b) |x|` variable is `usize`, so `for (2..(count + 1)) |n|` cannot reach a `u16` parameter
  without `@intCast` (T-018's §4 shipped that as a hard compile error). `zig fmt` never wraps long
  calls or trailing comments: keep every line ≤ 98 columns by hand, and give a long call's arguments
  named locals.
- Zig analyzes only what it references, so a `pub fn` nothing in the tree calls is never compiled.
  T-018 added `open`/`close` (148 lines, first caller is T-010's CLI): planting `mapped.destroy()`,
  `handle.stat()` and `value.nope` in those bodies left `zig build`, `zig build test` and every
  fitness metric green. Code whose caller comes later is anchored in the same change —
  `_ = &open; _ = &close;` in the file's existing `comptime` block, the reason commented, the anchor
  deleted when the caller lands; an anchor is not a test, so it breaks no "no new tests" plan. The
  same reaches a scratch copy: "the sketch compiles" and "metrics measured" are vacuous over
  unreferenced code until the sketch calls it or takes its reference.
- An assert must pin something independent. Before writing one, name the edit to the lines above it
  that would make it fire; if you cannot name one, delete it. Two shapes slip through: restating a
  local (`const n = 4 + 4 + 8 + 8;` then `assert(n == 4 + 4 + 8 + 8)` — write `assert(n == 24)`;
  `const bytes = buf[a..b];` then `assert(bytes.len == b - a)`), and restating a guard a few lines
  above (`if (count > max) return error.TooLong;` … `assert(count <= max);`). A postcondition loop
  over the slots the loop just guarded is the same restatement whatever justification the plan
  appends: T-005's `for (dimensions[0..count]) assert(dim >= 1)` — that slice *is* the range the reads
  touched; the independent range is the one the writes cannot reach
  (`for (dimensions[count..]) assert(dim == 1)`). Round-trips that re-decode with the primitives they
  just encoded check the std pair, not your layout; assert the literal bytes (`target[0] == 'G'`).
  Plans author these into §Design and the implementer copies them verbatim, so fix them in the plan.
  In a test the independent thing is the *fixture*: assert its shape (`assert(fits_size == 102)`,
  `assert(fits_size > capacity)` — T-007 round 2, the reason its boundary case was checkable at
  all). `assertion-density` is TigerStyle's 2.0 and fixed, so never write a restatement to reach it,
  and delete the vacuous ones you find. The `no-vacuous-asserts` gate measures four shapes
  mechanically (`fitness/analyzer/src/vacuous.zig`) and fails a round on any new one: a constant
  compared with its own value or with the sum of the constants that *define* it, a restated
  assignment, and a runtime twin of a `comptime` assert. What it cannot see stays a judgment: a guard
  restated a few lines above across a boundary (`assert(path.len > 0)` under `parse_args`'s own
  empty-path guard, T-010's nit); a fact the enclosing loop already guarantees
  (`assert(count * header_bytes <= all.len)` after a walk that only ever counted whole headers —
  T-027's nit, deleting it changed no test); and an argument precondition no fixture can reach
  (`assert(bytes.len > 0)` over `@embedFile` inputs that are all non-empty — T-028's nit, whose
  stated justification named a hypothetical file, not an input the suite has).
  Byte arithmetic belongs on the bytes the writer built (`position`, the returned slice's `len`),
  never on the constants that define it — that is also how the number comes out right. And a
  fixture's keys are literal strings, not the `key_*` constants the code reads: shared constants
  make a typo agree on both sides (T-009 killed two typo'd keys only because its table was literal).

## Planner

- Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment,
  or §Design prose that says one guard runs *before* another. "Refused *before* the count is read"
  needs a buffer that stops after the element id, so the other guard errors differently
  (`NestedArray`, not `Truncated`). "Elements are not validated" needs data a validating
  implementation would reject (`@splat(0)` passes either way). Two guards on one input need an input
  that trips **both** and expects the first guard's error: T-004's `row_bytes` tests fed only
  block-aligned over-limit counts, so moving `TooManyElements` below the alignment check survived all
  42 tests; `row_bytes(.q4_k, row_elements_max + 1)` → `TooManyElements` kills it (scratch copy). An
  input crafted so only one guard can fire proves the guard exists, never its position.
  Ordering claims about *arithmetic* need it too: "cap with a division before the multiply, so
  nothing can overflow" is pinned only by a case whose true product passes the integer type, not
  merely the limit — `{element_count_max/2+1, 2}` passes a divide-first and a multiply-first cap
  alike; `{element_count_max, element_count_max}` kills the multiply-first one (T-005 round 1).
  In a chain of guards, one both-guards input per *condition*, not per pair: T-008's §4 claimed
  `TooManyShards → InvalidShardIndex → PathTooLong → name` all pinned, covered `index < 1` against
  the capacity guard but not the sibling `index > count`, and moving that one line survived all 83
  tests. Nor is any order "impossible to pin": a well-formed 25-byte name and a 4-byte buffer trip
  the index guard and the capacity guard at once.
  Otherwise the claim is decoration, the mutant survives, and the plan's kill claim is wrong.
- Each comparison in §4 needs a test that separates it from the wrong *operand*, not only from a
  missing guard: a derived limit against its source (`length - data_start` against `length`, T-007:
  only a tensor that fits `bytes` but not what is left after its offset separates them), one count
  against the other (fixtures must break each symmetry in **both** orders). The same for a
  *weakened* comparison: a bound read from a caller needs its degenerate value too — T-008's
  `index > count` survived as `index > count and count != 0` until `count 0` got a case. Name that
  case in §Tests. Do not run mutation passes yourself: the evaluator does that on the real code.
- An assert on a value a caller can hand over is a documented error turned into a panic.
  `tensor_data` (T-007) asserts `info.offset % file.alignment == 0` in a file whose own doc says it
  re-checks because "a `File` can also be assembled by hand", and a hand-built `alignment == 0`
  divides by zero one line later (T-005 and T-006 flagged the same on `alignment`). When a `pub fn`
  deliberately re-checks what `parse` guaranteed, re-check it with an error code and a test.
- Nothing the plan declares may be inert: a constant no code reads (`array_header_size_bytes`) is
  dead code the implementer dutifully copies, exactly like an assert that cannot fire. Check the
  constants table against the §4 code below it: T-004 listed `tensor_type_id_max` as read by a
  "`from_u32` postcondition" its `from_u32` does not contain, leaving `assert(tensor_type_id_max ==
  42)` — a constant compared to its own value — as its only reader; the pairing the implementer
  found, `@backingInt(TensorType.q2_0) == tensor_type_id_max`, is the independent kind.
- Never write a number or a grep result from mental arithmetic — compute it in the scratch copy and
  state the division next to boundary constants. Every literal the plan dictates is *output*: run
  one command that prints the whole table (offsets, sizes, converted bit patterns) and paste it, and
  let a total be the sum that command printed. T-027's §7 did its 13 file sizes in its head: 2 wrong
  (f32 65 600 for 65 568, iq4_xs 37 184 for 37 152) and a pinned total matching neither the real
  538 260 nor the sum of its own list — a total over per-file literals the same test pins is a
  restatement anyway. Its bf16 f32 hex contradicted its own prose: 2⁻¹³³ is `0x0001_0000`, not the
  `0x0040_0000` it wrote. §7's greps are predictions too: run each over the current tree, copy the
  real output, and never dictate text holding a forbidden string: T-025's §4.6 dictated a comment
  holding `alignment_max == 4_096` while §7 required that exact grep to return nothing. T-005's
  `493_297` was expected to overflow where `maxInt(u64) / row = 493_447` (so `493_447`/`493_448`
  pins the guard) and its round-up loop expected `4097..4111 → 4096` where rounding up gives `4112`;
  the implementer debugged plan arithmetic three times while the real blocker hid behind the noise.
- A sweep task ("remove every X from `src/`") is defined by its *class*, not by the examples the task
  text gives, and the class grep — not the example grep — decides §3 Files. T-023's bullet said "task
  ids and review history", listed 12 exact rewrites, and its only check was `grep -rnE 'T-[0-9]{3}'
  src`, which cannot see "a **mutant** that deleted the guard" or a quoted `pub const
  tensor_count_max` source line; 11 such lines merged and cost the round. The `history_refs` gate
  counts that class now, so run its own grep over the whole tree *before* §3: that grep being clean
  is what put `src/model/config.zig` on §9's off-limits list, so the implementer found two veiled
  references it was forbidden to fix and asked — one round later. Rule on the borderline instances in
  §Assumptions, with the rewrite.
- A comment the plan dictates is a claim, judged true or false exactly like an assert; compiling the
  scratch copy proves nothing about it. For each one name the line that makes it true, and give a
  stated position its coordinate system. T-025 — whose only deliverable was true comments — wrote
  `// the second tensor sits exactly at that start` for `const second_offset = dup_data_start;`:
  false, a tensor's `offset` is relative to `data_start`; that cost the round. Its other comment
  claimed the alignment loop "would also fail on a bad ceiling", but that loop walks only values ≤
  the ceiling, so the clause cannot fire. Two tasks, T-025 and T-028, exist only to fix comments,
  over three recurring shapes. A claim about what *another repo* contains: grep it there, do not
  recall it (T-028 wrote "the type-traits table has no entry for GGML_TYPE_F32"; `ggml.c:663` has
  one, it sets no `to_float`). A test comment naming *where* an input fails: feed that input and
  quote the error (T-028's missing value section fails at `try read_sample` with `TruncatedSample`,
  not at the pair count below). A guarantee stronger than the mechanism gives: name what it detects
  (a 64-bit checksum moves when a byte changes or two samples trade places; it does not "pin the
  goldens bit for bit" — T-027's phrase, nitted again in T-028). No gate catches a wrong fact.

## Implementer

- Write the tests the plan's §Tests names, including its operand cases, before reporting. Running
  mutants is the evaluator's job, not yours.

## Evaluator

- Read the tool's Mutation section in `round-N/fitness.json` before judging: `run_fitness` gets the
  task base now and runs a pass every implementation round, and hand-planting only covers the lines
  you thought of (T-010's evaluator reported "12 mutants — 12 killed" while the tool's 13th,
  negating `argv.len == 0` at `main.zig:230`, survived). It plants only in the `src/` lines the task
  changed, so a diff in `tests/` or the C generator yields 0 planted and the judgment is yours alone:
  plant the data mutants too — flipping one byte of each golden `.bin` and swapping a file's two
  samples is the only check those bytes get (T-028). Every survivor needs a verdict: a missing test
  (name the input that kills it) or an equivalent mutant (say why no test can tell — a mutant of a
  test's own comparison, e.g. `expectEqual(file.checksum, file.checksum)`). Report counts only from
  runs in this session.
