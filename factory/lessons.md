# Lessons
Maintained by the retro agent and read by every agent. Each lesson is a rule and its reason.
Hard limit of 150 lines: merge and prune rather than only appending.
## All roles
- Zig 0.17 is not the Zig most training data shows: when unsure of a std API, grep the standard library
  source (`zig env` prints `lib_dir`) — guessed signatures cost whole rounds. Confirmed 0.17
  gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are lowercase (`.int`) and both
  `@"struct"` and `@"enum"` give `field_names`/`field_values`, never `.fields`; a range whose start
  exceeds its end panics with "integer overflow", so `for (1..n)` dies at `n <= 1` — bound such a loop
  with a `while` over an explicitly-sized index (T-010's sort, pinned by its zero/one-type test);
  `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice: `raw[0..N]`); at container scope
  write `comptime { assert(x); }`, not `comptime assert(x);`; a `for (a..b) |x|` variable is `usize`,
  so `for (2..(count + 1)) |n|` cannot reach a `u16` parameter without `@intCast` (T-018's §4 shipped
  that as a hard compile error). `zig fmt` wraps nothing — not a long call, a trailing comment or `//!`
  prose — so every line is as long as you typed it: keep them ≤ 98 columns by hand, generated table bodies
  included (T-035 shipped 99-column grids and 100-column prose, exactly on the gate), and give a long
  call's arguments named locals. A test binary
  writing to stderr makes `zig build test` print `failed command: … --listen=-` **while still exiting
  0**: read the exit code, not that line (T-030).
- Zig analyzes only what it references, so a `pub fn` nothing in the tree calls is never compiled
  (T-018's 148 lines of `open`/`close` left every metric green with `mapped.destroy()` planted in
  them). Code whose caller comes later is anchored in the same change — `_ = &open; _ = &close;` in the
  file's existing `comptime` block, the reason commented, the anchor deleted when the caller lands; an
  anchor is not a test, so it breaks no "no new tests" plan — and never write one *as* a test:
  `test { _ = &f; }` is a declaration the `tests` metric counts forever that asserts nothing (T-035's
  `iq_tables.zig` one, deleted to no effect).
- An assert must pin something independent. Before writing one, name the edit to the lines above it that
  would make it fire; if you cannot, delete it — an assert whose deletion changes no test was vacuous. Two
  shapes slip through: restating a local (`const n = 4 + 4 + 8 + 8;` then `assert(n == 4 + 4 + 8 + 8)` —
  write `assert(n == 24)`), and restating a guard a few lines above (`if (count > max) return
  error.TooLong;` … `assert(count <= max);`). A postcondition loop over the slots the loop just guarded is
  the same restatement whatever justification the plan appends — the independent range is the one the writes
  cannot reach (`for (dimensions[count..]) assert(dim == 1)`, T-005). Round-trips that re-decode with the
  primitives they just encoded check the std pair, not your layout; assert the literal bytes
  (`target[0] == 'G'`). Plans author these into §Design and the implementer copies them verbatim, so fix
  them in the plan. In a test the independent thing is the *fixture*: assert its shape
  (`assert(fits_size == 102)`, `assert(fits_size > capacity)` — T-007 round 2, the reason its boundary case
  was checkable at all), and prefill the buffer an "every element of `out` is written" claim judges with a
  value the code cannot produce — `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));`, a NaN no quant
  can make, whose doc comment opens `/// Test helper:` because only the tests below read it (T-031); under
  `@splat(0)` or `undefined` an unwritten slot agrees with the expected zero by luck.
  `assertion-density` is TigerStyle's 2.0 and fixed, so never write a restatement to reach it, and delete
  the vacuous ones you find. The `no-vacuous-asserts` gate measures four shapes mechanically
  (`fitness/analyzer/src/vacuous.zig`) and fails a round on any new one: a constant compared with its own
  value or with the sum of the constants that *define* it, a restated assignment, and a runtime twin of a
  `comptime` assert. What it cannot see stays a judgment, in five nitted shapes: a guard restated across a
  boundary a few lines above; a fact the enclosing loop already guarantees; a total the length asserts
  above it already give (`a.len + b.len + c.len == 1792`); an argument precondition no fixture in the suite
  can reach (its justification named a *hypothetical* input, not one the test has); an assert on the length
  of a `*const [N]T` parameter, whose type already fixes it — T-037's `signs.len == group_indices` copied
  `iq3_s.zig:74` and `iq4.zig`/`iq3_xxs.zig` agree, so the fix is the family, not one file: assert a length
  only on a dynamic slice. Byte arithmetic belongs on the bytes the writer built (`position`, the returned
  slice's `len`), never on the constants that define it — that is also how the number comes out right. And
  a fixture's keys are literal strings, not the `key_*` constants the code reads: shared constants make a
  typo agree on both sides (T-009 killed two typo'd keys only because its table was literal).
## Planner
- Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment, or
  §Design prose that says one guard runs *before* another. "Refused *before* the count is read" needs
  a buffer that stops after the element id, so the other guard errors differently (`NestedArray`, not
  `Truncated`). "Elements are not validated" needs data a validating implementation would reject
  (`@splat(0)` passes either way). Two guards on one input need an input that trips **both** and
  expects the first guard's error: T-004 fed `row_bytes` only block-aligned over-limit counts, so
  moving `TooManyElements` below the alignment check survived 42 tests; `row_bytes(.q4_k,
  row_elements_max + 1)` kills it. An input tripping one guard proves it exists, never its place.
  Arithmetic ordering needs it too: a divide-first cap survives a multiply-first mutant unless some case's
  true product passes the integer type — `{element_count_max/2+1, 2}` passes both caps and
  `{element_count_max, element_count_max}` kills the multiply-first one (T-005 round 1). In a chain of
  guards, one both-guards input per *condition*, not per pair: T-008's §4 covered `index < 1` against the
  capacity guard but not the sibling `index > count`, and moving that one line survived all 83 tests — no
  order is "impossible to pin" (a well-formed 25-byte name and a 4-byte buffer trip both), and otherwise
  the claim is decoration and the mutant survives.
- Each comparison in §4 needs a test that separates it from the wrong *operand*, not only from a
  missing guard: a derived limit against its source (`length - data_start` against `length`, T-007: only a
  tensor that fits `bytes` but not what is left after its offset separates them), one count
  against the other (fixtures must break each symmetry in **both** orders), and a *weakened* bound
  against its degenerate value (T-008's `index > count` survived as `index > count and count != 0`
  until `count 0` got a case). Name each case in §Tests.
- An assert on a value a caller can hand over turns a documented error into a panic: T-007's
  `tensor_data` asserts `info.offset % file.alignment == 0` in a file that re-checks because a `File` can
  be assembled by hand, and a hand-built `alignment == 0` divides by zero one line later — where a `pub fn`
  re-checks what `parse` guaranteed, re-check it with an error code and a test.
- Nothing the plan declares may be inert: a constant no code reads is dead code the implementer copies,
  like an assert that cannot fire — check the constants table against the §4 code below it (T-004's
  `tensor_type_id_max` was read only by `assert(it == 42)`, itself vacuous).
- Never write a number or a grep result from mental arithmetic — compute it in the scratch copy and state
  the division next to boundary constants. Every literal the plan dictates is *output*: run one command that
  prints the whole table (offsets, sizes, converted bit patterns) and paste its output verbatim, because a
  retyped paste is a new claim (T-035's §5.4 printed `0x4040404` with `%#x` but pasted `0x04040404`, and
  `[254, 255]` where the script gave `[126, 255]`; T-027 got 2 of 13 hand-computed sizes wrong and pinned a
  total matching neither the real number nor its own list). §6 Steps' and §7's greps are predictions too,
  and each runs on the tree it describes: a step's `Check:` line describes the tree *after* that step, so
  run it in the scratch copy that already has the appendices applied and paste what it prints (T-037
  dictated three that came out 1 line not 2, 4 not 6, and `git diff --stat` 4/5 not 5/1, and its `loc`
  10508 was a finished tree of 10507 with every file byte-identical to its own appendix — measure the
  metrics *last*); the base tree is only for a check that untouched text stays put, and a cached
  `zig build test` makes an empty log a false 0 (T-033's step 5 dictated `grep -c '^sample ' == 0` where a
  green run prints 577 expected-mismatch lines). Never dictate text holding a forbidden string (T-025
  dictated a comment containing `alignment_max == 4_096` while §7 required that grep to return nothing). A
  number the scratch *code* already fixes still has to be pasted when §Tests talks about it in prose: two
  owners of one offset, and only the code is measured (T-031's test wrote block 1's scale to bytes 18 and 19
  while its §4.7 prose said `0x4000 at 19..20`) — write a dictated index as arithmetic
  (`block * block_bytes + scale_bytes`) so the clash shows.
- A sweep task is defined by its *class*: run the *gate's own* grep (the `history_refs` patterns see a
  paraphrase where `grep -rnE 'T-[0-9]{3}'` does not) over the tree before §3, and list every hit with a
  ruling — T-023 listed a hit's own file as off-limits, so 11 veiled lines stayed and the ask came late.
- Copying an existing harness copies its guards, and one no input reaches is dead code mutation finds: when
  §5 says "copy its whole shape, do not import it", §7 must carry the template's *refusal tests* too (T-030
  copied `framing_test.zig`'s `read_sample`/`check_file` and left three refusal errors unreachable), and
  each copied guard needs the case that trips it — `byte_count != block_bytes` survived as `>` because its
  only mismatch case was over the width, never one short: an `!=` needs a value on **each** side.
- A comment the plan dictates is a claim, judged true or false exactly like an assert; compiling the scratch
  copy proves nothing about it. For each one name the line that makes it true, and give a stated position
  its coordinate system: T-025 wrote `// the second tensor sits exactly at that start` for
  `const second_offset = dup_data_start;` — false, a tensor's `offset` is relative to `data_start`, and it
  cost the round. A superlative names the set it ranks and the two numbers that decide it: `// wide enough
  for one block of the widest block format` on a `[64]f32` was false because `tensor_type.zig` prices Q6_K
  at 256 elements (T-031). A claim about what *another repo, or another file of this one*, contains — or a
  name the plan merely *uses* — is grepped in this session, never recalled: every path in
  §Assumptions/§Files/§Out-of-scope comes from `git ls-files`, every "edit this existing file" from reading
  the file at the task base. T-036 built §2, §3 and §9 on `bench/fixtures/*` and `src/inspect.zig` (neither
  in this tree, though `AGENTS.md` lists `bench/`) and dictated edits to `src/quant/iq4_test.zig` (no
  `_test.zig` under `src/`) and to `iq_tables.zig` tables present since T-034 — 4 of its 9 Deviations went
  to disproving phantoms (T-028's "no entry for GGML_TYPE_F32"; `ggml.c:663` has one). A `file:NNN` citation
  is that claim too: copy the number `grep -n` prints (T-035's three `ggml-quants.c` ones were 4 lines off),
  and a comment naming *where* an input fails: feed it and quote the error (T-028's fails at
  `try read_sample` with `TruncatedSample`). A count in a comment is a claim about a set the change grows,
  and its grep must match the *phrase* in any number (`grep -nE 'other [a-z]+ quantized files'`), never the
  number the base happens to show: T-036's golden table repeats that one four times and T-037's plan updated
  the two copies reading "eight" and left "four" and "five", and `iq_tables.zig`'s "the grid entries hold
  four element values" has been false since a u64 grid joined that file. Fix every copy in one edit, or
  state it once where the set lives. A guarantee stronger than the mechanism gives: name what it detects (a
  64-bit checksum moves when a byte changes or two samples trade places; it does not "pin the goldens bit
  for bit" — T-027's phrase, nitted again in T-028). No gate catches a wrong fact.
## Implementer
- Write the tests the plan's §Tests names, including its operand cases, before reporting. Running
  mutants is the evaluator's job, not yours.
- A comment *you* wrote is as checkable as an assert: if it names a boundary or says what code prints,
  compute the value or paste the output first (T-030's report called `0x0100` "bf16's smallest normal,
  2⁻¹²⁶"; it is 2⁻¹²⁵). A Deviation about a tool's behaviour is the same claim — run the tool and paste it:
  T-035 blamed a 100-column line on `zig fmt` re-wrapping `//!` prose, which `zig fmt` does not do.
## Evaluator
- Read the tool's Mutation section in `round-N/fitness.json` before judging: `run_fitness` gets the
  task base now and runs a pass every implementation round, and hand-planting only covers the lines
  you thought of (T-010's evaluator reported "12 mutants — 12 killed" while the tool's 13th survived).
  It plants only in the `src/` lines the task changed, so a diff in `tests/` or the C generator yields
  0 planted and the judgment is yours alone: plant the data mutants too — flipping one byte of each
  golden `.bin` and swapping a file's two samples is the only check those bytes get (T-028). Every
  survivor needs a verdict: a missing test (name the input that kills it) or an equivalent mutant (say
  why no test can tell — a mutant of a test's own comparison, e.g. `expectEqual(x, x)`). Report counts
  only from runs in this session.
