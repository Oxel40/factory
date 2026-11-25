# Lessons
## All roles
- - - Zig 0.17 is not the Zig most training data shows: when unsure of a std API, grep the standard library source (`zig
  env` prints `lib_dir`) — guessed signatures cost whole rounds. Confirmed 0.17 gotchas: array repeat `**` is gone (use
  `@splat`); `@typeInfo` tags are lowercase (`.int`) and both `@"struct"` and `@"enum"` give `field_names`/`field_values`,
  never `.fields`; `*` and `+` trap on overflow (`panic: integer overflow`) instead of wrapping — a comment saying the
  product "wraps to 92" is false (T-038's nit) — and a range whose start exceeds its end panics the same way, so `for
  (1..n)` dies at `n <= 1`: bound such a loop with a `while` over an explicitly-sized index (T-010's sort, pinned by its
  zero/one-type test); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice: `raw[0..N]`); `std.BoundedArray` is
  gone (no match under `std_dir`) — build a line with `std.fmt.bufPrint(&buf, …)`, which returns the slice (T-064 guessed
  `line.const()` and lost a round); at container scope write `comptime { assert(x); }`, not `comptime assert(x);`; a `for
  (a..b) |x|` variable is `usize`, so `for (2..(count + 1)) |n|` cannot reach a `u16` parameter without `@intCast`
  (T-018's §4 shipped that as a hard compile error). `zig fmt` wraps nothing (not a long call, a trailing comment or `//!`
  prose), so every line is as long as you typed it: keep them ≤ 98 columns by hand and give a long call's arguments named
  locals (T-035 shipped 99-column grids and 100-column prose, exactly on the gate). A test binary writing to stderr makes
  `zig build test` print `failed command: … --listen=-` **while still exiting 0**: read the exit code, not that line
  (T-030).
- - - Zig analyzes only what it references, so a `pub fn` nothing in the tree calls is never compiled (T-018's 148 lines
  of `open`/`close` left every metric green with `mapped.destroy()` planted in them). Code whose caller comes later is
  anchored in the same change — `_ = &open; _ = &close;` in that file's existing `comptime` block, the reason commented,
  deleted when the caller lands; never write the anchor *as* a test: `test { _ = &f; }` asserts nothing and is counted as
  a declaration (T-035's `iq_tables.zig` one, deleted to no effect).
- - - An assert must pin something independent. Before writing one, name the edit to the lines above it that would make it
  fire; if you cannot, delete it. A postcondition loop over the slots the loop just guarded is the same restatement
  whatever justification the plan appends — the independent range is the one the writes cannot reach (`for
  (dimensions[count..]) assert(dim == 1)`, T-005). Round-trips that re-decode with the primitives they just encoded check
  the std pair, not your layout; assert the literal bytes (`target[0] == 'G'`). In a test the independent thing is the
  *fixture*: assert its shape (`assert(fits_size == 102)`, `assert(fits_size > capacity)` — T-007 round 2, the reason its
  boundary case was checkable at all), and prefill a buffer that claim judges with a value the code cannot produce —
  `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));`, a NaN no quant can make, marked `/// Test helper:` (T-031);
  under `@splat(0)` or `undefined` an unwritten slot matches the expected zero by luck. `assertion-density` is
  TigerStyle's 2.0 and fixed: never write a restatement to reach it, and delete the vacuous ones you find. The
  `no-vacuous-asserts` gate (`fitness/analyzer/src/vacuous.zig`) fails the round on any new one it can see; these shapes
  it cannot see stay a judgment: a guard restated a few lines above; a fact the enclosing loop's length gives above it; an
  assert that a `for (ids) |id|` variable lies in the array its predicate scans (T-064's `is_kept(ids, id)`); an argument
  precondition no fixture in the suite can reach (its justification named a *hypothetical* input); an assert on a `*const
  [N]T` parameter's length, whose type already fixes it (T-037's `signs.len == group_indices` went into three files, so
  fix the family): assert a length only on a dynamic slice. Byte arithmetic belongs on the bytes the writer built
  (`position`, a returned slice's `len`), never on the constants that define it. And a fixture's keys are literal strings,
  not the `key_*` constants the code reads: shared constants make a typo agree on both sides (T-009); and a fixture
  *parameter* the output is blind to — perturb it in scratch, and where nothing changes (T-056's `rms_norm_epsilon`,
  100×), pin it to the artifact's own record (its README's `Epsilon:` line). ## Planner
- - - Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment, or §Design prose
  that says one guard runs *before* another. "Refused *before* the count is read" needs a buffer that stops after the
  element id, so the other guard errors differently. "Elements are not validated" needs data a validating implementation
  would reject (`@splat(0)` passes either way). Two guards on one input need an input that trips **both** and expects the
  first guard's error: T-004 fed `row_bytes` only block-aligned over-limit counts, so moving `TooManyElements` below the
  alignment check survived 42 tests. An input tripping one guard proves it too: a divide-first cap survives a
  multiply-first mutant unless some case's true product fits the integer type (`{element_count_max/2+1, 2}` clears both
  caps, `{max, max}` kills it, T-005). In a chain of guards, one both-guards input per *condition*, not per pair: T-008's
  §4 covered `index < 1` against the capacity guard but not the sibling `index > count`, and moving it survived all 83
  tests — a chain of n guards costs n−1 inputs tripping **two adjacent** guards and expecting the earlier one's error:
  every junction §Tests leaves unpinned is a `guard-swap` mutant the tool plants (T-050 lost three; T-059 lost three more
  to a §7 that pinned each count guard *alone*).
- - - Each comparison in §4 needs a test that separates it from the *weakened* guard, not only the missing one: for every
  guard the change adds or makes reachable, §Tests names the input that kills each weakening — direction flipped (`!=` to
  `>`, needing a value on **each** side), the bound moved by one, an extra conjunct, the guard moved one slot along the
  chain. A derived limit against its source (`length - data_start` against `length`, T-007: only a tensor that fits
  `bytes` but not what is left after its offset separates them), one count against the other (fixtures break each symmetry
  in **both** orders, and two same- typed arguments of one call need a fixture where they *differ*: at two shards
  `shard_path(buffer, path, number, count)` has `number == count`, so its swap passed 215 tests), and a weakened bound at
  its degenerate value (T-008's `index > count` survived as `index > count and count != 0`; T-048's `elements == 0`
  because its only 0-element fixture also had `byte_count = 0`). A `>` to `>=` in a first-winner scan needs two elements
  **tied at the winner**: `swiglu.bin`'s single 3-ulp element makes the `worst_index == 585` pin separate nothing, so §7's
  kill claim, copied from `task.md`, went false — re-plant a nit's kill in *this* tree (T-062). An input far past a limit
  pins nothing about where the limit sits: put cases on **both sides of the bound**, the other side *at* the bound and not
  merely under it (T-059's 2 drained and 4 refused against `op_case_count_max = 3` left `walked == max - 1` alive), and
  write the fixture's count as a **literal**, never `limit + 1` — a `limit` mutant moves guard and input together, so
  that §7 item survived `op_aux_count_max = 129`. A *tolerance* bound set to the measurement it judges (an ulp limit)
  is that mutant with its input built in — `worst >= ulp_max / 2` halves with `ulp_max + 1` — so pin it by equality to
  the measured worst (T-082's survivor cost a round). A task's example input only *reaches* its guard; bound it yourself.
- - An assert on a value a caller can hand over turns a documented error into a panic (T-007's `tensor_data` asserts an
  alignment a hand-assembled `File` can violate, and `alignment == 0` divides by zero one line later): where a `pub fn`
  re-checks what `parse` guaranteed, re-check it with an error code and a test.
- - - Nothing the plan declares may be inert: a constant no §4 code reads is dead code the implementer copies — check the
  constants table against the code below it. Every literal the plan dictates is *output*: run one command that prints the
  whole table (offsets, sizes, converted bit patterns) and paste its output verbatim, because a retyped paste is a new
  claim (T-035 retyped a pasted `0x4040404`; T-027 got 2 of 13 hand-computed sizes wrong). A count *labelling* a pasted
  block is a second owner of a fact no gate reads (T-052's §10.1 "38 lines" described 39): paste `wc -l` beside the fence,
  and take every paste and measurement from the scratch state you last *built* — re-run the generator after the last patch
  to its source, paste the file whole with a range recomputed at paste time (`sed -n "1,$(wc -l < $f)p"`, never a
  remembered `431,602p`), and hash the bytes *that* run wrote. A stale paste reads as consistent, so no checker sees it:
  T-050's Appendix A is a `sed -n '431,602p'` of a file its own §6 Check repeats, and its §4.6's nine "measured" checksums
  hashed an earlier build. §6's `Check:` lines are predictions too, each describing the tree *after* its step: run them in
  the scratch copy that already has the appendices applied and paste what they print (T-037's three Checks came out short
  and its `loc` one off — measure the metrics *last*); the base tree is only for a check that untouched text stays put,
  and a cached `zig build test` makes an empty log a false 0, so re- run with a fresh `ZIG_LOCAL_CACHE_DIR`. Never dictate
  text holding a forbidden string (T-025 dictated a comment containing `alignment_max == 4_096` while §7 required that
  grep to return nothing). Where the plan gives a number two owners, only one is measured: T-031's §4.7 prose said `0x4000
  at 19..20` while its test wrote 18 and 19 — dictate such an index as arithmetic (`block * block_bytes + scale_bytes`) so
  the clash shows. So is a comment giving the bit pattern of a constant the same fence declares: print `{x:0>8}` of
  `@bitCast` and paste it, or drop the hex (T-080's `0x3E28_5107` names another f32 than the `0.164161116` beside it,
  whose bits are `0x3E28_19DA`).
- A sweep task is defined by its *class*: run the *gate's own* grep (its `history_refs` patterns catch a paraphrase
  `grep -rnE 'T-[0-9]{3}'` misses) over the tree before §3 and rule every hit (T-023 exempted the hit's own file).
- - - No harness proves anything until an input is shown *reaching* what it guards, and every gate stays green when none
  does. Copying an existing harness copies its guards, and one no input reaches is dead code mutation finds: when §5 says
  "copy its whole shape, do not import it", §7 must carry the template's *refusal tests* too, each with the case that
  trips it (T-030's three unreachable `read_sample`/`check_file` refusals cost two later tasks whole cycles). In a
  generative or fuzz test the *input* needs that proof too: `Smith` replays a `.corpus` entry as its own encoding (first 4
  bytes = a payload length), so a raw file arrives as `bytes[4..]`, magic cut off, and every parser rejects it at byte 0 —
  `fuzz_ok`, `tests` and `mutation_ok` pass while 23 of 32 asserts can never fire (T-054). "Exit 0, `Runs: 250,978`" is
  not the proof: the same scratch log printed `Coverage: 166/13919` (1.19%), so §8 pastes that `Coverage:` line, shapes
  one corpus entry per unit, and §Tests pins each unit with a counter asserted `> 0` after its `fuzz` call.
- - - - A comment the plan dictates is a claim, judged true or false exactly like an assert; compiling the scratch copy
  proves nothing about it. For each one name the line that makes it true, and give a stated position its coordinate
  system: T-025 wrote `// the second tensor sits exactly at that start` for `const second_offset = dup_data_start;` —
  false, a tensor's `offset` is relative to `data_start`, and it cost the round. A superlative names the set it ranks and
  the two numbers that decide it: `// wide enough for one block of the widest block format` on a `[64]f32` was false
  because `tensor_type.zig` prices Q6_K at 256 elements (T-031). A claim about what *another repo or another file*
  contains, or a name the plan merely *uses*, is grepped here, never recalled: every path in §Assumptions/§Files/§Out-
  of-scope comes from `git ls-files`, every "edit this existing file" from reading the file at the task base (T-036 built
  §2, §3 and §9 on files absent from this tree). A `file:NNN` citation is that claim too: copy the number `grep -n` prints
  (T-035's were 4 lines off), and a comment naming *where* an input fails: feed it and quote the error (T-028's
  `TruncatedSample`). The cited line must *write* the value the sentence states: T-080 wrote "`expert_groups` is 1
  (`tests/golden/gen/ops.c:820`)" where :809 assigns 0, :820 only asserts `<= 1u`, and the golden README records
  `expert_group_count: 0`; six of its seven ggml numbers were wrong, one inside the wrong `#elif` branch of it. A
  corrected citation is a *token*: grep the wrong number over every file the plan dictates it into, because the same
  sentence in two appendices is one claim (T-080 fixed `vec.cpp:549` in `src/` and shipped it in the test). A count in a
  comment is a claim about a set the change grows: grep the *phrase* in any number (`grep -nE 'other [a-z]+ quantized
  files'`), not the number the base shows — it repeats four times in a golden table, and T-037's plan fixed the two
  reading "eight" and left "four" and "five" false. Fix every copy in one edit, or state it once where the set lives. A
  quantifier over it (`both`, `every`, `differ only in`) goes false the same way when a member is added, above all the
  copy a plan dictates by widening the smaller case: T-051's "the three files differ only in how much padding they carry",
  where the three data starts are 160, 160 and 128. A guarantee stronger than the mechanism names what it detects: a
  64-bit checksum moves when a byte changes or two samples trade places, not "bit for bit" (T-027, nitted again in T-028),
  and `indexOf(heading, text[0..found])` proves the heading comes *before* the value, not that the value sits in that
  section (T-062's §4.1). No gate catches a wrong fact, so grep the plan for the noun inside each dictated comment; five
  shapes are refuted by the plan itself, no scratch copy: an **order** claim against its line order and the §7 test names
  citing those guards (T-058: "both refused before a byte of the tensor is priced" above its own test "the row price
  before both"); a **digits** claim against the format string the same fence quotes ("seven significant digits" above
  `%.6g`); a **because**-clause about the case *without* the flag, refuted by the appendix's own no-flag row; and the
  **converse** of the premise a probe was chosen to stand for (T-063 dictated all three, and a *count* in a fourth
  disagreed with its own row by one). The fifth is a **provenance** clause: `// four variants of it measured in the plan`
  names a document no reader has and disagreed with the plan dictating it, which records one plant (the phrase came from
  the task text). Cite only an artifact in the tree, or state the boundary the fixture gives: a mean of squares of 336 225
  has f32 ulp 0.03125, so no `epsilon` under ~0.0156 moves `mean + epsilon` (T-062's only nit). ## Implementer
- - - Write every test §Tests names, with its operand cases, before reporting, and run the mutation pass your prompt shows
  with the task's base (the round runs it again; a survivor you found is one already fixed, T-049). Never a whole-tree
  pass (the 900 s stall) nor one backgrounded with `nohup … &` and `sleep` polls: T-050 hit the 4800 s cap inside a `sleep
  120`, the work done and no report. On a test-only diff that pass costs seconds (T-082: 7 mutants, 8 s): round 1 left
  it out and one survivor cost round 2. ## Evaluator
- - - Read the tool's Mutation section in `round-N/fitness.json` before judging: `run_fitness` runs a pass every round on
  the task base, and hand-planting only covers the lines you thought of (T-010: "12 killed" while its 13th survived). It
  plants on changed `src/`/`tests/` lines *outside* test blocks, `comptime` blocks, `/// Test helper` bodies and any
  line holding an `assert(` (T-083: six shape asserts deleted, 387/387 green), plus `golden-byte` mutants on changed
  golden files — so an all-test diff plants only on container-scope constants (T-061: 6) and the rest is your judgment. Plant what it cannot reach: a
  corpus entry that never parses as its unit, a flipped byte of a golden `.bin` (T-028), a deleted comparison call inside
  a test body, or a comparison *helper* neutered to `expectEqual(x, x)`, which takes every check routing through it down
  (T-061). Every survivor needs a verdict: a missing test (name the input that kills it) or an equivalent mutant (say why
  no test can tell, e.g. a mutant of a test's own comparison).