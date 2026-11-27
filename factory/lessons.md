# Lessons
## All roles
- - - Zig 0.17 is not the Zig most training data shows: when unsure of a std API, grep the standard library source (`zig env` prints `lib_dir`) —
  guessed signatures cost whole rounds. Confirmed 0.17 gotchas: array repeat `**` is gone (use `@splat`); `@typeInfo` tags are lowercase (`.int`) and
  both `@"struct"` and `@"enum"` give `field_names`/`field_values`, never `.fields`; `*` and `+` trap on overflow (`panic: integer overflow`) instead
  of wrapping — a comment saying the product "wraps to 92" is false (T-038's nit) — and a range whose start exceeds its end panics too, so `for
  (1..n)` dies at `n <= 1`: bound it with a `while` over an index (T-010's sort); `std.mem.readInt`/`writeInt` take `*const [N]u8` (from a slice:
  `raw[0..N]`); `std.BoundedArray` is gone — build a line with `std.fmt.bufPrint(&buf, …)`, which returns the slice (T-064 guessed `line.const()` and
  lost a round); at container scope write `comptime { assert(x); }`, not `comptime assert(x);`; a `for (a..b) |x|` variable is `usize`, so `for
  (2..(count + 1)) |n|` cannot reach a `u16` parameter without `@intCast` (T-018's §4 shipped that as a hard compile error). `zig fmt` wraps nothing
  (not a long call, a trailing comment or `//!` prose), so every line is as long as you typed it: keep them ≤ 98 columns by hand and give a long
  call's arguments named locals (T-035's 99-column grids, exactly on the gate). A test binary writing to stderr makes `zig build test` print `failed
  command: … --listen=-` **while still exiting 0**: read the exit code (T-030); and a *passing* `zig build test --summary all` prints no test counts,
  only `N/N steps succeeded` — so a `Check:` line predicting `577/577 tests passed` quotes a line no tool prints (T-089).
- - - Zig analyzes only what it references, so a `pub fn` nothing in the tree calls is never compiled (T-018's 148 lines of `open`/`close` left every
  metric green with `mapped.destroy()` planted in them). Code whose caller comes later is anchored in the same change — `_ = &open; _ = &close;` in
  that file's existing `comptime` block, the reason commented, deleted when the caller lands; never write the anchor *as* a test: `test { _ = &f; }`
  asserts nothing and is counted as a declaration (T-035's `iq_tables.zig` one, deleted to no effect).
- - - An assert must pin something independent. Before writing one, name the edit to the lines above it that would make it fire; if you cannot, delete
  it. A postcondition loop over the slots the loop just guarded is the same restatement whatever justification the plan appends — the independent
  range is the one the writes cannot reach (`for (dimensions[count..]) assert(dim == 1)`, T-005). Round-trips that re-decode with the primitives they
  just encoded check the std pair, not your layout; assert the literal bytes (`target[0] == 'G'`). In a test the independent thing is the *fixture*:
  assert its shape (`assert(fits_size > capacity)`, T-007 round 2), and prefill a buffer that claim judges with a value the code cannot produce —
  `const unwritten: f32 = @bitCast(@as(u32, 0xFFFF_FFFF));`, a NaN no quant can make, marked `/// Test helper:` (T-031); under `@splat(0)` or
  `undefined` an unwritten slot matches the expected zero by luck. Never write a restatement to reach TigerStyle's fixed
  2.0 assert density. The `no-vacuous-asserts` gate (`fitness/analyzer/src/vacuous.zig`) fails the round on any new one it
  can see; these shapes it cannot see stay a judgment: a guard restated a few lines above; a fact the enclosing loop's length gives above it; an
  assert that a `for (ids) |id|` variable lies in the array its predicate scans (T-064's `is_kept(ids, id)`); an argument precondition no fixture in
  the suite can reach (its justification named a *hypothetical* input); an assert on a `*const [N]T` parameter's length, whose type already fixes it
  (T-037's `signs.len`, three files: fix the family): assert a length only on a dynamic slice, and put a fact the compiler can refuse — two container-scope constants compared, a `.len` equality over two fixed-length arrays, `@sizeOf` of fixed types, a runtime `for` over a const table — in `comptime { … }` (T-107, four nits in one file). Byte arithmetic belongs on the bytes the writer built
  (`position`, a returned slice's `len`), never on the constants that define it. And a fixture's keys are literal strings, not the `key_*` constants
  the code reads: shared constants make a typo agree on both sides (T-009); and a fixture *parameter* the output is blind to — perturb it in scratch,
  and where nothing changes (T-056's `rms_norm_epsilon`, 100×), pin it to the artifact's own record (its README's `Epsilon:` line). ## Planner
- - - Every claim the plan makes needs an input that distinguishes it — in a test name, a test comment, or §Design prose that says one guard runs
  *before* another. "Refused *before* the count is read" needs a buffer that stops after the element id, so the other guard errors differently.
  "Elements are not validated" needs data a validating implementation would reject (`@splat(0)` passes either way). Two guards on one input need an
  input that trips **both** and expects the first guard's error (T-004 fed `row_bytes` only block-aligned over-limit counts, so moving
  `TooManyElements` below the alignment check survived 42 tests). An input tripping one guard proves it too: a divide-first cap survives a
  multiply-first mutant unless some case's true product fits the integer type (T-005). A chain of n guards costs n−1 inputs tripping **two adjacent**
  guards and expecting the earlier one's error: T-008's §4 covered `index < 1` against the capacity guard but not the sibling `index > count`, and
  moving it survived all 83 tests. Every junction §Tests leaves unpinned is a `guard-swap` mutant the tool plants (T-050 three; T-059 three more to a
  §7 pinning each alone). A validator that answers an **enum of verdicts** makes one fixture per verdict look complete and pin no junction: T-095's §4.3 wrote "order of the checks is part of the contract", gave all eight `Cover` verdicts an input of their own, and two adjacent guards could still swap with `zig build test` at 29/29 — count the junctions in the appendix's own guard chain (guards − 1) and give each one input that trips **both** guards and expects the earlier verdict.
- - - Each comparison in §4 needs a test that separates it from the *weakened* guard, not only the missing one: for every guard the change adds or
  makes reachable, §Tests names the input that kills each weakening — direction flipped (`!=` to `>`, needing a value on **each** side), the bound
  moved by one, an extra conjunct, the guard moved one slot along the chain. A derived limit against its source (`length - data_start` against
  `length`, T-007: only a tensor that fits `bytes` but not what is left after its offset separates them), one count against the other (fixtures break
  each symmetry in **both** orders, and two same-typed arguments of one call need a fixture where they *differ*: at two shards `shard_path(…, number,
  count)` has `number == count`, so its swap passed 215 tests), and a weakened bound at its degenerate value (T-008's `index > count` survived as
  `index > count and count != 0`; T-048's `elements == 0` because its only 0-element fixture also had `byte_count = 0`). A `>` to `>=` in a
  first-winner scan needs two elements **tied at the winner** (`swiglu.bin`'s single 3-ulp element made T-062's `worst_index == 585` pin separate
  nothing, and its §7 kill claim copied from `task.md` went false). An input far past a limit pins nothing about where the limit sits: put cases on
  **both sides of the bound**, the other side *at* the bound and not merely under it (T-059's 2 drained and 4 refused against `op_case_count_max = 3`
  left `walked == max - 1` alive), and write the fixture's count as a **literal**, never `limit + 1` — a `limit` mutant moves guard and input
  together, so that §7 item survived `op_aux_count_max = 129`. A *tolerance* bound set to the measurement it judges (an ulp limit) is that mutant with
  its input built in — `worst >= ulp_max / 2` halves with `ulp_max + 1` — so pin it by equality to the measured worst (T-082's survivor cost a round).
  A task's example input only *reaches* its guard; bound it yourself, and pin an arithmetic *order* (scale the sum once, not each term) at a count
  that is not a power of two: with `stream_count = 4` and `inverse = 1/4`, distributing the scale is bit-identical, so T-087's one surviving hand
  plant needed a 3-stream case to separate `16666667` from `16666668`. The same binds a header that claims two multiplies are not fused: §Tests needs a row whose pins *differ* between the associations, found by planting the variant — T-098's `{3, 4}` and `{1, 2, 3, 4}` rows made `(value * row_scale) * scale` and `value * (scale * row_scale)` print alike, so that hand plant survived `523/523` until a `{2, 3, 6}` row, and no operator reassociates, so the tool never shows it.
- - An assert on a value a caller can hand over turns a documented error into a panic (T-007's `tensor_data` asserts an alignment a hand-assembled `File`
  can violate, and `alignment == 0` divides by zero one line later): where a `pub fn` re-checks what `parse` guaranteed, re-check it with an error code and a test.
- - - Nothing the plan declares may be inert: a constant no §4 code reads, or a file-scope `const X = mod.X;` alias no call in that file uses, is dead
  code the implementer copies — check the table *and* the alias lines against the code below it (T-091's three "the shared three" alias comments left
  one alias unread in each of three files that use two). Every literal the plan dictates is *output*: paste one command's output for the whole table
  (offsets, sizes, converted bit patterns), never a retyped paste (T-035 retyped `0x4040404`; T-027 got 2 of 13 hand-computed sizes wrong). A count
  *labelling* a pasted block is a second owner of a fact no gate reads (T-052's §10.1 "38 lines" described 39), and so is a §6 `path 683 -> 647` pair
  — both sides are `wc -l` output, the before side `git show <base>:path | wc -l` (T-092's said 683 and 337 for files holding 625 and 591, and its
  header's base commit `16047e2` is no object in this repo: paste `git rev-parse --short HEAD` into that header, never a remembered hash). And take
  every paste from the scratch state you last *built*: re-run the generator after the last patch, recompute the range at paste time (`sed -n "1,$(wc
  -l < $f)p"`, never a remembered `431,602p`, T-050), and hash those bytes — a stale paste reads as consistent. A retry that only *appends* fences inherits the head's stale counts, so re-derive §3's line counts, §4's pasted sweeps and §6's `git diff --numstat` from the fences it just wrote (T-108: the head
  said 585 lines, 15 `pub`, `15 1813` and printed `rope_section_count: u64`, its fences and the tree 582, 13, `13 1814` and `u32` — seven deviations). §6's `Check:` lines are predictions too, each describing the tree *after* its step: run them in the scratch copy that already has the appendices applied and paste what they print
  (T-037's came out short; measure the metrics *last*); and where a file has a whole-file appendix that fence *is* the tree for a text check, so grep the fence: T-109's three `wc -l` checks matched its fences exactly (609/1520/1533) yet it hand-computed `grep -c '^test ' src/model/config_test.zig -> 42` for a fence holding 53; the base tree is only for a check that untouched text stays put, and a cached `zig build test`
  makes an empty log a false 0, so re-run with a fresh `ZIG_LOCAL_CACHE_DIR`. Once the orchestrator has applied the plan's appendices
  (`plan_files_applied`), `HEAD` *is* the changed tree: a dictated `git show HEAD:path` then diffs the moved file against itself and `mutate.sh … HEAD`
  plants nothing, so every "before" command names the task base hash, and "the change is still uncommitted" is a plan claim about the factory to check,
  not a free one (T-067's §2, §6 step 9, I1). Never dictate text a grep rejects — the greps are a fixed set,
  `fitness/manifest.json`'s own patterns plus §7's (T-025 dictated `alignment_max == 4_096` while §7 grepped it away; T-091's appendices dictated the
  task id twice and lost a fitness re-run). Where the plan gives a number two owners, only one is measured: T-031's §4.7 prose said `0x4000 at 19..20`
  while its test wrote 18 and 19 — dictate such an index as arithmetic (`block * block_bytes + scale_bytes`) so the clash shows. So is a §7 item that
  restates operands its Appendix fence already holds: T-087's §7 disagreed with its own fence on 9 of 12 cases and the evaluator paid to audit the
  pairs — §7 names the case, the fence owns the operands. So is a comment giving the bit pattern of a constant the same fence declares: print
  `{x:0>8}` of `@bitCast` and paste it, or drop the hex (T-080's `0x3E28_5107` names another f32 than the `0.164161116` beside it: `0x3E28_19DA`).
  An appendix fence is graded *code*, not a quote: `zig ast-check` it and `awk 'length > 100'` it before the plan is saved, because the orchestrator applies it verbatim and the fixed gates then fail on the plan's own commit (T-095's Appendix A shipped two 101-column comment lines; `plan_problems` said 0 and the round opened by repairing them). It is graded code *semantically* too: where such a fence tallies something against a formula, trace every term of the formula to the line that writes it — T-106's `build_fixture` asserted `entries == fixture_entry_count - omitted + added` while its loop counted only the `fixture_specs` rows, so the first §7 case with an added key panicked at the plan's own commit and the implementer rewrote the plan's code.
- A sweep task is defined by its *class*: run the *gate's own* grep (its `history_refs` patterns catch a paraphrase `grep -rnE 'T-[0-9]{3}'` misses)
  over the tree before §3 and rule every hit (T-023). A task that *enumerates* its instances is a sweep too: T-096 named "four pinned counts", its §2
  listed those four, and grep of the *shape* — a bare two-digit count in a comment, in every file in scope — found a fifth that goes false when a field is added.
- - - No harness proves anything until an input is shown *reaching* what it guards, and every gate stays green when none does. Copying an existing
  harness copies its guards, and one no input reaches is dead code mutation finds: when §5 says "copy its whole shape, do not import it", §7 must
  carry the template's *refusal tests* too, each with the case that trips it (T-030's three unreachable refusals cost two later tasks whole cycles).
  In a generative or fuzz test the *input* needs that proof too: `Smith` replays a `.corpus` entry as its own encoding, so a raw file arrives
  payload-only and every parser rejects it at byte 0 — `fuzz_ok` and `mutation_ok` pass with 23 of 32 asserts unable to fire (T-054). "Exit 0, `Runs:
  250,978`" is not the proof — the same log printed `Coverage: 166/13919` (1.19%), so §8 pastes that `Coverage:` line and §Tests pins each unit with a
  counter asserted `> 0`. A number a *shell* computes needs the reverse probe: break its input and show the run *stop* — `set -euo pipefail` catches
  neither a `$(wc -c < "$missing")` inside `$(( ))` nor a list that is not the set, so T-092's `run.sh` summed `ops_gen` (the programs it *builds*,
  not the ones a later loop *runs*) and a name with no `.bin` left the total untouched, wrote "The 10 .bin files … 2 837 244 bytes" into the README
  and exited 0.
- - - - A comment the plan dictates is a claim, judged true or false exactly like an assert; compiling the scratch copy proves nothing about it. For
  each one name the line that makes it true, and give a stated position its coordinate system (T-025's `// the second tensor sits exactly at that
  start` for `const second_offset = dup_data_start;` — a tensor's `offset` is relative to `data_start`, and it cost the round). A superlative names
  the set it ranks and the two numbers that decide it (T-031's `[64]f32` "widest block format", while `tensor_type.zig` prices Q6_K at 256). A claim
  about what *another repo or another file* contains is grepped here, never recalled: every path in §Assumptions/§Files/§Out-of-scope comes from `git
  ls-files`, every "edit this existing file" from reading the file at the task base (T-036). So is a claim about what the **real model file** holds — read it from that file (the product's `app inspect`, or a bounded KV dump in `$TMPDIR`), never inferred from what the reference tolerates — and about what the reference *does*, which comes from the lines that do it: T-106 twice wrote that shard 1 has no `qwen4exp.ple.image_token_id` when the file holds it as `uint32` 248056, and put "PLE injects at layer 0" where `qwen4exp.cpp:73-77` reads a list of layer indices (the file's holds 1); the implementer measured both and rewrote three dictated sentences. A §5 *template* named for a convention and a field §7
  cites as evidence are that claim too — grep the convention and the name in the file named (T-094 offered `conv1d_test.zig` as the `u32`-widths
  model, where it writes `window_values: u64`, and credited `dense_attn_test.zig` with an `input_checksum` it does not hold). A `file:NNN` citation is
  that claim too: copy the number `grep -n` prints (T-035's were 4 lines off) — a `file:a-b` **range** is two claims at its ends, which `grep -n`
  cannot see: print both endpoints and check each is the first/last line the sentence names (T-088 shipped `:1099-1108` for a rule that ends at 1109
  and `:1110-1122` for one that starts at 1112, one wrong range copied into four places) — and the cited line must *write* the value the sentence
  states (T-080 cited `ops.c:820` for "`expert_groups` is 1" where :809 assigns 0 and :820 only asserts `<= 1u`) — and where this repo already cites
  that reference line elsewhere, grep the *formula* here first: T-089 dictated `qwen4exp.cpp:94` (a blank line) for a formula its own
  `ple_rows_test.zig:40` cites at `:95`); a comment naming *where* an input fails: feed it and quote the error the build prints (T-028's
  `TruncatedSample`; T-096's postcondition comment described an assert a short table trips, where `non-matching for loop lengths` fails the build). A
  corrected citation is a *token*: grep the wrong number over every file the plan dictates it into — the same sentence in two appendices is one claim
  (T-080's `vec.cpp:549`). A reference **symbol name** is that claim too, and `citations_bad` cannot see it — it checks line numbers only: T-098's plan dictated `ggml_sign`, `op_sign` and `build_attn_linear_prepend_edges`, and the checkout holds `ggml_sgn`, `op_sgn` and `build_layer_attn_linear` (`grep -rn` the identifier itself). A count in a comment is a claim about a set the change grows: grep the *phrase* in any number, not the number the base
  shows — it repeats across a golden table, and T-037 fixed the two reading "eight" and left "four" and "five" false. Name the set a count covers:
  "the eight .bin files of this directory" holds while "this run writes" is 21 (T-084). A quantifier (`both`, `every`, `differ only in`) goes false
  the same way: T-051's three files "differ only in padding", starts 160, 160, 128. So is a set named by what its members share: grep that builder's
  call sites for what each expects (T-068's three named errors: two belong to another fixture). In a *move* task the one new
  text is that shape: a `//!` header re-flows the base banner's prose, so a quantifier already false in the banner ships into
  the new file (T-067's "Every tensor these tests hand to `dequantize_rows`"); and a `//!` header written *fresh* for that new file is the same claim about the *moved* set, whose members the plan's own fence holds — grep every `test` body in that block for the calls the sentence names and write the exceptions into it (T-108's `config_test.zig`: "every one builds a metadata-only GGUF … Each test declares its own `fixture_buffer_bytes` buffer", 39 of 41 true, false for the one comparing the two read tables and the one handed a hand-built `Ple` to `check_ple_head_ranges`), because a §9 that freezes the moved comments leaves no other hand to fix it. A guarantee stronger than the mechanism names what it detects: a
  64-bit checksum moves when a byte changes or two samples trade places, not "bit for bit" (T-027), and `indexOf(heading, text[0..found])` proves the
  heading comes *before* the value, not that the value sits in that (T-062's §4.1); and a stage-then-copy guarantee covers only the steps *before* the
  copy, so "a run that stops in the middle leaves its destination exactly as it found it" goes false when the copy itself fails (T-093's nit, refuted
  by a destination `chmod 000`). No gate catches a wrong fact, so grep the plan for the noun inside each dictated comment; nine shapes are refuted by
  the plan itself, no scratch copy: an **order** claim against that fence's line order and §7's test names (T-058's "both refused before a byte of the
  tensor is priced" above its own test "the row price before both"); a **digits** claim against the format string the same fence quotes ("seven
  significant digits" above `%.6g`); a **because**-clause about the case *without* the flag, refuted by the appendix's own no-flag row; the
  **converse** of the premise a probe was chosen to stand for (T-063 dictated all three); a **provenance** clause naming a document no reader has
  (T-062's `// four variants of it measured in the plan`, against a plan recording one plant); a **ratio** whose two numbers sit in that same fence
  (`// the first row is a thousand times the second` beside its own `0.0011999995` and `1.1313708`, T-087); and a **domain** claim — a distance over
  "any value of class C" is refuted by the *extreme* member of C, often one the same file already computes (T-091's "over two billion steps from any
  finite value" beside its own `ulp_order(-std.math.floatMax(f32))`, 8 388 608 apart); and a **slot** name over a flat array against the index formula
  the same plan prints (T-088's `// head 15 is the last head of the last token` under `rows[i*head_count + h]`: index 15 is head 15 of *token 0*, the
  last token's is 47); and a **producer's own arithmetic** claim — a comment saying a fixture is what some producer would build is refuted by that producer's formula, which the plan pastes in another appendix: T-109 dictated `heads_per_ngram = 3; // the count `read_ple` would derive 6 heads from` while its own Appendix A holds `check_ple_counts` deriving `(ngram_size - 1) * heads_per_ngram`, 9 at that fixture's `ngram_size = 4`. Where a task merges duplicated text, `diff` the copies first: they disagreed and both sides were false (T-091's "two billion"
  against "four billion"), and that diff lists the claims to measure. Cite only an artifact in the tree, or state the boundary the fixture gives: a
  mean of squares of 336 225 has f32 ulp 0.03125, so no `epsilon` under ~0.0156 moves it (T-062's only nit). Two more shapes the plan settles by itself: a comment that **quotes a tool message** is pasted from the command that prints it, never paraphrased (T-095 dictated `error: file exists in modules 'quant' and 'ops'`; the build prints `'ops' and 'quant'`), and a base comment that still holds is kept word-for-word — rewriting it authors a new claim (T-095's Appendix F turned `// one value per four bytes` into a false sentence about which case the count covers; the implementer restored the base text). §9's exclusions are written last and cover *prose*: grep the name the change removes or re-points over the whole tree, not only the files its appendices touch, because a comment in an untouched file describes the state the change ended — T-095 re-pointed every golden module's `quant` import at `src/ops.zig` and left `// build.zig points this at src/quant.zig` standing in three §9-forbidden files, so the implementer edited forbidden files and the diff ran 12 product paths where §3 said "no other file changes". Write that sentence last as well, and leave out what the contract itself needs: `tests/equivalent_mutants.jsonl` is where a claimed-equivalent mutant goes, so T-106's "`tests/**` stay as they are" forced a deviation to append one line, and T-109 wrote the same sentence against a task whose own acceptance names that file (there the implementer appended the line without deviating, so only the evaluator saw that the plan was the wrong party): write it as "`tests/**` except `tests/equivalent_mutants.jsonl`, where a claimed-equivalent mutant line may be appended" — and a count over a numbered list counts what *runs*: its "the 13 tests of §7" counted §7's `$TMPDIR` probe, so twelve tests landed. And a comment that states what a **variant** of the code answers (`// dividing that sum by 5 answers 0.6776`) is a measurement of that variant planted and run, never arithmetic: both hands got it wrong in one task — the plan dictated `0x3F2D_166C, 0.6776`, the implementer's rewrite then shipped `0.4`/`0x3F4C_CCCC` beside "the pinned `0x3FE4_F92E`", a pattern nowhere in the file, and round 2 paid (T-098). A pattern named as "the pinned" one must be a pin in that file, and check the arithmetic inside your own paste: `1/sqrt(6.0000002)` printed beside `0.4` is the tell it was typed, not run. ## Implementer
- - - Write every test §Tests names, with its operand cases, before reporting, and run the mutation pass your prompt shows, once, with the task's base
  (the round runs it again; a survivor you found is one already fixed, T-049): ~15 s per mutant, so **one** call over all named files with
  `MUTATION_BUDGET_S` sized to it, never one per file (per-file reach comes from `analyzer --mutants <file>`, seconds), and never a second pass over a
  tree the plan's base-tree run already proved (T-068: seven passes, 2 565 s of 6 052 s). Never a whole-tree pass (the 900 s stall) nor one backgrounded
  with `nohup … &` and `sleep` polls: T-050 hit the 4800 s cap inside a `sleep 120`, the work done and no report. A `tmux` job polled by `for i in $(seq 1 200); do sleep 5; done` inside one call is the same failure: T-098's round-1 implementer wrapped a mutation pass that had died mid-run that way and was stopped at 900 s idle having changed nothing (status 3, 1130 s and a retry lost), while that same command re-run later finished in 142 s — a pass that dies is re-run, not wrapped. On a test-only diff that pass costs
  seconds (T-082: 7 mutants, 8 s): round 1 left it out and one survivor cost round 2. Claim an equivalent mutant by **appending** to `tests/equivalent_mutants.jsonl` (`cat >>"$f" <<'EOF'`), never by rewriting it: it holds every earlier task's claim, and T-106's `write` replaced its 12 lines, which came back only from `git show <base>:tests/equivalent_mutants.jsonl`. That claim's *reason* is graded like its JSON: every fact it states about the code comes from the line that writes it, not from recall — T-109's accepted claim shipped "`ple_rows_min` seeds least to `maxInt(u64)`" into that file where `weights.zig:697` is `var least: u64 = 0;`. The same rule reads your `Deviations`: a number there is a command run on both variants, never an impression (that run's Deviation 3 said `derived` "measures 74 lines and `fn_lines_max` fails"; measured, it is 69 either way and the real break was `line_length_max` 101). ## Evaluator
- - - Read the tool's Mutation section in `round-N/fitness.json` before judging: `run_fitness` runs a pass every round on the task base, and hand-planting
  only covers the lines you thought of (T-010: "12 killed" while its 13th survived). It plants on changed `src/`/`tests/` lines *outside* test blocks,
  `comptime` blocks, `/// Test helper` bodies and any line holding an `assert(` (T-083: six shape asserts deleted, 387/387 green), plus `golden-byte`
  mutants on changed golden files — so an all-test diff plants only on container-scope constants (T-061: 6), and a diff of declarations only plants
  *nothing* (T-092: 0 planted, `no-surviving-mutants` passed on nothing); the rest is your judgment. Plant what it cannot reach: a corpus entry that never
  parses as its unit, a flipped byte of a golden `.bin` (T-028), a deleted comparison call inside a test body, or a comparison *helper* neutered to
  `expectEqual(x, x)`, which takes every check routing through it down (T-061). On a byte-for-byte *move* of test code it plants almost nothing (T-067: 1
  in a 915-line diff, 6 invalid), so plant the move: delete the area root's `_ = @import(...)` registration and count the tests that stop compiling, swap
  the two offsets the fixture writer passes, drop one `defer` inside a `test` block. Every survivor needs a verdict: a missing test (name the input that
  kills it) or an equivalent mutant (say why no test can tell, e.g. a mutant of a test's own comparison).
