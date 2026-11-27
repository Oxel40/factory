VERDICT: REVISE

The five array reads, their guards, `injects_ple` and the fixture writer do what the task and plan
ask, and I verified the real-model half of the acceptance myself. Two things the gates cannot see
are wrong, both in `src/model/config.zig`, and both are cheap to fix.

1. **`src/model/config.zig:395` — a GGUF value makes the product panic, and the doc comment at
   `:384` says the opposite.** The guard is
   `if (size == 0 or offset > ple_head_range_max or offset + size > ple_head_range_max)`, and the
   port dropped the reference's third conjunct — `qwen4exp.cpp:118` checks
   `head_vocab_sizes[h] > INT32_MAX` *before* summing (`:116-119`), which is exactly why the
   reference's sum cannot wrap. Here nothing bounds `size` before `offset + size`, and both come
   straight out of `uint64` array elements (`read_ple:375-376`), so a hostile shard answers a
   panic, not an error. Measured this session in a copy of `src tests build.zig build.zig.zon`
   under `$TMPDIR` with a test calling `check_ple_head_ranges` on `head_count = 1`,
   `head_offsets[0] = 2_147_483_647` (== `ple_head_range_max`, so the `>` is false) and
   `head_vocab_sizes[0] = std.math.maxInt(u64)`: `zig build test` **exits 1** with
   `thread panic: integer overflow … config.zig:395:64: in check_ple_head_ranges`. The same panic
   fires with `head_offsets[0] = 1`. Do: add the reference's conjunct —
   `size == 0 or offset > ple_head_range_max or size > ple_head_range_max or`
   `offset + size > ple_head_range_max` (wrap onto a second line: `line_length_max` is 100) — and
   delete the false half of `:384` ("The sum is taken in `u64`, so the addition cannot wrap": Zig
   traps on overflow). I ran that fix: `zig build test` exits 0, all tests pass, no panic. Then pin
   it, because no test reaches it today: the fixture cannot express the input
   (`Element_at.value` is `i64`, `config.zig:743`), so call the function directly the way the new
   sentinel test at `config.zig:2276` calls `get_int_array` — `head_count = 1`,
   `head_offsets[0] = ple_head_range_max`, `head_vocab_sizes[0] = std.math.maxInt(u64)`,
   `expectError(error.PleHeadRangeInvalid, check_ple_head_ranges(&ple))`. That input also **refutes
   the equivalence claim** added at `tests/equivalent_mutants.jsonl` for the `:395` boundary mutant:
   with `>=` the mutant short-circuits and answers `PleHeadRangeInvalid` where the committed code
   panics (I ran both — mutant exits 0, committed tree panics). After the fix the claim becomes
   sound (with `size > ple_head_range_max` present, both answer at `offset == max` before any sum),
   so keep it with that reason, or drop the line.

2. **`src/model/config.zig:201, 208, 210` — the change breaks two build modes no gate compiles.**
   The three `Ple` field defaults are `if (std.debug.runtime_safety) @splat(0) else @compileError(…)`
   (the plan's Appendix C text). Measured in the copy: `zig build -Doptimize=ReleaseFast` and
   `-Doptimize=ReleaseSmall` both fail with 2+ errors, first at `src/model/config.zig:201:54:
   error: layer_multipliers unset`; Debug and ReleaseSafe pass. Writing the three defaults as a
   plain `= @splat(0)` makes `zig build -Doptimize=ReleaseFast` exit 0 with the rest of the tree
   untouched, and the full suite still passes — so these three lines are the only ReleaseFast
   blocker, and the base tree built fine in that mode. Do: `= @splat(0)` (with a comment saying the
   zero is what a hand-assembled `Ple` carries, since `read_ple` zeroes its own). If the humans
   want the compile-time "you must fill these fields" guarantee, it needs a different spelling than
   a `runtime_safety` branch, because that flag is false in exactly the modes that ship.

## Nits (non-blocking)

- `src/model/config.zig:811-812`: `assert(rope_section_count <= array_elements_max)` and
  `assert(ple_layer_count <= array_elements_max)` compare two constants (4 ≤ 64, 1 ≤ 64), so they
  can never fire, and they sit in `array_element_count` after its three early returns without
  checking the `count` that function returns. `docs/TIGER_STYLE.md` puts compile-time relationships
  in `comptime assert`: move both into a `comptime { … }` block next to `array_elements_max`
  (`config.zig:819`), which keeps the assertion count where the density gate is (2.0108 against a
  floor of 2.0).
- `src/model/config.zig:391`: `assert(ple.head_offsets.len == ple.head_vocab_sizes.len)` is fixed
  by the types — both fields are `[ple_head_count_max]u64` (`config.zig:208, 210`) — so it can never
  fire at runtime; same for `assert(@sizeOf(field.bits) == @sizeOf(T))` at
  `src/gguf/builder.zig:207`, which is a fact the `switch` above it establishes. Make both
  `comptime assert`s (or fold the `Ple` one into a `comptime` block beside the fields); keep
  `config.zig:390`, whose `head_count` is a runtime number.
- `src/model/config.zig:838-845`: the `.wrong_element_type` and `.element_type_at_count` branches
  return the *other* width's scratch without ever writing it, and `build_fixture` declares those
  scratches `undefined` (`config.zig:1113-1114`) — so a broken row's element bytes are
  uninitialized memory, and the claim that the row is "the right number of the wrong kind of
  element, and nothing else about it wrong" is true only of the header. No test reads those bytes
  today (the type guard in `get_int_array:418` precedes any decode), but a later test that inspects
  a broken row would be non-deterministic. Prefill both scratches with a value the fixture never
  holds (e.g. `@splat(std.math.maxInt(i32))` / `@splat(std.math.maxInt(u64))`, marked
  `/// Test helper:`), or write the row's own values at the other width.

## Plan conformance

- `git diff e2b2766 --` touches exactly `src/gguf/builder.zig`, `src/gguf/metadata.zig`,
  `src/model/config.zig` and `tests/equivalent_mutants.jsonl` (§3). No scope creep; the `pub` on
  `array_header_size_bytes` is Appendix B's own diff.
- Appendix A applied **byte-identical** (`diff` of the plan fence against `src/gguf/builder.zig`:
  empty). Appendix C applied with 10 hunks; I diffed the fence against the committed file and read
  all ten. Each is a measured correction, not a free rewrite: (a) `:233-234` and `:651-652` replace
  the plan's false "four `int32` sections summing to the `rope_dimension_count`" — the sections sum
  to 32 while this file's `rope_dimension_count` is 64, and I confirmed both in the real shard
  (11+11+10+0) and at `fitness/holistic/inspect.expected:12` (`rope_dimension_count = 64`);
  (b) the byte-map test's prose and `other_name` (`:1195-1230`) recompute the alignment steps for
  `fixture_infos_end = 2021`: dropped 1973 → 1984 (64 = two steps below 2048), longer 2053 → 2080
  (one step), halved 1957 → 1984 (two steps) — all three re-derived correctly by hand, and the
  plan's 29-byte `other_name` would land the entries at 2042, padded back to 2048, i.e. the case
  would no longer leave the window, so lengthening it to 40 bytes is required.
- All five `## Deviations from the plan` items audited against `plan.md`. Four check out. Deviation
  3 cites **"Appendix F", which this plan does not have** (`grep -n "^## Appendix"` gives A at
  plan.md:424, B at 1095, C at 1115); the text it quotes is Appendix C's fence at its lines 911-914,
  which does contain the ungrammatical "at a count / comes from another key" the deviation says it
  repaired, and the base sentence is kept word-for-word. Wrong citation, right action — no phantom
  file was edited, because no Appendix F file exists to edit.
- Predicted `tests 488` (§7, §3) against 489 delivered: the one extra declaration is the
  `get_int_array` sentinel test at `config.zig:2276`, added to kill a planted mutant. That is the
  mutation gate's demand, in an allowed file, not creep.

## Acceptance, verified by my own probe

I built a `$TMPDIR` probe that memory-maps shard 1 (`.populate = false`), parses it with the
product's `gguf.parse` and calls `model.config.from_metadata` on the changed tree:

```
qwen4exp.rope.dimension_sections: type=int32 count=4 [11, 11, 10, 0]
qwen4exp.ple.layers:              type=int32 count=1 [1]
qwen4exp.ple.layer_multipliers:   type=uint64 count=3 [23703573157769, 20109073645365, 8052911324071]
qwen4exp.ple.head_offsets:        type=uint64 count=16 [0, 20000003, … 300001275]
qwen4exp.ple.head_vocab_sizes:    type=uint64 count=16 [20000003, … 20000171]
config: block_count=48 layers=1 ngram=3 heads=8 head_count=16 sections=11,11,10,0
        injects_ple(1)=true kind1=delta_net kind0=delta_net
```

So the fixture's five rows are the real shard's values element for element (acceptance item 1), the
PLE layer really is 1 and it really is a DeltaNet layer (item 2), and `layer 0` is DeltaNet too —
which is what the new layer-0 case at `config.zig:2161-2170` pins. Item 3 (`app inspect` unchanged)
rests on the `real-model-inspect` gate plus a diff that touches no `src/cli/` file.

## Mutation (measured this session)

- Tool's pass: 60 planted, 13 did not compile, **58/58 killed**, 2 claimed equivalent. Unlike a
  comment-only diff, this gate carried information.
- I judged both claims: `fixture_buffer_bytes 3_072 → 3073` holds (every use of the constant is the
  capacity itself or the two asserts at `:905` and `:1030`; no test compares against 3072, and the
  earlier `2_048 → 2049` claim at the base was accepted for the same reason). The `:395` boundary
  claim does **not** hold — see item 1.
- Hand plants the operators cannot reach, all in the copy: (a) delete `@memset(out[count..], 0)` in
  `get_int_array:429` → the suite fails (killed, by the sentinel test); (b) the overflow input of
  item 1 → panics, exit 1; (c) `= @splat(0)` for the three `Ple` defaults → ReleaseFast builds and
  the suite passes, which localizes item 2 to those three lines; (d) swapping which key fills which
  field (`key_ple_head_offsets` into `head_vocab_sizes`) is killed by the value asserts at
  `config.zig:2077` and `:2224`, so I did not need to plant it.
- Not a gap: swapping only the *order* of the two per-head `get_int_array` calls (`:375-376`) is
  semantically identical — nothing sits between them that either reads — so no test can pin it, and
  the comment "in the order the reference reads them" is true: the reference reads offsets at
  `qwen4exp.cpp:113` and vocab sizes at `:114`.

## Notes

- The `>=` to `>` confusion in my own first probe is worth recording for the retro:
  `ple_head_range_max` is `maxInt(i32)` = 2 147 483 647, not `maxInt(u32)`, so an
  `offset = 4_294_967_295` probe trips the second conjunct and never evaluates the sum. A probe
  for that guard has to name `ple_head_range_max` itself.
- The test binary writes to stderr, so `zig build test` printed `failed command: … --listen=-`
  while exiting 0 in a passing run, and printed nothing at all in another. Every exit code above
  came from the un-piped command.
- Acceptance's "an error naming the key" is met in the plan's sense (one `Config.Error` per kind,
  each asserted against the specific key: `config.zig:2009-2015`, `:2033`, `:2077`), not by an
  error payload carrying the key string. That is plan §2's settled reading, so I did not count it
  against the round.
- The `array_element_count` chain (`config.zig:806-813`) answers `head_count_written` for any key
  the first three tests miss; a typo in a fixture row would surface as `MissingKey` in the tests
  that read that key, so the fall-through is safe today. Pre-existing at the base is the related
  point that this helper's key strings are literals rather than the `key_*` constants the reader
  uses (`:807-809`): a typo on one side only agrees by luck.
