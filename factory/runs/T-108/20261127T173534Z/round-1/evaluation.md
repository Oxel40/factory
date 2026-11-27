VERDICT: APPROVE

## Plan conformance

Only the five paths of §3 changed (`git diff --name-only f548bff -- src tests bench build.zig
build.zig.zon`: `src/model.zig`, `src/model/config.zig`, `src/model/config_test.zig`,
`src/model/testing.zig`, `tests/equivalent_mutants.jsonl`). Nothing was added beyond the plan: no
new test, no renamed test, no anchor, no `pub` outside the two sets, `build.zig` untouched,
`src/model/weights.zig` untouched, `tests/equivalent_mutants.jsonl` gained exactly one appended
line (diff: `+1`, no other line touched).

Acceptance, measured here: `zig build test` exit 0 in a copy of `src tests build.zig
build.zig.zon docs` with fresh `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` (51 s cold); `tests`
524, the base's count; `src/model/config.zig` 582 lines (≤ 700) with `grep -c
'fixture\|Fixture\|^test '` = 0 and 0 `test` declarations; the acceptance's own run
`fitness/mutate.sh . "$TMPDIR/accmut" HEAD src/model/config.zig` reproduced word for word —
**87 of 88 mutants killed, 7 did not compile, 0 survived, 1 claimed equivalent at
`src/model/config.zig:399`, 126 s** — and no mutant is planted in fixture code because none is
left in that file.

The move is byte-identical, measured not eyeballed. Non-blank stripped lines of the base's fixture+
test block (base 586-2383) against `testing.zig:28..` + `config_test.zig:51..`: 1663 base vs 1664
new, with 22 unpaired base lines and 23 unpaired new lines, and those are exactly: 6 section-banner
lines deleted, 15 declarations given `pub `, `const fixture_bytes: u64 = gguf_tensor_info…` split
after the `=` (§4.2), and 7 new `/// Test helper:` first-lines. The 41 test names and the two
helpers appear in the identical order (`diff` of the two `grep` sequences is empty). Product code:
`diff` of base lines 1-585 against the new `config.zig` shows only 3 test-only imports removed and
13 `pub ` prefixes — lines 1-20 (the `//!` header) byte-identical, matching Appendix C's own
caption (plan.md:2294, "base lines 1-585 with the 13 `pub ` prefixes and with the three test-only
import lines deleted" — which is what makes 585 become 582).

Deviations 1-7 audited against `plan.md` by grep, every one, and all seven are real plan errors
resolved the right way (the fence wins): 585 at plan.md:8/43/57/59/207/373/388 vs Appendix C's 582
at plan.md:2292; `15	1813` at plan.md:216 vs measured `13	1814`; `pub const rope_section_count:
u64 = 4;` at plan.md:74 and :338 vs the base's `u32` (kept as `u32`); "36 one-line aliases, 18 and
18" at plan.md:153 vs 33 (18 + 15) in both Appendix B and the file; "88 mutants generated" and
"`config.zig:402`" at plan.md:224-225 vs 95 generated / 88 planted and `:399` in my own run; `loc`
28 534 at plan.md:351/378 vs 28 531 in `round-1/fitness.md`. Deviation 1 is process, verified by
`git log` (`3224c5c` "the plan's code, applied by the orchestrator") and a clean `src/`.

## Correctness

The moved text is the base's, so correctness is inherited; what the move could break is the
boundary, and that is pinned. All 33 `config_test.zig` aliases and the 6 `config.` aliases of
`testing.zig` are read (0 unused); all 13 newly-`pub` names in `config.zig` and all 15 `pub` names
in `testing.zig` have a reader across the boundary; `model/testing.zig` is imported only by
`config_test.zig` and the `src/model.zig` registration block, so no product path reaches it. All
14 functions of `testing.zig` carry `/// Test helper` as the first doc line, and `config_of` and
`expect_config_error` carry it too, so the markers are where the plan says and the base's own doc
lines below them are unchanged. `read_ple`, named by a moved comment in `testing.zig:387` and `:404`, is a
real function of `config.zig` (called at `src/model/config.zig:288`).

## Mutation (this session's measurements)

Round pass: 3 planted on changed lines, 2 killed, 0 survived, 1 claimed. Acceptance file pass
above: 87/88. The one new claim (`src/model/testing.zig:193`, `3_072` → `3073`) I planted by hand
in the copy: **the whole suite runs green, exit 0**. The reason holds — every test sizes its scratch
from the constant, `build_fixture` asserts `buffer.len == fixture_buffer_bytes`, `finish` returns
the padded prefix whose length comes from `fixture_bytes`, and the two length-pinning asserts
(`bytes.len < fixture_buffer_bytes`, `bytes.len == fixture_bytes`) and the pointer-span test's
`high = low + fixture_buffer_bytes` all move with the constant. The neighbouring property is pinned,
so the slack really is unreachable: handing `gguf.parse` the whole buffer instead of the returned
prefix **fails** "the fixture's byte map moves with the fixture…" (plant below). The base's older
claim at `config.zig:399` (surfaced again by the file pass) is sound: at `offset ==
ple_head_range_max` either `size == 0` (first conjunct, `src/model/config.zig:399`) or `size >= 1`
makes `offset + size > ple_head_range_max` (fourth conjunct), and both answer
`PleHeadRangeInvalid`. The stale base line 15 of `tests/equivalent_mutants.jsonl` (same claim
against the deleted `config.zig` line) can never match a plant, so it is inert, as §9 intended.

Because the mutation tool cannot reach `/// Test helper` bodies or `test` blocks, I hand-planted
what it cannot (one plant per command, one scratch copy, one warm cache):

1. `config_test.zig:151` `2_560` → `2_561` — **killed**: `359/360 tests passed (1 failed)`, naming
   `model.config_test.test.the real model's hyperparameters parse into every Config field`. This is
   the anchor proof: the moved tests compile *and run* in the main binary (360 tests there).
2. `testing.zig:522` delete `entries += @intFromBool(fixture.added_key != null);` — **killed**: 1
   failed, 2 crashed on the entry-count assert.
3. `testing.zig:325`/`:338` `values[@min(index, values.len - 1)]` → `…values.len]` (both branches) —
   **killed**: `panic: index out of bounds: index 3, len 3` and `index 16, len 16` in the n-gram and
   head-count tests.
4. `testing.zig:373-374` `fixture_bytes = gguf_tensor_info.data_start(…)` → `= fixture_infos_end`
   (padding dropped) — **killed**: crashes in the byte-map, parsed-fixture and PLE tests.
5. `config_test.zig:54` delete `defer gguf.deinit(&file, std.testing.allocator);` — **killed**:
   `test.the parsed fixture's keys and values view the caller's own buffer leaked 1 allocations`.
6. `testing.zig:211` `spec_bytes` string arm `8 + @as(u64, v.len)` → `8 + @as(u64, v.len) + 1` — **killed**:
   "a row's price is its key, its type id and its value's own width" `expected 24, found 25`.
7. `testing.zig:640` `gguf.parse(allocator, bytes)` → `buffer[0..]` — **killed**: the byte-map test.
8. `config_test.zig:636` neuter `expect_config_error` to ignore the caller's error — **not
   measured**: all three spellings I tried were refused by the compiler (`unused function
   parameter`, `error set is discarded`), so I have no kill there. The helper's body is byte-identical
   to the base's (it appears in the move diff's paired lines, unmodified), so its pinning power is the base's, which earlier
   rounds measured.

Counts for the record: 7 hand plants measured, 6 killed, 1 confirmed equivalent (the claim). Plants
2-4 ran with plant 1 still applied; their extra failures were distinct tests/crashes, so the
attribution is unambiguous.

## TigerStyle and metric gaming

No function was split, no assert was authored or deleted (647 in both trees, `vacuous_asserts` 0),
no assertion restates a guard, and nothing is asserted about a fixed-length parameter's `.len`. The
authored text is two `//!` headers, two import blocks, 33 alias lines, 7 marker lines and 2 lines of
`src/model.zig` — no dead alias, no unused `pub`, names and units unchanged from the base, imports
ordered as `src/quant.zig` does. The new registration block matches the area-root convention and is
what makes the 41 tests run (plant 1). The one authored claim that does not survive checking is the
`config_test.zig` header's quantifier, under Nits.

## Nits (non-blocking)

- `src/model/config_test.zig:1-6` — the header says "every one builds a metadata-only GGUF with the
  fixture of `testing.zig`, parses it with `gguf/file.zig`" and "Each test declares its own
  `fixture_buffer_bytes` buffer"; both are false for 2 of the 41 tests in the file: `:185` ("row i
  of `key_reads` names field i of `Config`, and the fixture holds every key") compares the two
  tables through `has_fixture_key`/`arrays_named_by_reads` and builds no GGUF, and `:1198` ("a PLE
  head size past the row index is refused before that sum is taken") hands a hand-assembled `Ple`
  to `check_ple_head_ranges` and never reaches `from_metadata`. Verified by scanning each of the 41
  bodies for `parse_fixture`/`build_fixture`/`config_of`/`expect_config_error`: 39 hit, 2 do not.
  Scope the quantifier instead of deleting the sentence, e.g. "all but two tests build a
  metadata-only GGUF …; those two ask about the fixture's tables, or about a `Ple` assembled by
  hand." This fix contradicts plan-authored text — plan.md:1061 and plan.md:1064 (Appendix B's
  fence) under §9's "no comment is re-flowed except the two `config.zig` header lines" — so the
  follow-up task must say it is amending that sentence.

## Notes

- The mutation flip is what the task asked for, and it is now measured rather than assumed: the 15
  `/// Test helper` markers (7 new) leave `src/model/testing.zig` with exactly 1 plantable mutant
  and `src/model/config_test.zig` with 0, where the same functions were plantable at the base inside
  `config.zig`. That is not over-permissiveness of the gate — the base text moved verbatim and the 6
  hand plants above (writer entry count, element clamp, padding, entry price, parse span, defer)
  fail on planted bugs there. `mutate.sh` will keep reporting 1 mutant for that file in future
  rounds, so an evaluator of a later change to `testing.zig` still has to hand-plant.
- Two more plan fictions the tree ignores correctly, recorded so the retro does not read them as
  facts: §4.1 item 1 and §3 say a `//!` sentence was "re-flowed" into `config.zig`'s header — base
  lines 1-20 are byte-identical to the file's and never mentioned the fixture section; §4.3 says the
  two helpers move "after the imports" — they sit where the base had them, between tests 38 and 39
  (`config_test.zig:624`, `:633`), which is what §9's "no re-order" requires. And §2's "all 41 test
  declarations name a name of the fixture block, or call the two helpers" rests on a *comment* in
  the one fixture-free test (base 2352 names `Element_at` in prose only); the decision to move it is
  still the planner's to make, but the measurement behind it is not a code reference.
- `config_test.zig:200` and `testing.zig:384` still say "the keys this file reads", where the read
  tables now live in `config.zig` and are aliased at the top of each file. Both sentences are true
  of the tables each file aliases, both are base text that §9 froze, and neither misleads about a
  boundary — wording only, so not queued.
- `fuzz_edges` (track row) moved 842 → 822 in this round's own run, against the implementer's 865
  and 866 and §8's 838. It is the fuzzer's coverage counter over an untouched corpus and not a gate;
  the implementer flagged it correctly.
