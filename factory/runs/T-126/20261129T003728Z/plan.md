PLAN
## T-126: Split `src/model/config_test.zig` in two

Task base: `dbbacd9` (`git rev-parse --short HEAD` in the worktree). Everything below was built and
measured in `$TMPDIR/scratch`, a copy of this worktree; the appendices are `cat` of those files.

## 1. Goal

Split `src/model/config_test.zig` (base: 1,446 lines, 54 `test` blocks, the #1 hotspot at 7,389
weighted) in two by what each test asks: the tests of how a file's bytes become a `Config` stay in
`src/model/config_test.zig` (666 lines, 25 blocks), and the tests of `validate`'s guards and of the
values `Config` derives move to a new `src/model/config_validate_test.zig` (795 lines, 29 blocks),
registered in `src/model.zig`. The two fixture helpers both files need move whole to
`src/model/testing.zig`. Nothing is added, changed or rewritten inside a test, an assertion or a
helper body.

## 2. Assumptions

- **Which blocks are "the second kind".** `task.md`'s 900-line cap settles the reading. The blocks
  that name `hand_config`/`expect_refuses` are 14 blocks plus the 2 helpers, 331 base lines
  (5 of the base's 1,446); moving only those leaves `config_test.zig` at 1,115 lines and fails
  "each under 900". So the second kind is read as every block whose *question* is a guard of
  `validate` or a derived value (`is_full_attention`, `layer_kind`, `injects_ple`, the derived
  `ple.head_count`) -- whether the `Config` came from the fixture or from `hand_config` -- and the
  first kind as every block whose question is the read itself: key presence, value and array types,
  integer widths, the read tables, and the fixture's own byte map. §4's table fixes the split by
  base line range, so the implementer decides nothing.
- **`config_of` and `expect_config_error` are the shared helpers** (base 566-575): both files call
  them, so they go to `src/model/testing.zig` as `pub`, which `task.md` names as the first option.
  `testing.zig` already imports `config.zig` and aliases `Config`, so each body moves verbatim and
  two alias lines are added there.
- **`hand_config` and `expect_refuses` move with their blocks** into
  `config_validate_test.zig`: no block outside the moved group names them (`grep -cw` over the cut
  pieces: kept 0, moved 17 for `expect_refuses`), so they are not shared and do not belong in
  `testing.zig`.
- **The four moved helpers get a `/// Test helper:` doc comment** (4 comment lines, §4). That is
  `testing.zig`'s existing convention for fixture code -- `parse_fixture` already carries one --
  and `fitness/mutate.sh` documents that a `/// Test helper` body is test scaffolding, not product
  code, so it plants nothing there. Without the marker the mutation pass plants a `statement-delete`
  mutant on each of `hand_config`'s 33 assignment lines, including fields `validate` never reads,
  and the task forbids the test that would kill them. §8 states the measured consequence. The
  bodies themselves are the base's bytes.
- **`config_test.zig`'s `//!` header stays as the base wrote it.** Its claim that "every one builds
  a metadata-only GGUF with the fixture of `testing.zig`" is already loose at the base for the two
  read-table blocks and the `spec_bytes` block, and the file keeps a smaller test set than the base
  has, so it stays no less true. The new file gets a header written from the blocks it holds.
- **Alias lines are pruned per file**, not copied: an alias no line of that file names is dropped
  (8 of the base's 24 import/alias lines leave `config_test.zig`; 5 leave the new file). An import
  line is not a test, an assertion or a helper body.

## 3. Files

| File | Lines after | Appendix | What it becomes |
|---|---|---|---|
| `src/model/config_validate_test.zig` | 795 (was: absent) | A (whole file) | New. 4-line `//!` header, 24 import/alias lines, then the 29 moved `test` blocks and the 2 moved helpers, in base order, byte for byte. 74 whole-line comment lines. |
| `src/model/config_test.zig` | 666 (base 1,446) | B (whole file) | Base 1-49 minus the 8 aliases its text no longer names, plus 2 alias lines for the helpers that moved to `testing.zig`, then base 50-425, 577-633, 744-765, 818-974, 1113-1124 unchanged. 25 `test` blocks, no top-level `fn`. 59 comment lines (base 126). |
| `src/model/testing.zig` | 564 (base 547) | C (whole file) | Base text plus, after `parse_fixture`, `pub fn config_of` and `pub fn expect_config_error` (base 566-575 verbatim, each with a `/// Test helper:` doc comment), and 2 alias lines beside `const Config = config.Config;`. 78 comment lines (base 74). |
| `src/model.zig` | 12 (base 11) | D (whole file) | Its `test {}` block gains `_ = @import("model/config_validate_test.zig");`. |

Nothing else changes: `src/model/config.zig`, `src/model/weights*.zig`, `src/gguf/`, `src/ops/`,
`src/quant/`, `src/cli/`, `src/main.zig`, `*.zig` area roots, `tests/`, `bench/`, `build.zig`,
`build.zig.zon`, `fitness/`, `docs/`, `factory/`.

## 4. Design

**The split, by base line range** (base 1-49 is the header and the import/alias block; the cut was
made with `awk` at these ranges, never by hand):

| Base lines | What it holds | Lands in |
|---|---|---|
| 50-425 | the fixture's byte map and buffer aliasing, the two read tables, `spec_bytes`, `MissingKey`, the architecture guard, the eight GGUF integer types, `OutOfRange`, non-integer values, float widths | `config_test.zig` |
| 426-565 | 6 blocks: `head_count` tiling, experts, `block_count` tiling, which relation answers first, `is_full_attention` twice | `config_validate_test.zig` |
| 566-576 | `config_of`, `expect_config_error` | `src/model/testing.zig` |
| 577-633 | the PLE group read as a group, the `image_token_id` fallback, no-group zeroes, the gate key, and the non-integer-under-a-PLE-key order beside the zero checks | `config_test.zig` |
| 634-743 | 4 blocks: conv kernel and per-layer width at zero, n-gram bounds, the derived head count, the two PLE bounds' order | `config_validate_test.zig` |
| 744-765 | `recurrent_layers` refused before any key is read | `config_test.zig` |
| 766-817 | `layer_kind` over the 4- and 8-layer cycles | `config_validate_test.zig` |
| 818-974 | array element type, the fixture's own array row, element counts, array keys required, an array key holding a scalar, counts bounded before the arrays they price | `config_test.zig` |
| 975-1112 | the PLE layer index range, a head's offset and row count, `injects_ple`, and the hand-built `Config` whose head size is past the row index | `config_validate_test.zig` |
| 1113-1124 | `get_int_array` zeroes the caller's slots past the file's elements | `config_test.zig` |
| 1125-1446 | `hand_config`, `expect_refuses`, and the 14 hand-`Config` blocks | `config_validate_test.zig` |

Moved: 762 base lines (29 blocks + 2 helpers). Kept: 624 base lines (25 blocks). 762 + 624 + 11
(566-576) + 49 (header) = 1,446, and 29 + 25 = 54, both the base's counts.

**Why these boundaries.** Four comments name their neighbour, and each pair stays in one file in
base order: base 614 "the test below keeps the gate, and the pair pins the order" holds 612 and 623
together; base 584 "the fallback of the test below" holds 577 and 593; base 821 "the count-only
cases below" holds 818 and 857; base 1055 "the test below keeps that half" and base 1176 "Every
refusal test below routes through `expect_refuses`" sit above moved blocks (1081, 1104, 1169
onward), all moved. Base 782's comment names "the zero-interval test of `is_full_attention`", base
542, which moves to the same file and stays above it. No reference crosses the two files.

**What is written, not moved** (Appendix A and C own the text; these are the only added lines in
the product tree):

- `src/model/config_validate_test.zig` lines 1-4: the `//!` header, four lines naming what its
  blocks ask (`validate`'s relations and bounds, `is_full_attention`, `layer_kind`, `injects_ple`)
  and how a `Config` gets there (the fixture of `testing.zig`, or `hand_config`).
- Appendix A lines 5-29: imports and aliases, base spelling, keeping only the 20 the moved text
  names. `const validate = config_module.validate;` loses the base's trailing comment ("the
  function every test in the block below calls"), which is false in a file that also holds the
  fixture-driven blocks.
- Appendix A, 3 comment lines above the two moved helpers:
  `/// Test helper: a `Config` written field by field and already accepted by `validate`;`
  `/// the blocks below refuse it by breaking its relations and bounds.` (over `hand_config`, whose
  body ends `try validate(&config);`) and
  `/// Test helper: asserts that `validate` refuses `config` with `expected`.` (over
  `expect_refuses`, whose body is `std.testing.expectError(expected, validate(&config))`).
- Appendix C, 4 comment lines over the two moved helpers, same convention, and 2 alias lines:
  `const Error = config.Error;`, `const from_metadata = config.from_metadata;`.

**New signatures** (`testing.zig`; the two bodies are the base's, unchanged):

```zig
pub fn config_of(fixture: Fixture) !Config
pub fn expect_config_error(fixture: Fixture, expected: Error) !void
```

Invariants, unchanged from the base: `config_of` reads the fixture out of a
`[fixture_buffer_bytes]u8` the caller's stack owns for the whole call, deinits the `gguf.File`
before returning, and so hands back a `Config` that borrows nothing; `expect_config_error` asserts
the error of exactly that call and nothing else.

**No assert is added anywhere, and no body of any kind changes** -- that is what `task.md` fixes
("Every moved test is byte-identical to the base, except for being moved"). A precondition and a
postcondition for the two files' shared setup already sit in moved text: `hand_config`'s
`try validate(&config); // Precondition: the baseline passes every guard broken below`, and
`testing.zig`'s own `assert(@as(u64, bytes.len) < fixture_buffer_bytes)` inside `parse_fixture`,
which `config_of` calls. Writing an assert into a moved body would break the byte identity the
acceptance check enforces, so the plan adds none and the `assert_density` row of §8 stays exactly
at the base's 2.0923566878980893.

## 5. Template

The base's `src/model/config_test.zig` is the new file's template: `//!` header, then `const`
imports, then alias lines, then blocks. For the two helpers landing in `testing.zig`, the model is
that file's own `pub fn parse_fixture` (base line 533): a `/// Test helper:` doc comment naming
what it builds and who owns the buffer, then the body. No new shape appears anywhere.

## 6. Steps

1. In `$TMPDIR`, copy the worktree and record the base: `git rev-parse --short HEAD` prints
   `dbbacd9`.
2. Cut the base file with `awk` at the ranges of §4 -- never retype the text. The command that made
   the three pieces in scratch, and what they measured:
   ```
   awk 'NR>=426&&NR<=565 || NR>=634&&NR<=743 || NR>=766&&NR<=817 || NR>=975&&NR<=1112 || NR>=1125' \
       src/model/config_test.zig > moved.zig     # 762 lines, 29 blocks
   awk 'NR>=50&&NR<=425 || NR>=577&&NR<=633 || NR>=744&&NR<=765 || NR>=818&&NR<=974 || NR>=1113&&NR<=1124' \
       src/model/config_test.zig > kept.zig      # 624 lines, 25 blocks
   awk 'NR>=566&&NR<=576' src/model/config_test.zig > helpers.zig   # 11 lines, 2 fns
   ```
3. Write `src/model/config_validate_test.zig` = Appendix A's lines 1-29 (header, imports, aliases)
   + the 3 `/// Test helper:` lines in their places + `moved.zig`. Since Appendix A is the whole
   file, step 2 and this step collapse to "write Appendix A".
4. Write `src/model/config_test.zig` = base 1-49 without the 8 aliases (`Error`, `Layer_kind`,
   `injects_ple`, `layer_kind`, `is_full_attention`, `validate`, `ple_head_count_max`,
   `ple_head_range_max`) + `const config_of = model_testing.config_of;` +
   `const expect_config_error = model_testing.expect_config_error;` + `kept.zig`. That is
   Appendix B.
5. Write Appendix C over `src/model/testing.zig` (base text + 2 alias lines + the 2 helpers with
   their doc comments) and Appendix D over `src/model.zig`.
6. `zig fmt src` -- in scratch it changed only one thing: the blank line the cut left at the end of
   `config_test.zig` (base 1124 is blank, so `kept.zig` ends with it and `zig fmt` drops it at
   EOF). It changed no line of any moved block.
7. Check the acceptance claims, all of which were run in scratch:
   - `wc -l src/model/config_test.zig src/model/config_validate_test.zig` -> `666`, `795`.
   - `grep -h '^test "' src/model/config_test.zig src/model/config_validate_test.zig | sort | uniq -d`
     -> nothing; `grep -c '^test "'` -> `25` and `29`, so 54 and none twice.
   - `diff moved.zig <(tail -n +30 src/model/config_validate_test.zig)` -> only the 3 added
     `/// Test helper:` lines and one blank line at the join;
     `diff kept.zig <(tail -n +44 src/model/config_test.zig)` -> only that trailing blank line.
     These two diffs are the byte-identity check.
   - `awk 'length>100'` over the four files -> nothing; `zig ast-check` -> clean on each.
8. `zig build test --prefix "$TMPDIR/zo"` with a `timeout` of its own and a scratch
   `ZIG_GLOBAL_CACHE_DIR`: exit `0`. A full (uncached) run prints 11 `failed command:` lines and
   exits 0 both at `dbbacd9` and after the split; the two logs diff to nothing but their cache
   paths, so the split is test-neutral. Read the exit code, not the noise.
9. `fitness/run.sh "$scratch" "$out"` with `FITNESS_MUTATION_BASE=dbbacd9`: exit `0`, "all gates
   pass", the table of §8.
10. The mutation pass, one call, against the task base:
    `timeout 840 fitness/mutate.sh "$scratch" "$TMPDIR/m" dbbacd9`. It prints
    `### Mutation: not applicable (no src/ or tests/ line changed since `dbbacd9` is mutable: only
    test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)`.
    If the round's own pass names the four files instead, it plants one mutant, on
    `src/model/testing.zig:185` (`fixture_buffer_bytes: u64 = 3_072` to `3073`), and that claim is
    already in `tests/equivalent_mutants.jsonl` at the base, so the run still reports "No mutant
    survived." Write no new claim; if a different survivor appears, `cat >>` one line per survivor
    and no more.

## 7. Tests

All 54 keep their base names and bodies. `src/model/config_test.zig` holds these 25, in this order
(grepped from Appendix B, the string after `test ` on each `^test "` line):
- `the parsed fixture's keys and values view the caller's own buffer`
- `the fixture's byte map moves with the fixture, and the helper's guard knows it`
- `the real model's hyperparameters parse into every Config field`
- `row i of `key_reads` names field i of `Config`, and the fixture holds every key`
- `a row's price is its key, its type id and its value's own width`
- `every key of the fixture's table is required: dropping any one is MissingKey`
- `a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read`
- `an integer key is accepted in every GGUF integer type`
- `an integer key accepts zero in every signed GGUF type`
- `an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not`
- `a value that is not an integer is InvalidValueType, not MissingKey`
- `a float key takes a float32 only, and a positive finite one`
- `the PLE scalars are read as a group, every one into its own field`
- `the image token id falls back to the EOS id, and only that one key is optional`
- `a file with no PLE group leaves every field of it zero, keys and all`
- `the gate key is what opens the block: without it its keys are not read at all`
- `a PLE key that is not an integer is InvalidValueType, before the zero checks beside it`
- `a file that names its recurrent layers is refused, before any key is read`
- `an array of the wrong element type is InvalidArrayElementType, whatever its length`
- `a row of the wrong element type holds elements this fixture never writes`
- `an array's element count is the one its key prices, and both sides refuse`
- `every array key the reader asks for is required: dropping it is MissingKey`
- `an array key holding a scalar is InvalidValueType, not MissingKey`
- `the PLE counts are bounded before the arrays they price are read`
- `an array read zeroes the caller's slots past the elements the file holds`

`src/model/config_validate_test.zig` holds these 29, in this order (grepped from Appendix A):
- `head_count must be a whole multiple of head_count_kv, which may not be zero`
- `expert_used_count may equal expert_count but not exceed it`
- `block_count must be a whole multiple of full_attention_interval, which may not be zero`
- `two broken relations report the first one: head count before experts`
- `is_full_attention is true for layers 3, 7, ... 47 of the real model`
- `is_full_attention does not divide by zero and does not overflow at maxInt(u32)`
- `the conv kernel and the per-layer width are refused at zero, the conv kernel first`
- `the n-gram size is refused outside 2..8, and its bound runs before the product`
- `the head count is derived and bounded, after the n-gram bound`
- `the two PLE bounds refuse each other's neighbour: n-gram before head count`
- `layer_kind names the four-layer cycle`
- `layer_kind names the eight-layer cycle and the interval that tiles it twice`
- `a PLE layer index names a layer of this model, on both sides of block_count`
- `a head's offset and row count fit the row index the gather addresses`
- `injects_ple names exactly the layer the `ple.layers` array holds`
- `a PLE head size past the row index is refused before that sum is taken`
- `a hand-assembled Config passes validate, and the refusal helper reports another error`
- `a hand-assembled Config with no PLE block passes validate with the whole group zero`
- `the PLE head count is bounded by the length of the two arrays it indexes`
- `a PLE head count its two factors do not derive is refused, and one they do is not`
- `a PLE head pair is bounded before its sum, at the bound and past it`
- `the PLE layer index is bounded by block_count, at it and past it`
- `the PLE n-gram size is refused outside the range the op implements, at both bounds`
- `a PLE block with no conv taps or no per-layer width is refused, the taps first`
- `attention heads the KV heads do not tile are refused at each end and at a divisor of 0`
- `more experts used than the model holds is refused, the equal count is not`
- `block_count not tiled by the full-attention interval is refused, an interval of 0 too`
- `the three relations run before the PLE group, whichever of them breaks`
- `the PLE guards refuse each other's neighbour, in the order validate runs them`

1. **No test is added, renamed, moved between these two files, or edited.** The 25 + 29 above are
   the base's 54 names; `sort | uniq -d` over both files prints nothing, and the `tests` metric
   stays 538 (§8), which is what proves none stopped running.
2. **Registration is what keeps them running.** Appendix D names the new file in `src/model.zig`'s
   `test {}` block. Without it `zig build test` compiles 29 fewer blocks while the file still
   parses, which is why §7's count and §8's `tests` and `unregistered_files` rows are the check.
3. **Negative space stays where the base put it.** Every bound keeps its literal on each side and
   one at it: `the n-gram size is refused outside 2..8, and its bound runs before the product`,
   `a PLE head pair is bounded before its sum, at the bound and past it`,
   `a PLE layer index names a layer of this model, on both sides of block_count`,
   `an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not`, and the
   zero-interval and `maxInt(u32)` guard `is_full_attention does not divide by zero and does not
   overflow at maxInt(u32)`.
4. **The guard-order junctions** -- 6 blocks that each trip two guards and expect the earlier
   error -- all move to `config_validate_test.zig` in base order:
   `two broken relations report the first one: head count before experts`,
   `the two PLE bounds refuse each other's neighbour: n-gram before head count`,
   `the head count is derived and bounded, after the n-gram bound`,
   `a PLE head pair is bounded before its sum, at the bound and past it`,
   `a PLE head size past the row index is refused before that sum is taken`, and the 13-refusal
   sweep `the PLE guards refuse each other's neighbour, in the order validate runs them`.
   Their reachability depends on `hand_config`'s baseline, which moves with them.
5. **The empty and sentinel cases** keep their own inputs:
   `a hand-assembled Config with no PLE block passes validate with the whole group zero` (the
   `head_count == 0` marker), and in the kept file `a file with no PLE group leaves every field of
   it zero, keys and all` and `the gate key is what opens the block: without it its keys are not
   read at all`. `an array read zeroes the caller's slots past the elements the file holds` keeps
   the unwritten-slot case with its `for (slots[3..])` walk.
6. **The moved helpers stay pinned by the same calls**: `expect_config_error` only ever runs
   through `config_of`, and `expect_refuses` only through `validate`, in base text;
   `hand_config` ends in `try validate(&config);` so a baseline that stopped passing fails every
   block that calls it.
7. **Measured, this session, on the tree of the appendices**: `zig build test` exit 0; `tests` 538
   in both the base run and the split run; 54 blocks present once each.
8. If the round's mutation run names a survivor the pass could not claim (§6 step 10), append one
   claim per survivor to `tests/equivalent_mutants.jsonl` with `cat >>`, never rewrite that file.

## 8. Fitness risks

Baselines and after-values are both from `fitness/run.sh` runs I made in this session: the base at
`dbbacd9` (`$TMPDIR/f-base3.json`) and the tree holding Appendices A-D (`$TMPDIR/f-final2.json`).
Every row below is one of those two runs.

| Fitness function (manifest: op, threshold) | Base | After the split | Why |
|---|---|---|---|
| `tests` (`no_decrease`) | 538 | 538 | 25 + 29 blocks, Appendix D registers the new file |
| `registered-files` (`<= 0`) | 0 | 0 | the one `@import` line in `src/model.zig` |
| `referenced-files` (`<= 0`) | 0 | 0 | the new file is reached from `src/model.zig`, which `src/main.zig`'s test block names |
| `layering` (`<= 0`), `no-import-cycles` (`<= 0`) | 0, 0 | 0, 0 | the new file imports `std`, `../gguf/file.zig` and two `model/` files; `config_test.zig` imports nothing from it |
| `function-length` (`fn_lines_max <= 70`) | 65 | 65 | no body changes; `hand_config` is 40 lines |
| `line-length` (`line_length_max <= 100`) | 100 | 100 | the moved text is the base's; `awk 'length>100'` prints nothing |
| `assertion-density` (`assert_density >= 2`) | 2.0923566878980893 | 2.0923566878980893 | no assert is added, moved or removed |
| `no-vacuous-asserts` (`<= 0`) | 0 | 0 | no assert is written |
| `comment-ratio` (`<= 0.33`) | 0.326 | 0.326 | 9 comment lines added (4 header, 4 doc, 1 trailing comment removed) over ~27 300 non-blank lines |
| `explicit-int-sizes` (`usize_count no_increase`) | 0 | 0 | no new integer type |
| `line-citations-never-grow` (`no_increase`) | 110 | 110 | no `path:N` citation is written or deleted |
| `citations-bad` (`<= 0`) | 0 | 0 | no line citation at all in the added text |
| `symbols-never-grow` (`no_increase`) | 1 | 1 | the one bad name is the base's `src/cli/inspect.zig:134 dual_hidden_size`; every backticked name the new header and doc comments use (`hand_config`, `from_metadata`, `is_full_attention`, `layer_kind`, `injects_ple`, `validate`, `testing.zig`) is a declaration of the file it sits in or of `config.zig` |
| `no-history-comments` (`<= 0`) | 0 | 0 | the new header names no task, round or split |
| `todo-markers`, `parse-errors`, `no-recursion`, `bounded-loops`, `handled-errors`, `zero-dependencies` | 0 | 0 | nothing new is executed |
| `real-model-inspect` (`== 1`) | 1 | 1 | `src/cli/` and `src/model/config.zig` do not change |
| `allocation-failure-tests` (`alloc_untested_files <= 0`) | 0 | 0 | `config_of` allocates nothing itself; `parse_fixture`, which does, keeps its existing coverage |
| `allocation-sites` (track) | 3 | 3 | no allocation site moves or appears |
| `fuzz` (`== 1`), `fuzz-tests-never-shrink` (`no_decrease`), `fuzz-coverage` (track) | 1, 6, 866 | 1, 6, 877 | no fuzz test changes; `fuzz_edges` depends on how warm the Zig corpus cache is, and it moved 866 -> 877 between two runs of these trees, so it is tracked, not gated |
| `golden-regen` (`== 1`) | 1 | 1 | no golden file and no generator is touched |
| `pub-documented` (`no_increase`) | 20 | 20 | the two new `pub fn` each carry a `/// Test helper:` doc comment |
| `mutation-runs` (`mutation_ok == 1`) | 1 | 1 | the pass ran; `zig build test` exits 0 in the copy it makes |
| `no-surviving-mutants` (`mutants_survived <= 0`) | -- | 0 planted, 0 survived, 0 equivalent, `mutation_score: null`, reported `vacuous: no mutant planted` | every changed line is a declaration, a comment, or a body inside a `test` block or a `/// Test helper` function: the whole diff is test code. That is the honest row for a move, and the report says so in words (§6 step 10). It is not hidden: the manifest's own note on `mutation-score` says such a row is vacuous, and an evaluator who wants the fixture code mutated names the files, which plants the one `fixture_buffer_bytes` mutant already claimed at the base |
| `size` (track) | 27 306 | 27 340 | +34 lines: 29 header/import lines and 4 doc lines in the new file, 17 in `testing.zig`, 1 in `src/model.zig`, 15 less elsewhere in the two test files |

`fitness/run.sh` on the split tree: `### Fitness: all gates pass`, exit 0.
`zig build test` on it: exit 0.

```fitness-prediction
{"loc": 27340, "tests": 538, "test_ok": 1, "build_ok": 1, "fmt_ok": 1, "fn_lines_max": 65, "line_length_max": 100, "assert_density": 2.0923566878980893, "vacuous_asserts": 0, "comment_ratio": 0.326, "line_citations": 110, "citations_bad": 0, "symbols_bad": 1, "history_refs": 0, "usize_count": 0, "allocation_sites": 3, "alloc_untested_files": 0, "layer_violations": 0, "import_cycles": 0, "unregistered_files": 0, "unreferenced_files": 0, "unlisted_areas": 0, "todo_count": 0, "pub_undocumented": 20, "inspect_real_ok": 1, "fuzz_ok": 1, "fuzz_tests": 6, "fuzz_edges": 877, "golden_regen_ok": 1, "mutation_ok": 1, "mutants_generated": 0, "mutants_planted": 0, "mutants_killed": 0, "mutants_survived": 0, "mutants_equivalent": 0, "mutants_invalid": 0}
```

## 9. Out of scope

- **Change nothing inside a block.** No test body, assertion, fixture row, helper body, test name,
  or comment inside a moved block. The reviewer diffs each block against the base range of §4; the
  two diffs of §6 step 7 are what the plan itself measured, and they show only the 3 added
  `/// Test helper:` lines.
- **Add nothing:** no test, no assert, no helper, no constant, no limit, no alias beyond the 2 in
  `testing.zig` and the 2 alias lines in `config_test.zig`, no comment beyond the 9 of §4. In
  particular do not add a test for the fields `hand_config` sets that `validate` never reads
  (`context_length`, `embedding_length`, the `ssm_*`, `hyper_connection_*` and `indexer_*` counts):
  the task forbids new tests, and the `/// Test helper:` markers keep the mutation pass out of that
  fixture code.
- Do not reformat, re-wrap, reorder, rename or re-comment a moved block; `zig fmt` must change
  nothing but the trailing blank line (§6 step 6).
- Do not choose a different split: not by "PLE" versus "not PLE", not three files, not moving a
  block across the boundary to even the two line counts, not moving `hand_config` or
  `expect_refuses` to `testing.zig` (only one file calls them), and not keeping them in
  `config_test.zig` for the new file to import.
- Do not touch `src/model/config.zig`, `src/model/weights.zig`, `src/model/weights_test.zig`,
  `src/gguf/`, `src/ops/`, `src/quant/`, `src/cli/`, `src/main.zig`, the area-root `*.zig` files
  other than `src/model.zig`, `build.zig`, `build.zig.zon`, `bench/`, `fitness/`, `docs/`,
  `factory/`, or anything under `tests/` except appending a claim as §7 item 8 allows.
- Keep scratch probes, the cut pieces (`moved.zig`, `kept.zig`, `helpers.zig`) and the built
  artifacts out of the tree: only Appendices A-D land. A stray copy under `src/` fails
  `referenced-files` and `registered-files` (measured: `src/model/model.zig` in scratch cost exactly
  those two FAILs and `tests` 539).
- Do not run a whole-tree mutation pass. The pass is §6 step 10's, once, against `dbbacd9`.

## Appendix A: `src/model/config_validate_test.zig` (whole file, 795 lines)

```zig
//! The tests of what `config.zig` decides about a `Config` rather than how it reads one: the
//! relations and bounds `validate` refuses, and the layer pattern `is_full_attention`,
//! `layer_kind` and `injects_ple` derive. A `Config` reaches a test here either as the fixture
//! file of `testing.zig` read by `from_metadata` or as `hand_config` writes it field by field.
const std = @import("std");

const gguf = @import("../gguf/file.zig");

const config_module = @import("config.zig"); // the guards and derived values these tests ask
const model_testing = @import("testing.zig"); // the fixture these tests build on

const Config = config_module.Config;
const Error = config_module.Error;
const Layer_kind = config_module.Layer_kind;
const from_metadata = config_module.from_metadata;
const injects_ple = config_module.injects_ple;
const layer_kind = config_module.layer_kind;
const is_full_attention = config_module.is_full_attention;
const validate = config_module.validate;
const ple_head_count_max = config_module.ple_head_count_max;
const key_ple_layers = config_module.key_ple_layers;
const key_ple_head_offsets = config_module.key_ple_head_offsets;
const key_ple_head_vocab_sizes = config_module.key_ple_head_vocab_sizes;
const ple_head_range_max = config_module.ple_head_range_max;

const config_of = model_testing.config_of;
const expect_config_error = model_testing.expect_config_error;
const parse_fixture = model_testing.parse_fixture;
const fixture_buffer_bytes = model_testing.fixture_buffer_bytes;

test "head_count must be a whole multiple of head_count_kv, which may not be zero" {
    var odd_buffer: [fixture_buffer_bytes]u8 = undefined;
    var odd: gguf.File = try parse_fixture(std.testing.allocator, &odd_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count",
        .replacement = .{ .uint32 = 25 }, // 25 of 2: one head left over
    });
    defer gguf.deinit(&odd, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&odd));

    var none_buffer: [fixture_buffer_bytes]u8 = undefined;
    var none: gguf.File = try parse_fixture(std.testing.allocator, &none_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 0 }, // refused as a relation, not as a division by zero
    });
    defer gguf.deinit(&none, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&none));

    var other_buffer: [fixture_buffer_bytes]u8 = undefined;
    var other: gguf.File = try parse_fixture(std.testing.allocator, &other_buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 3 }, // 24 of 3: the rule is divisibility, not this model's 2
    });
    defer gguf.deinit(&other, std.testing.allocator);
    const config: Config = try from_metadata(&other);
    try std.testing.expectEqual(@as(u32, 8), config.head_count / config.head_count_kv);
}

test "expert_used_count may equal expert_count but not exceed it" {
    var equal_buffer: [fixture_buffer_bytes]u8 = undefined;
    var equal: gguf.File = try parse_fixture(std.testing.allocator, &equal_buffer, .{
        .replaced_key = "qwen4exp.expert_used_count",
        .replacement = .{ .uint32 = 512 }, // the boundary: equal is allowed
    });
    defer gguf.deinit(&equal, std.testing.allocator);
    const config: Config = try from_metadata(&equal);
    try std.testing.expectEqual(config.expert_count, config.expert_used_count);

    const over = [_]u32{ 513, 1_000, std.math.maxInt(u32) };
    for (over) |used| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.expert_used_count",
            .replacement = .{ .uint32 = used },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.TooManyExperts, from_metadata(&file));
    }
}

test "block_count must be a whole multiple of full_attention_interval, which may not be zero" {
    const intervals = [_]u32{ 5, 0 };
    for (intervals) |interval| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.full_attention_interval",
            .replacement = .{ .uint32 = interval },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.BlockCountNotMultiple, from_metadata(&file));
    }

    var six_buffer: [fixture_buffer_bytes]u8 = undefined;
    var six: gguf.File = try parse_fixture(std.testing.allocator, &six_buffer, .{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 6 }, // 48 of 6, and not this model's 4
    });
    defer gguf.deinit(&six, std.testing.allocator);
    const config: Config = try from_metadata(&six);
    try std.testing.expect(is_full_attention(&config, 5)); // layers 5 and 11, not 3 and 7
    try std.testing.expect(!is_full_attention(&config, 4));
}

test "two broken relations report the first one: head count before experts" {
    var plain_buffer: [fixture_buffer_bytes]u8 = undefined;
    var plain: gguf.File = try parse_fixture(std.testing.allocator, &plain_buffer, .{});
    defer gguf.deinit(&plain, std.testing.allocator);
    const model: Config = try from_metadata(&plain);
    try std.testing.expectEqual(@as(u32, 24), model.head_count);
    try std.testing.expectEqual(@as(u32, 10), model.expert_used_count);
    try std.testing.expectEqual(@as(u32, 512), model.expert_count);

    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .replaced_key = "qwen4exp.attention.head_count_kv",
        .replacement = .{ .uint32 = 5 }, // 24 heads, and 5 does not tile 24
        .replaced_key2 = "qwen4exp.expert_count",
        .replacement2 = .{ .uint32 = 1 }, // below the fixture's 10 experts used
    });
    defer gguf.deinit(&file, std.testing.allocator);
    try std.testing.expectError(error.HeadCountNotMultiple, from_metadata(&file));
}

test "is_full_attention is true for layers 3, 7, ... 47 of the real model" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    const first_eight = [_]bool{ false, false, false, true, false, false, false, true };
    for (first_eight, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, is_full_attention(&config, layer));
    }
    try std.testing.expect(!is_full_attention(&config, 46));
    try std.testing.expect(is_full_attention(&config, 47)); // the model's last layer
    try std.testing.expect(!is_full_attention(&config, 48)); // and one past it

    var full_layers: u32 = 0;
    for (0..config.block_count) |layer_index| {
        const layer: u32 = @intCast(layer_index);
        if (is_full_attention(&config, layer)) full_layers += 1;
    }
    try std.testing.expectEqual(@as(u32, 48), config.block_count); // the loop's own bound
    try std.testing.expectEqual(@as(u32, 12), full_layers); // 48 / 4, the roadmap's 12 layers
}

test "is_full_attention does not divide by zero and does not overflow at maxInt(u32)" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var config: Config = try from_metadata(&file);

    config.full_attention_interval = 0;
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(!is_full_attention(&config, 47));
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 1; // every layer
    try std.testing.expect(is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 2; // 4_294_967_296 is a multiple of 2
    try std.testing.expect(!is_full_attention(&config, 0));
    try std.testing.expect(is_full_attention(&config, 1));
    try std.testing.expect(is_full_attention(&config, std.math.maxInt(u32)));

    config.full_attention_interval = 3; // and 4_294_967_296 is not a multiple of 3
    try std.testing.expect(!is_full_attention(&config, std.math.maxInt(u32)));
}

test "the conv kernel and the per-layer width are refused at zero, the conv kernel first" {
    // Both zero in one file: the conv guard is the first of the two, so it is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 0 },
    }, error.PleConvKernelZero); // the width still holds the fixture's own 160

    try expect_config_error(.{
        .replaced_key = "qwen4exp.embedding_length_per_layer_input",
        .replacement = .{ .uint32 = 0 },
    }, error.PleEmbeddingLengthZero); // the conv kernel still holds the fixture's own 4

    // The other side of both bounds: one tap and one column are a window and an embedding.
    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.conv_kernel",
        .replacement = .{ .uint32 = 1 },
        .replaced_key2 = "qwen4exp.embedding_length_per_layer_input",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 1), one.ple.embedding_length_per_layer_input);
}

test "the n-gram size is refused outside 2..8, and its bound runs before the product" {
    // The three refusals are written as literals, so moving a bound in `check_ple_counts` moves no
    // input along with it. `0` is the n-gram whose subtraction would trap unguarded.
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        try expect_config_error(.{
            .replaced_key = "qwen4exp.ple.ngram_size",
            .replacement = .{ .uint32 = ngram },
        }, error.PleNgramSizeInvalid);
    }

    const two: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 }, // the lower bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), two.ple.head_count); // (2 - 1) * the fixture's 8

    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 8 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 8), wide.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 56), wide.ple.head_count); // (8 - 1) * the fixture's 8
}

test "the head count is derived and bounded, after the n-gram bound" {
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid); // (3 - 1) * 0 heads

    const one: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 1 },
    });
    try std.testing.expectEqual(@as(u32, 1), one.ple.head_count); // (2 - 1) * 1, the smallest

    const full: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // the upper bound, at it
    });
    try std.testing.expectEqual(@as(u32, 64), full.ple.head_count); // (2 - 1) * 64

    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 65 }, // one past the bound
    }, error.PleHeadCountInvalid);

    // Reachable only because the product is `u64`: `2 * 4_294_967_295` in `u32` would trap.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = std.math.maxInt(u32) },
    }, error.PleHeadCountInvalid); // (3 - 1) * 4_294_967_295
}

test "the two PLE bounds refuse each other's neighbour: n-gram before head count" {
    // Both PLE counts broken in one file: the n-gram question comes first, so n-gram 9 with no
    // heads answers `PleNgramSizeInvalid`, which the heads-only refusal above cannot show.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleNgramSizeInvalid);

    // An n-gram the count check refuses and a conv kernel the length check refuses, in one file:
    // `check_ple_lengths` runs before `check_ple_counts`, so the conv kernel is the answer.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 0 },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .uint32 = 0 },
    }, error.PleConvKernelZero);
}

test "layer_kind names the four-layer cycle" {
    const four: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 4 }, // 4 tiles the fixture's interval 4
    });
    try std.testing.expectEqual(@as(u32, 4), four.block_count); // the cycle this array describes

    const kinds = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (kinds, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&four, layer));
    }
}

test "layer_kind names the eight-layer cycle and the interval that tiles it twice" {
    const eight: Config = try config_of(.{
        .replaced_key = "qwen4exp.block_count",
        .replacement = .{ .uint32 = 8 }, // 8 tiles the fixture's interval 4: attention at 3 and 7
    });
    try std.testing.expectEqual(@as(u32, 8), eight.block_count); // the cycle this array describes
    const cycle = [_]Layer_kind{
        .delta_net, .delta_net, .delta_net, .attention,
        .delta_net, .delta_net, .delta_net, .attention,
    };
    for (cycle, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&eight, layer));
    }

    const twice: Config = try config_of(.{
        .replaced_key = "qwen4exp.full_attention_interval",
        .replacement = .{ .uint32 = 2 }, // the fixture's 48 tiles 2: every other layer
    });
    try std.testing.expectEqual(@as(u32, 48), twice.block_count);
    const alternating = [_]Layer_kind{
        .delta_net, .attention, .delta_net, .attention,
        .delta_net, .attention, .delta_net, .attention,
    };
    for (alternating, 0..) |expected, index| {
        const layer: u32 = @intCast(index);
        try std.testing.expectEqual(expected, try layer_kind(&twice, layer));
    }

    // Patched by hand, as the zero-interval test of `is_full_attention` does: `validate` keeps a
    // zero interval out of every read `Config`, so only a hand-made one reaches `layer_kind`.
    var zero: Config = try config_of(.{});
    zero.full_attention_interval = 0;
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 0));
    try std.testing.expectError(error.FullAttentionIntervalZero, layer_kind(&zero, 47));
}
test "a PLE layer index names a layer of this model, on both sides of block_count" {
    // The fixture's `block_count` is 48, so 47 is the last index the file can name.
    const last: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expectEqual(@as(u32, 47), last.ple.layers); // the accepted side, read back

    // The other accepted end: 0 is a layer of this model too, so a guard that refused it alongside
    // the negatives would answer `PleLayerOutOfRange` on this file.
    const first: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 0 } },
    });
    try std.testing.expectEqual(@as(u32, 0), first.ple.layers); // the layer index, read back
    try std.testing.expect(injects_ple(&first, 0)); // and the block sits at the layer it names
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
    }, error.PleLayerOutOfRange);

    // The half an `int32` key alone never shows: the element is signed, and `-1` reads as
    // 4_294_967_295 in the `u32` field, past every model's layer count.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = -1 } },
    }, error.PleLayerOutOfRange);

    // Both range guards in one file, and which answers: the layer index is out of range *and* head
    // 15's size is zero. The layer guard runs first, because it prices the layer the block belongs
    // to before any head is looked at.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 48 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleLayerOutOfRange);
    // The same file with the layer index back inside answers the head guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);
}

test "a head's offset and row count fit the row index the gather addresses" {
    // The reference's guard, over every element. The fixture's own sizes are ~2e7, so a pair can
    // pass each half alone and fail the sum: offset 2_147_483_646 fits `int32`, and adding the
    // fixture's size for head 7, 20_000_077, gives 2_167_483_723 -- past `maxInt(i32)`.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 7, .value = 2_147_483_646 } },
    }, error.PleHeadRangeInvalid);

    // The offset past the row index on its own, before any sum is taken.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 3, .value = 2_147_483_648 } },
    }, error.PleHeadRangeInvalid);

    // The pair exactly at the bound is accepted: the fixture's size for head 5 is 20_000_063, so
    // offset 2_127_483_584 puts the sum at 2_147_483_647, `maxInt(i32)`. `>` instead of `>=` in the
    // guard would refuse this file, and every other answer here stays green.
    const at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_at = .{ .index = 5, .value = 2_127_483_584 } },
    });
    try std.testing.expectEqual(@as(u64, 2_127_483_584), at_bound.ple.head_offsets[5]);

    // A head with no rows: its offset is the fixture's own 180_000_455, so the offset and the sum
    // both fit and only the zero half of the guard refuses. Dropping that conjunct survives every
    // other case in this file.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 9, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The size half at the bound, accepted: the fixture's offset for head 0 is 0, so a size of
    // exactly `maxInt(i32)` sums to the bound. Widening that half to `>=` refuses this file; the
    // test below keeps that half from being a guard that only ever refuses.
    const size_at_bound: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 2_147_483_647 } },
    });
    try std.testing.expectEqual(@as(u64, 2_147_483_647), size_at_bound.ple.head_vocab_sizes[0]);

    // The last head is the one the guard has to reach, not only the first: this is the sixteenth of
    // sixteen, so a walk that stopped one short of `head_count` would let it through.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 0 } },
    }, error.PleHeadRangeInvalid);

    // The last head, accepted: the fixture's offset for head 15 is 300_001_275, and a size of
    // 1_800_000_000 puts the sum at 2_100_001_275, inside the bound. The element is the sixteenth,
    // so an accepted file shows the guard walked to it and the value came back in the field.
    const extra: Config = try config_of(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_at = .{ .index = 15, .value = 1_800_000_000 } },
    });
    try std.testing.expectEqual(@as(u64, 1_800_000_000), extra.ple.head_vocab_sizes[15]);
    const short_of_range: Config = try config_of(.{});
    try std.testing.expectEqual(@as(u64, 0), short_of_range.ple.head_vocab_sizes[16]);
}

test "injects_ple names exactly the layer the `ple.layers` array holds" {
    const config: Config = try config_of(.{});
    try std.testing.expect(injects_ple(&config, 1)); // the real shard's layer: PLE injects
    try std.testing.expect(!injects_ple(&config, 0)); // below it
    try std.testing.expect(!injects_ple(&config, 2)); // above it, a DeltaNet layer
    try std.testing.expect(!injects_ple(&config, 47)); // the last layer of the fixture's model

    // The layer the file names, read from the array and asked back: a reader that hard-coded 1, or
    // left the field at its zero, answers differently at 47 and at 1.
    const high: Config = try config_of(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_at = .{ .index = 0, .value = 47 } },
    });
    try std.testing.expect(injects_ple(&high, 47));
    try std.testing.expect(!injects_ple(&high, 1));

    // No PLE block at all: the gate key is gone, so every field of `Ple` is zero and no layer
    // injects -- including layer 0, which is the index the zeroed field names.
    const none: Config = try config_of(.{ .omitted_key = key_ple_layers });
    try std.testing.expect(!injects_ple(&none, 0));
    try std.testing.expect(!injects_ple(&none, 1));
}

test "a PLE head size past the row index is refused before that sum is taken" {
    var huge: Config = try hand_config();
    huge.ple.head_offsets[0] = ple_head_range_max; // `maxInt(i32)`, the bound itself
    huge.ple.head_vocab_sizes[0] = std.math.maxInt(u64); // past any bound the sum could hold
    try expect_refuses(huge, error.PleHeadRangeInvalid);

    try std.testing.expectEqual(@as(u32, 6), huge.ple.head_count);
}

/// Test helper: a `Config` written field by field and already accepted by `validate`;
/// the blocks below refuse it by breaking its relations and bounds.
fn hand_config() Error!Config {
    var config: Config = std.mem.zeroes(Config);
    config.block_count = 6;
    config.context_length = 32;
    config.embedding_length = 8;
    config.head_count = 4;
    config.head_count_kv = 2;
    config.attention_key_length = 4;
    config.attention_value_length = 6;
    config.layer_norm_rms_epsilon = 0.00001;
    config.rope_dimension_count = 4;
    config.rope_freq_base = 10000.0;
    config.expert_count = 5;
    config.expert_used_count = 2;
    config.expert_feed_forward_length = 5;
    config.expert_shared_feed_forward_length = 5;
    config.full_attention_interval = 3;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 2;
    config.ssm_group_count = 2;
    config.ssm_time_step_rank = 3;
    config.ssm_inner_size = 6;
    config.hyper_connection_count = 4;
    config.hyper_connection_low_rank = 2;
    config.indexer_head_count = 2;
    config.indexer_key_length = 2;
    config.indexer_top_k = 4;
    config.ple.ngram_size = 3;
    config.ple.heads_per_ngram = 3; // (3 - 1) * 3 = the 6 heads the block declares
    config.ple.conv_kernel = 2;
    config.ple.embedding_length_per_layer_input = 16;
    config.ple.head_count = 6;
    config.ple.layers = 5; // the last of the 6 blocks, one below `block_count`
    config.ple.layer_multipliers = @splat(1);
    config.ple.head_offsets = @splat(7); // every head starts at row 7 ...
    config.ple.head_vocab_sizes = @splat(4); // ... and holds 4 rows, so its pair ends at row 11
    try validate(&config); // Precondition: the baseline passes every guard broken below
    return config;
}

/// Test helper: asserts that `validate` refuses `config` with `expected`.
fn expect_refuses(config: Config, expected: Error) !void {
    try std.testing.expectError(expected, validate(&config));
}

test "a hand-assembled Config passes validate, and the refusal helper reports another error" {
    const base: Config = try hand_config();
    try validate(&base); // the baseline a file could have written
    try std.testing.expectEqual(@as(u32, 6), base.ple.head_count); // the count the gate reads
    try std.testing.expect(injects_ple(&base, 5)); // ... at the last of the 6 blocks
    try std.testing.expect(!injects_ple(&base, 4)); // and at no other

    // Every refusal test below routes through `expect_refuses`, so the helper is pinned once, the
    // way `compare_u64` and `compare_bytes` pin themselves in src/gguf/fuzz.zig: a config that
    // answers nothing comes back as a failed expectation, not as a pass.
    var past: Config = base;
    past.ple.head_count = 65;
    const accepted: Error!void = validate(&base);
    const missed: anyerror!void = std.testing.expectError(error.TooManyExperts, accepted);
    try std.testing.expectError(error.TestExpectedError, missed);
    try expect_refuses(past, error.PleHeadCountInvalid);
}

test "a hand-assembled Config with no PLE block passes validate with the whole group zero" {
    var none: Config = try hand_config();
    none.ple.ngram_size = 0;
    none.ple.heads_per_ngram = 0;
    none.ple.conv_kernel = 0;
    none.ple.embedding_length_per_layer_input = 0;
    none.ple.head_count = 0;
    none.ple.layers = 0;
    none.ple.layer_multipliers = @splat(0);
    none.ple.head_offsets = @splat(0);
    none.ple.head_vocab_sizes = @splat(0);
    try validate(&none);
    try std.testing.expect(!injects_ple(&none, 0)); // the zero layer index injects nothing either

    var absent: Config = try hand_config();
    absent.ple.head_count = 0;
    absent.ple.ngram_size = 0;
    absent.ple.layers = 9; // past the 6 blocks
    absent.ple.head_offsets = @splat(std.math.maxInt(u64));
    absent.ple.head_vocab_sizes = @splat(0);
    try validate(&absent);
}

test "the PLE head count is bounded by the length of the two arrays it indexes" {
    // The array's own length, at it: `ple_head_count_max` is what `head_offsets` and
    // `head_vocab_sizes` are declared with, so 64 heads is the most the walk can read.
    var full: Config = try hand_config();
    full.ple.heads_per_ngram = 32; // (3 - 1) * 32 = the 64 heads declared
    full.ple.head_count = ple_head_count_max;
    try validate(&full);

    // One head past those two arrays, and 100 heads, the count a caller of `bind_model` can hand
    // over today: the walk would read past the end of both arrays, so the count is refused before
    // the walk starts, not by it.
    for ([_]u32{ 65, 100 }) |heads| {
        var past: Config = full;
        past.ple.head_count = heads;
        try expect_refuses(past, error.PleHeadCountInvalid);
    }

    var wide: Config = full;
    wide.ple.heads_per_ngram = 33;
    wide.ple.head_count = 66;
    try expect_refuses(wide, error.PleHeadCountInvalid);
}

test "a PLE head count its two factors do not derive is refused, and one they do is not" {
    // One head fewer and one head more than the 6 that the baseline's (3 - 1) * 3 derives. A count
    // bounded only by the two arrays' length lets both through.
    for ([_]u32{ 5, 7 }) |heads| {
        var off: Config = try hand_config();
        off.ple.head_count = heads;
        try expect_refuses(off, error.PleHeadCountMismatch);
    }

    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 3, .per_ngram = 3, .heads = 6 },
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 4, .per_ngram = 2, .heads = 6 },
        .{ .ngram = 3, .per_ngram = 4, .heads = 8 },
    }) |shape| {
        var derived: Config = try hand_config();
        derived.ple.ngram_size = shape.ngram;
        derived.ple.heads_per_ngram = shape.per_ngram;
        derived.ple.head_count = shape.heads;
        try validate(&derived);
    }

    var no_heads: Config = try hand_config();
    no_heads.ple.heads_per_ngram = 0;
    try expect_refuses(no_heads, error.PleHeadCountMismatch);

    // The widest `heads_per_ngram` a file can name: (3 - 1) * 4_294_967_295 is 8_589_934_590 heads,
    // a product a `u32` would wrap. Taken wide, it is compared, and cannot land on 6 by accident.
    var huge: Config = try hand_config();
    huge.ple.heads_per_ngram = std.math.maxInt(u32);
    try expect_refuses(huge, error.PleHeadCountMismatch);
}

test "a PLE head pair is bounded before its sum, at the bound and past it" {
    // The pair that ends exactly at the row index the gather addresses: `ple_head_range_max` minus
    // one, plus one row. A guard of `>=` on that sum refuses this config, which is not one row too
    // large.
    var at: Config = try hand_config();
    at.ple.head_offsets[0] = ple_head_range_max - 1;
    at.ple.head_vocab_sizes[0] = 1;
    try validate(&at);

    // One row past it, and each half past it on its own: the offset and the size are separate
    // conjuncts, so a guard that lost one of them is caught by the other config.
    var past_offset: Config = at;
    past_offset.ple.head_offsets[0] = ple_head_range_max;
    try expect_refuses(past_offset, error.PleHeadRangeInvalid);

    var past_size: Config = at;
    past_size.ple.head_vocab_sizes[0] = std.math.maxInt(u64);
    try expect_refuses(past_size, error.PleHeadRangeInvalid);

    // The pair whose sum wraps a `u64`: each half is bounded before the addition, so the answer is
    // an error rather than the `panic: integer overflow` an unguarded `offset + size` gives.
    var wrapped: Config = at;
    wrapped.ple.head_offsets[0] = std.math.maxInt(u64);
    try expect_refuses(wrapped, error.PleHeadRangeInvalid);

    // A head of no rows, refused by that conjunct alone: its offset, and its sum with a zero size,
    // both sit inside the bound. This is the pair that leaves `ple_rows_min` with no row at all.
    var empty: Config = try hand_config();
    empty.ple.head_vocab_sizes[0] = 0;
    try expect_refuses(empty, error.PleHeadRangeInvalid);
}

test "the PLE layer index is bounded by block_count, at it and past it" {
    const last: Config = try hand_config(); // layer 5 of 6 blocks, accepted by the baseline
    try validate(&last);

    var at_count: Config = last;
    at_count.ple.layers = 6; // `block_count` itself: the array of blocks has no slot 6
    try expect_refuses(at_count, error.PleLayerOutOfRange);

    var past: Config = last;
    past.ple.layers = 9;
    try expect_refuses(past, error.PleLayerOutOfRange);
}

test "the PLE n-gram size is refused outside the range the op implements, at both bounds" {
    for ([_]u32{ 0, 1, 9 }) |ngram| {
        var outside: Config = try hand_config();
        outside.ple.ngram_size = ngram;
        try expect_refuses(outside, error.PleNgramSizeInvalid);
    }
    const Shape = struct { ngram: u32, per_ngram: u32, heads: u32 };
    for ([_]Shape{
        .{ .ngram = 2, .per_ngram = 6, .heads = 6 },
        .{ .ngram = 8, .per_ngram = 3, .heads = 21 },
    }) |shape| { // both bounds of `ngram_size`, at them
        var inside: Config = try hand_config();
        inside.ple.ngram_size = shape.ngram;
        inside.ple.heads_per_ngram = shape.per_ngram;
        inside.ple.head_count = shape.heads;
        try validate(&inside);
    }
}

test "a PLE block with no conv taps or no per-layer width is refused, the taps first" {
    var no_taps: Config = try hand_config();
    no_taps.ple.conv_kernel = 0;
    try expect_refuses(no_taps, error.PleConvKernelZero);

    var no_width: Config = try hand_config();
    no_width.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(no_width, error.PleEmbeddingLengthZero);

    // Both zero in one config: the conv guard is the first of the two, so it is the answer.
    var neither: Config = try hand_config();
    neither.ple.conv_kernel = 0;
    neither.ple.embedding_length_per_layer_input = 0;
    try expect_refuses(neither, error.PleConvKernelZero);

    // The other side of both bounds: one tap and one column are a window and an embedding.
    var thin: Config = try hand_config();
    thin.ple.conv_kernel = 1;
    thin.ple.embedding_length_per_layer_input = 1;
    try validate(&thin);
}

test "attention heads the KV heads do not tile are refused at each end and at a divisor of 0" {
    var uneven: Config = try hand_config();
    uneven.head_count = 5; // 2 KV heads tile no whole number of them
    try expect_refuses(uneven, error.HeadCountNotMultiple);

    var wider_kv: Config = try hand_config();
    wider_kv.head_count_kv = 3; // 3 KV heads tile no whole number of the 4 heads
    try expect_refuses(wider_kv, error.HeadCountNotMultiple);

    var no_kv: Config = try hand_config();
    no_kv.head_count_kv = 0; // a divisor of 0 tiles nothing, and divides nothing
    try expect_refuses(no_kv, error.HeadCountNotMultiple);

    var exact: Config = try hand_config();
    exact.head_count = 6;
    exact.head_count_kv = 3;
    try validate(&exact);
}

test "more experts used than the model holds is refused, the equal count is not" {
    var too_many: Config = try hand_config();
    too_many.expert_used_count = 6; // one past the model's 5
    try expect_refuses(too_many, error.TooManyExperts);

    var all: Config = try hand_config();
    all.expert_used_count = 5; // the count itself: using every expert is the model's business
    try validate(&all);
}

test "block_count not tiled by the full-attention interval is refused, an interval of 0 too" {
    var uneven: Config = try hand_config();
    uneven.block_count = 7; // the interval of 3 tiles no whole number of blocks
    try expect_refuses(uneven, error.BlockCountNotMultiple);

    var no_interval: Config = try hand_config();
    no_interval.full_attention_interval = 0;
    try expect_refuses(no_interval, error.BlockCountNotMultiple);

    var one_interval: Config = try hand_config();
    one_interval.full_attention_interval = 6; // one interval covering all 6 blocks
    try validate(&one_interval);
}

test "the three relations run before the PLE group, whichever of them breaks" {
    var heads_and_ple: Config = try hand_config();
    heads_and_ple.head_count = 5;
    heads_and_ple.ple.head_count = 100;
    heads_and_ple.ple.conv_kernel = 0;
    try expect_refuses(heads_and_ple, error.HeadCountNotMultiple);

    var experts_and_ple: Config = try hand_config();
    experts_and_ple.expert_used_count = 6;
    experts_and_ple.ple.ngram_size = 9;
    try expect_refuses(experts_and_ple, error.TooManyExperts);

    var tiling_and_ple: Config = try hand_config();
    tiling_and_ple.block_count = 7;
    tiling_and_ple.ple.layers = 9;
    try expect_refuses(tiling_and_ple, error.BlockCountNotMultiple);
}

test "the PLE guards refuse each other's neighbour, in the order validate runs them" {
    // Six junctions, one per pair of adjacent guards. Each config trips two guards and expects
    // the earlier one's error, which is the only input that tells the two orders apart.
    var lengths_and_ngram: Config = try hand_config();
    lengths_and_ngram.ple.conv_kernel = 0;
    lengths_and_ngram.ple.ngram_size = 9;
    try expect_refuses(lengths_and_ngram, error.PleConvKernelZero);

    var ngram_and_heads: Config = try hand_config();
    ngram_and_heads.ple.ngram_size = 9;
    ngram_and_heads.ple.head_count = 100;
    try expect_refuses(ngram_and_heads, error.PleNgramSizeInvalid);

    var arrays_and_derived: Config = try hand_config();
    arrays_and_derived.ple.head_count = 65; // past both arrays, and no (3 - 1) * 3 either
    try expect_refuses(arrays_and_derived, error.PleHeadCountInvalid);

    var derived_and_layer: Config = try hand_config();
    derived_and_layer.ple.heads_per_ngram = 30; // (3 - 1) * 30 = 60, not the 64 named here
    derived_and_layer.ple.head_count = ple_head_count_max; // at the arrays' length, so they pass
    derived_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(derived_and_layer, error.PleHeadCountMismatch);

    var heads_and_layer: Config = try hand_config();
    heads_and_layer.ple.head_count = 100;
    heads_and_layer.ple.layers = 6; // `block_count`: refused by the layer guard, if it ran
    try expect_refuses(heads_and_layer, error.PleHeadCountInvalid);

    var layer_and_ranges: Config = try hand_config();
    layer_and_ranges.ple.layers = 6;
    layer_and_ranges.ple.head_vocab_sizes[0] = 0; // refused by the range walk, if it ran
    try expect_refuses(layer_and_ranges, error.PleLayerOutOfRange);
}
```

## Appendix B: `src/model/config_test.zig` (whole file, 666 lines)

```zig
//! The tests of `config.zig`: every one builds a metadata-only GGUF with the fixture of
//! `testing.zig`, parses it with `gguf/file.zig`, and asks `config.zig` the question under test,
//! so what reaches `from_metadata` is a file this repository's own writer wrote and its own reader
//! read back. A test keeps its `fixture_buffer_bytes` buffer alive as long as it holds the `File`.
const std = @import("std");

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig"); // test-only: the values these tests write
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule

const config_module = @import("config.zig"); // the reader every test below calls
const model_testing = @import("testing.zig"); // the fixture every test below builds on

const Value = gguf_metadata.Value;
const Config = config_module.Config;
const Ple = config_module.Ple;
const from_metadata = config_module.from_metadata;
const get_int_array = config_module.get_int_array;
const key_ple_layers = config_module.key_ple_layers;
const key_ple_layer_multipliers = config_module.key_ple_layer_multipliers;
const key_ple_head_offsets = config_module.key_ple_head_offsets;
const key_ple_head_vocab_sizes = config_module.key_ple_head_vocab_sizes;
const key_reads = config_module.key_reads;
const ple_key_reads = config_module.ple_key_reads;
const ple_ngram_size_max = config_module.ple_ngram_size_max;
const Spec = model_testing.Spec;
const Fixture = model_testing.Fixture;
const build_fixture = model_testing.build_fixture;
const parse_fixture = model_testing.parse_fixture;
const write_array_entry = model_testing.write_array_entry;
const fixture_buffer_bytes = model_testing.fixture_buffer_bytes;
const fixture_specs = model_testing.fixture_specs;
const array_specs = model_testing.array_specs;
const arrays_named_by_reads = model_testing.arrays_named_by_reads;
const fixture_bytes = model_testing.fixture_bytes;
const fixture_infos_end = model_testing.fixture_infos_end;
const spec_bytes = model_testing.spec_bytes;
const spec_row = model_testing.spec_row;
const table_u32 = model_testing.table_u32;
const has_fixture_key = model_testing.has_fixture_key;

const config_of = model_testing.config_of;
const expect_config_error = model_testing.expect_config_error;
test "the parsed fixture's keys and values view the caller's own buffer" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);

    // `gguf.parse` copies no bytes, so every key and string value must sit inside the buffer the
    // test owns: a pointer outside this span is memory that is dead when `from_metadata` reads it.
    const low: u64 = @intFromPtr(&buffer);
    const high: u64 = low + fixture_buffer_bytes; // the caller's span, from its own address
    for (file.entries) |entry| {
        const key_start: u64 = @intFromPtr(entry.key.ptr);
        try std.testing.expect(key_start >= low); // the key starts inside the buffer ...
        try std.testing.expect(key_start + @as(u64, entry.key.len) <= high); // ... and ends there
    }
    const architecture: Value = gguf.find_metadata(&file, "general.architecture").?;
    const name_start: u64 = @intFromPtr(architecture.string.ptr);
    try std.testing.expect(name_start >= low); // the value the architecture name points at too
    try std.testing.expect(name_start + @as(u64, architecture.string.len) <= high);
    try std.testing.expectEqualStrings("qwen4exp", architecture.string);
}

test "the fixture's byte map moves with the fixture, and the helper's guard knows it" {
    const architecture: Spec = spec_row("general.architecture");
    const architecture_bytes: u64 = spec_bytes(architecture); // the row this test drops

    const dropped_infos_end: u64 = fixture_infos_end - architecture_bytes;
    const dropped_len: u64 = gguf_tensor_info.data_start(dropped_infos_end, gguf.alignment_default);
    var dropped_buffer: [fixture_buffer_bytes]u8 = undefined;
    var dropped: gguf.File = try parse_fixture(std.testing.allocator, &dropped_buffer, .{
        .omitted_key = "general.architecture",
    });
    defer gguf.deinit(&dropped, std.testing.allocator);
    try std.testing.expectEqual(dropped_len, @as(u64, dropped.bytes.len)); // 48 bytes shorter
    try std.testing.expectError(error.MissingKey, from_metadata(&dropped)); // every key is required

    const other_name: []const u8 = "qwen4exp-not-the-architecture-and-longer"; // 40 bytes, 32 more
    const renamed: Spec = .{ .key = architecture.key, .value = .{ .string = other_name } };
    const longer_infos_end: u64 = fixture_infos_end - architecture_bytes + spec_bytes(renamed);
    const longer_len: u64 = gguf_tensor_info.data_start(longer_infos_end, gguf.alignment_default);
    var longer_buffer: [fixture_buffer_bytes]u8 = undefined;
    var longer: gguf.File = try parse_fixture(std.testing.allocator, &longer_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .string = other_name },
    });
    defer gguf.deinit(&longer, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, longer.bytes.len)); // the 32-byte growth
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&longer));

    var second_buffer: [fixture_buffer_bytes]u8 = undefined;
    var second: gguf.File = try parse_fixture(std.testing.allocator, &second_buffer, .{
        .replaced_key2 = "general.architecture",
        .replacement2 = .{ .string = other_name },
    });
    defer gguf.deinit(&second, std.testing.allocator);
    try std.testing.expectEqual(longer_len, @as(u64, second.bytes.len)); // the same length again
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&second));

    const head_count_of_fixture: u64 = (table_u32("qwen4exp.ple.ngram_size") - 1) *
        table_u32("qwen4exp.ple.heads_per_ngram"); // the derived head count, (3 - 1) * 8
    const halved_infos_end: u64 = fixture_infos_end - head_count_of_fixture * 4; // 8 bytes to 4
    const halved_len: u64 = gguf_tensor_info.data_start(halved_infos_end, gguf.alignment_default);
    var halved_buffer: [fixture_buffer_bytes]u8 = undefined;
    var halved: gguf.File = try parse_fixture(std.testing.allocator, &halved_buffer, .{
        .broken_array_key2 = key_ple_head_vocab_sizes,
        .broken_array2 = .{ .wrong_element_type = {} },
    });
    defer gguf.deinit(&halved, std.testing.allocator);
    try std.testing.expectEqual(halved_len, @as(u64, halved.bytes.len)); // half a row shorter
    try std.testing.expectError(error.InvalidArrayElementType, from_metadata(&halved));
}

test "the real model's hyperparameters parse into every Config field" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    const config: Config = try from_metadata(&file);

    try std.testing.expectEqual(@as(u32, 48), config.block_count);
    try std.testing.expectEqual(@as(u32, 262_144), config.context_length);
    try std.testing.expectEqual(@as(u32, 2_560), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 24), config.head_count);
    try std.testing.expectEqual(@as(u32, 2), config.head_count_kv);
    try std.testing.expectEqual(@as(u32, 256), config.attention_key_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention_value_length);
    try std.testing.expectEqual(@as(u32, 64), config.rope_dimension_count);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[0]);
    try std.testing.expectEqual(@as(i32, 11), config.rope_dimension_sections[1]);
    try std.testing.expectEqual(@as(i32, 10), config.rope_dimension_sections[2]);
    try std.testing.expectEqual(@as(i32, 0), config.rope_dimension_sections[3]);
    try std.testing.expectEqual(@as(u32, 512), config.expert_count);
    try std.testing.expectEqual(@as(u32, 10), config.expert_used_count);
    try std.testing.expectEqual(@as(u32, 640), config.expert_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 640), config.expert_shared_feed_forward_length);
    try std.testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try std.testing.expectEqual(@as(u32, 4), config.ssm_conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.ssm_state_size);
    try std.testing.expectEqual(@as(u32, 16), config.ssm_group_count);
    try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    try std.testing.expectEqual(@as(u32, 6_144), config.ssm_inner_size);
    try std.testing.expectEqual(@as(u32, 4), config.hyper_connection_count);
    try std.testing.expectEqual(@as(u32, 320), config.hyper_connection_low_rank);
    try std.testing.expectEqual(@as(u32, 4), config.indexer_head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer_key_length);
    try std.testing.expectEqual(@as(u32, 2_048), config.indexer_top_k);

    // The two float keys as the exact f32 bit patterns the real file holds, not as approximate
    // decimals: 1e-6 is 9.999999974752427e-07 in f32, and 1e7 is 0x4B189680.
    const epsilon_bits: u32 = @bitCast(config.layer_norm_rms_epsilon);
    const freq_bits: u32 = @bitCast(config.rope_freq_base);
    try std.testing.expectEqual(@as(u32, 0x3586_37bd), epsilon_bits);
    try std.testing.expectEqual(@as(u32, 0x4B18_9680), freq_bits);
}

test "row i of `key_reads` names field i of `Config`, and the fixture holds every key" {
    const info = @typeInfo(Config).@"struct";
    try std.testing.expectEqual(info.field_names.len, key_reads.len); // one row per field, no spare
    for (key_reads, info.field_names) |read, name| {
        try std.testing.expectEqualStrings(read.field, name); // the row names this field
        try std.testing.expectEqualStrings("qwen4exp.", read.key[0..9]); // and is this model's key
        if (std.mem.eql(u8, read.field, "ple")) {
            // The gate key, and nothing else: the group's six keys belong to `ple_key_reads`.
            try std.testing.expectEqualStrings("qwen4exp.ple.layers", read.key);
        }
    }
    try std.testing.expectEqual(
        @as(u64, key_reads.len) + 1 + @as(u64, ple_key_reads.len) - arrays_named_by_reads,
        @as(u64, fixture_specs.len),
    ); // the array rows a read table does not name are not in the scalar table

    for (key_reads) |read| {
        // every key asked for is in one of the two fixture tables
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (ple_key_reads) |read| {
        // the group's keys too, or its reader reads a key nobody wrote
        try std.testing.expect(has_fixture_key(read.key));
    }
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "general.architecture")) continue;
        var asked: bool = false;
        for (key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        for (ple_key_reads) |read| {
            if (std.mem.eql(u8, read.key, spec.key)) asked = true;
        }
        try std.testing.expect(asked); // and no row of the fixture asks for nothing
    }
}

test "a row's price is its key, its type id and its value's own width" {
    try std.testing.expectEqual(@as(u64, 14), spec_bytes(.{ .key = "k", .value = .{
        .bool = true,
    } })); // 8 length prefix + 1 key byte + 4 type id + 1 for a `bool`
    try std.testing.expectEqual(@as(u64, 21), spec_bytes(.{ .key = "k", .value = .{
        .int64 = -1,
    } })); // 8 + 1 + 4 + 8 for an `int64`
    try std.testing.expectEqual(@as(u64, 24), spec_bytes(.{ .key = "k", .value = .{
        .string = "abc",
    } })); // 8 + 1 + 4 + 8 length + 3 bytes of name
    try std.testing.expectEqual(@as(u64, 48), spec_bytes(spec_row("general.architecture")));
}

test "every key of the fixture's table is required: dropping any one is MissingKey" {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.layers")) continue;
        if (std.mem.eql(u8, spec.key, "qwen4exp.ple.image_token_id")) continue;
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        const bytes: []const u8 = try build_fixture(&buffer, .{ .omitted_key = spec.key });
        try std.testing.expect(@as(u64, bytes.len) < fixture_bytes); // the entry really vanished
        var file: gguf.File = try gguf.parse(std.testing.allocator, bytes);
        defer gguf.deinit(&file, std.testing.allocator);
        // Including `general.architecture`: a file with no architecture key misses a key, which
        // is a different answer from a file naming another architecture.
        try std.testing.expectError(error.MissingKey, from_metadata(&file));
    }
}

test "a wrong architecture is UnsupportedArchitecture, before the missing key beside it is read" {
    for ([_][]const u8{ "llama", "qwen4exp2", "Qwen4exp", "qwen4exp ", "" }) |name| {
        // `block_count` is dropped in the same file: an implementation that read every
        // hyperparameter key first would answer `MissingKey`, leaving the guard order untested.
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .omitted_key = "qwen4exp.block_count",
            .replaced_key = "general.architecture",
            .replacement = .{ .string = name },
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&file));
    }

    var typed_buffer: [fixture_buffer_bytes]u8 = undefined;
    var typed: gguf.File = try parse_fixture(std.testing.allocator, &typed_buffer, .{
        .replaced_key = "general.architecture",
        .replacement = .{ .uint32 = 4 }, // the key is there; it is not a name
    });
    defer gguf.deinit(&typed, std.testing.allocator);
    try std.testing.expectError(error.UnsupportedArchitecture, from_metadata(&typed));
}

test "an integer key is accepted in every GGUF integer type" {
    const forty_eight = [_]Value{
        .{ .uint8 = 48 },
        .{ .int8 = 48 },
        .{ .uint16 = 48 },
        .{ .int16 = 48 },
        .{ .uint32 = 48 },
        .{ .int32 = 48 },
        .{ .uint64 = 48 },
        .{ .int64 = 48 },
    };
    for (forty_eight) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
        // The untouched key still holds 48: an arm that read the wrong tag would shift the rest.
        try std.testing.expectEqual(@as(u32, 48), config.ssm_time_step_rank);
    }

    const widest = [_]struct { value: Value, want: u32 }{
        .{ .value = .{ .uint8 = 255 }, .want = 255 },
        .{ .value = .{ .uint16 = 65_535 }, .want = 65_535 },
        .{ .value = .{ .uint32 = 4_294_967_295 }, .want = 4_294_967_295 },
    };
    for (widest) |entry| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = entry.value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(entry.want, config.context_length);
    }
}

test "an integer key accepts zero in every signed GGUF type" {
    const zeros = [_]Value{
        .{ .int8 = 0 },
        .{ .int16 = 0 },
        .{ .int32 = 0 },
        .{ .int64 = 0 },
    };
    for (zeros) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        const config: Config = try from_metadata(&file);
        try std.testing.expectEqual(@as(u32, 0), config.context_length);
        // The untouched key still holds 48: a wrong signed tag would move the reads around it.
        try std.testing.expectEqual(@as(u32, 48), config.block_count);
    }

    // One below zero, same four types: the guard stays pinned, so the four above are a boundary.
    const below_zero = [_]Value{
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -1 },
        .{ .int64 = -1 },
    };
    for (below_zero) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }
}

test "an integer value no u32 holds is OutOfRange, and maxInt(u32) itself is not" {
    // `context_length` carries the boundary: it enters no relation, so an accepted value here is
    // accepted by `from_metadata`, not merely by `get_u32`.
    const too_big = [_]Value{
        .{ .uint64 = 4_294_967_296 }, // maxInt(u32) + 1
        .{ .uint64 = std.math.maxInt(u64) },
        .{ .int8 = -1 },
        .{ .int16 = -1 },
        .{ .int32 = -2_147_483_648 },
        .{ .int64 = -1 },
        .{ .int64 = std.math.maxInt(i64) },
    };
    for (too_big) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.context_length",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var last_buffer: [fixture_buffer_bytes]u8 = undefined;
    var last: gguf.File = try parse_fixture(std.testing.allocator, &last_buffer, .{
        .replaced_key = "qwen4exp.context_length",
        .replacement = .{ .uint64 = std.math.maxInt(u32) }, // the largest accepted value
    });
    defer gguf.deinit(&last, std.testing.allocator);
    const config: Config = try from_metadata(&last);
    try std.testing.expectEqual(@as(u32, 4_294_967_295), config.context_length);
}

test "a value that is not an integer is InvalidValueType, not MissingKey" {
    const not_counts = [_]Value{
        .{ .string = "48" },
        .{ .bool = true },
        .{ .bool = false },
        .{ .float32 = 48.0 },
        .{ .float64 = 48.0 },
    };
    for (not_counts) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.block_count",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }
}

test "a float key takes a float32 only, and a positive finite one" {
    const not_floats = [_]Value{
        .{ .float64 = 1e-6 }, // the right number, the wrong width
        .{ .uint32 = 10_000_000 }, // the right value as a count
        .{ .string = "1e7" },
        .{ .bool = true },
    };
    for (not_floats) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.rope.freq_base",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.InvalidValueType, from_metadata(&file));
    }

    const unusable = [_]Value{
        .{ .float32 = 0.0 },
        .{ .float32 = -1e-6 },
        .{ .float32 = std.math.inf(f32) },
        .{ .float32 = -std.math.inf(f32) },
        .{ .float32 = @bitCast(@as(u32, 0x7fc0_0001)) }, // a quiet NaN, from its bits
    };
    for (unusable) |value| {
        var buffer: [fixture_buffer_bytes]u8 = undefined;
        var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
            .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
            .replacement = value,
        });
        defer gguf.deinit(&file, std.testing.allocator);
        try std.testing.expectError(error.OutOfRange, from_metadata(&file));
    }

    var tiny_buffer: [fixture_buffer_bytes]u8 = undefined;
    var tiny: gguf.File = try parse_fixture(std.testing.allocator, &tiny_buffer, .{
        .replaced_key = "qwen4exp.attention.layer_norm_rms_epsilon",
        .replacement = .{ .float32 = 1e-38 }, // the smallest usable value still reads
    });
    defer gguf.deinit(&tiny, std.testing.allocator);
    const small: Config = try from_metadata(&tiny);
    try std.testing.expect(small.layer_norm_rms_epsilon > 0.0);
    try std.testing.expect(small.layer_norm_rms_epsilon < 1e-6);
}

test "the PLE scalars are read as a group, every one into its own field" {
    const config: Config = try config_of(.{});

    try std.testing.expectEqual(@as(u32, 3), config.ple.ngram_size);
    try std.testing.expectEqual(@as(u32, 8), config.ple.heads_per_ngram);
    try std.testing.expectEqual(@as(u32, 4), config.ple.conv_kernel);
    try std.testing.expectEqual(@as(u32, 248_044), config.ple.eos_token_id);
    // The fixture writes an id different from the EOS id, so the fallback of the test below can
    // never pass in place of this read.
    try std.testing.expectEqual(@as(u32, 248_045), config.ple.image_token_id);
    try std.testing.expectEqual(@as(u32, 160), config.ple.embedding_length_per_layer_input);
    // Derived from the two counts above, never read: `(3 - 1) * 8`. A reader that took a seventh
    // key out of the file has no 16 to answer with.
    try std.testing.expectEqual(@as(u32, 16), config.ple.head_count);
}

test "the image token id falls back to the EOS id, and only that one key is optional" {
    const without_image: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.image_token_id",
    });
    try std.testing.expectEqual(@as(u32, 248_044), without_image.ple.image_token_id);
    try std.testing.expectEqual(without_image.ple.eos_token_id, without_image.ple.image_token_id);

    // The other id of the pair is required: a fallback needs a value to fall back to, and the row
    // above has no `optional` set, so an absent EOS id is a missing key, not a zero.
    try expect_config_error(.{ .omitted_key = "qwen4exp.ple.eos_token_id" }, error.MissingKey);
}

test "a file with no PLE group leaves every field of it zero, keys and all" {
    // Only the gate key is gone: the block's six other keys are still in this file, so a reader
    // that went straight to them would derive a head count from the first two of those.
    const config: Config = try config_of(.{ .omitted_key = "qwen4exp.ple.layers" });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "the gate key is what opens the block: without it its keys are not read at all" {
    // A non-integer under a PLE key is accepted once the gate is gone, because nothing behind the
    // gate is read; the test below keeps the gate, and the pair pins the order.
    const config: Config = try config_of(.{
        .omitted_key = "qwen4exp.ple.layers",
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
    });
    try std.testing.expectEqual(std.mem.zeroes(Ple), config.ple);
}

test "a PLE key that is not an integer is InvalidValueType, before the zero checks beside it" {
    // Two PLE keys hold a `bool` in one file, and the n-gram read answers `InvalidValueType` first:
    // a reader that asked the two zero questions before reading would answer `PleConvKernelZero`.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .bool = true },
        .replaced_key2 = "qwen4exp.ple.conv_kernel",
        .replacement2 = .{ .bool = true },
    }, error.InvalidValueType);
}

test "a file that names its recurrent layers is refused, before any key is read" {
    // A key the fixture's table does not hold, added after its rows.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
    }, error.RecurrentLayersUnsupported);

    // The junction: `block_count` is missing in the same file. The check runs before the field
    // walk, so the refusal is the answer and not the missing key's `MissingKey`.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .uint32 = 3 },
        .omitted_key = "qwen4exp.block_count",
    }, error.RecurrentLayersUnsupported);

    // The value under the key is never looked at, so its type changes nothing.
    try expect_config_error(.{
        .added_key = "qwen4exp.attention.recurrent_layers",
        .added_value = .{ .bool = false },
    }, error.RecurrentLayersUnsupported);
}

test "an array of the wrong element type is InvalidArrayElementType, whatever its length" {
    // The two array guards and which one answers: this file holds the wrong *kind* of element at a
    // count that is also wrong, 17 offsets where `head_count` prices 16, so the type guard sits in
    // front of the length guard; the count-only cases below keep the pair from being one guard.
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_type_at_count = 17 },
    }, error.InvalidArrayElementType);
    // The same shape on the other key type: five sections where the field holds four, and each
    // element is a `uint64` where the key holds `int32`.
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_type_at_count = 5 },
    }, error.InvalidArrayElementType);
}

test "a row of the wrong element type holds elements this fixture never writes" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .wrong_element_type,
    });
    defer gguf.deinit(&file, std.testing.allocator);
    const value: Value = gguf.find_metadata(&file, key_ple_head_offsets) orelse
        return error.TestUnexpectedError; // the row is in the file; only its element type differs
    const array: gguf_metadata.Array = switch (value) {
        .array => |v| v,
        else => return error.TestUnexpectedError, // an array row, written by `write_array_entry`
    };
    try std.testing.expectEqual(gguf_metadata.ValueType.int32, array.element_type);
    try std.testing.expectEqual(@as(u64, 16), array.count); // the count this fixture prices
    // 16 elements at the 4 bytes that the `int32` element type prices.
    try std.testing.expectEqual(@as(u64, 16 * 4), @as(u64, array.bytes.len));
    for (0..16) |index| {
        const element: i32 = std.mem.readInt(i32, array.bytes[index * 4 ..][0..4], .little);
        try std.testing.expectEqual(@as(i32, 2_147_483_647), element); // the unwritten marker
    }
}

test "an array's element count is the one its key prices, and both sides refuse" {
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 3 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = "qwen4exp.rope.dimension_sections",
        .broken_array = .{ .element_count = 5 },
    }, error.InvalidArrayLength);

    // The reference's two refusals of `ple.layers`: "more than one element" and "zero elements".
    // The empty one is refused here and not by the gate above: the key's *presence* already opened
    // the block, so the gate's absence branch never runs.
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layers,
        .broken_array = .{ .element_count = 0 },
    }, error.InvalidArrayLength);

    // One element either side of the three multipliers, and of the sixteen per-head values. The
    // two per-head keys share one count, so breaking only one pins the read of the other: a reader
    // that asked for 16 offsets and 15 sizes would refuse the second key, not the first.
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 2 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 4 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_offsets,
        .broken_array = .{ .element_count = 15 },
    }, error.InvalidArrayLength);
    try expect_config_error(.{
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 17 },
    }, error.InvalidArrayLength);

    // One short of a field's bound, and the bound itself: 64 offsets are `head_count_max`, the
    // count the fixture reaches only when its two counts derive 64 heads.
    const wide: Config = try config_of(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 }, // (2 - 1) * 64 heads, the bound
    });
    try std.testing.expectEqual(@as(u32, 64), wide.ple.head_count);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 20_000_171), wide.ple.head_vocab_sizes[63]);
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 2 },
        .replaced_key2 = "qwen4exp.ple.heads_per_ngram",
        .replacement2 = .{ .uint32 = 64 },
        .broken_array_key = key_ple_head_vocab_sizes,
        .broken_array = .{ .element_count = 63 }, // one short of the count this file prices
    }, error.InvalidArrayLength);
}

test "every array key the reader asks for is required: dropping it is MissingKey" {
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
    }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_layer_multipliers }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_offsets }, error.MissingKey);
    try expect_config_error(.{ .omitted_key = key_ple_head_vocab_sizes }, error.MissingKey);
}

test "an array key holding a scalar is InvalidValueType, not MissingKey" {
    try expect_config_error(.{
        .omitted_key = key_ple_head_offsets,
        .added_key = key_ple_head_offsets,
        .added_value = .{ .uint32 = 16 }, // the count the key prices, as a scalar instead
    }, error.InvalidValueType);
    try expect_config_error(.{
        .omitted_key = "qwen4exp.rope.dimension_sections",
        .added_key = "qwen4exp.rope.dimension_sections",
        .added_value = .{ .bool = true },
    }, error.InvalidValueType);
    // The other junction of the same chain: a *string* is an array of one element to the reference,
    // and this reader refuses every non-array alike.
    try expect_config_error(.{
        .omitted_key = key_ple_head_vocab_sizes,
        .added_key = key_ple_head_vocab_sizes,
        .added_value = .{ .string = "offsets" },
    }, error.InvalidValueType);
}

test "the PLE counts are bounded before the arrays they price are read" {
    // `ngram_size` 9 is one past `ple_ngram_size_max`, and the fixture prices each array's length
    // from the count it writes, so this file carries nine multipliers where the field holds eight
    // slots; a reader that filled the field before bounding the count would write past it.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 9 },
    }, error.PleNgramSizeInvalid);

    // `heads_per_ngram` 0 derives `head_count` 0, so the fixture writes the two per-head arrays
    // empty: the derived count is refused before their lengths are asked for.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.heads_per_ngram",
        .replacement = .{ .uint32 = 0 },
    }, error.PleHeadCountInvalid);

    // And the array length is not what bounds the counts: the same nine-element multiplier row
    // under a legal `ngram_size` is the length answer, because the count guard sits in front.
    try expect_config_error(.{
        .replaced_key = "qwen4exp.ple.ngram_size",
        .replacement = .{ .uint32 = 3 },
        .broken_array_key = key_ple_layer_multipliers,
        .broken_array = .{ .element_count = 9 },
    }, error.InvalidArrayLength);
}

test "an array read zeroes the caller's slots past the elements the file holds" {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, .{});
    defer gguf.deinit(&file, std.testing.allocator);
    var slots: [ple_ngram_size_max]u64 = @splat(std.math.maxInt(u64));
    try get_int_array(&file, key_ple_layer_multipliers, u64, &slots, 3);
    try std.testing.expectEqual(@as(u64, 23_703_573_157_769), slots[0]);
    try std.testing.expectEqual(@as(u64, 20_109_073_645_365), slots[1]);
    try std.testing.expectEqual(@as(u64, 8_052_911_324_071), slots[2]);
    for (slots[3..]) |slot| try std.testing.expectEqual(@as(u64, 0), slot); // the five others
}
```

## Appendix C: `src/model/testing.zig` (whole file, 564 lines)

```zig
//! The GGUF fixture every test of `config.zig` builds its `Config` on: one whole metadata-only
//! shard written by this repository's own writer `gguf/builder.zig`, with one entry per key of
//! `key_reads` and of `ple_key_reads`, plus the architecture key, the byte map that prices that
//! shard entry by entry, and the helpers that write it, vary it one key at a time, and read it
//! back. Each test declares its own `fixture_buffer_bytes` buffer and keeps it alive as long as
//! it holds the `File`: `gguf.parse` copies no bytes, so every key and string value it hands back
//! is a view into that buffer.
const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_builder = @import("../gguf/builder.zig"); // test-only: the fixture writer
const gguf_metadata = @import("../gguf/metadata.zig");
const gguf_tensor_info = @import("../gguf/tensor_info.zig"); // test-only: the padding rule
const gguf_header = @import("../gguf/header.zig"); // test-only: the header's own width

const config = @import("config.zig"); // the two read tables this fixture is built from

const Value = gguf_metadata.Value;
const Config = config.Config;
const Error = config.Error;
const from_metadata = config.from_metadata;
const key_reads = config.key_reads;
const ple_key_reads = config.ple_key_reads;
const ple_head_count_max = config.ple_head_count_max;
const rope_section_count = config.rope_section_count;
const ple_layer_count = config.ple_layer_count;

/// One metadata entry of the fixture: the key as a **literal**, and the value to write under it.
/// The literals are deliberate: sharing `key_reads` between this table and the reads above would
/// move a typo in a row to both sides at once, and every test below would still pass while the
/// real file's keys went unread.
pub const Spec = struct {
    key: []const u8,
    value: Value,
};

/// The fixture's entries, in file order: `general.architecture`, one row per key of `key_reads`,
/// and one row per key of `ple_key_reads`, holding the values dumped out of
/// `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`. The one row whose value here is
/// not the real file's is marked below (the file holds 248056 under that key).
pub const fixture_specs = [_]Spec{
    .{ .key = "general.architecture", .value = .{ .string = "qwen4exp" } },
    .{ .key = "qwen4exp.block_count", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.context_length", .value = .{ .uint32 = 262_144 } },
    .{ .key = "qwen4exp.embedding_length", .value = .{ .uint32 = 2_560 } },
    .{ .key = "qwen4exp.attention.head_count", .value = .{ .uint32 = 24 } },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = .{ .uint32 = 2 } },
    .{ .key = "qwen4exp.attention.key_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.value_length", .value = .{ .uint32 = 256 } },
    .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = .{ .float32 = 1e-6 } },
    .{ .key = "qwen4exp.rope.dimension_count", .value = .{ .uint32 = 64 } },
    .{ .key = "qwen4exp.rope.freq_base", .value = .{ .float32 = 1e7 } },
    .{ .key = "qwen4exp.expert_count", .value = .{ .uint32 = 512 } },
    .{ .key = "qwen4exp.expert_used_count", .value = .{ .uint32 = 10 } },
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = .{ .uint32 = 640 } },
    .{ .key = "qwen4exp.full_attention_interval", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ssm.state_size", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.ssm.group_count", .value = .{ .uint32 = 16 } },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = .{ .uint32 = 48 } },
    .{ .key = "qwen4exp.ssm.inner_size", .value = .{ .uint32 = 6_144 } },
    .{ .key = "qwen4exp.hyper_connection.count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = .{ .uint32 = 320 } },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = .{ .uint32 = 128 } },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = .{ .uint32 = 2_048 } },
    .{ .key = "qwen4exp.ple.ngram_size", .value = .{ .uint32 = 3 } },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = .{ .uint32 = 8 } },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = .{ .uint32 = 4 } },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = .{ .uint32 = 248_044 } },
    // What is written is the end-of-text id plus one, so the id read from this key and the id the
    // fallback substitutes can never be mistaken for each other.
    .{ .key = "qwen4exp.ple.image_token_id", .value = .{ .uint32 = 248_045 } },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = .{ .uint32 = 160 } },
};

/// One array row of the fixture: the key, and the file's own elements typed. They live in their
/// own table because `Value`'s array payload is raw bytes, while the element type of the row is
/// exactly what `get_int_array` guards.
const Array_spec = struct { key: []const u8, elements: Array_elements };
const Array_elements = union(enum) {
    int32_array: []const i32,
    uint64_array: []const u64,
};

/// The five array rows, in the order the reader asks for them. Every value is the value shard 1
/// of `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` holds there, read back with the
/// product's own parser.
pub const array_specs = [_]Array_spec{
    .{
        .key = "qwen4exp.rope.dimension_sections",
        .elements = .{ .int32_array = &.{ 11, 11, 10, 0 } },
    },
    .{ .key = "qwen4exp.ple.layers", .elements = .{ .int32_array = &.{1} } },
    .{
        .key = "qwen4exp.ple.layer_multipliers",
        .elements = .{ .uint64_array = &.{
            23_703_573_157_769,
            20_109_073_645_365,
            8_052_911_324_071,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_offsets",
        .elements = .{ .uint64_array = &.{
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        } },
    },
    .{
        .key = "qwen4exp.ple.head_vocab_sizes",
        .elements = .{ .uint64_array = &.{
            20_000_003,
            20_000_023,
            20_000_033,
            20_000_047,
            20_000_059,
            20_000_063,
            20_000_069,
            20_000_077,
            20_000_081,
            20_000_093,
            20_000_107,
            20_000_147,
            20_000_153,
            20_000_159,
            20_000_161,
            20_000_171,
        } },
    },
};

/// How to vary the fixture: one entry omitted, two written with a different value, one added
/// after the rows, and up to two `array_specs` rows written differently from the file.
pub const Fixture = struct {
    omitted_key: ?[]const u8 = null,
    replaced_key: ?[]const u8 = null,
    replacement: Value = .{ .uint32 = 0 },
    replaced_key2: ?[]const u8 = null, // a second key: two broken relations in one file
    replacement2: Value = .{ .uint32 = 0 },
    added_key: ?[]const u8 = null, // a key the table above does not hold, written after its rows
    added_value: Value = .{ .uint32 = 0 },
    // One row of `array_specs` written differently from the file: `broken_array_key` names the
    // row and `broken_array` says how -- the type its elements are, their count, or the value of
    // one element this runtime has to address.
    broken_array_key: ?[]const u8 = null,
    broken_array: Broken_array = .{ .element_count = 0 },
    broken_array_key2: ?[]const u8 = null,
    broken_array2: Broken_array = .{ .element_count = 0 },
};

/// How `broken_array_key`'s row differs from the file's. `element_at`'s value is `i64` so a test
/// can write a negative layer index as easily as a row index past the bound; the row's own type
/// bounds it.
const Broken_array = union(enum) {
    wrong_element_type, // the count the key prices, at the other array type's width
    element_type_at_count: u64, // that other type, at exactly this many elements
    element_count: u64, // exactly this many elements, whatever the file's counts imply
    element_at: Element_at, // the file's own elements, one of them rewritten
};

const Element_at = struct { index: u64, value: i64 };

/// The fixture declares no tensors, so it has no data section: `finish` only pads.
const no_data: []const u8 = &.{};

/// Scratch space for one fixture. Units: bytes. Larger than the file on purpose: `finish` returns
/// the exact prefix, so the slack never reaches a test.
pub const fixture_buffer_bytes: u64 = 3_072;

/// Bytes of the fixture's GGUF header. Units: bytes -- the 24 `gguf/header.zig` declares as
/// `header_size_bytes` and its `parse` reads.
const fixture_header_bytes: u64 = gguf_header.header_size_bytes;

/// Test helper: bytes one `fixture_specs` row costs `write_entry`: the key's 8-byte length prefix
/// and its bytes, the value's 4-byte type id, and the value at its own width. The `array` tag is
/// the one the fixture never writes and `write_entry` refuses, so it is refused here too.
pub fn spec_bytes(spec: Spec) u64 {
    const value: u64 = switch (spec.value) {
        .uint8, .int8, .bool => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string => |v| 8 + @as(u64, v.len),
        .array => unreachable, // no `Config` key holds an array, here or in `write_entry`
    };
    assert(value >= 1); // no GGUF value is zero bytes, so no entry is only its key
    return 8 + @as(u64, spec.key.len) + 4 + value;
}

/// Test helper: the `fixture_specs` row written under `key`, so a test names the key it varies.
pub fn spec_row(key: []const u8) Spec {
    var found: ?Spec = null;
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) found = spec;
    }
    assert(found != null); // Precondition: the caller names a key the table holds
    return found.?;
}

/// Test helper: bytes one `array_specs` row costs `write_entry`: the key as `spec_bytes` prices
/// it, the array's head -- the element type's 4-byte id and the 8-byte count -- and the elements.
fn array_spec_bytes(spec: Array_spec) u64 {
    const elements: u64 = switch (spec.elements) {
        .int32_array => |values| 4 * @as(u64, values.len),
        .uint64_array => |values| 8 * @as(u64, values.len),
    };
    // A row with no elements still costs its key and the two heads.
    return 8 + @as(u64, spec.key.len) + 4 + gguf_metadata.array_header_size_bytes + elements;
}

/// Test helper: how many elements the fixture writes under `key`. The two index arrays are as
/// long as the field they fill, whatever the file says; the three PLE value arrays are as long as
/// the counts this fixture writes, because that is what a real file does: the reference prices
/// `layer_multipliers` at `ple_ngram_size` and the two per-head arrays at the head count it
/// derives, in `llama_model_qwen4exp::load_arch_hparams`. A test that moves a PLE count moves the
/// array length with it, so the count guard stays separate from the guard on the array length.
fn array_element_count(key: []const u8, ngram_written: u64, head_count_written: u64) u64 {
    if (std.mem.eql(u8, key, "qwen4exp.rope.dimension_sections")) return rope_section_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layers")) return ple_layer_count;
    if (std.mem.eql(u8, key, "qwen4exp.ple.layer_multipliers")) return ngram_written;
    return head_count_written; // the two per-head arrays, one element per derived head
}

/// The longest array row the fixture ever writes: a file whose PLE head count passes the bound is
/// refused before its arrays are read. Units: elements.
const array_elements_max: u64 = ple_head_count_max;

comptime {
    assert(rope_section_count <= array_elements_max);
    assert(ple_layer_count <= array_elements_max);
}

/// Test helper: the value an element of a row of the wrong element type carries. Such a row's
/// elements come from the scratch of the other width, which this row never wrote, so they hold a
/// value no correct fixture can hold.
const fixture_unwritten_i32: i32 = std.math.maxInt(i32);
const fixture_unwritten_u64: u64 = std.math.maxInt(u64);

/// Test helper: the elements of `spec` as this fixture writes them -- the row's own values, its
/// one value repeated to reach `count` or its tail dropped to stop there, and `broken` in place.
fn array_elements_for(
    spec: Array_spec,
    count: u64,
    broken: ?Broken_array,
    int32_scratch: []i32,
    uint64_scratch: []u64,
) Array_elements {
    assert(count <= array_elements_max); // Precondition: a row the table bounds, or a test's count
    for (array_specs) |row| {
        switch (row.elements) {
            .int32_array => |values| for (values) |value| assert(value != fixture_unwritten_i32),
            .uint64_array => |values| for (values) |value| assert(value != fixture_unwritten_u64),
        }
    }
    const at: ?Element_at = if (broken != null and broken.? == .element_at)
        broken.?.element_at
    else
        null;
    if (broken != null and
        (broken.? == .wrong_element_type or broken.? == .element_type_at_count))
    {
        switch (spec.elements) {
            .int32_array => {
                @memset(uint64_scratch, fixture_unwritten_u64);
                return .{ .uint64_array = uint64_scratch[0..count] };
            },
            .uint64_array => {
                @memset(int32_scratch, fixture_unwritten_i32);
                return .{ .int32_array = int32_scratch[0..count] };
            },
        }
    }
    return switch (spec.elements) {
        .int32_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                int32_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= std.math.minInt(i32)); // both halves, or `@intCast` traps
                assert(element.value <= std.math.maxInt(i32));
                int32_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .int32_array = int32_scratch[0..count] };
        },
        .uint64_array => |values| blk: {
            assert(values.len >= 1); // Precondition: a row of the table has something to repeat
            for (0..count) |index| {
                uint64_scratch[index] = values[@min(index, values.len - 1)];
            }
            if (at) |element| {
                assert(element.index < count); // Precondition: the test names an element it holds
                assert(element.value >= 0); // Precondition: a `uint64` row from a signed value
                uint64_scratch[element.index] = @intCast(element.value);
            }
            break :blk .{ .uint64_array = uint64_scratch[0..count] };
        },
    };
}

/// Test helper: the `uint32` the table itself holds under `key`, before any replacement.
pub fn table_u32(key: []const u8) u32 {
    for (fixture_specs) |spec| {
        if (!std.mem.eql(u8, spec.key, key)) continue;
        assert(spec.value == .uint32); // Precondition: the row named is a `uint32` one
        return spec.value.uint32;
    }
    unreachable; // Precondition: the caller names a key the table holds
}

/// Where the fixture's entries end: the header plus one entry per row of each table. Units: bytes.
pub const fixture_infos_end: u64 = blk: {
    var total: u64 = fixture_header_bytes;
    for (fixture_specs) |spec| total += spec_bytes(spec);
    for (array_specs) |spec| total += array_spec_bytes(spec);
    break :blk total;
};

/// The whole fixture: `fixture_infos_end` rounded up to `finish`'s padding. Units: bytes.
pub const fixture_bytes: u64 =
    gguf_tensor_info.data_start(fixture_infos_end, gguf.alignment_default);

const fixture_entry_count: u64 = fixture_specs.len + array_specs.len;

comptime {
    assert(fixture_infos_end < fixture_buffer_bytes); // The scratch space holds the entries.
    assert(fixture_bytes >= fixture_infos_end); // Padded up, never down ...
    assert(fixture_bytes - fixture_infos_end < gguf.alignment_default);
    // The fixture holds one entry per key this file reads, plus the architecture key: a row
    // added to one table and not the other trips here rather than in every test below.
    assert(@as(u64, fixture_specs.len) == @as(u64, key_reads.len) + 1 +
        @as(u64, ple_key_reads.len) - arrays_named_by_reads);
    assert(std.mem.eql(u8, key_reads[key_reads.len - 1].field, "ple"));
    @setEvalBranchQuota(10_000);
    for (key_reads) |read| {
        assert(has_fixture_key(read.key)); // every key `from_metadata` asks for is in the fixture
    }
    for (ple_key_reads) |read| {
        assert(has_fixture_key(read.key)); // and the same for the PLE group's keys
    }
    assert(arrays_named_by_reads == 2); // which rows those are, not merely how many
}

/// Array rows whose key one of the two read tables names: the RoPE sections row, and the PLE gate
/// key. The rest are read inside `read_ple`, so they have no `Key_read` row of their own.
pub const arrays_named_by_reads: u64 = blk: {
    var count: u64 = 0;
    for (array_specs) |spec| {
        if (names_key(spec.key)) count += 1;
    }
    break :blk count;
};

/// Test helper: does one of the two fixture tables hold `key`?
pub fn has_fixture_key(key: []const u8) bool {
    for (fixture_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    for (array_specs) |spec| {
        if (std.mem.eql(u8, spec.key, key)) return true;
    }
    return false;
}

/// Test helper: does one of the two read tables ask for `key`?
fn names_key(key: []const u8) bool {
    for (key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    for (ple_key_reads) |read| {
        if (std.mem.eql(u8, read.key, key)) return true;
    }
    return false;
}

/// Test helper: does the fixture name `name` with its optional key? `null` names nothing.
fn matches(name: []const u8, wanted: ?[]const u8) bool {
    const key: []const u8 = wanted orelse return false;
    return std.mem.eql(u8, name, key);
}

/// Test helper: one fixture entry, whichever of the 13 `Value` tags it carries.
fn write_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    value: Value,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    comptime {
        assert(@typeInfo(Value).@"union".field_names.len == 13);
    }
    switch (value) {
        .uint8 => |v| try builder.add_int(key, u8, v),
        .int8 => |v| try builder.add_int(key, i8, v),
        .uint16 => |v| try builder.add_int(key, u16, v),
        .int16 => |v| try builder.add_int(key, i16, v),
        .uint32 => |v| try builder.add_int(key, u32, v),
        .int32 => |v| try builder.add_int(key, i32, v),
        .uint64 => |v| try builder.add_int(key, u64, v),
        .int64 => |v| try builder.add_int(key, i64, v),
        .float32 => |v| try builder.add_f32(key, v),
        .float64 => |v| try builder.add_f64(key, v),
        .bool => |v| try builder.add_bool(key, v),
        .string => |v| try builder.add_string(key, v),
        .array => unreachable, // an array entry comes from `array_specs`, with its elements typed
    }
    assert(builder.position > before); // Something landed.
    assert(builder.position - before >= 8 + @as(u64, key.len));
}

/// Test helper: one row of `array_specs`, written with its elements' own width and type id.
pub fn write_array_entry(
    builder: *gguf_builder.Builder,
    key: []const u8,
    elements: Array_elements,
) gguf_builder.Error!void {
    const before: u64 = builder.position;
    switch (elements) {
        .int32_array => |values| try builder.add_int_array(key, i32, values),
        .uint64_array => |values| try builder.add_int_array(key, u64, values),
    }
    assert(builder.position - before == array_spec_bytes(.{ .key = key, .elements = elements }));
}

/// Test helper: the fixture's bytes -- the entries of `fixture_specs` and `array_specs` (minus
/// `omitted_key`, with `replacement` under `replaced_key`, `replacement2` under `replaced_key2`,
/// and one `array_specs` row broken in place), no tensor infos, and padding to the alignment.
pub fn build_fixture(buffer: []u8, fixture: Fixture) gguf_builder.Error![]const u8 {
    assert(@as(u64, buffer.len) == fixture_buffer_bytes); // Precondition: sized scratch.

    var entries: u64 = 0;
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        entries += 1;
    }
    entries += @as(u64, @intFromBool(fixture.added_key != null));
    assert(entries == fixture_entry_count - @as(u64, @intFromBool(fixture.omitted_key != null)) +
        @as(u64, @intFromBool(fixture.added_key != null)));

    var builder: gguf_builder.Builder = try gguf_builder.Builder.init(buffer, 0, entries);
    var ngram_written: u64 = table_u32("qwen4exp.ple.ngram_size");
    var heads_written: u64 = table_u32("qwen4exp.ple.heads_per_ngram");
    for (fixture_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var value: Value = spec.value;
        if (matches(spec.key, fixture.replaced_key)) value = fixture.replacement;
        if (matches(spec.key, fixture.replaced_key2)) value = fixture.replacement2;
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.ngram_size")) {
            ngram_written = value.uint32;
        }
        if (value == .uint32 and std.mem.eql(u8, spec.key, "qwen4exp.ple.heads_per_ngram")) {
            heads_written = value.uint32;
        }
        const before: u64 = builder.position;
        try write_entry(&builder, spec.key, value);
        assert(builder.position - before == spec_bytes(.{ .key = spec.key, .value = value }));
    }
    try write_array_entries(&builder, fixture, ngram_written, heads_written);
    if (fixture.added_key) |key| {
        const at: u64 = builder.position;
        try write_entry(&builder, key, fixture.added_value);
        assert(builder.position - at == spec_bytes(.{ .key = key, .value = fixture.added_value }));
    }
    assert(builder.metadata_written == entries);
    const plain_file = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null; // and the key it adds
    if (plain_file) {
        assert(builder.position == fixture_infos_end);
    }
    return builder.finish(gguf.alignment_default, no_data);
}

/// Test helper: the `array_specs` rows, written after the scalar entries.
fn write_array_entries(
    builder: *gguf_builder.Builder,
    fixture: Fixture,
    ngram_written: u64,
    heads_written: u64,
) gguf_builder.Error!void {
    var head_count_written: u64 = 0;
    if (ngram_written != 0) {
        head_count_written = @min((ngram_written - 1) * heads_written, array_elements_max);
    }
    var int32_scratch: [array_elements_max]i32 = undefined;
    var uint64_scratch: [array_elements_max]u64 = undefined;
    for (array_specs) |spec| {
        if (matches(spec.key, fixture.omitted_key)) continue;
        var count: u64 = array_element_count(spec.key, ngram_written, head_count_written);
        var broken: ?Broken_array = null;
        assert(fixture.broken_array_key == null or fixture.broken_array_key2 == null or
            !std.mem.eql(u8, fixture.broken_array_key.?, fixture.broken_array_key2.?));
        if (matches(spec.key, fixture.broken_array_key2)) {
            broken = fixture.broken_array2;
        }
        if (matches(spec.key, fixture.broken_array_key)) {
            broken = fixture.broken_array;
            if (fixture.broken_array == .element_count) {
                count = fixture.broken_array.element_count;
            }
            if (fixture.broken_array == .element_type_at_count) {
                count = fixture.broken_array.element_type_at_count;
            }
        }
        const elements: Array_elements =
            array_elements_for(spec, count, broken, &int32_scratch, &uint64_scratch);
        try write_array_entry(builder, spec.key, elements);
    }
}

/// Test helper: the fixture, built and parsed by `gguf.zig` itself, so `from_metadata` gets a
/// real `File` and not a hand-made one. The caller owns the buffer and deinits the file.
pub fn parse_fixture(allocator: std.mem.Allocator, buffer: []u8, fixture: Fixture) !gguf.File {
    const bytes: []const u8 = try build_fixture(buffer, fixture);
    const dropped: u64 = @as(u64, @intFromBool(fixture.omitted_key != null));
    const added: u64 = @as(u64, @intFromBool(fixture.added_key != null)); // the one entry added
    assert(@as(u64, bytes.len) < fixture_buffer_bytes); // A prefix, never the whole buffer.
    const plain_bytes = fixture.omitted_key == null and fixture.replaced_key == null and
        fixture.replaced_key2 == null and fixture.broken_array_key == null and
        fixture.broken_array_key2 == null and fixture.added_key == null;
    if (plain_bytes) {
        assert(@as(u64, bytes.len) == fixture_bytes);
    }
    const file: gguf.File = try gguf.parse(allocator, bytes);
    assert(@as(u64, file.entries.len) + dropped == fixture_entry_count + added);
    return file;
}

/// Test helper: the fixture of this file built and parsed, then read by `config.zig` into the
/// `Config` a test asks about. The caller owns the buffer.
pub fn config_of(fixture: Fixture) !Config {
    var buffer: [fixture_buffer_bytes]u8 = undefined;
    var file: gguf.File = try parse_fixture(std.testing.allocator, &buffer, fixture);
    defer gguf.deinit(&file, std.testing.allocator);
    return from_metadata(&file);
}

/// Test helper: asserts that the file one of these fixtures describes is refused by
/// `from_metadata` with `expected`.
pub fn expect_config_error(fixture: Fixture, expected: Error) !void {
    try std.testing.expectError(expected, config_of(fixture));
}
```

## Appendix D: `src/model.zig` (whole file, 12 lines)

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Nothing is re-exported; the area's files are imported by path.

test {
    _ = @import("model/config.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/config_validate_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
```
