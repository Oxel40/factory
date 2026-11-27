# T-108 round 1 — implementer report

## Summary

The plan's code was already in the tree when I started (commit `3224c5c`, "T-108: the plan's
code, applied by the orchestrator"), so this round's work was verification: I changed no file.
I checked each of the five written paths against its appendix fence (extracted the fenced block
from `plan.md` and diffed it with the file), checked that the move carried the code unchanged,
ran every §6 check, the whole fitness suite with `FITNESS_MUTATION_BASE` set, and both mutation
runs §6 items 8 and 9 name. All gates pass; both mutation runs leave no unclaimed survivor.

Move verified by counts, not by eye:

```
$ python3 <diff of the base's fixture+test block against the two new files, non-blank lines>
lines of base fixture+test block: 1663; identical text lines reused: 1655
lines made `pub` (same text plus the 4-char prefix): 14
unpaired missing lines: 8; unpaired new lines: 79
```

The 8 unpaired deletions are the base's 6-line section banner (`// ------…` plus the five
`// Tests: a GGUF fixture …` lines) and the one `const fixture_bytes: u64 = gguf_tensor_info…`
line §4.2 breaks after the `=` because `pub` pushes it past 100 columns (its pair is the two
lines `pub const fixture_bytes: u64 =` / `    gguf_tensor_info.data_start(…)`). The 79 new lines
are the two `//!` headers, the import blocks, the 33 alias lines, and the 7 new
`/// Test helper:` first-lines. Test names are identical and in the base's order:

```
$ diff <(git show f548bffcb671:src/model/config.zig | grep '^test "') <(grep '^test "' src/model/config_test.zig) && echo SAME_NAMES
SAME_NAMES
$ grep -c '^test "' src/model/config_test.zig
41
```

All 41 run in the main test binary, under their new module name (`All 360 tests passed.`; the
first three lines the run prints for them):

```
278/360 model.config_test.test.the parsed fixture's keys and values view the caller's own buffer...OK
279/360 model.config_test.test.the fixture's byte map moves with the fixture, and the helper's guard knows it...OK
280/360 model.config_test.test.the real model's hyperparameters parse into every Config field...OK
```

§6 item 2, the fixture out of the product file:

```
$ grep -c 'fixture\|Fixture\|^test ' src/model/config.zig
0
$ grep -c '^test \|^[[:space:]]*test ' src/model/config.zig
0
```

Every one of the 14 functions of `src/model/testing.zig` carries `/// Test helper` as the first
line of its doc comment (15 markers in the file; the extra one is on the
`fixture_unwritten_i32` / `fixture_unwritten_u64` pair), as are `config_of` and
`expect_config_error` in `config_test.zig`. No name in `src/` or `tests/` outside
`config_test.zig` imports `model/testing.zig` except `src/model.zig`'s registration `test` block.

## Files changed

None. `zig fmt src build.zig` changed nothing and `git status --short` is empty, so the diff this
round is the orchestrator's commit, exactly the five paths §3 names:

```
$ zig fmt src build.zig; git status --short
(no output)
$ git diff --numstat f548bffcb6712452e1862a3dc67a332d227f46ff HEAD
2	0	src/model.zig
13	1814	src/model/config.zig
1229	0	src/model/config_test.zig
645	0	src/model/testing.zig
1	0	tests/equivalent_mutants.jsonl
$ wc -l src/model/config.zig src/model/testing.zig src/model/config_test.zig src/model.zig tests/equivalent_mutants.jsonl
   582 src/model/config.zig
   645 src/model/testing.zig
  1229 src/model/config_test.zig
    12 src/model.zig
    21 tests/equivalent_mutants.jsonl
  2489 total
```

Each file is byte-for-byte its appendix fence (fence lines / file lines: A 645/645,
B 1229/1229, C 582/582, D 12/12; `unified_diff` empty for all four).

## Deviations from the plan

1. **I wrote nothing, because the plan's whole file set was already committed.** §6 steps 1 and 3
   are the orchestrator's commit `3224c5c`; steps 2 and 4-10 are checks, and I ran them all. This
   is what the round's instructions describe ("the plan's code is already in the tree"), not a
   plan body I could not find.
2. **`src/model/config.zig` is 582 lines, not 585.** §1 ("2 383 lines to 585"), §3 ("2 383 to 585
   lines"), §4.1 ("The base file's lines 1-585 are kept") and §6 item 1 (`wc -l` … prints `585`)
   all say 585; Appendix C's own heading says "(whole file, 582 lines)" and its fence holds 582
   lines, which is what is in the tree. The fence is the text, so I kept it. The same 3-line drift
   makes §4.1's pasted `grep -n '^pub '` block wrong in both columns: it lists lines
   67, 73, 74, 75, 84, 85, 90, 94, 100, 123, 141, 395, 431 for names that sit at
   64, 70, 71, 72, 81, 82, 87, 91, 97, 120, 138, 392, 414:

   ```
   $ grep -n '^pub ' src/model/config.zig | sed -n '1,25p'
   32:pub const Error = error{
   54:pub const architecture_name: []const u8 = "qwen4exp";
   64:pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";
   70:pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
   71:pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
   72:pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";
   81:pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
   82:pub const ple_head_count_max: u32 = ple_rows.head_count_max;
   87:pub const rope_section_count: u32 = 4;
   91:pub const ple_layer_count: u32 = 1;
   97:pub const ple_head_range_max: u64 = std.math.maxInt(i32);
   120:pub const ple_key_reads = [_]Ple_key_read{
   138:pub const key_reads = [_]Key_read{
   182:pub const Ple = struct {
   …
   ```

   The 13 names §4.1 lists are the 13 newly-`pub` ones (`Error`, `architecture_name`, `Ple`,
   `Layer_kind`, `from_metadata`, `injects_ple`, `layer_kind`, `is_full_attention` were already
   `pub` at the base).
3. **§6 item 4's expected numstat is off in both columns.** It predicts
   `15	1813	src/model/config.zig`; the run prints `13	1814	src/model/config.zig` (above).
   13 matches §4.1's own list of thirteen names and the 13 added `pub ` prefixes in the diff; §3's
   "15 lines changed to `pub`" is the stale number.
4. **§4.1's paste also prints `pub const rope_section_count: u64 = 4;`; the tree has `u32`.**
   The base line 90 reads `const rope_section_count: u32 = 4;`, and the move keeps that type. The
   two `limit` mutants §7 item 45 predicts for that line and for
   `pub const ple_layer_count: u32 = 1;` were both planted and both killed by the §6 item 9 run
   (below).
5. **§4.3 says "36 one-line aliases, 18 from `config_module` and 18 from `model_testing`"; the
   file holds 33: 18 and 15.** 15 is the set §2 and §4.2 both name ("the set is exactly the 15
   names Appendix B's `model_testing.` aliases list", "Fifteen declarations are `pub`"), and the
   fence holds 15. No alias is unused: checking every alias against the rest of its file finds 0
   unread in `config_test.zig` and 0 unread among the 6 `config.` aliases in `testing.zig`.
6. **§6 item 8's numbers: 88 generated is actually 95 generated / 88 planted, and the claim sits
   at `:399`, not `:402`.** The run the acceptance names
   (`mutate.sh . "$TMPDIR/m" HEAD src/model/config.zig` — with a file named, `mutate.sh` mutates
   that file whole, so `HEAD` is the right base here):

   ```
   ### Mutation: 87 of 88 mutants killed (all of `src/model/config.zig`)

   7 did not compile and count for nothing; 110 s.

   No mutant survived.
   ```

   and its one claimed equivalent is the base's existing
   `src/model/config.zig:399` boundary claim (`offset > ple_head_range_max` → `offset >= …`),
   matched by text. `mutation.json` for that run: `mutants_generated 95, mutants_planted 88,
   mutants_killed 87, mutants_survived 0, mutants_equivalent 1, mutants_invalid 7, seconds 110`.
   Nothing was planted in fixture code because none is left in that file.
7. **§8's `loc` prediction is 28 534; measured 28 531** (the same 3-line fence gap). Every other
   predicted metric matched: `tests` 524, `asserts` 2.035830618892508, `fn_lines_max` 66,
   `line_length_max` 100, `usize_count` 0, `history_refs` 0, `vacuous_asserts` 0,
   `unregistered_files` 0, `unreferenced_files` 0, `layer_violations` 0, `import_cycles` 0,
   `citations_bad` 9, `todo_count` 0, `mutants_planted` 3, `mutants_survived` 0,
   `mutants_equivalent` 1. `fuzz_edges` is a track row, not a gate: §8 writes 838, the two runs
   printed 865 and 866.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

All gates pass. `zig build` exit 0; `zig build test` exit 0 (the `failed command: … --listen=-`
line the build prints belongs to `gguf.fuzz.test.fuzz the GGUF writer through the parser` writing
its replay diagnostics to stderr; that test binary reports `All 360 tests passed.` and exits 0,
and the fuzz step is unchanged by this task). `zig fmt --check src build.zig` prints nothing, and
`awk 'length > 100 {print FILENAME":"FNR}' src/model/*.zig` prints nothing.

```
$ FITNESS_MUTATION_BASE=f548bffcb6712452e1862a3dc67a332d227f46ff MUTATION_BUDGET_S=600 \
    /home/erik/factory/fitness/run.sh . "$TMPDIR/fit2"
### Fitness: all gates pass
| tests-never-shrink | tests | 524 | no_decrease - | 524 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | no_increase - | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| mutation-score | mutation_score | 1 | track - | 1 | no | pass |
| mutation-runs | mutation_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | 0 | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | 1 | track - | 1 | no | pass |
| mutants-invalid | mutants_invalid | 0 | track - | 8 | no | pass |
| mutants-planted | mutants_planted | 3 | track - | 36 | no | pass |
| size | loc | 28531 | track - | 28454 | no | pass |
```

(the table has 37 rows; the ones above are the ones §8 flags to watch, and every row of it reads
`pass`). The first `run.sh` call, made exactly as the round's prompt writes it with no
`FITNESS_MUTATION_BASE`, printed `mutation_ok -`, `mutation_score -` and `mutants_survived -`
while still saying "all gates pass" — those three gates do not run without a base — so the run
pasted above is the one with `FITNESS_MUTATION_BASE` set to the task base.

Mutation, §6 item 9 / the command this round's prompt names
(`MUTATION_BUDGET_S=600 timeout 840 fitness/mutate.sh . "$TMPDIR/mutation" f548bffcb6712452e1862a3dc67a332d227f46ff`):

```
### Mutation: 2 of 3 mutants killed (lines changed since `f548bffcb671`)

0 did not compile and count for nothing; 10 s.

No mutant survived.

Claimed equivalent (the evaluator judges each reason):

- `src/model/testing.zig:193` limit: `pub const fixture_buffer_bytes: u64 = 3_072;` → `pub const fixture_buffer_bytes: u64 = 3073;`: …
```

3 generated, 3 planted, 2 killed, 0 survived, 1 claimed. The two killed are the `rope_section_count`
`4 → 5` and `ple_layer_count` `1 → 2` `limit` mutants §7 item 45 names. The one claim is the line
Appendix E appends; `testing.zig` generates exactly that one mutant and
`src/model/config_test.zig` generates none, which is why §7 item 43's numbers hold. I planted
nothing by hand and appended nothing to `tests/equivalent_mutants.jsonl` beyond the line the plan's
Appendix E already applied (21 lines; `tail -n 1 | jq -r .file` prints `src/model/testing.zig`).

Acceptance, item by item: `zig build test` exit 0 with `tests` 524, the base's count;
`config.zig` 582 lines (≤ 700) with no `test` block and no fixture declaration; the acceptance's
own mutation command leaves no unclaimed survivor; the diff is `src/model/`, `src/model.zig` and
`tests/equivalent_mutants.jsonl` only (`git diff --name-only f548bff` also lists the
`factory/runs/T-108/…` journals, which the orchestrator wrote).

## Concerns

- **Moved comments whose "this file" named `config.zig` now sit in a file that reads no keys.**
  `src/model/config_test.zig:200` — "The fixture holds exactly the keys this file reads, plus the
  architecture key" — and `src/model/testing.zig:384` — "The fixture holds one entry per key this
  file reads" — were true in the base, where the read tables and the fixture shared one file. In
  `config_test.zig` the sentence's subject reads nothing; in `testing.zig` the keys belong to
  `config.zig`, which `testing.zig` only aliases. I left both byte-identical because §9 forbids
  re-wording ("no comment is re-flowed except the two `config.zig` header lines") and the task
  demands the body move unchanged. The other nine `this file` in `config_test.zig`
  (`:668, 886, 905, 997, 1040, 1075, 1131, 1147`) read of the synthetic GGUF file the fixture
  writes, and `:1140` ("survives every other case in this file") is true of `config_test.zig`.
- **`tests/equivalent_mutants.jsonl:15` still claims an equivalence for
  `const fixture_buffer_bytes: u64 = 3_072;` in `src/model/config.zig`, a line this move deletes.**
  §9 says keep it ("the file is a log of claims"), and line 21 carries the same claim for the new
  home, so the log now holds the claim twice with the older path dead. A future sweep may want the
  stale line annotated or removed.
- **The moved fixture is invisible to the mutation gate by design.** All 14 of `testing.zig`'s
  functions carry `/// Test helper`, so `mutate.sh` excludes their bodies and generates 1 mutant
  in the whole file; `config_test.zig` generates none. That is what `task.md` asks for ("Its
  helpers keep (or get) their `/// Test helper` comments, so the mutation tool leaves them
  alone"), and the 41 tests are what exercise `build_fixture`, `write_entry` and
  `array_elements_for` — but an injected bug there is no longer something `no-surviving-mutants`
  can see, so an evaluator who wants that coverage has to hand-plant it.
- `fuzz_edges` moved 842 → 865/866 between my two runs and §8 predicted 838. It is a track row and
  the fuzz corpus is untouched; the number comes from the fuzzer's own coverage counter.
- Nothing here re-registers or re-wires `build.zig`: the `src/` test modules come in through
  `src/main.zig` → `src/model.zig`, which is why Appendix D's two lines are what make the 41
  moved tests run (§8's note: an unregistered `config_test.zig` would drop `tests` to 483).
