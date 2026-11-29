VERDICT: APPROVE

## Plan conformance

The four committed files are byte-identical to the plan's appendices: I cut each fenced block out of
`plan.md` (A 361-1155, B 1161-1826, C 1832-2395, D 2401-2412) and `diff`ed against `HEAD` — no output
for any of the four. Nothing outside §3's four files is in the diff (`--stat`: `src/model.zig` +1,
`config_test.zig` -784ish, `config_validate_test.zig` +795, `testing.zig` +17). No test, assertion or
helper body was added; the only prose written is the 4-line `//!` header, the 3 `/// Test helper:`
lines over `hand_config`/`expect_refuses`, and the 4 over `config_of`/`expect_config_error`.

One deviation, audited against the plan text: it deletes `const Fixture = model_testing.Fixture;` and
`const array_specs = model_testing.array_specs;` from `config_test.zig`. `plan.md:47-48` states the
rule ("an alias no line of that file names is dropped") and `plan.md:56`/`plan.md:157` say Appendix B
drops 8 aliases. Those contradict each other: in Appendix B as written, `Fixture` and `array_specs`
occur on exactly their own alias lines (`grep -n` over the extracted fence: line 27 and line 33, no
other hit), so Appendix B carried two dead aliases. The implementer followed the rule, not the count.
Consequences are tracked rows, not gates: `wc -l` 664 (plan's 666), `loc` 27338 (prediction 27340).
No other dead alias or import survives in the three files (script over every `const x = ...` line: no
alias appears fewer than twice). `write_array_entry` at `src/model/config_test.zig:29` is named only
by a comment (`:524`) — §2's wording ("no line … names") covers it, base text, left alone.

## Correctness — the move is exact, and it runs

I did the inverse of the move myself, not the implementer's `awk` cut. Extracted every top-level
`test`/`fn` body (through the closing brace at column 0) from base `config_test.zig` (58 blocks) and
base `testing.zig` (14 blocks), and looked for each verbatim in the reviewed tree's five files:
**0 missing, 2 changed**, and the only difference in those two is `fn` → `pub fn` on
`config_of`/`expect_config_error`. Base has no top-level `// ` comment lines, so nothing lives between
blocks to lose. `grep -h '^test "' src/model/config*_test.zig | sort | uniq -d` prints nothing; 25 +
29 = 54 names, and the sorted name set is identical to base's.

Nothing stopped running: with a full `--summary all` run the reviewed tree reports
`29/29 steps succeeded; 683/683 tests passed` (exit 0), and a copy of the base tree with one planted
false assert reports `682/683 tests passed (1 failed)` — same 683 total on both sides, so the split
dropped no test from the run. (`tests 538` alone is a static declaration count, so this is the check
that matters, and it is a run count.)

Cross-file dangling prose: base has no `// ----` section dividers, and every relative comment
reference resolves inside the file it now sits in — kept `:425 → :434`, `:455 → :464`, `:500 → :513`;
moved `:413` names base 1104 (`a PLE head size past the row index…`), moved with it; moved `:370`'s
"same file" and kept `:222`/`:482`'s "the same file" mean the fixture, not the Zig file. `hand_config`
and `expect_refuses` are named nowhere in `config_test.zig`; no file outside `src/model.zig:7`
references the test files, and `hand_config`/`expect_refuses`/`config_of`/`expect_config_error` are
each defined once.

## Plants I ran this session

One copy of `src tests build.zig build.zig.zon` in `$TMPDIR/t126eval/copy`, one `ZIG_LOCAL_CACHE_DIR`
reused, one plant per command, each reverted and `diff -rq`-checked back to the reviewed tree
(`COPY-CLEAN`). Exit codes are the gate's own (`test_ok` reads them), and every kill below exits 1.

| plant | result |
|---|---|
| `config_validate_test.zig:286` `@as(u32, 4)` → `5` | fails: `373/374 tests passed (1 failed)`, named `model.config_validate_test.test.layer_kind names the four-layer cycle` — the moved blocks run in the main binary |
| `config.zig:452` `ple.ngram_size > ple_ngram_size_max` → `>=` | killed by 2 moved tests, `372/374` |
| `config.zig:322` drop the `size == 0 or` conjunct | killed by 3 moved tests, `371/374` — routes through `hand_config` + `expect_refuses` in their new file |
| `config.zig:354` delete `@memset(out[count..], 0);` | killed by kept `config_test` `an array read zeroes the caller's slots past the elements the file holds`, `373/374` |
| `config.zig:263` `!= null` → `== null` | 34 failures `340/374`, including kept `a file that names its recurrent layers is refused…` (`config_test.zig:477`), which calls `expect_config_error` through the alias to `testing.zig` |
| delete `config.context_length = 32;` from `hand_config` | survives: `374/374 tests passed`, exit 0 — confirms `plan.md:38-42`'s claim that unmarked `hand_config` would carry unkillable `statement-delete` survivors, which is why the `/// Test helper:` markers are right here |
| delete `try std.testing.expectError(expected, config_of(fixture));` from `testing.zig:563` | does not compile — `error: unused function parameter` ×2, so that `statement-delete` is an *invalid* mutant even without the marker: marking the helper costs no real reach |

So task.md's "the mutation score of `src/model/config.zig` does not fall" holds: every test body is
the base's bytes, all 54 run in the same binary (683 both trees), and guards whose only killers moved
are still killed through the new layout (plants 2 and 3).

## Mutation gate

`fitness.md`'s footer is honest and I agree with it: `Mutation: not applicable (… only test blocks,
`comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)`, `mutants_planted 0`,
so `mutation-score` and `no-surviving-mutants` carry **no information** this round — they are the tool
working on a move diff, not evidence. The plants above are the evidence, and the implementer's 7-row
hand table is consistent with mine. No claim was added to `tests/equivalent_mutants.jsonl` (0 survivors
appeared), which §7 item 8 requires.

## Nits (non-blocking)

- `src/model/testing.zig:551-553` — the doc comment ends "The caller owns the buffer." That is false
  at this declaration: `config_of(fixture)` takes no buffer; `var buffer: [fixture_buffer_bytes]u8`
  is declared inside it at line 554 and dies with the call, and the `gguf.File` is deinits'ed at line
  556 before `from_metadata`'s `Config` is returned. It is copied from `parse_fixture`'s comment at
  `:534` ("The caller owns the buffer and deinits the file"), where it is true. Rewrite it to the
  invariant that holds here — the returned `Config` borrows nothing (every `Ple` array is a fixed
  `[N]u64`, `config.zig:169-172`), so it outlives the call.

## Notes

- `src/model/config_test.zig:1-4` (kept base header, §2's explicit choice) says "every one builds a
  metadata-only GGUF … and parses it with `gguf/file.zig`". Measured over the kept blocks, 2 of 25
  name no fixture build or parse: `row i of \`key_reads\` names field i of \`Config\`, and the fixture
  holds every key` and `a row's price is its key, its type id and its value's own width` (both work off
  `fixture_specs`/`spec_bytes`). Those are the same two blocks at the base, so the sentence is no more
  false than before, only proportionally looser — no change asked for.
- `zig build test` prints 11 `failed command: …` lines with their diagnostics
  (`expected error.TooManyExperts, found void`, the slice diff, `usage: app …`) in **both** trees —
  11 in my cold run of the reviewed copy and 11 in the base copy — while `--summary all` reports
  `29/29 steps succeeded; 683/683 tests passed`. Pre-existing and identical before/after; my kills
  still exit 1, so `test_ok` does respond to real failures.
- The plan's `hand_config` group count (`plan.md:20`, "331 base lines") is a little high: the 14
  hand-`Config` blocks plus `hand_config` and `expect_refuses` total 316 lines by my extraction. Its
  conclusion is unaffected either way — moving only those leaves ~1 130 lines, so the wider split is
  forced by the 900-line acceptance item, and §2's reading of "the second kind" is the one the task
  can mean.
