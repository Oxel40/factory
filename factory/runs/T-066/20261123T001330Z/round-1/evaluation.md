VERDICT: APPROVE

## Plan conformance

Measured against `plan.md`, not against the report:

- §3/§6 line counts and greps all reproduce in the worktree: `wc -l` = 188 / 531 / 63 / 162 / 262 /
  430 / 142; `grep -c '^test '` = 0 / 14 / 1 / 2 / 3; `grep -c 'b.addTest' build.zig` = 8;
  `case_output_values_max` at `tests/golden/sample.zig:162` and its guard at `:203`;
  `git diff --numstat -- build.zig tests/golden/sample.zig tests/golden/ops_test.zig` =
  `46 9`, `70 612`, `10 2`. My own analyzer run reproduces §6 step 8 and the report exactly:
  `files 41, functions 190, tests 279, loc 14509, fn_lines_max 48, line_length_max 100,
  asserts 322, assert_density 2.064516129032258, vacuous_asserts 0, layer_violations 0,
  import_cycles 0, unreferenced_files 0, unregistered_files 0, history_refs 0`.
  `awk 'length > 100' tests/golden/*.zig build.zig` prints nothing.
- `git diff --name-only d9ec2ec -- src tests bench build.zig build.zig.zon` lists exactly the seven
  planned files: no `src/`, no golden `.bin`, no `tests/golden/gen/`, no `fitness/`, no fifth test
  file, no `build.zig` loop (§9). `tests` goes 278 → 279: one new declaration (§7.2) plus §7.3's
  one `expectError`; the 20 moved test names are §7's list verbatim, and the per-module run counts
  are 21 (ops 14 + sample 7), 8, 9, 10 — every moved test really runs.
- The move is a move. Multiset `comm` over the base `ops_test.zig` (1 073 lines) against the five
  finished files leaves **23** base lines with no exact twin, every one a `pub`-prefixed or
  `@import`/`@embedFile`-reshaped declaration line, a rewritten doc comment, or the reworded
  `unwritten` note; and **zero** base test-body or case-table line is unmatched. In the other
  direction, every line without a base twin is a doc/import/alias line, `pub` prefixes, or the new
  test of §7.2 plus §7.3's one assertion.
- Appendices A–E were extracted from `plan.md` and diffed against the files: they match byte for
  byte except the four claimed prose deviations, and I audited all four against the plan.
  1. Appendix B really does lose `model.` — `grep -n model` over Appendix B lines 1-16 finds
     nothing, while base line 8 begins "model. All three op files…", so the appendix shipped a
     sentence ending "reads the" followed by a new sentence. Restoring it and re-wrapping the same
     7 lines (file still 531, `line_length_max` still 100) is right.
  2. Appendices C/D/E say "The bytes come from `@embedFile`"; `grep -c '@embedFile'` is 0 in all
     three new op files (only `compare.zig` and `ops_test.zig` embed). The replacement sentences
     ("That file embeds the bytes", "which also embeds the bytes") are true of `compare.zig`.
  3. Appendix E's `f32_at` alias comment named the wrong set: §4.3's own row is
     ops_test 2 / rms_norm 0 / swiglu 0 / matvec 1, so the only other caller is the framing file.
     The fix is true.
  4. `within_ulp_bound` is at base `ops_test.zig:722`, called at base 786, 787, 821 — all inside
     the 691-833 block that moves to `swiglu_test.zig`. So §4.3's table omits one name but the
     plan's rule puts it where it is; no code follows. Confirmed by grep, not by the report.
- No alias is inert: every `compare.X` alias appears 3+ times in its file (declaration plus the
  §4.3 call count), and every import is used. The split also satisfies the acceptance item "no op
  test file defines a helper that another op test file also needs" by construction — a private
  helper used across files would not compile, and the build does.

## Correctness

`read_case` (`tests/golden/sample.zig:193-232`): the new guard sits third in the limit chain, after
`EmptyCase` and the element and row guards and **before** `output_values` is widened
(`@as(u64, output_values) * f32_bytes_per_element`), so nothing consumes the count before it is
bounded; `EmptyCase` still answers first for a zero field, and the arithmetic in §4.5's test buffers
is right (16 + 4 + 4 + 4 097×4 = 16 412; 16 + 4 + 4 + 4 096×4 = 16 408; `output_bytes` 16 384). The
constant's doc comment ("one value per element of its input vector … 4 096 x 4 = 16 384 bytes")
matches the goldens: 2 560/2 560, 640/640, 32/2 560.

Mutation, my own run: `fitness/mutate.sh . $TMPDIR/mut d9ec2eca9211` → **13 planted, 13 killed, 0
invalid, 0 survivors, 0 equivalents, `mutants_truncated false`, 9 s**, matching §8's prediction. I
listed the 13 with `analyzer --mutants`: 10 in `matvec_sections` (`matvec_test.zig:89-97`), 2 on the
new guard (`sample.zig:203` `boundary` `>`→`>=`, `guard-delete`), 1 `limit` on `swiglu_ulp_max`
(`swiglu_test.zig:26`, 4→5). So the gate is not vacuous, but `compare.zig` and every `test` block
got zero coverage — that part is mine to measure.

Ten hand plants in a copy under `$TMPDIR` (`src tests build.zig build.zig.zon`), one
`zig build test` each, all killed (exit 1), none in the worktree:

| plant | result |
| - | - |
| output guard moved below `if (consumed > bytes.len)` | `expected error.TooManyOutputValues, found error.TruncatedCase` |
| output guard moved above `EmptyCase` | §7.3's assert: `expected error.EmptyCase, found error.TooManyOutputValues`; and `expected error.TooManyElements, found error.TooManyOutputValues` |
| output guard moved one slot up (between the element and row guards) | `expected error.TooManyRows, found error.TooManyOutputValues` |
| `case_output_values_max = case_vector_elements_max * 2` | new test fails — the 16 408/16 412 buffer literals and `output_bytes == 16_384` pin the bound's *value*, not only its position |
| `case_output_values_max = case_vector_elements_max - 1` | new test crashes on the same postcondition |
| `count_differences` stride `index * f32_bytes_per_element` → `index` (`compare.zig`) | rms_norm and matvec "bit for bit" tests fail |
| `unwritten` sentinel `0xFFFF_FFFF` → `0` (`compare.zig`) | matvec refusal test fails (it asserts the pattern literally) |
| `f32_at` `.little` → `.big` (`compare.zig`) | matvec refusal test and ops_test's finiteness test fail |
| `rms_norm(made, vector, weight, …)` operands swapped (test block, tool cannot reach) | RMSNorm golden test fails |
| two rows of `files` swapped in `compare.zig` (positional coupling the split creates) | ops_test budget test fails; rms_norm and both matvec tests crash on their asserts |

That last one is the split's own new risk — `files[0]`, `files[1]`, `files[2]` in three files — and
it fails loudly rather than silently, so no test is missing for it.

## TigerStyle

No limit is unbounded now: the header's fourth field was the last section length without a named
maximum, and it has one (`case_output_values_max`, units in the name and the doc). The new test's
three asserts are not restatements of the guard above them (`output_bytes` comes from the size
table applied to the header's own count; `walk.rest.len == 0` is about the buffer). Comments
explain why, name no task or round (`history_refs 0`), and the four prose deviations each replaced a
false comment rather than adding one. Nothing was split to dodge `function-length`: `fn_lines_max`
stays 48 and every body moved whole.

## Nits (non-blocking)

- None

## Notes

- The task's bullet lists `ulp_order`, `ulp_difference`, `worst_ulp_difference` and `UlpReport` among
  "the comparison helpers they share"; §4.3 measured each as called by the SwiGLU file alone, and the
  task's own acceptance item is "no op test file defines a helper that another op test file also
  needs". Keeping them private to `swiglu_test.zig` (plan §9 forbids moving them) is the reading I
  judge correct — a helper with one caller in `compare.zig` would be dead flexibility.
- Coverage of `compare.zig` by the mutation pass is 0 by construction: its three helpers are
  `/// Test helper:` bodies, which `fitness/analyzer/src/mutants.zig` skips, and the `files`/`Case`/
  `File` table lines hold no plantable token. My four hand plants there are the evidence those
  helpers are pinned, and they are pre-existing code, newly exposed.
- Two tool behaviours, for the retro rather than for this change: `guard_mutants` plants
  `guard-swap` only when *both* adjacent guard lines are changed lines, so at this diff the two
  order mutants around the new guard (`sample.zig:201-203`) were outside the pass and I planted them
  by hand (both killed); and the `/// Test helper:` comment at `tests/golden/matvec_test.zig:84-85`
  attaches to `const MatvecSections` (line 86), not to `fn matvec_sections`, which is why 10 of the
  pass's 13 mutants landed inside that function body — the pass treats it as product code while it
  skips `compare.zig`'s helpers. Both are base-tree facts, and the 13 kills are real kills.
- `tests/golden/ops_test.zig:7` keeps the base sentence "The bytes come from `@embedFile`, so
  nothing here opens a file or reads the model". After the split this file embeds only
  `ops/README.md` (line 32) and reaches the three goldens through `compare.zig`'s embeds, which the
  alias comment on line 23 states. The sentence is true as written, so it stays a note, not a
  follow-up task.
- `case_output_values_max` is deliberately the element limit (4 096 values), and the three op
  goldens queued in `BACKLOG.md` (T-059, T-064, T-065) declare at most one output value per input
  element. If one of them declares more, the guard refuses its golden and that task widens the
  constant — the bound is in `tests/golden/sample.zig`, the file the plan says those tasks own.
- The report says "the `pub ` prefix on the twelve moved declarations"; there are thirteen
  (`grep -c '^pub ' tests/golden/compare.zig` → 13, the plan's own step-1 Check). A report count,
  not a tree fact.
- `fuzz_edges` 640 → 635 in this round's fitness run (the report saw 620): tracked, not a gate, and
  the fuzz step is rooted at `src/gguf.zig`, which this diff never touches — corpus-cache warmth, as
  `fitness/run.sh`'s header describes.
