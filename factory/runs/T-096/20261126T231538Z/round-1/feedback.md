VERDICT: APPROVE

## What was checked

Diff under review: `git diff 6edd856 -- src tests bench build.zig build.zig.zon` touches exactly two
product paths, `src/model/config.zig` (+232 −118, 1026 lines) and `src/cli/inspect.zig` (+44 −11,
560 lines). Nothing in `tests/`, `bench/`, `build.zig`, `tests/equivalent_mutants.jsonl` or
`fitness/holistic/inspect.expected` changes; no probe line survives in the tree
(`grep -c dual_hidden_size src/model/config.zig` → 0). `zig fmt --check src` exits 0; no line in
either file exceeds 100 columns.

**1. Plan conformance.** All five §6 steps are present: `Key_read` + `key_reads` and the
field-indexed `inline for` read; `Spec` + `fixture_specs` + `spec_bytes` + `spec_row` driving
`fixture_infos_end` / `fixture_bytes` / `fixture_entry_count`; the comptime cross-check;
`config_print_fields` driving `print_config`; the four §7 tests. I rebuilt the plan's own state to
audit scope: applying Appendix A and Appendix B verbatim to the task base (`patch -p1`) gives
`wc -l` 1028 / 560, and `src/cli/inspect.zig` is then byte-identical to the shipped file, while
`src/model/config.zig` differs by 15 insertions / 17 deletions in 9 hunks — exactly the corrections
the report lists (import, postcondition comment, `fixture_header_bytes` + its doc, `fixture_bytes`
doc, the deleted quota, three test comments, the guard-order comment). Nothing else was added.

**2. Acceptance criteria, measured in a copy (`$TMPDIR/t096`, `src tests build.zig build.zig.zon`
plus the worktree's `.zig-cache`, shared `ZIG_LOCAL_CACHE_DIR`).** The Appendix-C probe — one
`dual_hidden_size: u32` field, one `key_reads` row, one `fixture_specs` row, and *no*
`config_print_fields` row — built and ran: `Build Summary: 29/29 steps succeeded; 301/301 tests
passed`, `run test 301 pass (301 total)`, exit 0 (the task's predicted 465 declarations is a
`--summary all` count, not a printed line). No test of §7.4's report and no byte-map expectation
moved. `real-model-inspect` passes in `fitness.md` (byte-identical to
`fitness/holistic/inspect.expected`), and `config_print_fields` is exactly the 25 field names in
struct order (recomputed from the file), so the report cannot move.

**3. Hand plants (all in the copy; one bash call each, scratch tree restored after each).** The
tool's own pass planted 6 and killed 6 (3 invalid), so I planted what its operators cannot reach:

| Plant | Result |
| --- | --- |
| swap adjacent `key_reads` rows 6↔7 (`head_count_kv` ↔ `key_length`, both fixtures 256) | 1 step failed: "row i of `key_reads` names field i of `Config`…" — killed. `Key_read.field` is unused by product code, so this test is the only thing that pins the index pairing. |
| swap two adjacent `config_print_fields` names (equal values, 16/16) | the report contract test failed — killed. |
| drop `"ssm_inner_size"` from `config_print_fields` | the report contract test failed — killed; the list is load-bearing, not decoration. |
| `spec_bytes` prong `.uint16, .int16 => 2` → `=> 4` (a prong the generator has no operator for) | three test binaries panicked on `builder.position - before == spec_bytes(spec)` — killed, and the `spec_bytes`/`write_entry` pairing is live. |
| `config_print_fields` name → `head_count_kvv` | `error: no field named 'head_count_kvv' in struct 'model.config.Config'` — the comment at `src/cli/inspect.zig:171-172` is true. |
| one extra `key_reads` row with no `fixture_specs` row | compile error at `src/model/config.zig:380` (`assert(fixture_entry_count == key_reads.len + 1)`) and `:615` — the cross-check is live, and the rewritten postcondition comment is the accurate one. |
| move the `general.architecture` row to the end of `fixture_specs` | 301/301 pass. Equivalent by construction: entries are found by key (`spec_row`), and `fixture_infos_end`, the 48-byte dropped-entry case and the padding window are all order-independent. The tool plants no row permutations, so no claim was owed in `tests/equivalent_mutants.jsonl`. |

Base comparison, same caches: the task base runs `299/299 tests passed` and prints the same
`expected 1, found 2 / slices differ` + `failed command: … --listen=-` stderr noise that the
changed tree prints, exiting 0 in both. That noise is pre-existing (the CLI usage tests) and not
this change's; the +2 in the changed tree is the two new §7 tests.

**4. Table facts recomputed independently of the code.** 25 `Config` fields, 25 `key_reads` rows
with `.field` in exactly field order, 26 `fixture_specs` rows whose keys are exactly
`general.architecture` + the 25 read keys, 25 `config_print_fields` names equal to the field names
in order; field types only `u32`/`f32`, so the `if (field_type == f32) … else get_u32` dispatch
covers the struct. Summing `8 + key + 4 + value` per row by hand gives 1 178 entry bytes + 24 =
1 202 = `fixture_infos_end`, and `data_start(1202, 32)` = 1 216 — the base's pinned literals, so
the derivation moved nothing. No `1_202`/`1_216`/`1202`/`1216` remains anywhere in `src`, `tests` or
`fitness`, and no bare key count survives in the two files (`grep -niE '2[0-9] (keys|fields|reads)'`
hits nothing relevant).

**5. Deviations — all 11 audited against `plan.md` by grep, not memory.** (1) The quota: §9 says
"no `@setEvalBranchQuota`" and §8 calls it out of scope while Appendix A ships the line — a real
plan contradiction; deleting it compiles (I built 26 `key_reads` × 27 `fixture_specs` in the probe
without it, under the default 1000-branch budget). (2) `fixture_header_bytes`: §4 dictates
`= 24` and "Signatures are exact", so this is a deviation, but a in-task one — `gguf/header.zig:34`
declares `header_size_bytes: u64 = 24` and `:47` asserts it against `Cursor.min_file_size`, both
cited correctly, and the value is identical. (3)–(7), (10): each rewritten comment is a real defect
in the plan's prose that I re-verified: the architecture row makes the string prong written (so
"the three tags the fixture never writes" is false); the value is `"qwen4exp"`, 8 bytes, not 9;
`read.field` is never read by product code while `inspect.zig`'s `@field(config, name)` does refuse
at compile time; "the 25 keys" is a bare count of exactly the kind the task removes; the §7 claim
that the mutation tool moves a `spec_bytes` prong is false (no prong operator in the generator for
those lines) and the added literal pins plus my `=> 4` plant close it. (8) §6 step 1's `wc -l` of
1031 is wrong: the verbatim appendices give 1028. (9) §6 step 3's "test count lower by the probe's
rows" is unfalsifiable — the probe adds no test declaration, and my probe run reported 301, the
shipped count. (11) The probe ran in the tree and was reverted (task.md asked for `$TMPDIR`); the
tree is clean.

**6. TigerStyle and gaming.** New names carry their units (`fixture_infos_end`, `spec_bytes`,
`Key_read`, `config_print_fields`); no function was split to dodge the 65-line cap (both new
functions are 15 and 12 lines and each has one job); no test asserts nothing. `assert(printed ==
config_print_fields.len)` at `src/cli/inspect.zig:175` survives the "restates its own loop"
criticism in the useful direction — deleting the `printed += 1;` above it makes it fire — and the
new §7.2 literals (14/20/24/48) are the only pins for the three tags the fixture never writes.
`assert(found != null)` in `spec_row` (`:353`) is a genuine precondition of a test helper. Nothing
in the diff restates a guard to lift assert density.

## Nits (non-blocking)

- None

## Notes (for the retro, not the backlog)

- Three asserts introduced or moved by this change cannot fire at runtime, in either tree:
  `src/model/config.zig:145` (`info.field_names.len == key_reads.len`) and `:613` (the same
  comparison in the new test) are both front-run by a compile error — my extra-row probe failed at
  `:615` with `error: non-matching for loop lengths`, lengths 26 and 25 — and `:342`
  (`assert(value >= 1)`) is unreachable while every `ValueType` in `spec_bytes` prices ≥ 1. All
  three are dictated by plan §4/§7 and all three are true statements about the design, so they are
  documentation rather than dead code; the mutation tool skips them anyway (`:342` holds an
  `assert(`; the `field` literals at `:60`–`:84` sit outside the test blocks it plants in). Worth
  the retro's eye only as a count of asserts that no input can reach.
- Two plan artifacts are weaker than what shipped, and the shipped form is the better one: plan §7
  describes §7.4's expectation as built from `config_print_fields` itself, whereas Appendix B (shipped
  verbatim) keeps a literal block, which is what makes my reorder plant die — a list-derived
  expectation would survive a permutation of two equal-valued names. And §7's claim about the
  mutation tool moving a `spec_bytes` prong is false for this generator; the deviation report already
  records that, so only the retro reads it.
- The design keeps the field↔row pairing by *index* (plan §4's rationale: comptime name lookup
  "measured to be unreliable here"), which is why `Key_read.field` exists only for the test. I did
  not reproduce that plan measurement, and the consequence is that one test — the §7.1 name
  comparison, killed by my swap plant — is the sole owner of that pairing. If the pairing is the
  invariant the task cares about, a comptime name check would be the durable owner; that is a plan
  question, not a defect in this change.
- `src/model/config.zig:50` wraps the `Key_read` doc mid-identifier ("`hyper_connection`" / next line
  "`.count`"), and `src/cli/inspect.zig:134` names `dual_hidden_size`, a field that does not exist,
  inside a counterfactual ("a field added to `Config` later — `dual_hidden_size`, or an array key
  such as a `[4]u32`"). Both are plan prose shipped verbatim and both are true as written; `zig fmt`
  wraps nothing, so the wrap is the plan's line length. No action.
