# T-107 round 1 — implementer

## Summary

The five array keys are read, guarded and held; `injects_ple` answers the layer the
`qwen4exp.ple.layers` array names. `src/gguf/builder.zig` gained `add_int_array` and its three
tests (Appendix A, verbatim), and `src/model/config.zig` gained the array element-type map, the
four `Config`/PLE constants, `array_element_type`, `get_int_array`, `read_ple`,
`check_ple_head_ranges`, `injects_ple`, the `rope_dimension_sections` field, the two new errors,
and the fixture side that writes and breaks array rows (Appendix C, plus the count assert of
Appendix F). `src/gguf/metadata.zig`'s one-line change is the orchestrator's committed diff; I
did not touch it.

The array values in the fixture tables are the real shard's, read back through the product's own
parser in a `$TMPDIR` probe of
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`: `qwen4exp.rope.dimension_sections` is
`int32` `[11, 11, 10, 0]`, `qwen4exp.ple.layers` is `int32` `[1]`, `layer_multipliers` is `uint64`
with 3 elements, and the two per-head arrays are `uint64` with 16 — the derived head count, of
`block_count` 48 and one PLE layer, at layer 1, whose own block is a DeltaNet block.

`git diff --numstat` at report time:

```
114	2	src/gguf/builder.zig
840	55	src/model/config.zig
2	0	tests/equivalent_mutants.jsonl
```

## Files changed

- `src/gguf/builder.zig` — `add_int_array` beside `add_string_array`, and the three tests the
  appendix names (an `int32` row and a `uint64` row read back, an empty row, and the row that does
  not fit the buffer). 549 → 661 lines, the number §3 predicts.
- `src/model/config.zig` — everything in §4/Appendix C: `InvalidArrayElementType`,
  `InvalidArrayLength`, `PleLayerOutOfRange`, `PleHeadRangeInvalid`; `rope_section_count`,
  `ple_layer_count`, `ple_head_range_max`, `array_elements_max`; the `key_ple_*` keys; the
  `Array_spec`/`Broken_array`/`Array_elements` fixture types and the five `array_specs` rows; the
  `array_specs` half of `fixture_infos_end`, `fixture_entry_count` and the comptime asserts;
  `array_element_type`, `get_int_array`, `read_ple`, `check_ple_head_ranges`, `injects_ple`;
  `rope_dimension_sections` in `Config`; the array writer, breaker and byte-map cases. 1505 → 2290
  lines (§3 predicts 2245; the 45-line difference is the tests and comment repairs named under
  Deviations 2 and 3).
- `tests/equivalent_mutants.jsonl` — two claims appended (13 → 15 lines).

## Deviations from the plan

1. Two Appendix C sentences state a sum that the file refutes. The real shard's four sections sum
   to 32 while its `rope_dimension_count` is 64 (`fitness/holistic/inspect.expected:12`
   `rope_dimension_count = 64`; the fixture's own read-back asserts 64), so
   `array_specs`'s "four `int32` sections summing to the `rope.dimension_count` above" and the
   field doc's "They split `rope_dimension_count` across the head … nothing here checks that they
   sum to it" both went false as dictated. They now read "four `int32` sections whose sum, 32, is
   half the `rope.dimension_count` above" and "Their sum, 32, is half the `rope_dimension_count` of
   64 this file reads".
2. The fixture's five array rows move `fixture_infos_end` from 1501 to 2021 and `fixture_bytes`
   stays 1504 → 2048, which makes three *base* comments in the byte-map test false and silently
   disables one of its cases. At the base, the 29-byte alternative architecture name grew the
   entries by 21 bytes and pushed the padded file one step above `fixture_bytes`; at 2021 entries
   that growth rounds back to 2048, the plain fixture's own length, so the case no longer left the
   alignment window and a `build_fixture`/`parse_fixture` conjunction mutant survived it. `other_name`
   is now `"qwen4exp-not-the-architecture-and-longer"` (40 bytes, 32 more than `"qwen4exp"`), the
   row grows 48 → 80 bytes, the entries land at 2053 and the file at 2080, one step above 2048; the
   header comment now says what the four shapes below do instead of claiming that no other test
   moves the file, and the dropped-key comment says "two alignment steps below" (1973 → 1984, and
   2048 − 1984 = 64). Measured from the tables: `array_specs` rows cost 8 + key + 4 + 12 + elements.
3. Appendix F's new comptime comment duplicated the base sentence above it, and carried a typo ("at
   a count comes from another key"). The base sentence is kept word-for-word and only the new fact
   is added: "The array rows under no read-table key are read inside `read_ple`, at a count that
   comes from another key."
4. Five tests beyond the appendices, each the input that kills one mutant the tool planted (they
   are listed under Fitness). No appendix assertion, needle or literal was dropped.
5. `tests/equivalent_mutants.jsonl` is not in §3's table; the contract requires it for a claimed
   equivalent mutant, so it gained two lines and nothing else.

## Fitness

All gates pass — `/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness4"` prints
`### Fitness: all gates pass`, with

```
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| assertion-density | assert_density | 2.0108303249097474 | >= 2 | 2.018867924528302 | yes | pass |
| tests-never-shrink | tests | 489 | no_decrease - | 477 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| citations-never-grow | citations_bad | 9 | no_increase - | 9 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
```

`zig build` and `zig build test` both exit 0; `zig fmt src build.zig` changes nothing after the
last edit. `citations_bad` is 9 before and after this change — the same nine lines the run lists
advisory, none in a file this task touched.

Mutation, run three times with the task base
(`MUTATION_BUDGET_S=600 timeout 840 /home/erik/factory/fitness/mutate.sh . "$TMPDIR/mutation4"
e2b2766a08794d8d15e658f656e630bab97921d3`), final pass:

```
### Mutation: 58 of 60 mutants killed (lines changed since `e2b2766a0879`)

13 did not compile and count for nothing; 193 s.

No mutant survived.
```

The first pass left eight survivors; six are now killed by tests written for them:

- `config.zig:367` boundary `layers[0] < 0` → `<= 0`: killed by the accepted layer-0 case in "a PLE
  layer index names a layer of this model, on both sides of `block_count`" — the array holds 0, the
  file is accepted, `ple.layers` reads back 0 and `injects_ple(&first, 0)` is true.
- `config.zig:290` statement-delete `@field(&config, name) = sections;`: killed by four
  `rope_dimension_sections` read-backs (11, 11, 10, 0) in "the real model's hyperparameters parse
  into every Config field".
- `config.zig:431` statement-delete `@memset(out[count..], 0);`: killed by "an array read zeroes
  the caller's slots past the elements the file holds", which calls `get_int_array` directly with
  the field prefilled with `maxInt(u64)` and asserts the three read values and the five zeroed
  slots — `read_ple` zeroes the whole `Ple` struct first, so no fixture can show this line.
- `config.zig:1087`, `:1155`, `:1156` negate on the `replaced_key2` / `broken_array_key2`
  conjuncts of the two helpers' `plain_*` predicates: killed in the byte-map test — the lengthened
  `other_name` puts the second-replacement file at 2080, and a fourth shape breaks the
  `head_vocab_sizes` row through the *second* slot (`broken_array_key2` with
  `.wrong_element_type`), which takes half a row off (16 sizes, 8 bytes → 4) and lands the file at
  1984, so each helper's byte-map assert fires when its conjunct flips.

Two are claimed equivalent, with the reason in `tests/equivalent_mutants.jsonl`: `config.zig:396`
`offset >` → `offset >=` in `check_ple_head_ranges` (the same condition's `size == 0` conjunct
means every pair reaching that test has `size >= 1`, so `offset + size > ple_head_range_max` is
already true at `offset == ple_head_range_max`), and `config.zig:751` `fixture_buffer_bytes:
3_072 → 3073` (scratch capacity; `finish` returns the written bytes and `parse_fixture` asserts
that they are shorter than it, `gguf.parse` never sees the slack).

## Concerns

- The byte-map test's alignment prose ("two alignment steps below", "one step above") counts steps
  derived from `fixture_specs` and `array_specs`. Adding a row to either table moves
  `fixture_infos_end` (2021) and can move those step counts, exactly as this task moved the base's.
  The assertions themselves are priced from the tables and need no edit.
- The `get_int_array` sentinel test reaches a private reader directly. Through `from_metadata` the
  `@memset(out[count..], 0)` line is unobservable, because `read_ple` zeroes `Ple` before any
  array read; if that zeroing is ever removed, the fixture-level pin appears and this call could
  go.
- `array_elements_max = ple_head_count_max` caps the fixture's scratch, so no fixture can write an
  array row longer than the bound `check_ple_counts` enforces; a longer row than that is reachable
  only from a real file, and nothing in the suite holds one.
- The per-head offset and size values in `array_specs` are the shard's own, so they are consistent
  with `ple_rows.zig`'s bound but not with any table the PLE gather will actually address; a later
  task that reads those rows against real token rows will not agree with this fixture.
- `zig build test` prints a pre-existing stderr block ("expected this output … `a` … `b`" and the
  `usage: app inspect` lines) while still exiting 0. A copy of `HEAD` with no change from this task
  prints the same block (`$TMPDIR/head-test.log`, exit 0), so it is not from this diff.
