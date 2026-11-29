PLAN
## T-132: Split `src/model/config.zig`: reading the metadata apart from the rules of a `Config`

## 1. Goal

Move the "what a `Config` is and what holds of one" half of `src/model/config.zig` into a new
`src/model/config_rules.zig` -- 15 declarations, byte-identical -- so a change to what is read and a
change to what is allowed touch different files. `config.zig` imports the new file and re-exports
every public name that moved, so no caller outside the two files changes.

## 2. Assumptions

1. `fn check_ple_lengths` is the one declaration that cannot move unchanged: `read_ple` (staying)
   calls it at base line 290 **and** `validate` (moving) calls it at base line 451, and
   `config_rules.zig` may not import a model file, so the guard becomes `pub fn check_ple_lengths`
   (4 bytes added, no other byte of the block differs). `config.zig` keeps the name in file scope
   with one private alias, so `read_ple`'s body -- and every other body -- is byte-identical.
2. `check_ple_head_ranges` (base 312-328) and `divides` (base 468-477) stay private: `validate` is
   their only caller in the tree, and `validate` moves. Measured: their names appear at no line
   outside `src/model/config.zig` at base.
3. What moves is the 15 base blocks listed in §3 and nothing else. `Ple` and its `comptime` block
   move (they are a type and its shape check); `check_ple_counts`, `Ple_key_read`, `key_ple_reads`,
   `Key_read`, `key_reads`, the typed getters and `array_element_type` stay: each one names a
   metadata key or turns a read value into a field.
4. All 12 moved public names are re-exported from `config.zig`, and every one of them has a reader
   today outside the two config files -- §4's table names it, from `grep -rnE
   '\b(config_module|model_config|config)\.<name>\b' over `src` and `tests`. Six are read by a
   `src/` file and six only by a test file (`layer_kind` and `ple_ngram_size_max` among them), which
   is why the test files are in the acceptance's "caller" set. Nine of the 12 are read by a `src/`
   file; three are read only by a test file: `Ple`, `layer_kind` and `ple_ngram_size_max`.
5. The only other difference from base is blank lines: a moved block leaves the single blank line
   that followed it doubled, and `zig fmt` collapses doubled blanks. No code line and no comment line
   moves.
6. `tests/equivalent_mutants.jsonl` gains one line: `fitness/mutate.sh` matches a claim with
   `.file == $m.file`, and line 14 of that file claims the `check_ple_head_ranges` boundary mutant by
   the path `src/model/config.zig`, which that guard no longer lives in. The appended line is the same
   claim with the new path, made by the `jq` command in §6 item 7 -- never retyped.
7. No test file is touched: `tests` stays 568 (`tests-never-shrink` would allow more; the task does
   not).

## 3. Files

| path | purpose | base lines | after (fence) | comment-only lines (fence) |
| --- | --- | --- | --- | --- |
| `src/model/config_rules.zig` | new: the `Config`/`Ple`/`Layer_kind`/`Error` types, the constants that bound them, and the rules and derived answers over a filled `Config` (`validate`, `layer_kind`, `is_full_attention`, `injects_ple`, `check_ple_lengths`, `check_ple_head_ranges`, `divides`) | -- | 217 (Appendix A, diff fence that creates the file) | 60 |
| `src/model/config.zig` | the metadata reader only: the key tables, `from_metadata`, `check_architecture`, `check_recurrent_layers`, `read_ple`, the typed getters and `check_ple_counts`; plus the import of, and 12 re-exports from, `config_rules.zig` | 500 | 312 (Appendix B, whole file) | 54 |
| `src/model.zig` | registers the new file of the area, one `_ = @import(...)` line | 12 | 13 (Appendix C, whole file) | 3 |
| `tests/equivalent_mutants.jsonl` | one appended equivalent-mutant claim naming the moved line by its new path | 27 | 28 | not a Zig file |

The `comment-ratio` gate is `<= 0.315` and measures 0.310 at base and 0.310 with both fences applied
(§8). The two rewritten file headers are 7 and 6 `//!` lines; base's header was 7.

## 4. Design

No new function, no changed body, no new constant: every declaration below is base's, moved. The
names and their exact text are in Appendix A and Appendix B; this section says which side each lands
on and who reads it.

Moved to `src/model/config_rules.zig` (base line ranges; the text is byte-identical except item 1):

| base lines | declaration (exact signature as the fence writes it) | read by |
| --- | --- | --- |
| 18-39 | `pub const Error = error{ ... };` (14 members, unchanged) | `src/model/testing.zig:21`, `src/model/weights.zig:47`, `config_validate_test.zig:13`, and both config files |
| 57-59 | `pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;` and `pub const ple_head_count_max: u32 = ple_rows.head_count_max;` | `config_test.zig:25`, `testing.zig:25`, and in the new file the two `Ple` array field sizes and `validate`'s n-gram guard |
| 61-63 | `pub const rope_section_count: u32 = 4;` | `testing.zig:26`, and in the new file `Config.rope_dimension_sections`' size |
| 68-69 | `pub const ple_head_range_max: u64 = std.math.maxInt(i32);` | `check_ple_head_ranges`, `src/model/weights.zig:716,717,783,787,790`, `config_validate_test.zig:24` |
| 137-160 | `pub const Ple = struct { ... };` | `Config.ple`, `weights_test.zig:517`, `config_test.zig:16` |
| 162-167 | `comptime { ... }` -- the `Ple` field-shape check | runs where the struct is declared |
| 169-171 | `pub const Layer_kind = enum { delta_net, attention };` | `weights.zig:125,133`, `weights_test.zig:532,537,588` |
| 173-207 | `pub const Config = struct { ... };` | `inspect.zig:26`, `weights.zig:16`, `testing.zig:20`, both config test files |
| 312-328 | `fn check_ple_head_ranges(ple: *const Ple) Error!void {` | `validate` only |
| 357-364 | `pub fn injects_ple(config: *const Config, layer: u32) bool {` | `weights.zig:494,497`, `config_validate_test.zig:16` |
| 366-373 | `pub fn check_ple_lengths(ple: *const Ple) Error!void {` (base writes `fn`; the only edit) | `read_ple` (through the alias) and `validate` |
| 438-466 | `pub fn validate(config: *const Config) Error!void {` | `weights.zig:308`, `config_validate_test.zig:19`, `from_metadata` |
| 468-477 | `fn divides(count: u32, group: u32) bool {` | `validate` only |
| 479-485 | `pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {` | `config_validate_test.zig:17`; `weights.zig:124` names it in a doc comment and reads the type instead |
| 487-500 | `pub fn is_full_attention(config: *const Config, layer: u32) bool {` | `weights.zig:493`, `config_validate_test.zig:18` |

Staying in `src/model/config.zig`: `architecture_name`, the two `key_general_*` and five
`key_ple_*`/`key_attention_recurrent_layers` key constants, `ple_layer_count`,
`array_element_type`, `Ple_key_read`, `ple_key_reads`, `Key_read`, `key_reads`, `from_metadata`,
`check_architecture`, `check_recurrent_layers`, `read_ple`, `get_int_array`, `check_ple_counts`,
`get_u32`, `widen_signed`, `get_f32`.

New lines in `config.zig`, and only these (Appendix B writes them):

- one import: `const config_rules = @import("config_rules.zig");`
- one private alias, the seam's only call: `const check_ple_lengths = config_rules.check_ple_lengths;`
- twelve re-exports, one per moved public name:
  `pub const Config = config_rules.Config;`, `pub const Error = config_rules.Error;`,
  `pub const Layer_kind = config_rules.Layer_kind;`, `pub const Ple = config_rules.Ple;`,
  `pub const injects_ple = config_rules.injects_ple;`,
  `pub const is_full_attention = config_rules.is_full_attention;`,
  `pub const layer_kind = config_rules.layer_kind;`, `pub const validate = config_rules.validate;`,
  `pub const ple_head_count_max = config_rules.ple_head_count_max;`,
  `pub const ple_head_range_max = config_rules.ple_head_range_max;`,
  `pub const ple_ngram_size_max = config_rules.ple_ngram_size_max;`,
  `pub const rope_section_count = config_rules.rope_section_count;`

`Error`, `Config`, `Ple` and `check_ple_lengths` are in `config.zig`'s file scope through those
aliases, which is why `from_metadata`, `read_ple` and the getters keep their exact base text; a
top-level `pub const` is as visible to the rest of the file as a plain one. Do not add a second,
private alias for the same names.

`config_rules.zig`'s imports are `std`, `std.debug.assert` and `../ops/ple_rows.zig`, the last
because the two moved constants are `ple_rows.ngram_size_max` and `ple_rows.head_count_max`. No
other moved declaration names `ple_rows`. `ops` sits below `model`, so the `layering` gate is
unaffected, and no file under `src/model/` is imported by the new one.

Assertions: the plan adds none and deletes none. The 14 `assert(` lines of the moved blocks travel
with their code -- 2 in the `comptime` block and `Ple`'s guards (`assert(no_ple.head_offsets.len ==
ple_head_count_max)`), 1 in `check_ple_head_ranges` (the precondition), 2 in `check_ple_lengths`
(paired with its guards), 4 in `validate` (its postconditions), 2 in `divides` (its invariant that a
tiling group count never exceeds the total, and no overflow), 2 in `layer_kind` (the interval guard's
pair, and that `ordinal` cannot wrap) -- and 21 stay in `config.zig`. Measured on the applied tree:
`asserts` 697 and `assert_density` 2.02416918429003, the same as base (§8).

Invariants this split must keep, each pinned by §7 item 1 to 4:

- `config_rules.zig` imports no file under `src/model/` (checked by the grep in §7 item 5).
- `config.zig` is the only importer of `config_rules.zig` (grep in §7 item 6), so there is no cycle
  and the `no-import-cycles` gate stays at 0.
- Every declaration that moved is present verbatim in the new file, and every declaration that stayed
  is present verbatim in `config.zig` (§7 items 1 and 2: 15 and 25 blocks found, 0 missing).

## 5. Template

`src/ops.zig:1-41` is the existing shape of a re-export block: a `//!` header that says why the
names are re-exported, one import per source file, then plain
`pub const Tensor = gguf_model.Tensor;` lines (no doc comment on an alias -- `pub_undocumented`
skips that form, and 20 stays 20). Copy that, not a doc comment per alias.

For the new file's header, copy the shape of `src/ops/ple_rows.zig:1-11`: one `//!` paragraph naming
the concern and what the file does not do, then `const std` / `const assert`, then the cross-area
import with a one-line `//` naming why it is imported.

Registration: `src/model.zig`'s test block is the area's registration point; the new line goes after
the `model/config.zig` line, alphabetical within the `model/` names, as Appendix C writes.

## 6. Steps

1. `git rev-parse --short HEAD` -- the task base is `b8477c2`. Save the base file:
   `git show b8477c2:src/model/config.zig > "$TMPDIR/config.base.zig"`.
2. Write `src/model/config_rules.zig` from Appendix A (the fence is a `git apply` patch that creates
   the file: `git apply` it, or write the file whole). Do not type any declaration: every one of them
   is base's text.
3. Write `src/model/config.zig` from Appendix B (whole file) and `src/model.zig` from Appendix C
   (whole file).
4. Prove the move, byte for byte, over the base ranges of §3. This is the acceptance's first bullet:

   ```sh
   cd "$TMPDIR" && cat > ranges.txt <<'R'
   18 39
   57 59
   61 63
   68 69
   137 160
   162 167
   169 171
   173 207
   312 328
   357 364
   366 373
   438 466
   468 477
   479 485
   487 500
   R
   ok=0; fail=0
   while read a b; do
     sed -n "${a},${b}p" config.base.zig > blk
     [ "$a" = 366 ] && sed -i 's/^fn check_ple_lengths(/pub fn check_ple_lengths(/' blk
     if grep -qzF -f blk "$TREE/src/model/config_rules.zig"; then ok=$((ok+1)); else
       fail=$((fail+1)); echo "MISSING $a-$b"; fi
   done < ranges.txt
   echo "moved blocks byte-identical: $ok, not found: $fail"
   ```

   Measured in scratch: `moved blocks byte-identical: 15, not found: 0`. The `grep -zF` form needs the
   whole block to appear contiguously, so a block split or reworded fails.
5. Prove the reader kept its text. Take every block of base lines outside those 15 ranges and outside
   the 7-line header and the `ple_rows` import line, split on blank lines, and check each block
   appears verbatim in the new `config.zig`. Measured in scratch:
   `kept items contiguous in config.zig: 25 of 25`.
6. `zig fmt src && zig fmt --check src build.zig` -- clean.
7. Append the one claim, made from the existing line and never retyped:

   ```sh
   jq -c 'select(.file == "src/model/config.zig" and .operator == "boundary" and
     (.original | startswith("if (size == 0")))' tests/equivalent_mutants.jsonl |
   jq -c '.file = "src/model/config_rules.zig"' >> tests/equivalent_mutants.jsonl
   ```

   It selects exactly 1 line; `wc -l tests/equivalent_mutants.jsonl` goes 27 to 28. The appended
   line's text is pasted in §7 item 10.
8. `zig build test` -- exit 0, no `error:` line. Then
   `git diff --name-only b8477c2` -- exactly the four paths of §3, nothing else.
9. `fitness/run.sh . "$TMPDIR/fitness"` -- every gate passes, and compare §8's numbers. Run the
   mutation pass the prompt names, once, over both config files against `b8477c2`; claim anything that
   survives and no test can tell apart (appending to the ledger changes no `tests` count), and report
   anything it cannot claim instead of fixing it silently.

## 7. Tests

No test is added, changed or removed: the acceptance says the `tests` metric is unchanged, and the
analyzer measures 568 before and after. The moved code is already pinned by tests that import
`config.zig` by path, so the split must not break their names; these are the pins that would fail if
a moved declaration came out wrong (`grep -c '^test "' src/model/config_validate_test.zig` is 29,
`src/model/config_test.zig` 25):

1. `validate`'s guard chain, in order: `the n-gram size is refused outside 2..8, and its bound runs
   before the product`, `the head count is derived and bounded, after the n-gram bound`,
   `the two PLE bounds refuse each other's neighbour: n-gram before head count`,
   `expert_used_count may equal expert_count but not exceed it`,
   `two broken relations report the first one: head count before experts` -- the negative space of the
   moved `validate`, `check_ple_lengths` and `check_ple_head_ranges`.
2. `layer_kind names the four-layer cycle`, `layer_kind names the eight-layer cycle and the interval
   that tiles it twice`, and the `FullAttentionIntervalZero` case at
   `config_validate_test.zig:330-331` -- the moved `layer_kind` and its `assert`s' pair guards.
3. `is_full_attention is true for layers 3, 7, ... 47 of the real model` and
   `is_full_attention does not divide by zero and does not overflow at maxInt(u32)`.
4. The reader still reaches the moved guards: `read_ple`'s refusal of a zero conv kernel and zero
   per-layer width is `the conv kernel and the per-layer width are refused at zero, the conv kernel
   first`, which now runs through `config.zig`'s private alias to the guard in the other file. A moved
   `check_ple_lengths` that `read_ple` failed to reach would fail it.
5. Split check (import direction): `grep -n '@import' src/model/config_rules.zig` lists `std`,
   `std.debug.assert` and `../ops/ple_rows.zig` only -- no `"config.zig"`, no `../model/`.
6. Split check (one importer): `grep -rln 'config_rules\.zig"' src tests` prints
   `src/model/config.zig` and `src/model.zig` and nothing else. `src/model.zig` is the registration
   line of Appendix C.
7. Caller check: `git diff --name-only b8477c2 -- src/cli src/gguf src/ops src/quant tests` prints
   only `tests/equivalent_mutants.jsonl`; `src/model/config_test.zig`,
   `src/model/config_validate_test.zig`, `src/model/testing.zig`, `src/model/weights.zig`,
   `src/model/weights_test.zig` and `src/cli/inspect.zig` are byte-unchanged, and `zig build test`
   passing over them is what proves the 12 re-exports are the complete public surface: drop any one of
   them from Appendix B and that file stops compiling.
8. Registration: `unregistered_files` and `unreferenced_files` are both 0 in the analyzer run of §8 --
   Appendix C is what makes them 0, and deleting Appendix C's line makes `registered-files` fail.
9. Line length and function length over the fences: `awk 'length > 100' src/model/config_rules.zig
   src/model/config.zig` prints nothing; `fn_lines_max` 65 (the unchanged `read_ple`/`key_reads`
   region), under the 70 gate.
10. Ledger line, byte-for-byte (what §6 item 7 appends, pasted from that command's output):
    `{"file":"src/model/config_rules.zig","operator":"boundary","original":"if (size == 0 or offset >
    ple_head_range_max or size > ple_head_range_max or","mutated":"if (size == 0 or offset >=
    ple_head_range_max or size > ple_head_range_max or","reason":"The two comparisons differ only at
    \`offset == ple_head_range_max\`, ... no input can tell them apart."}` -- one line, 28 lines total,
    and `jq -e 'select(.file=="src/model/config_rules.zig")'` finds it.
11. Negative space of the split itself: `zig build test` fails if `config_rules.zig` is registered in
    a second module (the `file exists in modules` error), and the `layering` gate fails if the
    Appendix A import of `../ops/ple_rows.zig` is replaced by an import of a `src/model/` file.

## 8. Fitness risks

All numbers below are this session's measurements: `fitness/run.sh`'s own analyzer and the `awk`/`grep`
of §8's rows, run over a copy of the base tree and over a copy with every appendix of this plan
applied. `fitness/run.sh` was not run end to end (its fuzz, golden-regen and ReleaseSafe steps were
not run); the rows marked `not run` cannot move under this diff because `git diff --name-only
b8477c2` names no file outside the four of §3 -- no golden file, no `build.zig`, no test file.

| manifest id | op | gate | measured base | measured with the appendices applied |
| --- | --- | --- | --- | --- |
| `size` (metric `loc`) | track | no | 27881 | 27912 (the 12 aliases, 2 file headers, 3 comment lines) |
| `tests` | no_decrease | yes | 568 | 568 |
| `tests` (build/test step, metric `test_ok`) | == 1 | yes | 1 | 1 (`zig build test` exit 0, log identical to base's) |
| `function-length` (`fn_lines_max`) | <= 70 | yes | 65 | 65 |
| `line-length` (`line_length_max`) | <= 100 | yes | 100 | 100 |
| `assertion-density` (`assert_density`) | >= 2 | yes | 2.02416918429003 | 2.02416918429003 (`asserts` 697 both) |
| `bounded-loops` (`unbounded_loops`) | <= 0 | yes | 0 | 0 |
| `explicit-int-sizes` (`usize_count`) | no_increase | yes | 0 | 0 |
| `layering` (`layer_violations`) | <= 0 | yes | 0 | 0 (`config_rules.zig` imports `ops`, which is below `model`) |
| `no-import-cycles` (`import_cycles`) | <= 0 | yes | 0 | 0 (one edge: `config.zig` to `config_rules.zig`) |
| `referenced-files` (`unreferenced_files`) | <= 0 | yes | 0 | 0 |
| `registered-files` (`unregistered_files`) | <= 0 | yes | 0 | 0 (Appendix C; without it the new file is unregistered) |
| `citations-never-grow` (`citations_bad`) | <= 0 | yes | 0 | 0 (`fitness/citations.sh` against Strata, both trees) |
| `symbols-never-grow` (`symbols_bad`) | no_increase | yes | 1 | 1 (`fitness/symbols.sh`; the 1 is base's, unchanged) |
| `line-citations-never-grow` (`line_citations`) | no_increase | yes | 100 | 100 -- the two rewritten headers name source files and functions with **no** `:N`, which is why 100 does not grow |
| `comment-ratio` | <= 0.315 | yes | 0.310 | 0.310 (114 comment lines of 369 non-blank in the two files, 54+60) |
| `pub-documented` (`pub_undocumented`) | no_increase | advisory | 20 | 20 (every moved `pub` keeps its `///`; the 12 aliases are the plain-alias form the row skips) |
| `real-model-inspect` (`inspect_real_ok`) | == 1 | yes | not run end to end | not run: `from_metadata`, `validate` and every read keep their base bytes, and §6 item 4 proves it byte for byte |
| `fuzz` (`fuzz_ok`), `golden-regen` (`golden_regen_ok`), `tests-releasesafe` | == 1 | yes | not run | not run: no fuzz test, golden file or `build.zig` is touched (`git diff --name-only` of §6 item 8); the fuzz and ReleaseSafe steps are cold builds longer than this session's command limit |
| `no-surviving-mutants` (`mutants_survived`) | <= 0 | yes | not run | risk, handled two ways: (a) the ledger claim of §6 item 7, without which the `check_ple_head_ranges` boundary mutant of base line 316 is a survivor under its new path; (b) the pass now mutates **every** line of `config_rules.zig` (an untracked file has no changed-line filter), so lines never mutated at their own task are exposed. Anything that survives and is not equivalent is reported, not hidden |
| `build`, `format` (`build_ok`, `fmt_ok`) | == 1 | yes | 1 | 1 (Appendix B and C are `zig fmt --check` clean; Appendix A applies with `git apply`) |

The one way this change breaks a gate by accident is a moved declaration typed instead of copied: a
reworded guard fails one of the 568 tests, and an uncited-but-numeric comment on an alias would move
`line_citations`. §6 item 2 says do not type them; §7 item 1 and 2 prove the copy.

```fitness-prediction
{"files": 68, "loc": 27912, "tests": 568, "asserts": 697, "assert_density": 2.02416918429003, "fn_lines_max": 65, "line_length_max": 100, "usize_count": 0, "todo_count": 0, "unbounded_loops": 0, "layer_violations": 0, "import_cycles": 0, "unregistered_files": 0, "unreferenced_files": 0, "citations_bad": 0, "line_citations": 100, "comment_ratio": 0.31, "pub_undocumented": 20}
```

## 9. Out of scope

- No new function, no new constant, no new assert, no new test, no deleted test, no changed test file.
  Do not "improve" `validate`, split it, reorder its guards, or add a doc comment to any alias.
- Do not touch `src/model/config_test.zig`, `src/model/config_validate_test.zig`,
  `src/model/testing.zig`, `src/model/weights.zig`, `src/model/weights_test.zig`,
  `src/cli/inspect.zig` or any file under `src/gguf`, `src/ops`, `src/quant`, `src/cli`, `tests/`,
  `bench/`, `build.zig`, `build.zig.zon`. The re-exports exist so those files need nothing.
- Do not change any function body, including the whitespace inside one. The only bytes added inside a
  moved declaration are the `pub ` of `check_ple_lengths`.
- Do not rewrite or delete any existing line of `tests/equivalent_mutants.jsonl`; append one line
  (§6 item 7). Do not append a claim for a mutant you did not run.
- Do not run a whole-tree mutation pass; run the pass the prompt names, over the two config files
  against `b8477c2`, once.
- Do not move `check_ple_counts`, `key_reads`, `ple_key_reads`, `Ple_key_read`, `array_element_type`,
  `widen_signed`, `get_u32`, `get_int_array`, `get_f32`, `check_architecture`,
  `check_recurrent_layers`, `read_ple` or `from_metadata` -- they read metadata. In particular do not
  make `check_ple_head_ranges` or `divides` `pub`: they have no caller across the seam, and a `pub`
  with no reader outside its file is what this split is meant to remove.
- No file outside `src/`, `tests/` and the plan's report; scratch probes go in `$TMPDIR`.

## Appendix A: `src/model/config_rules.zig` (diff against the task base, creates the file)

```diff
diff --git a/src/model/config_rules.zig b/src/model/config_rules.zig
new file mode 100644
index 0000000..d2a5475
--- /dev/null
+++ b/src/model/config_rules.zig
@@ -0,0 +1,217 @@
+//! What a `Config` is and what holds of one: the types that the reader of `config.zig` fills, the
+//! relations and ranges that bound a filled `Config`, and the two questions every later layer asks
+//! of one -- which mixer layer *n* runs, and whether PLE injects there. The relations are operating
+//! errors, never assertions: a `Config` from a corrupt file is bad input, and a caller that
+//! assembles one by hand can put any number in it. Nothing here reads a file: `config.zig` imports
+//! this file, and this file imports no model file, so the two concerns change apart.
+
+const std = @import("std");
+const assert = std.debug.assert;
+
+const ple_rows = @import("../ops/ple_rows.zig"); // the op that consumes two of the PLE counts
+
+/// Every way `from_metadata` can fail. Input problems are errors, never assertions: a GGUF file is
+/// attacker-controlled data, and a `Config` is a plain struct a caller can assemble by hand.
+pub const Error = error{
+    MissingKey, // the key is not in the file
+    UnsupportedArchitecture, // general.architecture holds another name, or not a name
+    InvalidValueType, // the key is there but holds the wrong kind of value
+    OutOfRange, // a number, but not one this field can hold
+    HeadCountNotMultiple, // head_count not tiled by head_count_kv (including head_count_kv == 0)
+    TooManyExperts, // expert_used_count > expert_count
+    BlockCountNotMultiple, // block_count not tiled by full_attention_interval (including 0)
+    RecurrentLayersUnsupported, // the file lists its recurrent layers one by one
+    FullAttentionIntervalZero, // an interval that tiles no layer at all
+    PleConvKernelZero, // a PLE conv with no window reads no tap
+    PleEmbeddingLengthZero, // a PLE embedding with no width holds nothing
+    PleNgramSizeInvalid, // an n-gram length the PLE op does not implement
+    PleHeadCountInvalid, // a PLE head count outside what its op addresses
+    PleHeadCountMismatch, // head_count is not (ngram_size - 1) * heads_per_ngram
+    InvalidArrayElementType, // the array under an array key holds elements of another type
+    InvalidArrayLength, // the array's element count is not the count this key must hold
+    PleLayerOutOfRange, // a PLE layer index negative, or at or past `block_count`
+    PleHeadRangeInvalid, // a head's offset and size do not fit the row index the gather addresses
+};
+
+/// The two limits of the PLE op, named by the file that owns them.
+pub const ple_ngram_size_max: u32 = ple_rows.ngram_size_max;
+pub const ple_head_count_max: u32 = ple_rows.head_count_max;
+
+/// How many sections `qwen4exp.rope.dimension_sections` holds: the reference reads it into
+/// `rope_sections`, a `std::array<int, 4>` in `llama-hparams.h`. Units: sections.
+pub const rope_section_count: u32 = 4;
+
+/// The largest row index the PLE gather can address; the row index it computes is signed 32-bit.
+pub const ple_head_range_max: u64 = std.math.maxInt(i32);
+
+/// The PLE block: the n-gram hash that turns a token window into the hashed embedding PLE injects,
+/// at the layers the `qwen4exp.ple.layers` array names. A file with no such key has no PLE at all
+/// and this group is all zeroes; `head_count` is zero exactly then, because `check_ple_counts`
+/// refuses a declared block with no heads. Every count is bounded by `src/ops/ple_rows.zig`.
+pub const Ple = struct {
+    ngram_size: u32 = 0,
+    heads_per_ngram: u32 = 0,
+    conv_kernel: u32 = 0,
+    eos_token_id: u32 = 0,
+    image_token_id: u32 = 0,
+    embedding_length_per_layer_input: u32 = 0,
+    /// Derived, never read: `(ngram_size - 1) * heads_per_ngram`. Zero says no PLE block.
+    /// `read_ple` stores that product; `validate` refuses a hand-built group whose count differs.
+    head_count: u32 = 0,
+    /// The one layer index the `qwen4exp.ple.layers` array holds; 0 says the file declares none.
+    layers: u32 = 0,
+    /// One entry per n-gram position: the rolling-hash multiplier; past `ngram_size`, all zero.
+    layer_multipliers: [ple_ngram_size_max]u64 = @splat(0),
+    /// Per head: the first row of that head's hashed-embedding table and its row count, both
+    /// `uint64` in the file. `check_ple_head_ranges` refuses a pair the `int32` row index cannot
+    /// hold, so a later op can narrow them without re-checking; slots past `head_count` are zero.
+    head_offsets: [ple_head_count_max]u64 = @splat(0),
+    head_vocab_sizes: [ple_head_count_max]u64 = @splat(0),
+};
+
+comptime {
+    // The two per-head fields are sized to one bound, which `check_ple_head_ranges` indexes alike.
+    const no_ple: Ple = std.mem.zeroes(Ple);
+    assert(no_ple.head_offsets.len == no_ple.head_vocab_sizes.len);
+    assert(no_ple.head_offsets.len == ple_head_count_max); // the cap `validate` bounds by
+}
+
+/// Which kind of mixer one layer runs -- the two kinds the reference sets per layer in its
+/// `is_recr_impl` bitset.
+pub const Layer_kind = enum { delta_net, attention };
+
+/// The hyperparameters of `architecture_name`, one field per row of `key_reads`, in field order.
+/// No defaults: only `from_metadata` fills every one, and a `Config` assembled by hand owes its
+/// holder a `validate` call before any consumer indexes an array by one of these counts.
+pub const Config = struct {
+    block_count: u32,
+    context_length: u32,
+    embedding_length: u32,
+    head_count: u32,
+    head_count_kv: u32,
+    attention_key_length: u32,
+    attention_value_length: u32,
+    layer_norm_rms_epsilon: f32,
+    rope_dimension_count: u32,
+    /// RoPE: the four dimension sections, the real shard's `int32` array `[11, 11, 10, 0]`. Their
+    /// sum, 32, is half the `rope_dimension_count` of 64 this file reads; nothing checks that sum.
+    rope_dimension_sections: [rope_section_count]i32,
+    rope_freq_base: f32,
+    expert_count: u32,
+    expert_used_count: u32,
+    expert_feed_forward_length: u32,
+    expert_shared_feed_forward_length: u32,
+    full_attention_interval: u32,
+    ssm_conv_kernel: u32,
+    ssm_state_size: u32,
+    ssm_group_count: u32,
+    ssm_time_step_rank: u32,
+    ssm_inner_size: u32,
+    hyper_connection_count: u32,
+    hyper_connection_low_rank: u32,
+    indexer_head_count: u32,
+    indexer_key_length: u32,
+    indexer_top_k: u32,
+    /// The PLE block, read as one group; the `ple` row of `key_reads` carries its gate key.
+    ple: Ple,
+};
+
+/// The bound the PLE gather needs per head: a head with no rows, an offset past the row index, a
+/// size past it, or a pair whose sum passes it, names a table this runtime cannot address. Each
+/// half is bounded before the sum is taken because `+` on a `u64` traps on overflow, and the bound
+/// is `ple_head_range_max` rather than `maxInt(u32)` because the row index is signed.
+fn check_ple_head_ranges(ple: *const Ple) Error!void {
+    // Precondition: the count the walk runs to is bounded by the two fields' own length.
+    assert(ple.head_count <= ple.head_offsets.len);
+    for (0..ple.head_count) |index| {
+        const offset: u64 = ple.head_offsets[index];
+        const size: u64 = ple.head_vocab_sizes[index];
+        if (size == 0 or offset > ple_head_range_max or size > ple_head_range_max or
+            offset + size > ple_head_range_max)
+        {
+            return error.PleHeadRangeInvalid; // Before any op addresses a row it cannot reach.
+        }
+    }
+}
+
+/// Does PLE inject at `layer`? Exactly the layer the `qwen4exp.ple.layers` array names, and no
+/// other. The reference aborts the process for an index at or past `n_layer_all`; here such an
+/// index answers false, because a file whose index is out of range never gets this far: `read_ple`
+/// refuses it with `PleLayerOutOfRange`. A `Config` can be assembled by hand, so nothing asserts.
+pub fn injects_ple(config: *const Config, layer: u32) bool {
+    if (config.ple.head_count == 0) return false; // no PLE block: the marker `Ple`'s doc names
+    return layer == config.ple.layers;
+}
+
+/// The two PLE lengths that cannot be zero: the conv window and the width of the embedding the
+/// block makes, each a rejection naming its own key. A key the file leaves out is `MissingKey`.
+pub fn check_ple_lengths(ple: *const Ple) Error!void {
+    if (ple.conv_kernel == 0) return error.PleConvKernelZero;
+    if (ple.embedding_length_per_layer_input == 0) return error.PleEmbeddingLengthZero;
+    assert(ple.conv_kernel > 0); // Paired with the guard above.
+    assert(ple.embedding_length_per_layer_input > 0);
+}
+
+/// Every relation and range a `Config` must satisfy, in the one place they are checked. All
+/// operating errors, never assertions: a `Config` from a corrupt file is bad input, and a caller
+/// that assembles one by hand can put any number in it, so a consumer that indexes an array by a
+/// config count relies on this having run. The three `u32` relations come first: a `Config` that
+/// declares no PLE block returns at its zero head count and still has to satisfy them.
+pub fn validate(config: *const Config) Error!void {
+    if (!divides(config.head_count, config.head_count_kv)) return error.HeadCountNotMultiple;
+    if (config.expert_used_count > config.expert_count) return error.TooManyExperts;
+    if (!divides(config.block_count, config.full_attention_interval)) {
+        return error.BlockCountNotMultiple;
+    }
+    const ple: *const Ple = &config.ple;
+    if (ple.head_count == 0) return; // no PLE block: the marker every consumer reads
+    try check_ple_lengths(ple);
+    if (ple.ngram_size < 2 or ple.ngram_size > ple_ngram_size_max) {
+        return error.PleNgramSizeInvalid;
+    }
+    if (ple.head_count > ple.head_offsets.len) return error.PleHeadCountInvalid;
+    // The count is the one the two factors the file declares derive, so this guard is a hand-built
+    // `Config`'s. The product is taken in `u64` because `*` on a `u32` traps.
+    const derived: u64 = @as(u64, ple.ngram_size - 1) * @as(u64, ple.heads_per_ngram);
+    if (derived != @as(u64, ple.head_count)) return error.PleHeadCountMismatch;
+    if (ple.layers >= config.block_count) return error.PleLayerOutOfRange; // a layer of this model
+    try check_ple_head_ranges(ple);
+    assert(ple.head_count <= ple.head_offsets.len);
+    assert(ple.layers < config.block_count); // Paired with the guard, in the field's own width.
+    assert(ple.ngram_size <= ple.layer_multipliers.len); // the other array these counts price
+    assert(ple.head_count == derived); // Paired with the guard that compared the product.
+}
+
+/// Does `group` tile `count` exactly? The zero guard comes first **because it divides next**: a
+/// `head_count_kv` or `full_attention_interval` of zero is corrupt input, and dividing by it would
+/// stop the process instead of reporting it.
+fn divides(count: u32, group: u32) bool {
+    if (group == 0) return false; // Before the division below.
+    const groups: u32 = count / group;
+    assert(groups <= count); // Groups of at least one never outnumber the total.
+    assert(groups * group <= count); // The groups fit inside the count, so no overflow either.
+    return groups * group == count; // Exact tiling, nothing left over.
+}
+
+/// Which kind of mixer `layer` runs, as a value rather than a `bool`; `layer` is zero-based. An
+/// interval of 0 is refused, not answered `.delta_net`, because `validate` rules it out.
+pub fn layer_kind(config: *const Config, layer: u32) Error!Layer_kind {
+    if (config.full_attention_interval == 0) return error.FullAttentionIntervalZero;
+    assert(config.full_attention_interval != 0); // Paired with the guard: 0 is never answered.
+    return if (is_full_attention(config, layer)) .attention else .delta_net;
+}
+
+/// Is `layer` one of the full-attention layers? Every `full_attention_interval`-th layer, going
+/// from one: layer 3 with interval 4, so the real model's 48 blocks hold 12 of them
+/// (`docs/ROADMAP.md`). The sum is one bit wider than `layer`, because `layer` may be `maxInt(u32)`
+/// and a `u32` `+ 1` there would panic; the interval is zero-checked because a `Config` can be
+/// assembled by hand as well as by `from_metadata`.
+pub fn is_full_attention(config: *const Config, layer: u32) bool {
+    const interval: u64 = config.full_attention_interval;
+    if (interval == 0) return false; // No interval divides; refuse rather than trap.
+    const ordinal: u64 = @as(u64, layer) + 1; // 1-based: layer 0 is the first layer.
+    assert(ordinal > @as(u64, layer)); // Cannot wrap: one bit wider than `layer`.
+    const group: u64 = ordinal % interval;
+    assert(group < interval); // A real remainder, for a non-zero interval.
+    return group == 0;
+}
```

## Appendix B: `src/model/config.zig` (whole file, 312 lines)

```zig
//! The model's hyperparameters: the `qwen4exp.*` keys named in `docs/ROADMAP.md`, read out of a
//! parsed `gguf.File` into one `Config`. The reads are strict about types, and a value a field
//! cannot hold answers as an operating error, never an assertion: a wrong number here is a wrong
//! shape everywhere. What a `Config` is and what holds of one live in `config_rules.zig`, whose
//! public names are re-exported below. Ported from src/models/qwen4exp.cpp,
//! `llama_model_qwen4exp::load_arch_hparams`, and its array reads from
//! src/llama-model-loader.cpp, `llama_model_loader::get_arr`.

const std = @import("std");
const assert = std.debug.assert;

const gguf = @import("../gguf/file.zig");
const gguf_metadata = @import("../gguf/metadata.zig");

const config_rules = @import("config_rules.zig"); // what a `Config` is, and what holds of one.

const check_ple_lengths = config_rules.check_ple_lengths; // the guard `read_ple` calls.

const Value = gguf_metadata.Value;

// The declarations behind these names live in `config_rules.zig`, which imports no model file; the
// names are re-exported here so a caller of the reader keeps importing one file.
pub const Config = config_rules.Config;
pub const Error = config_rules.Error;
pub const Layer_kind = config_rules.Layer_kind;
pub const Ple = config_rules.Ple;
pub const injects_ple = config_rules.injects_ple;
pub const is_full_attention = config_rules.is_full_attention;
pub const layer_kind = config_rules.layer_kind;
pub const validate = config_rules.validate;
pub const ple_head_count_max = config_rules.ple_head_count_max;
pub const ple_head_range_max = config_rules.ple_head_range_max;
pub const ple_ngram_size_max = config_rules.ple_ngram_size_max;
pub const rope_section_count = config_rules.rope_section_count;

/// The only architecture this runtime runs (`docs/ROADMAP.md`), the prefix of every key below.
pub const architecture_name: []const u8 = "qwen4exp";

const key_general_architecture: []const u8 = "general.architecture";

/// The key whose presence asks "does this model have PLE layers at all"; `read_ple` reads it.
pub const key_ple_layers: []const u8 = "qwen4exp.ple.layers";

/// The three PLE arrays: the rolling-hash multipliers, and each head's row offset and row count.
pub const key_ple_layer_multipliers: []const u8 = "qwen4exp.ple.layer_multipliers";
pub const key_ple_head_offsets: []const u8 = "qwen4exp.ple.head_offsets";
pub const key_ple_head_vocab_sizes: []const u8 = "qwen4exp.ple.head_vocab_sizes";

/// The key that would name the recurrent layers one by one; the interval is the rule here.
const key_attention_recurrent_layers: []const u8 = "qwen4exp.attention.recurrent_layers";

/// How many layer indices `qwen4exp.ple.layers` may hold. Units: layers.
pub const ple_layer_count: u32 = 1;

/// The element type an array key must declare for a field of Zig type `T`.
fn array_element_type(comptime T: type) gguf_metadata.ValueType {
    return switch (T) {
        i32 => .int32,
        u64 => .uint64,
        else => @compileError("config reads int32 and uint64 arrays, not " ++ @typeName(T)),
    };
}

/// One PLE metadata key and the `Ple` field it fills, in read order. The order is what makes the
/// fallback work: it substitutes the EOS id this very table reads one row above.
const Ple_key_read = struct {
    field: []const u8,
    key: []const u8,
    optional: bool = false,
};

pub const ple_key_reads = [_]Ple_key_read{
    .{ .field = "ngram_size", .key = "qwen4exp.ple.ngram_size" },
    .{ .field = "heads_per_ngram", .key = "qwen4exp.ple.heads_per_ngram" },
    .{ .field = "conv_kernel", .key = "qwen4exp.ple.conv_kernel" },
    .{ .field = "eos_token_id", .key = "qwen4exp.ple.eos_token_id" },
    .{ .field = "image_token_id", .key = "qwen4exp.ple.image_token_id", .optional = true },
    .{
        .field = "embedding_length_per_layer_input",
        .key = "qwen4exp.embedding_length_per_layer_input", // the width of a PLE embedding
    },
};

/// One metadata key and the `Config` field it fills. The pair is written as a row rather than
/// inferred: `indexer_head_count` is `qwen4exp.attention.indexer.head_count`.
const Key_read = struct { field: []const u8, key: []const u8 };

pub const key_reads = [_]Key_read{
    .{ .field = "block_count", .key = "qwen4exp.block_count" },
    .{ .field = "context_length", .key = "qwen4exp.context_length" },
    .{ .field = "embedding_length", .key = "qwen4exp.embedding_length" },
    .{ .field = "head_count", .key = "qwen4exp.attention.head_count" },
    .{ .field = "head_count_kv", .key = "qwen4exp.attention.head_count_kv" },
    .{ .field = "attention_key_length", .key = "qwen4exp.attention.key_length" },
    .{ .field = "attention_value_length", .key = "qwen4exp.attention.value_length" },
    .{ .field = "layer_norm_rms_epsilon", .key = "qwen4exp.attention.layer_norm_rms_epsilon" },
    .{ .field = "rope_dimension_count", .key = "qwen4exp.rope.dimension_count" },
    .{ .field = "rope_dimension_sections", .key = "qwen4exp.rope.dimension_sections" },
    .{ .field = "rope_freq_base", .key = "qwen4exp.rope.freq_base" },
    .{ .field = "expert_count", .key = "qwen4exp.expert_count" },
    .{ .field = "expert_used_count", .key = "qwen4exp.expert_used_count" },
    .{ .field = "expert_feed_forward_length", .key = "qwen4exp.expert_feed_forward_length" },
    .{
        .field = "expert_shared_feed_forward_length",
        .key = "qwen4exp.expert_shared_feed_forward_length",
    },
    .{ .field = "full_attention_interval", .key = "qwen4exp.full_attention_interval" },
    .{ .field = "ssm_conv_kernel", .key = "qwen4exp.ssm.conv_kernel" },
    .{ .field = "ssm_state_size", .key = "qwen4exp.ssm.state_size" },
    .{ .field = "ssm_group_count", .key = "qwen4exp.ssm.group_count" },
    .{ .field = "ssm_time_step_rank", .key = "qwen4exp.ssm.time_step_rank" },
    .{ .field = "ssm_inner_size", .key = "qwen4exp.ssm.inner_size" },
    .{ .field = "hyper_connection_count", .key = "qwen4exp.hyper_connection.count" },
    .{ .field = "hyper_connection_low_rank", .key = "qwen4exp.hyper_connection.low_rank" },
    .{ .field = "indexer_head_count", .key = "qwen4exp.attention.indexer.head_count" },
    .{ .field = "indexer_key_length", .key = "qwen4exp.attention.indexer.key_length" },
    .{ .field = "indexer_top_k", .key = "qwen4exp.attention.indexer.top_k" },
    .{ .field = "ple", .key = key_ple_layers },
};

/// The `Config` this file declares: architecture checked first, then one read per `Config` field in
/// field order, then the relations between them -- a wrong architecture answers before a missing
/// key is noticed. Allocates nothing; `file.bytes` outlives the result.
pub fn from_metadata(file: *const gguf.File) Error!Config {
    try check_architecture(file);
    try check_recurrent_layers(file); // the interval is the only layer rule this runtime reads
    var config: Config = undefined;
    const Rope_sections = [rope_section_count]i32; // the one array field of `Config` itself
    const info = @typeInfo(Config).@"struct";
    // Row `i` of the table belongs to field `i`, so a struct field with no row reads an
    // out-of-bounds row -- a compile error, never an `undefined` field.
    inline for (info.field_names, info.field_types, 0..) |name, field_type, index| {
        const read: Key_read = key_reads[index];
        // The field's own type picks the reader; another type fails the assignment below.
        if (field_type == Ple) {
            comptime {
                // `read_ple` bounds the PLE layer index by `block_count`, and this walk is the read
                // order, so the row that fills `block_count` has to come before the `ple` row.
                assert(std.meta.fieldIndex(Config, "block_count").? < index);
            }
            @field(&config, name) = try read_ple(file, read.key, config.block_count);
        } else if (field_type == Rope_sections) {
            var sections: Rope_sections = undefined;
            try get_int_array(file, read.key, i32, &sections, rope_section_count);
            @field(&config, name) = sections;
        } else if (field_type == f32) {
            @field(&config, name) = try get_f32(file, read.key);
        } else {
            @field(&config, name) = try get_u32(file, read.key);
        }
    }
    try validate(&config); // the one place a `Config`'s counts are bounded
    assert(info.field_names.len == key_reads.len);
    assert(file.entries.len >= key_reads.len + 1);
    return config;
}

/// `general.architecture` must name `architecture_name`, and must be a string to be a name: a
/// wrong or non-string value is `UnsupportedArchitecture`, because the key *is* there.
fn check_architecture(file: *const gguf.File) Error!void {
    const value: Value = gguf.find_metadata(file, key_general_architecture) orelse
        return error.MissingKey;
    const name: []const u8 = switch (value) {
        .string => |v| v,
        else => return error.UnsupportedArchitecture, // a number under this key is not a name
    };
    if (!std.mem.eql(u8, name, architecture_name)) return error.UnsupportedArchitecture;
    assert(name.len == architecture_name.len); // Paired: only an exact match gets this far.
    assert(std.mem.eql(u8, architecture_name, "qwen4exp")); // The constant's value, as a literal.
}

/// A file that names its recurrent layers one by one is one this runtime cannot honour: the
/// interval is the rule here, and the reference lets the list win wherever both keys are present.
fn check_recurrent_layers(file: *const gguf.File) Error!void {
    if (gguf.find_metadata(file, key_attention_recurrent_layers) != null) {
        return error.RecurrentLayersUnsupported;
    }
    // The two presence checks look for different keys, and both name this architecture.
    assert(!std.mem.eql(u8, key_attention_recurrent_layers, key_ple_layers));
    assert(std.mem.startsWith(u8, key_attention_recurrent_layers, architecture_name ++ "."));
}

/// The PLE block, read only when the file declares PLE layers at all: `gate_key` is the key of the
/// `ple` row of `key_reads`, and its own value is never read. Every zero default is a rejection.
fn read_ple(file: *const gguf.File, gate_key: []const u8, block_count: u32) Error!Ple {
    var ple: Ple = std.mem.zeroes(Ple);
    if (gguf.find_metadata(file, gate_key) == null) return ple; // a model with no PLE layers
    inline for (ple_key_reads) |read| {
        if (read.optional) {
            // An absent key means a file written before the key existed; the reference substitutes
            // the EOS id this table reads one row above.
            const image: ?Value = gguf.find_metadata(file, read.key);
            if (image == null) {
                @field(&ple, read.field) = ple.eos_token_id; // the row above, as the reference does
            } else {
                @field(&ple, read.field) = try get_u32(file, read.key);
            }
        } else {
            @field(&ple, read.field) = try get_u32(file, read.key);
        }
    }
    try check_ple_lengths(&ple);
    ple.head_count = try check_ple_counts(ple.ngram_size, ple.heads_per_ngram);
    assert(ple.ngram_size >= 2 and ple.ngram_size <= ple_ngram_size_max);
    assert(ple.head_count <= ple_head_count_max); // Paired with the check that derived it.

    // The gate key is read again here, as the array it is: the check above only asked whether
    // it exists. The two per-head ranges are not checked here: `validate` takes the `Config`.
    var layers: [ple_layer_count]i32 = undefined; // the element type the real file carries
    try get_int_array(file, gate_key, i32, &layers, ple_layer_count);
    if (layers[0] < 0 or @as(i64, layers[0]) >= @as(i64, block_count)) {
        return error.PleLayerOutOfRange;
    }
    ple.layers = @intCast(layers[0]); // both halves of the guard above ran first
    assert(ple.layers < block_count); // Postcondition: the bound, in the field's own width.

    const mult = &ple.layer_multipliers;
    try get_int_array(file, key_ple_layer_multipliers, u64, mult, ple.ngram_size);
    try get_int_array(file, key_ple_head_offsets, u64, &ple.head_offsets, ple.head_count);
    try get_int_array(file, key_ple_head_vocab_sizes, u64, &ple.head_vocab_sizes, ple.head_count);
    return ple;
}

/// The `count` elements of type `T` under `key`, in file order, into the caller's slots. Guards in
/// order: the key must exist, then it must hold an array, then the array's element type, then the
/// element count must be exactly `count`; nothing is decoded before all four hold. A scalar under
/// an array key is `InvalidValueType`. The slots from `count` on are zeroed.
pub fn get_int_array(
    file: *const gguf.File,
    key: []const u8,
    comptime T: type,
    out: []T,
    count: u64,
) Error!void {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    if (value != .array) return error.InvalidValueType; // a scalar or a string under an array key
    const array: gguf_metadata.Array = value.array;
    if (array.element_type != array_element_type(T)) return error.InvalidArrayElementType;
    if (array.count != count) return error.InvalidArrayLength; // neither more nor fewer elements
    // Precondition: the field holds every element the count may carry.
    assert(count <= out.len);
    // Precondition, from `parse_array`: a fixed-width array's payload is element width times count.
    assert(array.bytes.len == @as(u64, count) * @as(u64, @sizeOf(T)));
    for (out[0..count], 0..) |*slot, index| {
        const at: u64 = index * @as(u64, @sizeOf(T));
        slot.* = std.mem.readInt(T, array.bytes[at..][0..@sizeOf(T)], .little);
    }
    @memset(out[count..], 0); // the slots the file does not fill, so a whole-field walk stops
}

/// The PLE head count the two counts derive, `(ngram_size - 1) * heads_per_ngram`, and the two
/// bounds it has to land inside. The n-gram size is checked **before** the product: the reference
/// derives first, and there an n-gram of 0 wraps the subtraction into a huge count.
fn check_ple_counts(ngram_size: u32, heads_per_ngram: u32) Error!u32 {
    if (ngram_size < 2 or ngram_size > ple_ngram_size_max) return error.PleNgramSizeInvalid;
    const heads: u64 = @as(u64, ngram_size - 1) * @as(u64, heads_per_ngram);
    if (heads == 0 or heads > ple_head_count_max) return error.PleHeadCountInvalid;
    const head_count: u32 = @intCast(heads);
    assert(@as(u64, head_count) == heads); // Postcondition: the narrowing to `u32` lost nothing.
    assert(heads % @as(u64, ngram_size - 1) == 0); // Invariant: the heads split into whole n-grams.
    return head_count;
}

/// The `u32` under `key`, from any of the eight GGUF integer types. Guards in order: the key must
/// exist, then its type must be an integer, then the value must fit a `u32` -- the bound is on the
/// widened value, **before** any narrowing, so truncation cannot smuggle a large number past it.
fn get_u32(file: *const gguf.File, key: []const u8) Error!u32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const widened: u64 = switch (value) {
        .uint8 => |v| v,
        .uint16 => |v| v,
        .uint32 => |v| v,
        .uint64 => |v| v,
        .int8 => |v| try widen_signed(i8, v),
        .int16 => |v| try widen_signed(i16, v),
        .int32 => |v| try widen_signed(i32, v),
        .int64 => |v| try widen_signed(i64, v),
        else => return error.InvalidValueType, // bool, string, array, float32, float64: no count
    };
    if (widened > std.math.maxInt(u32)) return error.OutOfRange; // Before any narrowing.
    const count: u32 = @truncate(widened);
    assert(@as(u64, count) == widened); // The narrowing lost no bit.
    assert(widened <= 4_294_967_295); // The bound as a literal, not as the guard above.
    return count;
}

/// A signed GGUF integer as a `u64`. Zig 0.17's `@truncate` refuses a signed operand and `@intCast`
/// of a negative is undefined rather than an error, so the sign is checked as an operating error.
fn widen_signed(comptime T: type, value: T) Error!u64 {
    comptime {
        assert(@typeInfo(T) == .int); // Only the four signed GGUF types reach this.
        assert(@typeInfo(T).int.signedness == .signed); // Paired: unsigned never widens here.
    }
    if (value < 0) return error.OutOfRange; // Before the cast: a negative one is UB.
    const widened: u64 = @intCast(value);
    assert(widened <= std.math.maxInt(i64)); // Postcondition: non-negative, sign-extended.
    return widened;
}

/// The `float32` under `key`, strictly: an integer or a `float64` under a float key is refused
/// rather than converted, and a zero, negative, NaN or infinite value is `OutOfRange`.
fn get_f32(file: *const gguf.File, key: []const u8) Error!f32 {
    const value: Value = gguf.find_metadata(file, key) orelse return error.MissingKey;
    const number: f32 = switch (value) {
        .float32 => |v| v,
        else => return error.InvalidValueType, // only float32 is a hyperparameter here
    };
    if (!(number > 0.0) or !std.math.isFinite(number)) return error.OutOfRange;
    assert(number > 0.0); // Postcondition, paired with the guard above.
    assert(std.math.isFinite(number)); // Paired: the other half of the same guard.
    return number;
}
```

## Appendix C: `src/model.zig` (whole file, 13 lines)

```zig
//! The area root of `src/model/`: `src/main.zig`'s test block names this file, and this file
//! names every file of the area, so a file added under `src/model/` is referenced here rather
//! than in `src/main.zig`. Nothing is re-exported; the area's files are imported by path.

test {
    _ = @import("model/config.zig");
    _ = @import("model/config_rules.zig");
    _ = @import("model/config_test.zig");
    _ = @import("model/config_validate_test.zig");
    _ = @import("model/testing.zig");
    _ = @import("model/weights.zig");
    _ = @import("model/weights_test.zig");
}
```
