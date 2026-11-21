VERDICT: APPROVE

# T-060 round 1 — evaluation

## Plan conformance

`git diff --numstat 026cf55 -- src tests bench build.zig build.zig.zon` prints exactly the five
files §3 lists and its pairs exactly as §3's table states (`12 34 dequantize`, `10 31 inspect`,
`4 0 gguf.zig`, `9 32 model_files`, `61 0 testing.zig`). Nothing else in the allowed paths
changed, and `tests/`, `build.zig`, `build.zig.zon` are untouched, as §9 requires. No step is
missing and nothing was added beyond the plan: the only new declarations are the four constants,
`build_shard` and `tmp_path` in `src/gguf/testing.zig`, plus the one registration block at
`src/gguf.zig:44-47`.

The moved code is the same code. Diffing the base copies against the new ones: `build_shard`'s
body is byte-identical to both deleted copies (`git show 026cf55:src/cli/inspect.zig`,
`:src/cli/dequantize.zig`) apart from the added `pub `; `tmp_path`'s body is byte-identical apart
from the two assertions §2 says change. The CLI swap of
`std.fmt.bufPrint("{s}/{s}/{s}", .{ tmp_subdirectory, &tmp.sub_path, fixture_shard_name })` for
`gguf_testing.tmp_path(&path_buffer, &tmp, gguf_testing.fixture_shard_name)` joins the same three
parts with two slashes into the same `[128]u8`, so `path` is byte-identical.

The one Deviation is accurate and correctly resolved. Appendix A's fenced paste is 55 lines
(measured by extracting it from `plan.md`); its diff against `src/gguf/testing.zig` is six added
blank lines and nothing else, which is how the file reaches the 61 lines §3's table, Appendix A's
own heading and §6 step 1's `wc -l` Check all state. Taking the measured Check as the claim and
keeping the paste verbatim is right.

The weakened precondition is sound, not a loosened guard: `path_bytes_max` is `pub … = 4096`
(`src/gguf/model_files.zig:60`), and `join_bytes` (`src/gguf/testing.zig:41-43`) is exactly the
write bound — the largest index the loop touches is `join_bytes - 1`, and assert 2
(`buffer.len >= join_bytes`) is what makes every `@memcpy` in-bounds. Importing `path_bytes_max`
instead would put `model_files.zig` and `testing.zig` on an import cycle, which the
`no-import-cycles` gate forbids. No caller can hand over a too-small buffer: the three
`model_files.zig` sites use `[path_bytes_max]u8` and the two CLI sites `[128]u8` against a join of
`14 + sub_path.len + 10 + 2` bytes.

Deletions are complete and the retained imports are all still read: `grep -n
'gguf_file\|gguf_builder' src/cli/dequantize.zig` returns nothing; `inspect.zig` still needs
`gguf_file` at its three `.alignment = gguf_file.alignment_default` lines (417, 424, 431); and
`const assert` is still used in both files (`inspect.zig:41`, `dequantize.zig:77`).
`grep -rn 'fn build_shard\|tmp_subdirectory: \[\]const u8 =' src/` finds one definition of each,
both in `src/gguf/testing.zig` (23, 30), and `grep -rn 'zig-cache/tmp' src/` finds one constant.

## Correctness

Traced one call: `tmp_path(buf, tmp, "model.gguf")` with an 8-byte `sub_path` → `join_bytes = 14 +
8 + 10 + 2 = 34`; the loop writes `.zig-cache/tmp` (0..14), `/` + `sub_path` (14..23), `/` +
`model.gguf` (23..34), and returns `buf[0..34]` — no leading slash, one slash between parts, name
last, nothing written past index 33. The assert order is right: `name.len > 0` precedes
`name[name.len - 1]`, and `buffer.len >= join_bytes` precedes the writes. No overflow: every term
is `u64` and the sum is bounded by the three lengths.

## Mutation evidence (my runs, this session)

The tool planted one mutant (`analyzer` generated 1, `mutants_truncated false`, killed) and the
round adds no entry to `tests/equivalent_mutants.jsonl` (`mutants_equivalent 0`), so there was no
claim to judge — but that one mutant is thin by construction: the moved code sits in
`/// Test helper` bodies, which `fitness/mutate.sh:269` skips. So the judgment rests on hand
plants. In a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (`zig build test`,
baseline 9/9 steps, 266/266 pass) I planted 10 in `src/gguf/testing.zig`; 9 failed:

1. parts reordered to `{ &tmp.sub_path, tmp_subdirectory, name }` → 5 tests fail (`expected error.TensorNotFound, found error.FileNotFound`).
2. `return buffer[0..written]` → `buffer[0..written - 1]` → 5 tests fail.
3. `written += 1;` deleted after the slash → assertion panic (assert 3).
4. `if (written > 0)` → `if (true)` → assertion panic (assert 3).
5. assert 3 deleted *and* plant 4 together → 5 tests fail, so the guard is not the only defence.
6. parts reordered to `{ name, tmp_subdirectory, &tmp.sub_path }` (name not last, count unchanged) → assertion panic: this is the only edit assert 4 catches, so it is live, not a tautology.
7. `tmp_subdirectory` `".zig-cache/tmp"` → `".zig-cache/tm"` → 6 tests fail, including the `IsDir` test that pins the constant directly.
8. `Builder.init(buffer, 1, 0)` → `(buffer, 0, 1)` (swapped counts) → assertion panic in `finish`.
9. `add_tensor` dimensions `{12,1,1,1}` → `{12,2,1,1}` → 2 tests fail.
10. `add_tensor(..., .f32, 0)` → `.f16` → **survived, 266/266**. See Notes: the same plant on the base tree's two copies also passes (265/265), so it is not introduced here.

The tests assert behaviour, not the fixture's own arithmetic: the three `model_files.zig` tests and
the two CLI tests each expect an error *other than* `FileNotFound` through a path the helper
built, so a wrong join surfaces as `found error.FileNotFound`. The `tests 251 → 252` step is the
area root's existing registration convention (nine identical `test { _ = @import(...); }` blocks,
required by `registered-files`/`referenced-files`), not assertion inflation.

## Metrics, measured base vs new with the factory analyzer

`functions 176 → 175`, `asserts 307 → 306`, `density_functions 144 → 143`, `assert_density
2.1180555555555554 → 2.125874125874126`, `tests 251 → 252`, `loc 13280 → 13280`, `files 32 → 33`,
`vacuous_asserts 0`, `import_cycles 0`, `layer_violations 0`, `line_length_max 100`. The density
rise is the deduplication itself (three copies became two, one assert-bearing function fewer); no
function was split, and the longest stays 48 lines. `awk 'length > 100'` over `src` prints
nothing, and `zig fmt --check src build.zig` is silent.

## Nits (non-blocking)

- None

## Notes

- A real test gap that this move makes visible but does not cause: nothing in the suite pins the
  fixture's tensor *type*. Planting `.f32` → `.f16` at `src/gguf/testing.zig:34` passes 266/266,
  and the same plant on the base tree's two private copies passes 265/265 — measured, so it is
  pre-existing, not a regression, and this plan explicitly forbids new tests (§7, §9). It belongs
  on the backlog rather than in this round's follow-up: the tests that use the shared fixture
  assert only refusals (`MissingKey`, `TensorNotFound`, `RowOutOfRange`, `FileNotFound`), never a
  decoded value, so a wrong element type in the one fixture three areas now share is invisible.
- The `no-surviving-mutants` gate carried almost no information for this diff (1 mutant generated;
  `/// Test helper` bodies are skipped by design). The evidence is the hand-plant table above, run
  in a writable copy; a whole-tree pass would not have changed it.
- `task.md`'s acceptance grep, as written, exits 2 on this machine (`grep: src/: Is a directory`);
  the `-r` form the plan dictates is the same pattern and finds exactly the two intended lines. A
  wording fix in human-owned backlog text, not a code issue, so it is not queued here.
- The `//!` header's "nothing in the runtime imports this file" is the existing convention, not a
  new falsehood: `src/gguf/builder.zig`'s header says the same while `model_files.zig` imports it
  at file scope. Nothing in the runtime *calls* it, and the product build emits none of it.
- `src/quant/dequantize.zig:build_fixture_file` and `src/model/config.zig:build_fixture` build
  their own GGUF bytes in memory and never call `model_files.open`, so the header's "every area
  that opens a model file" holds as written; whether those two fixtures should also move is a
  decision for the humans, not a defect here.
