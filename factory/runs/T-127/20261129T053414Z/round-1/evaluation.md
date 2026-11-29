VERDICT: APPROVE

## What I verified

Diff is `src/cli/inspect.zig`, `src/cli/run.zig`, `tests/equivalent_mutants.jsonl`; no other path
under `src tests bench build.zig build.zig.zon`. Both Appendix A and B fences were applied
byte-for-byte: extracting each plan fence and diffing against `ec74b6f` gives 0 differing lines for
both files, and diffing base (`c346080`) against the tree shows the only removed lines in
`inspect.zig` are the four rewritten signatures/`&model` adaptations plus the three `inspect(...)`
call sites in the base's own failure tests — no base assertion was weakened, and the `dual_hidden_size`
comment block at `src/cli/inspect.zig:140-144` is carried from base verbatim (`symbols_bad 1` is
pre-existing at the base, not this change).

Acceptance, re-run by me in a copy (`$TMPDIR/t127ev`, fresh sources, shared `$TMPDIR` caches):

- `app inspect <shard1>`: 41 lines, `diff` against `fitness/holistic/inspect.expected` empty.
- `app inspect <shard1> --metadata`: 291 lines; `diff <(head -41 …)` against the plain output empty,
  so the report is untouched and the dump is appended.
- The dump holds exactly the first shard's 67 entries in file order: `od -An -j16 -N8 -tu8` on shard 1
  gives `n_kv = 67` (shard 2: `n_tensors 1, n_kv 3` — its `split.no = 1` value is absent; the dump's
  `split.no: u16 = 0` is shard 1's own), and 67 lines in the dump match the entry grammar, with
  `general.tags: [string; 7] = …` last.
- The two required lines, verbatim: `qwen4exp.ple.ngram_size: u32 = 3`,
  `qwen4exp.ple.heads_per_ngram: u32 = 8`.

Fitness Mutation footer is informative this round (25 planted, 24 killed, 1 claimed equivalent,
10 invalid), so the analyzer did reach the new lines.

## Plants I ran (scratch copy; each restored after, control run exits 0)

Killed (non-zero exit, named test):

1. delete `try collect_type_bytes(&totals, model);` → `every section of the report reaches the
   writer, in the report's own order`.
2. delete `try out.print("tensor_count = {d}\n", …);` → same test.
3. swap `print_entry`'s key/type print with `print_array` → dump, array-head, array-bound tests.
4. `readInt(.big)` for the f32 elements of the hand-built float array → array element types.
5. `array_elements_printed` 8 → 9 → whole-dump and nine-element tests (so 7.5's exactly-8 pin bites).
6. ellipsis guard `array.count > shown` → `>=` → whole-dump and exactly-eight tests.
7. `dump_buffer_bytes` 8192 → 8193 → exit 0, which is what the one equivalent-mutant claim predicts.

Survived (see Nits): the flag-content guard relaxed to a prefix match, and a string value truncated
at its first newline (both exit 0, 385/385 steps succeeded).

## Plan conformance and Deviations

All of §6 A.0–A.6 and B.1–B.3 are present; the usage pin `expectEqual(@as(u64, 123), written.len)`
is at `src/cli/run.zig:212`. I grepped every Deviation citation: `plan.md:1491` and `:1497` are the
`parse_inspect` and `parse_dequantize` code Dev 4 names; Appendix A contains the `inspect` doc
comment Dev 3 moved, the `const gguf_builder` line with `// test-only:` Dev 5 relocated, and it ends
with a blank line (`wc -l` of the extracted fence = 1019 over the plan's stated 1018), and
`zig fmt --check` on the applied `ec74b6f` file exits 1 while the final file exits 0 — so Dev 6 is
real and fixed. Dev 1 (the extra report-order test) and Dev 2 (the `expectEqual(960, bytes.len)`
fixture pin) are additions beyond §7; both are small, both support the equivalent-mutant claim
rather than widen behaviour, and I accept them.

## Nits (non-blocking)

- `src/cli/inspect.zig:4`, `:208` and `:227` say the dump is "one line per metadata key/entry", and
  the plan's §2 decision is that a string prints with no escaping — so on the real model that
  sentence is false: the 67 entries of shard 1 occupy 250 lines because
  `tokenizer.chat_template`'s value holds newlines (`tokenizer.chat_template: string = "{%- set
  image_count = namespace(value=0) %}` starts one entry that runs to the end of the template). Do
  two things: reword those three sentences to say one entry per entry, a string's own newlines
  printing as the file holds them; and pin the no-escaping decision in the fixture, e.g. add
  `try builder.add_string("dump.newline", "a\nb");` at `src/cli/inspect.zig:751` and a `dump_line`
  expectation for it — measured gap: replacing the `.string` arm's value with
  `value[0..std.mem.indexOfScalar(u8, value, '\n') orelse value.len]` (a "one line per entry" fix)
  leaves `zig build test` at exit 0, 385/385 steps.
- `src/cli/run.zig:122`: the flag guard's content boundary is pinned only on the short side. Replacing
  `!std.mem.eql(u8, arguments[2], flag_metadata)` with
  `!std.mem.startsWith(u8, arguments[2], flag_metadata)` exits 0 (385/385), so nothing refuses
  `--metadata=x`; the §7.10 list at `src/cli/run.zig:375-380` refuses `--meta` and `-metadata` but
  never a longer or differently-cased spelling, unlike the command name, which is pinned against
  `inspector` and `INSPECT`. Add `&.{ "inspect", "m.gguf", "--metadata=x" }` and
  `&.{ "inspect", "m.gguf", "--METADATA" }` to that `refused` set.

## Notes

- The equivalent-mutant claim's wording overstates: `dump_buffer_bytes` *is* a bound the `Builder`
  enforces (`Builder refuses a buffer too small`), so "never a bound" is wrong as a general
  statement; what makes 8192 → 8193 equivalent is that the fixture is 960 bytes and 25 printed lines
  fit either size, which the claim also states. The claim itself holds (plant 7 above).
- The Mutation pass plants no string-escaping or `eql`→`startsWith` variants, so a green
  `no-surviving-mutants` did not cover either Nit; both needed hand plants.
- Report facts to correct in the record (no code change): `general.tags` is line **291**, not 289,
  and it is the last line — the dump does not end with `split.tensors.count`; the dump is 250 *lines*
  for 67 *entries*, so "250 metadata lines — one per entry of shard 1" is false; and the report's
  `fuzz_edges 900` disagrees with `fitness.md`'s 842 (a tracked number, not a gate).
- `print_entries`'s `assert(printed == shard.entries.len)` restates its own loop bound — it fires only
  if the counter moves. It is the base `print_config` pattern §5 names as the template, so I ask for
  no change; noting it so the density figure is read with that in mind.
