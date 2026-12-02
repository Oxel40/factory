# T-133 round 2 — implementer

## Summary

Round 2 does the test plan round 1 left undone, plus the three assert/comment items in
`round-1/feedback.md`. Everything is in the four files below; `src/cli/forward.zig` was not touched
again, so the command's product lines remain byte-for-byte the task base and `app forward --check`
cannot print different bytes.

`src/model/testing.zig` gains the writer's own tests — the two plan §7 tests plus the negative pair
§7 dictates ("a row whose `bytes` hold fewer elements than its dimensions price trips the writer's
byte-count assert, and the same row one element longer trips it the other way; both are asserted on
`image_data_bytes`"): a three-row table of unequal sizes (24, 40, 52 bytes) written by `image_file`
and parsed back by `gguf/file.zig`, each tensor pinned at the literal offsets `0, 32, 96`, each
row's own bytes at that offset, the padding between rows pinned to zero, and the section pinned to
148 bytes by both walks; then the two mismatched rows (36 and 44 bytes against the 40 their
dimensions price) priced through `image_data_bytes` in a forked child, which must die on a signal.

Gates: `fitness/run.sh` exit 0, every gate passes. Mutation: 7 of 7 planted mutants killed.
Test counts: the analyzer's `tests` metric 668 (the last merged value, in the gate table's `previous`
column) → 672; round 1's evaluation counted 501 tests in the unit-test module and the two plant
copies below report `503/504 tests passed` against one deliberate failure each.

The evaluator's measured survivor is dead, and I measured it rather than assuming it. In a copy of
`src tests build.zig build.zig.zon` under `$TMPDIR/pA` (factory cache dir reused), `image_row_bytes`
replaced by `return @as(u64, row.bytes.len);` with its three asserts deleted — the plant that
`round-1/feedback.md` item 1 reports as surviving with 501 tests green:

```text
Build Summary: 29/31 steps succeeded (1 failed); 503/504 tests passed (1 crashed)
error: 'model.testing.test.a row whose bytes do not fill its dimensions is refused' terminated with signal ABRT with stderr:
       expected error.TooManyExperts, found void
       thread 1789429 panic: reached unreachable code
       /usr/lib/zig/std/debug.zig:442:14: 0x108de99 in assert (std.zig)
           if (!ok) unreachable; // assertion failure
                    ^
       /home/erik/.local/state/factory/tmp/implementer-20261202T003644Z/pA/src/model/testing.zig:861:11: 0x144211b in probe_aborts__func_1801 (main.zig)
           assert(status & 0x7f != 0); // ended by a signal: the guard was there to fire
                 ^
       /home/erik/.local/state/factory/tmp/implementer-20261202T003644Z/pA/src/model/testing.zig:866:17: 0x144206c in test.a row whose bytes do not fill its dimensions is refused (main.zig)
           probe_aborts(price_beta_short); // 36 bytes against the 40 its dimensions price
                       ^
```

One more hand plant, of a line the mutation tool cannot reach either (it sits in a
`/// Test helper:` body): deleting `@memset(scratch[0..section_bytes], 0);` from `image_file`, so
the gaps between aligned rows keep whatever the scratch held (`$TMPDIR/pB`):

```text
Build Summary: 29/31 steps succeeded (1 failed); 503/504 tests passed (1 failed)
error: 'model.testing.test.the image writer puts every tensor at the offset its own table prices' failed:
       expected error.TooManyExperts, found void
       expected 0, found 170
       /usr/lib/zig/std/testing.zig:93:17: 0x12c0ce4 in expectEqualInner__func_1027 (std.zig)
                       return error.TestExpectedEqual;
                       ^
```

170 is `0xaa`, what Zig Debug leaves in `undefined` memory — the padding assert sees the gap the
writer stopped zeroing.

## Files changed

`git diff --numstat HEAD`, HEAD being round 1's commit (`f8be4f5 T-133: round 1 (REVISE)`):

```text
1	4	src/cli/forward_test.zig
168	0	src/model/testing.zig
1	2	src/model/weights.zig
2	1	src/model/weights_test.zig
```

- `src/model/testing.zig` (+168, the whole round-2 change): the three test blocks, their fixtures,
  and two `/// Test helper:` probes. Test names, in file order:

```text
792:test "the image writer puts every tensor at the offset its own table prices" {
826:test "the section the offsets price is the section the file holds" {
871:test "a row whose bytes do not fill its dimensions is refused" {
```

- `src/cli/forward_test.zig`: the tautological metadata-count assert replaced in place, and the
  constant its replacement made unused deleted.
- `src/model/weights_test.zig`: `fix_write`'s unreachable `rows.len <= table.len` assert replaced by
  the pricing assert feedback item 2 dictates.
- `src/model/weights.zig`: one comment line, feedback item 4.

Nothing outside `src/` changed. `git diff --name-only 27239116b22b7c00200ac73deeabee1241aed7f5` for
the whole task, with the plan §3 table: every planned file (`src/cli/forward.zig`,
`src/cli/forward_test.zig`, `src/model/testing.zig`, `src/model/weights_test.zig`, `src/cli.zig`) is
changed; `src/model/weights.zig` is the one file §3's table does not list, and it is a comment the
round-1 evaluation ordered (item 4).

git diff --name-only 27239116b22b7c00200ac73deeabee1241aed7f5 -- src tests bench build.zig build.zig.zon

```text
src/cli.zig
src/cli/forward.zig
src/cli/forward_test.zig
src/model/testing.zig
src/model/weights.zig
src/model/weights_test.zig
```

## Deviations from the plan

1. Plan §7 says the negative cases are "asserted on `image_data_bytes`" but not how a fired
   `assert` is observed. In Zig 0.17 there is no way to do it in-process: `grep -c
   "expectPanics" /usr/lib/zig/std/testing.zig` prints `0`, and the test runner always reports
   `expected_panic_msg.* = 0;` (`/usr/lib/zig/compiler/test_runner.zig:114`), so a fired assert
   takes the whole test binary down. `probe_aborts` therefore forks: the child calls the pricing and
   reaches `std.os.linux.exit_group(0)` only if it returned, and the parent asserts the child ended
   on a signal (`status & 0x7f != 0`) and never reached that exit (`status >> 8 == 0`). Both probes
   are needed: with the guard deleted the short row prices 144 instead of 148 and the child answers
   normally, which is what the first assert catches.
2. The negative pair is its own test block ("a row whose bytes do not fill its dimensions is
   refused") rather than lines inside the first §7 test: the forked child cannot share the `File`
   that test parses, and `probe_aborts` must be the last thing that happens in its own process.
3. Feedback item 3 dictates
   `assert(image_scalar_specs.len + image_array_specs.len == 28); // units: entries, the count the base pinned`.
   That line is 108 columns and the `line-length` gate allows 100 (`line_length_max | 100 | <= 100`),
   so the comment is shorter; the expression and the literal are as dictated:

```text
```text
1341:    assert(image_scalar_specs.len + image_array_specs.len == 28); // units: entries in the metadata
```
```

4. `image_metadata_count` (`src/cli/forward_test.zig:1325`) is deleted. Its only use was the
   tautology item 3 replaces, and the number it spelled is the base's own literal
   (`git show 2723911:src/cli/forward.zig` line 2020: `const image_metadata_count: u64 = 28;`), now
   written literally in the assert.
5. Plan §3's table does not list `src/model/weights.zig`; its one comment line changed because
   round-1 feedback item 4 names it.
6. `probe_buffer_bytes` is not slack: the image those fixtures write is exactly 500 bytes, and
   `probe_parse` asserts the writer's answer fills the buffer byte for byte. That is a deviation from
   my own first draft, not from the plan: the mutation tool planted `1_024 → 1025` on that fixture
   constant and nothing could see it, so the buffer is now exactly the file's length — which kills
   that mutant in both directions (501 bytes fails the equality, 499 returns `error.BufferFull`).
   The 500 is measured, not derived: a temporary `std.debug.print` of `bytes.len` printed `LEN 500`.

## Feedback addressed

1. **`src/model/testing.zig` — the two plan §7 tests, and the negative pair.** Done; the plant that
   round 1 measured as surviving is killed, pasted above (Summary) at
   `src/model/testing.zig:861` / `:866` of that copy. What the first test pins:
   `probe_offsets = {0, 32, 96}` as literals (row sizes 24, 40, 52; gaps 8 and 24),
   `gguf_tensor_info.byte_count(&info)` equal to each row's own `bytes.len`, each row's bytes
   `expectEqualSlices`-equal at `file.data_start + info.offset`, every byte of the gap before it
   zero, the two metadata tables read back (`file.entries.len`, `file.alignment`, the array row's
   `count`, `element_type` and its 16 little-endian element bytes), and the last row ending at the
   file's last byte. The second test pins `image_data_bytes` against the last tensor's end measured
   out of the parsed infos, and against `file.bytes.len - file.data_start`: one walk, not two that
   drifted. The third runs the two mismatched rows through `image_data_bytes` in a child.
2. **`src/model/weights_test.zig` `fix_write`.** `assert(rows.len <= table.len);` deleted (no caller
   can trip it), and the dictated assert added — after the table is filled, because it prices the
   table:

src/model/weights_test.zig lines 218-224, in `fix_write`:

```zig
        assert(used + width <= @as(u64, values.len)); // Paired: the bytes are there to take
        table[index] = .{ .name = row.name, .dims = row.dims, .bytes = values[used..][0..width] };
        used += width;
    }
    assert(model_testing.image_data_bytes(table[0..rows.len], @intCast(fix_alignment)) <=
        fix_data_bytes); // the section the table prices fits the scratch the writer is handed
    return model_testing.image_file(buffer, &section, .{
```

   Assert count flat (three in the helper). **Corrected Deviation 2:** the helper is `fix_write`, and
   its three asserts are `rows.len > 0`, the per-row `used + width <= values.len`, and this one — the
   table's priced section fitting the `fix_data_bytes` scratch. The plan's literal *equality* between
   the cursor and `image_data_bytes` cannot hold at this call site: `used` sums unaligned widths, and
   `fix_rows`'s `ssm_dt.bias` (`.{ 3, 1, 1, 1 }`, 12 bytes at `fix_alignment = 32`) is padded to 32,
   so the cursor and the table's answer differ by the padding.
3. **`src/cli/forward_test.zig:1344`.** Replaced in place with the base's count as a literal; pasted
   under Deviation 3.
4. **`src/model/weights.zig:12`.** The false comment is gone and the import says what it is:
   `const gguf_model_files = @import("../gguf/model_files.zig"); // the shards a name is read from`
   — `ModelFiles`/`Tensor` at :16-17 are the binder's product types and `gguf_model_files.find_tensor
   (self.files, name)` at :249 reads a name out of them.

## Fitness

`zig fmt --check src build.zig` exit 0; `zig build` exit 0; `zig build test` exit 0, and the same
tree with `--summary all` prints `Build Summary: 31/31 steps succeeded`.

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness6"` → exit 0, `### Fitness: GATES` (no
`GATES FAILING` header, no `**FAIL**` row):

`fitness/run.sh` header, its metric table and the advisory offenders list:

```text
### Fitness: all gates pass

| fitness function | metric | value | threshold | previous | gate | result |
|---|---|---|---|---|---|---|
| build | build_ok | 1 | == 1 | 1 | yes | pass |
| tests | test_ok | 1 | == 1 | 1 | yes | pass |
| tests-releasesafe | test_releasesafe_ok | 1 | == 1 | 1 | yes | pass |
| format | fmt_ok | 1 | == 1 | 1 | yes | pass |
| function-length | fn_lines_max | 65 | <= 70 | 65 | yes | pass |
| line-length | line_length_max | 100 | <= 100 | 100 | yes | pass |
| assertion-density | assert_density | 2.0066079295154187 | >= 2 | 2.0022371364653244 | yes | pass |
| no-recursion | recursive_fns | 0 | <= 0 | 0 | yes | pass |
| bounded-loops | unbounded_loops | 0 | <= 0 | 0 | yes | pass |
| handled-errors | swallowed_errors | 0 | <= 0 | 0 | yes | pass |
| no-vacuous-asserts | vacuous_asserts | 0 | <= 0 | 0 | yes | pass |
| no-guarded-asserts | guarded_asserts | 4 | <= 0 | - | no | warn |
| zero-dependencies | dependencies | 0 | <= 0 | 0 | yes | pass |
| parse-errors | parse_errors | 0 | <= 0 | 0 | yes | pass |
| tests-never-shrink | tests | 672 | no_decrease - | 668 | yes | pass |
| explicit-int-sizes | usize_count | 0 | no_increase - | 0 | yes | pass |
| allocation-sites | allocation_sites | 14 | track - | 14 | no | pass |
| layering | layer_violations | 0 | <= 0 | 0 | yes | pass |
| no-import-cycles | import_cycles | 0 | <= 0 | 0 | yes | pass |
| listed-areas | unlisted_areas | 0 | <= 0 | 0 | no | pass |
| referenced-files | unreferenced_files | 0 | <= 0 | 0 | yes | pass |
| registered-files | unregistered_files | 0 | <= 0 | 0 | yes | pass |
| no-history-comments | history_refs | 0 | <= 0 | 0 | yes | pass |
| real-model-inspect | inspect_real_ok | 1 | == 1 | 1 | yes | pass |
| forward-check-runs | forward_ok | 1 | track - | - | no | pass |
| forward-check-layers | forward_layers | 36 | track - | - | no | pass |
| forward-check-layer0 | forward_rel_l2_layer0 | 0.010235526084745088 | track - | - | no | pass |
| forward-check-routes | forward_routes_matched | 0 | track - | - | no | pass |
| todo-markers | todo_count | 0 | <= 0 | 0 | yes | pass |
| allocation-failure-tests | alloc_untested_files | 0 | <= 0 | 0 | yes | pass |
| fuzz-tests-never-shrink | fuzz_tests | 6 | no_decrease - | 6 | yes | pass |
| fuzz | fuzz_ok | 1 | == 1 | 1 | yes | pass |
| golden-regen | golden_regen_ok | 1 | == 1 | 1 | yes | pass |
| citations-bad | citations_bad | 0 | track - | 0 | no | pass |
| citations-never-grow | citations_bad | 0 | <= 0 | 0 | yes | pass |
| symbols-never-grow | symbols_bad | 0 | no_increase - | 0 | yes | pass |
| line-citations-never-grow | line_citations | 100 | no_increase - | 100 | yes | pass |
| comment-ratio | comment_ratio | 0.303 | <= 0.307 | 0.302 | yes | pass |
| pub-documented | pub_undocumented | 20 | no_increase - | 20 | no | pass |
| doc-lines-deleted | doc_lines_deleted | - | track - | 52 | no | pass |
| fuzz-coverage | fuzz_edges | 900 | track - | 845 | no | pass |
| mutation-score | mutation_score | - | track - | 1 | no | pass |
| mutation-runs | mutation_ok | - | == 1 | 1 | yes | pass |
| no-surviving-mutants | mutants_survived | - | <= 0 | 0 | yes | pass |
| equivalent-mutants | mutants_equivalent | - | track - | 2 | no | pass |
| mutants-invalid | mutants_invalid | - | track - | 19 | no | pass |
| mutants-planted | mutants_planted | - | track - | 70 | no | pass |
| size | loc | 34502 | track - | 34178 | no | pass |

**no-guarded-asserts** offenders:
- `src/gguf/file.zig:138 assert restates the guard above it, which already returned`
- `src/model/config_rules.zig:179 assert restates the guard above it, which already returned`
- `src/model/config_rules.zig:180 assert restates the guard above it, which already returned`
```

The four `no-guarded-asserts` warnings are advisory (`gate` column `no`) and pre-existing: none of
`src/gguf/file.zig`, `src/model/config_rules.zig` is in this task's diff.

Shipping modes, in a copy at `$TMPDIR/rel` (the worktree keeps no `zig-out`):
`zig build -Doptimize=ReleaseFast` exit 0 and `zig build -Doptimize=ReleaseSmall` exit 0.

Mutation pass over every line changed since the task base:

```text
### Mutation: 7 of 7 mutants killed (lines changed since `27239116b22b`)

3 did not compile and count for nothing; 16 s.

No mutant survived.
```

No claim was added to `tests/equivalent_mutants.jsonl`: every planted mutant is killed, and the two
guards in `image_row_bytes` whose deletion no input can show (`assert(row.dims[0] >= 1 …)` and
`assert(row.dims[2] >= 1 …)`) were not planted — the pairing assert two lines below,
`assert(@as(u64, row.bytes.len) == bytes);`, already refuses a zero dimension (0 against 24 bytes),
so that plant is equivalent. It is left unclaimed because nothing planted it.

## Concerns

- `assertion-density` is 2.0066079295154187 against a `>= 2` floor. `test` blocks and their
  `std.testing.expect*` calls do not move that metric: three runs in which I added nine expects
  inside `test` blocks all printed `2.002202643171806`, and the two `assert`s I then put in
  `probe_file` (a 5+-line function) moved it to the value above. So the writer's tests buy the gate
  nothing except the two asserts in `probe_file`; a future task that adds 5+-line functions without
  asserts spends the margin.
- `no-surviving-mutants` stayed near-vacuous for this code, as round 1's Notes said: every function
  of the writer carries the `/// Test helper:` doc comment and `fitness/mutate.sh:284` skips those
  bodies, so nothing was planted in `image_file`, `image_data_bytes`, `image_row_bytes`,
  `image_data_start`, `zero_row` or `tiny_mixer` this round either. The new pins are proven against
  the two hand plants pasted above, not against the gate.
- The forked-child probe is Linux-specific (`std.os.linux.fork`, `waitpid`, `exit_group`) and prints
  the child's panic trace to the test binary's stderr — expected noise, `All 504 tests passed.` with
  it. On another OS the guard test would need a different mechanism; this runtime targets one machine.
- Four fixture literals now pin the writer's exact output (offsets `0, 32, 96`, section 148 bytes,
  image 500 bytes, array 16 bytes). They are measured this session, and any change to the writer's
  encoding has to move them together.
- Some `zig build test` runs print a bare `failed command: .../o/<hash>/test --seed=0x... --listen=-`
  line and still exit 0, with no test error above it. That is not this round's: three runs of the
  *task base* (`git archive 27239116b22b` into `$TMPDIR/basetree`, shared cache dir) printed
  `base run1 exit=0 failedcmd=1`, `base run2 exit=0 failedcmd=0`, `base run3 exit=0 failedcmd=0`. My
  tree's runs behave the same way, and every `zig build test` here exited 0.
- The two moved asserts round 1's Notes call unfireable (`zero_row`'s
  `assert(@as(u64, row.bytes.len) > 0)` and `image_data_bytes`'s
  `assert(used >= @as(u64, tensors.len) * image_f32_bytes)`) are still in place and still unfired.
  Round 1's evaluation listed neither above; deleting them costs 2 of the density margin, so I left
  them alone.
