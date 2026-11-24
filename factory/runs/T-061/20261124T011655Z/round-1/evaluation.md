VERDICT: APPROVE

Measured in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` (never in the read-only
worktree), one `zig build fuzz` per bash call, one scratch copy and one `ZIG_LOCAL_CACHE_DIR` reused.
Control: the unmutated copy exits 0 (112 tests in the fuzz binary); plants 1, 3 and 5 below show the
copy can fail.

## Plan conformance

- The four appendices are byte-identical to the plan: I extracted each fence from `plan.md` and diffed
  it against the file — Appendix A against lines 1..9, B against 27..32, C against 43, and Appendix D
  (1132 lines) against 420..1551: all four `diff`s empty. The base body 26..411 is otherwise
  untouched apart from the one inserted import.
- Scope: `git diff --numstat fd0d051d -- src tests bench build.zig build.zig.zon` is
  `1202 8 src/gguf/fuzz.zig` and nothing else. `build.zig` unchanged; no `tests/` change; only
  `src/gguf/` touched, as the task requires.
- Acceptance: `fuzz_tests` 5 -> 6 (I ran the test binary: "6 fuzz tests found"), and the task's
  mutation check passes — deleting `try compare_u64(&counts.offsets, item.offsets[index], got.offset);`
  (`src/gguf/fuzz.zig:1086`) makes `zig build fuzz` exit 1 with
  `'gguf.fuzz.test.fuzz the GGUF writer through the parser' failed:` / `offsets: never compared`,
  exactly as plan §6 step 9 predicted.
- The one addition beyond the plan is Deviation 1, `test "the widest shapes cost the bytes their
  bounds price"` (`src/gguf/fuzz.zig:1552-1605`, 54 lines). I checked it and kept it: the round's
  mutation pass planted 9 mutants on the section's bound constants (6 checked, 3 invalid), and a
  ±1 of a bound is invisible to the sweep's accept/refuse outcomes. I re-planted one myself —
  `entries_max = 16 -> 17` — and the new test fails with `expected 3360, found 3584`, and one of the
  three "did not compile" claims, `array_count_max = 4 -> 5`, really does stop the build
  (`reached unreachable code` in the `comptime` block). The three literals' arithmetic is right
  against the tree (header 24, `entry_bytes_widest` 208, `info_bytes_widest` 80, one widest tensor
  1680 = 4 x 210 x 2, data starts 3360/3232/2432). Not scope creep: it is inside the one in-scope
  file and it is what makes `no-surviving-mutants` mean something this round.

## Deviations audited (all four, grepped in `plan.md` and the tree)

1. Extra test — real deviation from plan.md:276 ("One new `test` declaration"); justified, kept.
2. plan.md:278 says `corpus = &.{"a", "", shape_corpus.bytes}` and plan.md:286 says
   "14 pinned entries"; Appendix D (which plan.md:450 orders pasted verbatim) passes one entry
   (`src/gguf/fuzz.zig:1493`). The plan contradicts itself; the implementer followed the appendix and
   said so. Nothing is lost: the 73-row sweep, run before any input, is what moves every counter, and
   the implementer's dump shows it (`SWEEP built=73, empty_files=1` before any corpus input).
3. plan.md:17's `build.zig:156-176` is the router/conv1d golden block — the fuzz step is at
   `build.zig:27-40`; plan.md:18/255's `src/gguf.zig:44` is wrong (`_ = @import("gguf/fuzz.zig")` is
   at `src/gguf.zig:21`); plan.md:30's "two `catch unreachable` sites" do not exist
   (`grep -c 'catch unreachable' src/gguf/builder.zig` -> 0). All three implementer claims are true;
   no file cited was edited.
4. `for (tensor_types)` vs `inline for (std.enums.values(...))` (`src/gguf/fuzz.zig:1517`) — same
   13 counters, fine.

## Correctness and hand plants

Read the harness itself: `draw_shape`'s remainders keep every drawn field inside its bound (no
multiply to overflow); `element_length`'s six-bit fields and `@min` clamp match the `comptime`
element check; `place_tensors` cannot leave `total > data_bytes_max` because it restarts at 0, so
`compare_data`'s `offsets[i] + sizes[i] <= total` holds and `tensor_data` never sees an out-of-range
extent; `finish` pads the data start exactly as the round trip expects (`written.len - total`);
`add_tensor`'s `metadata_written == metadata_count` assert is unreachable because `write_file` stops
at the first `BufferFull`, so no refusal can be turned into an assertion — the task's "never an
assertion" clause holds.

Five hand plants (the tool cannot reach these lines: every changed line except the bound constants is
inside a test block, a `comptime` block or a `/// Test helper:` body):

1. delete the tensor-offset comparison — **killed**, and it is the acceptance item.
2. `compare_u64`'s `expectEqual(expected, actual)` -> `expectEqual(expected, expected)` —
   **survived**: `zig build fuzz` exit 0, 112/112. Nit 2.
3. `item.offsets[index]` -> `item.offsets[0]` in that same comparison (a swapped field, which the
   operators do not plant) — **killed** (`expected 0, found 32`, both new tests).
4. delete the byte-for-byte comparison of the data section, leaving `counts.data_bytes += 1` and the
   length comparison — **survived**: exit 0, 112/112. Nit 1.
5. product code, `src/gguf/tensor_info.zig:101` `offset % alignment` -> `offset % 32` — **killed**,
   and `gguf.fuzz.test.fuzz the GGUF writer through the parser` is among the failing tests: the
   harness does catch a parser that refuses a file this area wrote.

Mutation section of `round-1/fitness.md` is informative this round (9 generated, 6 planted, 6 killed,
3 invalid — not a `0 of 0` footer), but it only ever touched the bound constants: for the 1186 harness
lines it plants nothing at all, so the verdict above rests on the five plants, 3 killed and 2 listed
below.

TigerStyle: loops all bounded by a named limit, units stated on the constants and counters, no
allocation left unfreed (`defer gguf_file.deinit`), errors routed not swallowed (`run_shape` re-turns
anything that is not `error.BufferFull`), refusals and empty/zero-length/boundary cases in the sweep.
No restatement written to reach the density gate, and the extra test adds no assert of that kind.

## Nits (non-blocking)

- `src/gguf/fuzz.zig:1102-1103` — `counts.data_bytes += 1` sits outside the comparison, so this is the
  one round-trip comparison in the section whose comparison can be deleted with nothing failing: I
  replaced :1103 with `_ = byte; _ = at;` and `zig build fuzz` exited 0 with 112/112 tests passing (the
  same tree fails for plants 1, 3 and 5, so the copy is not at fault). Do it as one counted call
  instead, `try compare_u64(&counts.data_bytes, data_byte(item.offsets[index] +% at), byte);`, so the
  increment and the comparison cannot be pulled apart — which is what the `Counts` doc comment at
  `src/gguf/fuzz.zig:722` ("Every counter moves inside the same call as the comparison it belongs to")
  claims and today is false for this one field.
- `src/gguf/fuzz.zig:966-974` — nothing pins that the two comparison helpers compare anything:
  replacing `compare_u64`'s `expectEqual(expected, actual)` with `expectEqual(expected, expected)`
  (which neuters every numeric round-trip check in the 1132-line section, counters still moving) left
  `zig build fuzz` at exit 0, 112/112. Pin the helpers at one call site, e.g. at the top of
  `test "fuzz the GGUF writer through the parser"`, before `run_sweep()`:
  `try std.testing.expectError(error.TestExpectedEqual, compare_u64(&counts.built, 1, 2));` and the
  matching `expectError(error.TestExpectedEqualSlices, compare_bytes(&counts.built, "a", "b"));`.
- `src/gguf/fuzz.zig:1381,1386,1441` — the corpus entry's `.alignment = 256` never reaches a declared
  `general.alignment`: `draw_shape` (`src/gguf/fuzz.zig:629`) takes the declared arm only when the
  word's bit 0 is set, and 256 is even, so the replayed shape declares none. The comment at :1381
  ("six tensors, and an alignment entry") is false, and `alignment_keys`/`alignment_values`/
  `declared_alignments` are pinned only by the sweep, never by fixed bytes — the implementer's own
  dump shows it (`declared_alignments` stays 13 across the replay; `default_alignments` 60 -> 62).
  Either write a word that lands on the declared arm (17 -> `(17 >> 1) % 13 == 8` -> 256) or restate
  the comment as "no alignment entry: the 13 alignment rows of `sweep_shapes` are what reach it".
- `src/gguf/fuzz.zig:872` — the `assert(item.lengths[index][element] <= string_bytes_max)` loop runs
  before this entry's element lengths are written (they are written at :876-886), so it judges the
  previous entry's lengths and never the entry it documents; the last entry's lengths are never
  checked. Move the loop after the writes, or delete it and let `element_length`'s `@min` at :790
  carry the claim.

## Notes

- Two numbers in plan §4.1 are wrong about the tree and were not flagged by the implementer (nothing
  in the code depends on them, because both are derived in code): `alignment_shift_max` is stated as
  "std.math.log2_int(u64, gguf_file.alignment_max) = 5" with `alignment_max = 1048576`, while
  `src/gguf/file.zig:60` is `alignment_max: u32 = 4_096`, so the constant is 12 and the sweep draws
  13 alignments (which is what the report's `default_alignments=60 + declared_alignments=13 = 73`
  rows show); and the `widest_type` row cites "Q5_K 176 bytes/256 elements", while the section's own
  `widest_type` prices 210 (visible as 1680 = 4 x 210 x 2 in the added test's second literal).
- The implementer's "Files changed" line says Appendix C added `const gguf_file = @import("file.zig")`;
  the diff adds `const gguf_tensor_type = @import("tensor_type.zig")` (plan Appendix C) and `gguf_file`
  was already imported at the base. Report-only error; the tree matches the plan.
- `tests` is 333 rather than the plan's predicted 332 solely because of Deviation 1.
- The plan's §8 expectation that the mutation pass would report "not applicable" for this all-test
  diff did not hold: the tool plants on container-scope constants outside test blocks, so 9 mutants
  landed on the fuzz section's bounds. A future all-test task that adds bound constants should expect
  `limit` mutants on them and say in §Tests which literal or row pins each.
