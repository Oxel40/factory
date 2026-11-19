VERDICT: APPROVE

I read the code and re-ran the mutation pass myself in `$TMPDIR/T008r2` (a copy of this tree,
`zig test src/gguf/model_files.zig`, 83 tests: 83/83 pass unmutated). 34 mutants planted this
round, 32 killed. The two survivors are accounted for, one in each camp:

- `for (0..shard_digits - 1)` in `write_shard_digits` — equivalent, not a gap: the fifth digit is
  a pad zero for every `index <= shard_count_max == 8`, and the field it does not rewrite already
  holds `00001` from the `@memcpy`. Same mutant round 1 called equivalent.
- `write_data(&second_data, 1)` (equal salts) — survives, and now *documents* that it may: the
  comment at `src/gguf/model_files.zig:249-251` says the salts are defence in depth and that the
  pointer assertions pin the shard. That is what round 1's nit asked for.

## Round 1's feedback: all four items addressed, verified by mutation

1. `src/gguf/model_files.zig:443-451` — the capacity-guard ordering now runs once per index guard
   (`for ([_]u16{ 0, 3 })`, 4-byte buffer, well-formed 25-byte name, `tiny[0] == 0xa5`). Mutant
   moving `if (index > count)` below the capacity guard: **KILLED** (`FAIL (TestUnexpectedError)`),
   which is exactly the round-1 survivor.
2. `:245`, `:247` — the two restatement asserts are now `assert(first_data_bytes == 486)` and
   `assert(second_data_bytes == 130)`. They bite: `first_shared_offset 384 → 352` **KILLED** at
   comptime, `second_shared_bytes 34 → 33` **KILLED**, `second_shared_offset 96 → 64` **KILLED**
   (by the neighbouring `embd_bytes < second_shared_offset`, so the non-overlap reason the nits
   asked to be written down is itself asserted, not just commented).
3. `:212` — the byte map's `// 98` is now `// 130`, and the pins in item 2 keep the map honest.
4. `:452-459` — `count == 0` is tested (`shard_path(&zero, "model-00001-of-00002.gguf", 1, 0)` →
   `InvalidShardIndex`, buffer untouched). Mutant `index > count and count != 0`: **KILLED**.

Nits taken as well: the `find_tensor` doc hole now reads "a programmer error rather than an
operating one" (`:170-172`); the reversed "shard 1's parsed file … not registered" sentence is
corrected (`:630`); the 96-not-64 reason is in the code comment with the true reason (`:208-212`).

## Plan conformance

Complete, and nothing beyond it: the diff against `7022b53` touches only `src/gguf/model_files.zig`
(+644) and `src/main.zig` (the one `@import` test block). All §6 steps done; the eleven test
declarations are the plan's seven `shard_path` and three `find_tensor` tests plus the import. No
file I/O, no `MemoryMap`, no `ModelFiles.open`/`deinit`, no `shard_paths` iterator, no
`shard_count_max` validation beyond the entry assert, no TODO markers, no `build.zig`/docs/BACKLOG
touch. Round 2 changed test/fixture/comment lines only — `shard_path`, `write_shard_digits`,
`find_tensor`, `ModelFiles`, `Tensor` and the constants are byte-identical to the round-1 code that
already survived 27 mutants. The eight deviations are documented and each is a repair; round 2
added none.

## Correctness (traced, not inferred)

Fixture arithmetic checked by hand: infos 24+48+(50+40+45) = 207 → `% 32 == 15` → `data_start` 224;
184 → `% 32 == 24` → 192; `first_data_bytes` 384+102 = 486, `second_data_bytes` 96+34 = 130; type
sizes 2×144 = 288, 2×34 = 68, 3×34 = 102, 4×18 = 72, 1×34 = 34. Buffers 725/346 hold
`data_start + data`. In `shard_path`, every suffix slice fits exactly in the 20-byte suffix,
`suffix_start` cannot underflow past the guard, `digits_start + 4 <= first.len - 15`, and the three
postcondition asserts are only reached for `count > 1` where `path.len >= 20`, so
`path[path.len - 1]` is safe. `index` is bounded by `count <= shard_count_max == 8` before the
rewrite, so `write_shard_digits`' preconditions hold and five digits suffice.

`find_tensor`'s `catch unreachable` is sound, and I confirmed the claim under it rather than taking
it: `parse_tensor_info` refuses a non-aligned offset (`src/gguf/tensor_info.zig:99`,
`MisalignedTensor`), which is `tensor_data`'s precondition assert, and `check_data`
(`src/gguf/file.zig:151-165`) runs the same bounds `tensor_data` re-checks
(`src/gguf/file.zig:205-216`). So for a `File` from `parse` the error cannot occur, and `?Tensor`
is total.

Behavioural mutants killed include: each of the four guards deleted, ceiling `>` → `>=`, capacity
`<` → `<=`, suffix-length `<` → `<=`, `suffix_start` off by one, `index_field_offset 1 → 0`, each
name clause deleted (opening dash, `00001` field, `-of-`, digit loop, `.gguf`), writing `count`
instead of `index`, digits least-significant-first (with `_ = reverse`, so it dies behaviourally
and not merely as an unused local), `0..shard_count_max` instead of `0..shard_count`, first-shard
only, `orelse return null`, reversed shard iteration, and `data` taken from `files.files[0]`
(wrong shard).

## TigerStyle

No unbounded loop (`shard_digits`, `shard_count_max`, explicit test tables); `u16`/`u64`
throughout with `usize_count` still 0; no allocation in production code; the two helpers
(`write_shard_digits`, `write_data`) are pure leaves, not a split to dodge the length gate — the
longest function is `shard_path` at 40 lines. Every assert in the file can fire: I found no
tautology left (the two unfireable ones round 1 named are gone, and the plan's unfireable
`shard_count_max <= maxInt(u16)` was replaced with `>= 2` in round 1, which the fitness of the
comptime block still bounds from both sides). Invalid input is an error, never an assert, except
the two documented preconditions on `write_shard_digits` and `write_data` and the `ModelFiles`
invariant assert, all sanctioned by §9. Tests cover the negative space: malformed names, both index
bounds, `count` 0 and over the ceiling, every buffer length 0..25 against the exact fit, empty
model, unregistered slot, both shard orders, near-miss names.

## Nits (non-blocking)

- `src/gguf/model_files.zig:630-633`: the reflowed comment strands three words — "…but is **not**"
  / "registered, so a" / "search that ran past…". Reflow the sentence so no comment line ends on a
  connector; `zig fmt` will not do it.
- `src/gguf/model_files.zig:397`: `assert(count > shard_count_max)` inside the loop over
  `{ shard_count_max + 1, 9, 100, maxInt(u16) }` is a fixture-shape assert that can only fire if
  `shard_count_max` changes. Legitimate (it names the negative space of the table), but it is the
  weakest assert in the file; keep or drop as the retro prefers.
- For the record, strengthening round 1's acceptance of `catch unreachable`: its precondition is
  enforced upstream at `src/gguf/tensor_info.zig:99` as well as `check_data`, so T-018 can keep the
  `?Tensor` signature with confidence, or revisit it when it owns construction.
