VERDICT: APPROVE

IQ3_XXS decodes through the checked tables exactly as `dequantize_row_iq3_xxs` does, the five
tables are compared entry for entry with ggml's own arrays, and every plan step landed. All
evidence below is from runs in this session, in a scratch copy at `$TMPDIR` (the worktree itself
was not written).

## 1. Plan conformance

Every §3 file is present in the diff and nothing else changed; §6 steps 1–10 are all done, and
the six §7 test changes to `dequantize.zig` (97/99 pair, refusal list to 2, empty-row list to 11
with `.iq3_s` refused, dispatch arm's five values) are there. The eight §7 `iq3_xxs` tests and the
two §5.3 table tests are verbatim in intent, with the §7 expected bit patterns as written.

The five deviations in the implementer report are all real and each is an improvement on the plan;
I checked each:

1. `iq3_xxs.zig:349` — the plan's `assert(256 == block_elements)` is a constant compared with its
   own definition; `assert(at[2] == block_elements)` is a fixture claim. Correct call.
2. Citations. Verified against `/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src`:
   `dequantize_row_iq3_xxs` at `ggml-quants.c:2575`, `db = d * (0.5f + (aux32 >> 28)) * 0.5f` at
   2589, `& 127` at 2591, the `y[j+0]`/`y[j+4]` pair at 2595–2596 (so the `sign_of` doc comment's
   "`j` … 0..3 … 4..7" is ggml's own `j`), `to_float` at `ggml.c:829`, and in `ggml-common.h`
   `QK_K`:89, `typedef struct` of `block_iq3_xxs`:407 (closing `} block_iq3_xxs;` at 410),
   `kmask_iq2xs`:509, `ksigns_iq2xs`:513, `iq2s_grid`:758, `iq3xxs_grid`:1017, `iq3s_grid`:1052.
   The implementer's numbers are right and the plan's were wrong.
3. `run.sh` numstat 3/3: the plan predicted 4/2; only comment rewrapping plus `mkdir -p`.
4. Test counts: the plan's "180 in the main step" is its own arithmetic error (170 there, 9
   framing, 6 golden; 185 declarations). Not an implementation defect.
5. §5.4's pasted `ksigns[126..128]=[254,255]` is wrong in the plan; the generated file ends
   `… 252, 125, 126, 255` and the Zig body matches (verified by `t4` below).
6. The two rewritten comments are now true — and `t1`/`t4` below prove the new claim precisely:
   flipping `iq3xxs_grid[99]` or `ksigns_iq2xs[40]` does fail the walk, while flipping
   `iq3s_grid[300]` or `iq2s_grid[500]` does not, which is exactly "walk only part of these arrays,
   and none of them reads `iq3s_grid` or `iq2s_grid` yet".

## 2. Correctness

Traced one group by hand against ggml: block 0 `d` = `readInt(u16, blocks[0..2], .little)`;
`indices_at = 2`, `aux_at = 66`; group `g` reads `aux32` at `66 + 4g` and index bytes at
`2 + 8g .. 2 + 8g + 8`, matching `qs + QK_K/4` and `qs += 8`. In `decode_group`, pair `l` takes
`ksigns_iq2xs[(aux32 >> 7l) & 127]`, `indices[2l]`/`indices[2l+1]`, writes
`values[l*8 + j]` from the low entry's byte `j` with mask bit `j` and
`values[l*8 + 4 + j]` from the high entry with mask bit `j + 4` (`iq3_xxs.zig:88-96`) — the
`y[j+0]`/`y[j+4]` pair exactly, and 4 pairs × 4 bytes × 2 = 32 slots, so every element of the
group is written once and `g*32 + 0..31` tiles the block. Scale is built once per group as
`d * (0.5 + field) * 0.5`, left-associated, no `@mulAdd`; the golden sample of 8 192 real model
elements matches ggml bit for bit, which is the strongest evidence the float order is right.
`out.len == 0` dequantizes to nothing without touching the empty slice (`@divExact(0, 256) = 0`).
`first_difference` asserts the file length before reading, so no partial last read; the `@intCast`
to `u32` is unreachable for a 1024-entry grid.

Acceptance, checked independently: (a) the walk over `iq3_xxs.bin` passes; (b) the table test fails
on a single changed entry in each of the five tables (§4 below); (c) I re-ran
`tests/golden/gen/run.sh` in a scratch copy: exit 0, and `md5sum` over every file under
`tests/golden/quant/` (13 samples, README, 5 tables) diffed against the committed bytes printed
nothing — the ten pre-existing samples are unchanged byte for byte.

## 3. Anchoring

`iq3_xxs.zig` is referenced from `src/main.zig:545`, and its tests ran (they fail under my
mutants); `dequantize.zig:57` calls the row function in product code, so the port is compiled into
the binary, not only into a test module. Nothing in this change is uncompiled.

## 4. Mutants

The tool's pass stands (from this round's `fitness.md`/`fitness.json`): 24 generated, 23 planted
in the changed `src/` lines, 23 killed, 1 invalid, 0 survivors, 70 s.

Hand-planted in this session for what those operators cannot plant (endianness, index/stride
arithmetic, float grouping, table data). 16 planted: 15 killed, 1 invalid (`m4`, which failed to
compile as an unused local and proves nothing on its own — `m4b` is its valid replacement), 0
survived. Two unmutated control copies stayed green, so the runs are not accidentally failing.

| mutant | file:line | killed by |
| --- | --- | --- |
| `d` read `.big` | iq3_xxs.zig:112 | walk, dispatch |
| `aux32` read `.big` | iq3_xxs.zig:120 | walk, dispatch |
| `kmask_iq2xs[bit & 3]` | iq3_xxs.zig:71 | walk, dispatch |
| `grid_high` = `grid_low` | iq3_xxs.zig:85 | walk, "grid index selects four values" |
| `indices[2*pair+1]` for `grid_low` | iq3_xxs.zig:84 | walk, "grid index selects four values" |
| block stride `index_bytes` (96) | iq3_xxs.zig:110 | walk, "two IQ3_XXS blocks in a row" |
| scale `(d * 0.5 + field) * 0.5` | iq3_xxs.zig:122 | walk, "the group scale is the top 4 bits" |
| `aux32 >> (scale_shift - 1)` | iq3_xxs.zig:121 | walk, "the group scale is the top 4 bits" |
| sign field step `4 * pair` | iq3_xxs.zig:82 | walk, "the third sign field … 16 elements in" |
| table compare read `.big` | iq_tables.zig:413 | both table tests |
| table walk stops one short | iq_tables.zig:412 | "one changed table entry … at both ends" |
| `iq3xxs_grid[99] ^= 1` | iq_tables.zig:84 | walk + both table tests |
| `iq3s_grid[300] ^= 1` | iq_tables.zig:96 | "every entry of every IQ lookup table" |
| `iq2s_grid[500] ^= 0x10` | iq_tables.zig:163 | "every entry of every IQ lookup table" |
| `ksigns_iq2xs[40] ^= 1` | iq_tables.zig:31 | walk + both table tests |
| (invalid) second write uses `low` | iq3_xxs.zig:96 | did not compile |

No equivalent mutants among them: every one changes a value some input distinguishes.

## 5. Metric gaming

`assert(at.len == made.len)`, `assert(aux_values.len == made.len)` tie two parallel fixture
tables — meaningful. The other `comptime` asserts in the tests are fixture-shape claims naming a
byte or element position (`assert(97 == block_bytes - 1)`, `assert(2 + index_bytes - 1 ==
block_bytes - 33)`, `assert(tables.ksigns_iq2xs[1] == 129)`), each pinning why the fixture reaches
the element it says. Nothing restates an assignment or a guard from a few lines above. Functions
are not split to dodge the length limit: `sign_of` is the 3-line sign lookup the plan names and is
under `density_lines_min`, `decode_group` mirrors `iq4.zig:decode_subblock`. No allocation, no
recursion, every loop bounded by a named constant.

## Nits (non-blocking)

- `src/quant/iq_tables.zig:439-442` — `test { _ = &first_difference; _ = &iq2s_grid; }` is a dead
  declaration: the file is already reachable from product code (`iq3_xxs.zig:31` imports it, and
  the tables are read at `iq3_xxs.zig:71,84,85`), so the anchor pins nothing, and it counts as one
  of the 185 `tests` (`tests-never-shrink`'s new floor) while asserting nothing. Verified in
  scratch: deleting those four lines leaves `zig build test` exit 0, and moving the two
  `_ = &…;` lines into the existing `comptime` block at `:417` also leaves it exit 0. Do the move
  (the lesson's rule is that an anchor is not a test), or delete them; leave
  `src/main.zig:546` alone, that import is AGENTS.md's house rule for a new file.

## Notes

- `assert(iq3xxs_grid.len + iq3s_grid.len + iq2s_grid.len == 1792)`
  (`iq_tables.zig:426`) is arithmetically implied by the three length asserts three lines above;
  its value is that it ties the header comment's "1792 grid entries" to code, and the
  `no-vacuous-asserts` gate does not flag it. Kept.
- `iq_tables.zig:430`'s "a body that stopped early or dropped its last entry fails here" fails in
  the loose sense: a short array literal is a type error at the declaration, before this block
  runs; the end-entry asserts catch a *wrong* last entry. True enough to leave.
- `values[second] = … sign_of(signs, @intCast(second - first + byte))` (`iq3_xxs.zig:96`) computes
  `byte + grid_bytes` indirectly; correct, and the `// the pair owns 8 elements` comment above
  makes it readable.
- `assert(table_count == 5)` in `tests/golden/gen/dequant.c` restates a macro, and C would
  zero-fill rather than reject a short `tables[]` initializer list, so it catches nothing — but it
  mirrors the file's existing `assert(format_count == 13)`, sits in the unmeasured generator, and
  came from the plan.
- `first_difference` is product code that only a test calls. The plan's reason (a test module
  outside `src/` cannot `@import` a path under `src/`) holds for the tables; the comparison loop
  itself could live in `tests/golden/dequantize_test.zig` instead, which would drop five
  re-exports to three.
