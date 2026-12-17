VERDICT: APPROVE

## What I checked, and what it measured

**Scope.** `git diff --numstat 2a098a0869db049df3c614da1eaa87ee83843d33 -- src tests bench build.zig build.zig.zon`
prints `426 82 src/model/attention.zig` and nothing else: one file, as plan §3 says (`tests/` untouched,
no new area, no `.zig` added). Test blocks in the file: `grep -c '^test '` 12 at the base, 16 now — the
four new blocks are §7 items 16–19.

**Plan conformance.** I compared the shipped product code line by line against the plan §4 fences
(plan.md:46–116): `cache_positions_max`, the two new `Error` members, the four-guard order in
`from_slice` (`NoMemory`, `rows == 0`, `rows > cache_positions_max`, length), the four asserts that
"stay", `cache_token`'s `const at: u64 = (head * cache.rows + position) * width;` and its reworded
`assert(cache.rows >= 1 and position < cache.rows);`, the three guards in `step` in the order
mask → capacity → order, and every slice expression in the per-KV-head loop. All ship as written. The
one real difference is `cache_token`'s extra `positions: [4]i32` parameter (Deviation 6, and plan.md:75
does omit it). Nothing in the diff is outside the plan: no new function, no new file, no test helper
beyond `one_token`.

**Acceptance item 3 measured by me, both halves.** In copies under `$TMPDIR` (never the worktree):
base `2a098a0` built to `app-pre`, HEAD built to `app`. Both `forward --check
/home/erik/.local/share/factory/reference/m3 --json` ran to exit 0, 214 lines each,
`diff` empty, both `sha256 d012c97036915f05a725676446d2d658ff70743ceb677022985f33a877e87b09`
(2m28.6s and 2m29.6s). The two binaries differ in bytes, so this is a measurement, not a cache artifact.

**`cache_positions_max = 2051` is not a recalled number.** Strata's
`engine/include/strata/kernels/qsa.hpp:137` `qsa_selection_width(n_kv, s)` returns
`min(n_kv, s.idx_top_k + s.idx_block - 1)`, and its own comment says the source bound is 2,051 and
"Below the bound the selection is the IDENTITY"; `inspect.expected.json` holds `indexer_top_k = 2048`,
so `2048 + 4 - 1 = 2051` is the right capacity ceiling, and the doc comment's claim holds.

**Mutation gate was not vacuous, and I did not rely on it.** `round-1/fitness.json` records 46
generated / 44 planted / 44 killed / 2 invalid / 21 lines skipped under the `test-helper` rule — a real
pass, not T-051's "0 compiled". The 21 skipped lines are in `one_token`/`two_steps`, so I planted there
myself, plus what no operator reaches (call arguments, guard order, statement deletion, the test-body
oracle). In a copy of `src tests build.zig build.zig.zon` with its own `ZIG_*_CACHE_DIR`, **25 hand
plants: 24 killed, 1 plant did not compile** (`k_at` with `visible` instead of `head_block`: the
constant becomes unused, so the build fails before any test runs — an invalid mutant, not a survivor).
Killed, with the first test that fails:

- `cache.written += 1;` deleted (control) → *a full cache, a mask of the wrong length and a short buffer refuse the token*.
- `q_at = head * s.head_elements` (drop `group`) → *four query heads and two KV heads…*; `group = s.kv_heads / s.query_heads` → same test.
- `k_at = (cache.rows - head - 1) * head_block` → *two tokens fill a two-head cache, one row per head*.
- `head_block = s.head_elements` (no `cache.rows`) → *a position past zero turns the query and the key the cache holds*. **Only** the position-1 oracle added over §7 kills this; the old fixtures are 1–2 rows, where the block and one row coincide.
- `rows_visible = position` → *a token at each of four positions attends the rows written so far*; `visible = head_block` → panic in the op; `mask[0..cache.rows]` → *a position past zero…*; mask and scores both whole-capacity → killed.
- `at = (head + position) * width` in `cache_token` → *two tokens fill a two-head cache…*; `@intCast(position + 1)` into both rope calls → *one token through one query head and one KV head*.
- argument swaps the operators do not plant: `q`↔`gate`, `k`↔`v`, `out`↔`q`, `gate` slice at offset 0 → all killed.
- guard chains: `step`'s capacity/order guards swapped, `from_slice`'s capacity guard moved after the length check, `rows >= cache_positions_max`, the order guard deleted, the capacity guard in `step` deleted → each killed by the refusal test it belongs to (deleted capacity guard aborts on the `cache_token` assert).
- skipped helper lines and a test body: `one_token`'s filler mask `<=`→`<`, its final mask `==`→`<=`, `two_steps`' first position `0`→`1`, and test 17's hand oracle reading one row instead of `position + 1` → all killed. The last one is the proof that the acceptance walk (item 1) asserts real numbers rather than restating the product.

**Test adequacy.** The new blocks assert behaviour, not shape: test 17 walks positions 0–3 and
compares `b.attn` with a hand-built `ops.attention` over rows `0..p` whose keys come from a hand
project→norm→mRoPE, pins row `p` of both `cache.keys` and `cache.values` to those hand rows, pins
`written == p+1`, and pins the answers differing. The refusals pin both sides of three guards and the
guard *order* (position 2 with an all-`-inf` 2-value mask → `MaskLengthMismatch`; position 2 with
nothing written → `CacheFull`, capacity ahead of order; position 1 unwritten → `PositionOutOfOrder`;
rewind → `PositionOutOfOrder`; each refusal leaves `written` unchanged). The capacity test accepts 2050
and 2051 and refuses 2052 with a buffer sized for 2051 rows, which is what pins the capacity guard
ahead of the length guard (my plant confirms it fails when the guards swap).

**Deviations from the plan — all six grepped, not skimmed.** Deviations 1, 2, 3, 6 check out, and §7's
items 16–19 already carry "Revised during the build" notes matching them; plan.md:75 really does omit
`positions`. Two are wrong as descriptions of the plan and belong on the record:

- **Deviation 5 cites a section plan.md does not have.** `grep -n "^#\{2,4\} " plan.md` lists §§1–9 only;
  there is no "§4.C.2 sweep table". The string it justifies ("one row per head") *is* dictated by the
  plan, at plan.md:176, so the edit is in scope and the citation is a fiction.
- **Deviation 4 misquotes the plan.** The plan §4 comment reads "…is past `cache_positions_max`: M7's
  indexer selects a subset **above it**…" (plan.md:55–56), not "past it". The shipped "there" is
  equivalent; the deviation is cosmetic and its stated reason quotes a phrase from the comparison clause.

Neither changes a line of product code, so neither is a REVISE item.

## Nits (non-blocking)

- `src/model/attention.zig:72-73` — the `PositionOutOfOrder` doc gives a reason that is false for one of
  the two inputs the tests pin: "a row inside the range this token attends would hold nothing any token
  wrote". It holds for the hole (`:1474`, position 1 with nothing written) but not for the rewind
  (`:1541`: position 0 after rows 0 and 1 are written, `written == 2` asserted at `:1540`) — there every
  attended row *is* written, and the step is refused anyway. A reader who takes the doc as an exact
  characterization will think a rewind is legal. Reword to what both cases share, e.g. "the position is
  not the next row the cache offers: a step there either attends a row nothing wrote or writes a row
  twice." (The sentence is carried from plan.md's §4 fence, so the follow-up plan should own the
  rewording rather than treat it as implementer drift.)

## Notes

- The `PositionOutOfOrder` and `CapacityBeyondSelection` docs, and the whole per-head walk, are the
  plan's text; I judged them against Strata's kernel bound rather than against the plan alone.
- `cache_token`'s closing clause ("One rope call per head, because a head's cache row is contiguous
  while `k`'s heads are strided by the cache's own row count", `src/model/attention.zig:359-360`) is
  base text that the diff re-wrapped. Read plainly it names the wrong operand — `b.k`'s heads are
  contiguous (`b.k[head * width .. (head + 1) * width]`); it is the cache rows that are `cache.rows *
  width` apart. Under the charitable reading ("`k`'s heads *in the cache*") it is true, so it is not a
  nit; the next person who touches that comment should name the cache, not `k`.
- `step`'s new compound `assert(rows_visible <= cache.rows and visible <= cache.keys.len)` restates the
  `position >= cache.rows` guard one line above (given `rows_visible = position + 1`) plus a
  `kv_heads >= 1` fact `from_slice` already asserts. It matches the plan §4 fence and the file's
  existing style, so I am not filing it; note only that `assert_density` is at 2.005, so deleting an
  assert to clean this up has almost no headroom.
- `Cache`'s `from_slice` doc still says unwritten rows are "one the caller's mask hides"
  (`src/model/attention.zig:235-236`); after this change the mixer reads no unwritten row at all, so that
  clause is now belt-and-braces rather than the reason nothing is zeroed. True, so not filed.
- `Cache.scores`'s comment ("the attention's weights of the last query head") still holds: after the
  per-KV-head loop, `scores[0..rows_visible]` holds the last query head of the last KV head, which is
  the last query head overall; slots past `rows_visible` keep an earlier step's values.
- No caller of `step`/`Cache` exists outside this file's tests (`grep -rn "model/attention.zig|model_attention" src/`
  → only `src/model.zig:7 _ = @import(...)`), so the module is anchored for compilation but still
  unreached by `main`. That is the plan's intent ("M6 grows it"), and it is why the forward bytes could
  not move — which I measured anyway rather than argued.
- Fitness numbers I re-read rather than trusted: `tests 812` (808 at base, +4 blocks), `fn_lines_max 69`
  with `step` at 66 lines by `awk '/^pub fn step\(/,/^}/'`, and the capacity fixtures' `18459`/`18450`
  literals reproduce as `2*2051*4+2051` and `2*2050*4+2050`.
