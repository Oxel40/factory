VERDICT: APPROVE

The change is what the task and plan ask: a third framing golden (`ple_rows.bin`, 2 440 bytes)
written by a generator that ports Strata's host-side PLE loop, a test file that re-derives every
row from the metadata the file itself carries, and a README section that cites the reference and
records every parameter. All three acceptance items are verified by me, not reported.

## What I measured (this session)

1. **Byte-for-byte reproduction (acceptance 1).** Copied `tests/` to `$TMPDIR/.../gentree` and ran
   `bash tests/golden/gen/run.sh --out "$PWD/out"` there (28 s once the ggml objects were cached in
   `$TMPDIR/golden-gen`; never in the worktree). `diff -rq out/ops tests/golden/ops` and
   `diff -rq out/quant tests/golden/quant`: both empty, exit 0. The committed `.bin` and the 48 720-byte
   README are what the committed generator writes.
2. **A third transcription of the reference.** I transcribed the rule from
   `qwen4exp.cpp:1102-1121` in Python and re-derived all 288 rows of the committed `.bin`:
   **0 mismatches**. The twelve `meta_checksum` / `token_checksums` / `row_checksums` literals in the
   test equal FNV-1a of the byte ranges the reader slices; the README's four case rows
   (`11864469`, `9663979`, `176514610`, `170054832`) equal `rows[0]` and `rows[8]` of each case;
   `sum(wc -c)` of the ten `.bin` files is 2 839 684, the number in the README sentence and in
   `ops_table.total_sentence`; `widest` per case is 18 017 082 / 19 274 935 / 19 906 176, so the
   `widest < head_vocab_sizes[0]` assert (20 000 003) is a real data claim (0.90–0.996 of the
   modulus), not a range that holds for want of reach.
3. **Citations, re-grepped at Strata `c77572806996349b49995e4f98d41b5294d36a21`** (repo HEAD, so the
   plan's drift is genuinely fixed): `ggml_get_rows` at 1199, `set_input` 1066 with its `}` at 1127,
   `get_prev_tokens` at 1096, the scalars at 85/86/88, `ple_n_heads` at 95, `require_arr_len` at
   104-106, the uint64 head locals at 110-114 and the range check at 115-121,
   `llama-hparams.h:320` uint64 / `:322-323` uint32, `get_prev_tokens` body at
   `llama-kv-cache.cpp:1836-1887`. Every one of Deviations 5-8 is real.
4. **Plants — one bash call each, in copies of `src tests build.zig build.zig.zon` under `$TMPDIR`
   with their own `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`.** Baseline 216/216 exit 0.
   - C generator, cut poisoning removed (`ple_rows.c:182` ternary): regenerated `.bin` differs at
     byte 1389 → `zig build test` exits 1, **213/216, 3 `ple_rows_test` tests crash** (metadata,
     row-equality and the after-EOS test).
   - README only (`248320` → `248321`, `.bin` untouched): **227/228, 1 failed** — the `@embedFile`
     of the README is rebuilt from a warm cache, so the T-065 cache trap does not apply to these
     needles.
   - Zig port, `mixed = (mixed ^ w) *% m` (multiply-after-xor): **16/17, crashed**.
   - Zig reader, `token_count` / `head_count` header reads swapped: **10/17, 2 failed 5 crashed**.
   - Zig port, window-cut propagation removed at both sites: **16/17, crashed**.
   - Two plants that *correctly* pass: dropping `cut or` in `prev` alone (`:226`) and dropping the
     flag carry alone (`:227`). In both ports the cut rule is written twice — the `cut ? -1 :`
     ternary and the `window[back] = if (cut) eos` assignment — so a one-site edit is a no-op and
     removing both is caught. Not a gap; noted because it is where a future single-line edit is
     invisible.
5. **Mutation gate read, not just its number:** footer says `92 of 92 mutants killed … 11 did not
   compile and count for nothing; 121 s`, `mutants_equivalent 0`, and
   `tests/equivalent_mutants.jsonl` is not in the diff — so there is no equivalence claim to judge
   this round, and 81 real mutants died. Informative, not vacuous.
6. **Plan conformance.** Every §3 file is present and nothing else: `ple_rows.c` (new),
   `ple_rows.bin`, `ple_rows_test.zig`, `run.sh`, `ops_table.zig`, one `build.zig` entry,
   regenerated `README.md`; no `src/` line changed, as planned. `run.sh` is +2 prose lines only.
   All ten Deviations grepped against `plan.md` and all cite real lines (360-361, 255, 254/58, 272,
   266, 365, 392/663/807, 664/808, 396, 409/700, 1338-1358). Deviation 1 is the important one: the
   plan's §8 claim (`usize_count` unchanged at 6, "the metric counts `src/`") and its §7 JSON
   (`"usize_count": 6`) are both false — the gate is `no_increase` against previous `0` and the
   analyzer walks the test modules too, so Appendix B's `@as(usize, …)` sites would have failed the
   round. My own re-measure: `grep -c ple_rows tests/golden/gen/run.sh` = 6, `wc -l` = 299, test
   file 528, README 48 720, `build.zig` 108, `tests` 448 (439 + the 9 `test` blocks of the new
   file). No test asserts nothing: the refusal test covers each guard on both sides of its bound,
   the empty-before-limit pair, and two adjacent over-limit pairs (`4097/65` → tokens, `65/9` →
   heads), which is what killed the two `guard-swap` survivors.

## Nits (non-blocking)

- `tests/golden/ops_table.zig:115-117` — the rewritten comment is false: "the rest by name in
  `tests/golden/ops_test.zig`". `ops_test.zig` never calls `op_id_of` (grep: 0 hits); the other four
  kinds are asked by name in the test file of the op that owns them (`router_test.zig:24`,
  `conv1d_test.zig:22`, `gdn_step_test.zig:31`, `ple_rows_test.zig:33`). The base comment said
  exactly that; restore that wording and name the four files, within 100 columns.
- `tests/golden/ple_rows_test.zig:398` — "head 15 is the last head of the last token" is wrong for
  the index it describes: `head_count - 1` = 15 is head 15 of **token 0** (309 928 373); the last
  token's head 15 is index 47 (303 365 432). The assert below compares index 15 with index
  `2*head_count - 1` = 31, i.e. token 1's head 15. Say "head 15 of the first token, compared with
  head 15 of the second".
- Off-by-one citation ranges, same family the round already fixed at `:1120-1121`: the window rule
  is at `qwen4exp.cpp:1099-1109` (1109 is `ctx[s] = cut ? eos : t;`), not `:1099-1108`
  (`ple_rows.c:13`, `:175`, `:331` → the regenerated README at `ops/README.md:650`, and
  `ple_rows_test.zig:213`); and the mixing/reduction is `:1112-1121` (`for (n = 2…)` through the
  cast), not `:1110-1122` ("verbatim", `ple_rows.c:194`) — 1110 is the window loop's `}`. Fix the
  `.c`, then regenerate; the test's needles must move with it.

## Notes

- Plan-side errors, no tree action: §3 predicts `ple_rows.c` at 412 lines (it is 416 after the
  prose fixes of Deviations 5-9, undisclosed but harmless); §8's `usize_count` prose and §7's
  `"usize_count": 6` both disagree with the tree the round started from (previous 0).
- `assert(item.op_id == ple_op_id)` in the walk test restates `read_ple_case`'s own `UnknownPleOp`
  guard, but across two independent owners of the fact (the header bytes in the golden and
  `ops_table.op_id_of`), so I read it as the cross-check rather than a restatement; the analyzer's
  `no-vacuous-asserts` also passed it.
- The cut rule being expressed twice in both ports means the two single-site plants above cannot
  fail any test. I confirmed the pair-removal *does* fail (C: 3 tests; Zig: 1 test), so the property
  is pinned.
