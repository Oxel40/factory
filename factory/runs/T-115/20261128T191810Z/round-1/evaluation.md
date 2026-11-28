# Evaluation — T-115, round 1

VERDICT: APPROVE

Round 1 of 5. Base `4e659bf1c234fcf1aafa50b4057ac65cbd94a4d3`. Four files in scope:
`tests/golden/{compare,sample,ops_table,framing_test}.zig`. A comment-only sweep: citations
replaced, narration deleted, doc comments kept. All measurements below were taken by me in this
session, in a copy of `src tests build.zig build.zig.zon` under `$TMPDIR` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`.

## 1. Plan conformance — exact, with three audited deviations

I extracted each whole-file fence from `plan.md` (Appendices A–D) and diffed it against the file in
the tree. The tree is the fence verbatim except the three documented comment edits, and nothing else:

- Appendix A → `compare.zig`: 391 lines both, 1 changed line (`:5-6`, `concatenates matvec_bin`).
- Appendix B → `sample.zig`: 464 lines both, 1 changed line (`:231`, `Cases most files…`).
- Appendix C → `ops_table.zig`: 128 fence → 129 tree lines, the header sentence split in two.
- Appendix D → `framing_test.zig`: **identical to the fence**.

No step of §6 was skipped, and nothing outside the four files moved: `git diff --numstat` over `src
tests bench build.zig build.zig.zon` shows only those four (22+/439−). `tests/equivalent_mutants.jsonl`
untouched — the change adds no mutant claims, so there was nothing for me to judge there.

I audited **all three** deviations against `plan.md` (grep, not memory), and all three citations are
real:

- Deviation 1 cites §5's rule. `plan.md:160` reads "Everything else the sweep keeps is the base
  sentence with whole clauses removed, never reworded". The plan's own Appendix A fence *did*
  reword that base sentence into a plural ("concatenates them"), and `compare.zig:17` embeds three
  `.bin` files of which `ops_test.zig` concatenates only one (`ops_test.zig:32` and `:171` use only
  `matvec_bin` with `++`). The implementer's line restores the base fact; the plan's line was the
  falsehood. Accept.
- Deviation 2: base `sample.zig` said "Cases **most files** of this framing hold", the fence dropped
  `most`. True as the implementer wrote it: `grep -c 'op_cases:.*&[a-z_]*_case_bytes'` over
  `tests/golden/gen/` gives 7 files with 2 cases, 1 with 1 (`conv1d`), 1 with 3 (`dense_attn`).
- Deviation 3: I re-ran the implementer's grep myself. `@embedFile("ops/` appears in `compare.zig:15
  -17` (`rms_norm`, `matvec`, `swiglu`) and `hc_mix_test.zig:28` (`hc_mix`) — four of the ten rows
  embedded a second time — and `conv1d/dense_attn/gdn_step/hc_mix/mrope/ple_rows/router` each keep
  their own `const cases = [_]compare.Case` tables. So the fence's "the tests walk this table for
  everything" is false and the replacement is true. It costs one line: `ops_table.zig` is 129 lines /
  29 comment-only against §3's 128/28, and `loc` is 27 609 against §8's 27 608 (`size` is track-only;
  `comment_ratio` 0.336 unchanged). Honest, not a plan-fiction: the cited §3 line (`plan.md:52`),
  §6 step 6 (`plan.md:180`, "46, 104, 28 and 19 … 411 to 197") and §8 (`plan.md:193`, `loc` 27 608)
  all exist and are quoted correctly in the report.

## 2. Acceptance items — measured, all pass

- **Code identical to base.** For each file I stripped comment text (`s#//.*##`) and md5'd the
  nonblank remainder: base and tree are equal per file — `f972e914…`, `ff5a52b6…`, `069b9c44…`,
  `71de60cf…`. I first checked that no string literal in the four files contains `//`, so the strip
  cannot have hidden a literal edit; that also proves §9 byte-for-byte (every needle literal in the
  tables, and every `@embedFile("…")` string, is unchanged).
- **No line citation remains.** `perl -0777 -ne 's/"(?:\\.|[^"\\])*"/""/g; while(m{(?:tests|src|ops|
  ggml|bench)/\S*\.zig:\d+(?:-\d+)?}g){$n++} END{print $n+0,"\n"}'` gives `0` for all four files.
  `citations_bad` 0 and `line_citations` 122 in `round-1/fitness.json`. The one real citation
  (`framing_test.zig:278-280`, `ggml/src/ggml.c, ggml_rope_impl`) checks out against the reference:
  `grep -n 'ggml_rope_impl' …/ggml/src/ggml.c` → the definition begins at `4266`, and line `4285`
  (`assert(b->type == GGML_TYPE_I32)`) sits inside it, so "insists its second operand is an `i32`
  tensor" is the right function and the right fact. No "Ported from" was added — correct, these files
  port nothing, and §9 says not to.
- **Comment-only lines fall by more than half.** 411 → 198 (`compare` 98→46, `sample` 228→104,
  `ops_table` 54→29, `framing_test` 31→19); needed 411→≤205. And it is deletion, not relocation:
  lines carrying a comment fell 554 → 336, i.e. *more* than the comment-only fall, so trailing
  comments did not absorb the deleted ones (143 → 138 only). Comment **words** fell 8 054 → 4 542
  (44 %), so the line count is not a reflow artefact.
- **Doc comments on public declarations unchanged**: per file `pub` declarations and how many lack a
  `///`: compare 20/8 → 20/8, sample 32/0 → 32/0, ops_table 8/0 → 8/0, framing_test 0/0 → 0/0. No
  public declaration lost its doc comment; `pub_undocumented` 20 → 20.
- **Nothing deleted that a test needed**: the deleted `assert` count is 0 (`assert_density` 2.0924 →
  2.0924), no test declaration or test name changed, and no `.bin`, README or generator moved.

## 3. Comment truth (the thing a comment-only round can still get wrong)

I re-derived the quantitative claims in the kept comments: 16-byte header (u32+u32+u64) and the
`comptime` check on it; `q4_k_sample_bytes` 16+2 304+16 384 = 18 704 = `samples_q4_k.len / 2`
(`framing_test.zig:39` pins 37 408); the three sections ≤ 398 336+2 048+396 288 = **796 672**
(as at `sample.zig:352`); output section 396 288 and element bound 99 584 × 4 = 398 336, both as
`tests/golden/ops/README.md` records for `gdn_step`; "the 13 formats `from_u32` knows" matches
`src/gguf/tensor_type.zig:20-32` (13 fields) and the file count the `comptime` assert ties
`golden.len` to; `special_count = 7` matches the seven patterns listed; `matvec.bin` five cases,
`row_count` 16; `2_147_483_648` "over two billion"; 1.0→2.0 = `2*0x3F800000+1` = 2 130 706 433;
`0xFFFFFFFF` vs unwritten = 3 212 836 864; "the `>` of the worst scan is what names the first
element of a tie" matches `compare.zig:252`; the four callers of `cover_of` are exactly
`dense_attn/gdn_step/hc_mix/mrope_test.zig`; `ops_table`'s "`ops_gen` order" claim matches
`tests/golden/gen/run.sh:124` name-for-name against `spec`. FNV-1a 64 constants are the standard
ones. `tests/golden/compare.zig:49` "two cases that tile a 180-byte file and meet at byte 100"
matches the table it sits on. No false comment found; no `path:N`-style narration left.

## 4. Mutants and liveness

The mutation gate planted nothing (all 160 changed lines are comment lines) and all three
`mutation-tool-invalid` entries are its own parse failures on comment text
(`framing_test.zig:121`, `sample.zig:120,122`), so `mutants_planted 0 / 0 of 0 killed / limits_ok:
true` is structurally vacuous, as §6 step 8 predicted — I did not treat it as evidence. Evidence
instead: the per-file comment-stripped identity above (no behaviour *can* have changed), plus three
hand plants in `$TMPDIR`, each in a file the sweep touched, each confirmed to fail the suite:

1. `framing_test.zig:12` `f32_compared_pairs: u64 = 32_768` → `32_769` → exit 1, "27/29 steps
   succeeded (1 failed); 11/12 tests passed (1 failed)", `expected 32769, found 32768`.
2. `compare.zig:222` `bits ^ 0x7FFF_FFFF` → `bits ^ 0x7FFF_FFFE` (a mask mutant the operator set
   could not plant, since the line is unchanged) → exit 1, "234/267 tests passed (33 failed)".
3. `sample.zig` `Cases.next`: delete `self.rest = progress.rest;` (statement-delete in an
   advance-a-then-validate walk) → exit 1, "294/309 tests passed (4 failed, 11 crashed)".

3 planted, 3 killed. A cold-cache `zig build test` in the copy exits 0 and the warm re-run reports
"29/29 steps succeeded; 12/12 tests passed" with the 54 `golden output[…]` ulp reports, so the four
swept files are compiled and their tests run.

## 5. Metric gaming

No vacuous asserts added (no assert changed at all); the density is unchanged to four decimals. The
line-count fall is content deletion (word count §2). No function was split; `fn_lines_max` 65 → 65.
No test was added, renamed or weakened: the test declaration list per file is byte-identical to base.

## 6. Nits — none

Nothing left in these four files is false, dead, misleading about a boundary, or untested; the two
wording items I noted (below) are true sentences and cost a whole cycle each to change, so they are
recorded here, not queued.

## Nits (non-blocking)

- None

## Notes (for the retro; nothing queued)

- `zig build test` prints `failed command: …/test --cache-dir=… --listen=-` for **every** test
  binary that writes to stderr, and still exits 0 with "29/29 steps succeeded". I proved the
  mechanism by adding one `std.debug.print` to a passing test in a copy: exit stayed 0 and exactly
  one `failed command` line appeared. So the 11 such lines in a cold run are the harness's own ulp
  reports, not failures — and the exit code plus the "N/N tests passed" summary are the signal. Worth
  knowing before anyone cites a `zig build test` log as failure evidence (both the plan and the
  implementer report cite the ulp output; citing it is fine, reading those lines as failures is not).
- Two kept sentences are true but less informative than the base text that the plan's fences
  compressed: `sample.zig:225-227` now names only the rope, router and conv kinds for
  `aux_bytes_per_value` (base said explicitly that this is why *one* constant prices every kind's
  section, and `read_op_case` does use it for all six kinds), and `ops_table.zig:4-6` says "the tests
  read the names, the lengths, the byte total from it" and drops the case kinds (`op_id_of`/`bytes_of`
  readers). Neither is false or boundary-misleading; both would be fixed by a future sweep that edits
  prose anyway, and neither justifies a cycle on its own.
- Root cause of all three deviations is the plan format, not the implementer: the appendices are
  whole files, so the fence — not §5's prose — is where base sentences get reworded, and a reworded
  base sentence inside a fence becomes the fence's claim. §5's own "never reworded" rule caught it
  only because the implementer checked the fence against the base text.
- The mutation gate is structurally vacuous for any comment-only round in `tests/golden/`: the tool
  plants on changed lines only, and a comment-only diff has none that compile. `round-1/fitness.md`
  reports this honestly (3 invalid, 0 planted), which is the right outcome; the inverse identity
  check (comments stripped ⇒ byte-identical) is the check to demand, and this round passes it.
