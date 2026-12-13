VERDICT: APPROVE

Round 3 changes four lines: two in a test (`src/cli/forward.zig:1130-1131`), two of comment
(`src/model/reference.zig:57-58`). Both code items of `round-2/feedback.md` land where that feedback
named them, and both report items were done. Everything measured below ran in this session, in a
copy of `src tests build.zig build.zig.zon docs` at `$TMPDIR/T156eval` with fresh
`ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR` (`$TMPDIR/C1`) — never in the worktree, whose `src`,
`tests` and `build.zig` are untouched (`git status --short src tests build.zig` → empty).

Baseline in that copy, committed tree: `zig build test --summary all` → exit 0,
`Build Summary: 31/31 steps succeeded; 932/932 tests passed`, and `grep -c 'cached'` over the log →
`0`, so those 932 ran.

## Round-2 feedback, item by item

1. **The `rel_l2` denominator (`src/cli/forward.zig:920`) is now pinned, and the swap dies.** The new
   line is `try std.testing.expectEqual(@as(f64, 1) / @sqrt(@as(f64, 30)), compared.rel_l2);`, after
   the `max_abs` pin, in the test that reaches `record_nodes`. I planted the swap the mutation tool
   cannot make — `sed -i '920s/compare(scratch, view)/compare(view, scratch)/'` — and the tree
   answers `29/31 steps succeeded (1 failed); 605/606 tests passed (1 failed)`, exit 1, with
   `expected 0.18257418583505536, found 0.16012815380508713` in "a node is compared with its own
   block's buffer…". The `max_abs` pin passes under that plant, so the new line adds information, it
   does not restate its neighbour. Control plant at the same call, `compare(scratch, scratch)` →
   `605/606`, exit 1, `expected 1, found 0`: the tests do reach the call. `src/ops/compare.zig:31`
   divides by the *first* argument (`norm / @sqrt(expected_squared)`), so the shipped
   `compare(scratch, view)` prices every node line over the capture file's norm — the same direction
   as the pre-existing residual call at `src/cli/forward.zig:339` (`compare(captured, wide)`).
   The fixture's own arithmetic checks out: file row `{1, 2, 3, 4}` (squares 1+4+9+16 = 30), buffer
   row `{1, 2, 3, 5}`, one element off by 1. The exact `f64` compare is not fragile: I ran the cast —
   comptime `@as(f64,1)/@sqrt(@as(f64,30))` and a runtime accumulation of the same expression are both
   `0x3fc75e9746a0b098`, bit-equal in `-Odebug` and `-OReleaseFast`.
2. **`src/model/reference.zig:57-58` now states the capture as the capture holds it.** Measured by me
   on the capture `fitness/run.sh` reads: `wc -l -c …/m3/SHA256SUMS` → `302 27754`; longest row
   (`awk '{ if (length($0)>m) m=length($0) } END { print m }'`) → `102`; the file ends in a newline,
   so 302 rows = 302 lines. `27 754 < 32 768`, so the bound still holds. The sibling comments are
   right too: `nodes/index.tsv` is `106 4028` with longest row 50 and widest name 38, matching
   `:69-70` and `:76-78`.
3. **The two round-2 plan citations that plan.md does not contain are not repeated.** I re-ran the
   greps the round-3 report relies on: `grep -c 'tests/forward_test' plan.md` → `0`, and plan.md:47
   reads ``| `src/cli/forward_test.zig` | captures the whole command refuses: …``;
   `grep -c 'rel_l2' plan.md` → `1`, at plan.md:193, inside the `fitness-prediction` block. Its one
   `## Deviations from the plan` (the pin landing in `src/cli/forward.zig`, where round-2 feedback
   named it, not in §3's `src/cli/forward_test.zig` row) greps clean and is feedback-driven, not a
   phantom step.
4. **The node lines of blocks 0 and 1 are pasted, and they are real.** `grep -c '^node '
   round-3/implementer.md` → `106`, of which `31` are `missing`. I built the tree in the copy
   (`zig build --prefix "$TMPDIR/out"`, exit 0) and ran `app forward --check
   /home/erik/.local/share/factory/reference/m3` myself: exit 0 in 128 s, 214 lines, census
   `106 node / 48 layer / 48 ffn / 10 ple_* / 1 logits / 1 input`, `grep -c '^node ' → 106`,
   `'^node .* missing$' → 31`. `diff` of my run's 106 node lines against the report's pasted 106 is
   empty: byte-identical. The 75 compared rows also match this round's `fitness.md` advisory
   line-for-line (0 mismatches on both numbers).

## Acceptance, measured here

`app forward --check`: one line per row of `nodes/index.tsv` (106), 31 honest `missing`, layers and
routes unchanged (`48 layer`, `48 ffn`, routes `match`). `--json` carries `"node"`:
`src/cli/report.zig:159-160` prints `{"checkpoint":"node","node":"<name>","elements":N,…}`, and the
fitness advisory's jq reads `.stage // .node // .checkpoint`, which is how this round's 75 node rows
reached `fitness.md`. Refusals: the three task-named captures sit in the six-case table at
`src/cli/forward_test.zig:2562`, each asserting the exact printed line, the error tag and an empty
report writer; `:2672` puts the same refusal through a real file, so the `flush` is pinned and not a
no-op. I hand-planted `reference.trace.name_of()` → `reference.trace.name_of()[0..0]` at
`src/cli/forward.zig:378` (a plant the operators do not make: the name arriving through the error
union) and two tests fail, `604/606`, exit 1 — `a capture the reader stops at…` at
`forward_test.zig:2668` and `the refusal of a node capture reaches a real file…`. §7's six
`reference.zig` tests exist under house names (`:1587, 1610, 1643, 1661, 1690, 1763`); §7.7-9 are
folded into the table, a shape change round 2 already accepted.

## Mutants and the one claim

The gate's pass is not vacuous: `mutants_generated 100`, `mutants_planted 84`, `mutants_invalid 15`,
`mutants_survived 0`; the implementer's third slice ran the one plantable mutant the gate's 99 left
(`1 of 1 killed`), so all 100 are accounted for. 179 of the changed lines sit in `/// Test helper`
bodies the tool never mutates; the four hand plants above (2 of this round's class, 2 pre-existing
ones I re-measured: the trace-name plant, and `node_occurrence`'s `return earlier;` →
`return earlier & 0;`, killed by "a node name of the index says its block…" crashing its assert) all
die, so the pairing of a stem's two namings to the two mixes is pinned.

`src/model/reference.zig:544` guard-delete (the only claim in `tests/equivalent_mutants.jsonl`):
**sound**, and I checked its premise by running it rather than reading it. `split_fields` is called
only by `parse_index` (`:490`), cuts five tabs, and hands everything past them to field 6; a row with
seven fields therefore leaves a tab inside field 6, and field 6 is read only by
`std.fmt.parseInt(u64, extent, 10)` at `:502`. `zig run` of `parseInt(u64, "1\textra", 10)` answers
`error.InvalidCharacter` (and `""` likewise), so both forms refuse the same row with
`error.BadIndexList`. No input separates them.

## Notes (non-blocking context, not work)

- `fitness/run.sh:170` builds its advisory node lines from the `--json` stream with
  `.stage // .node // .checkpoint`, which prints no `node ` prefix and drops the 31 `missing` rows.
  Reading that section as "the command prints 75 node lines" would be wrong; the text-mode run above
  is the record. Nothing to change in the product for this.
- The fitness table pasted at `round-3/implementer.md` shows `mutation_*`, `mutants_*` and
  `doc_lines_deleted` as `-` where `round-3/fitness.md` reports `1 / 0 / 1 / 15 / 84 / 100 / 11`.
  That is their own `run.sh` pass, whose mutation step did not run; the mutation numbers in the
  report's own Mutation section agree with `fitness.md` (85 planted, 15 that did not compile, 84
  killed, 1 claimed equivalent). No false claim, and `fitness.md` is the gate record.
- `comment_ratio` 0.303 against a 0.307 ceiling and `assert_density` 2.007029876977153 against a
  floor of 2: both margins are thin, so a later round has room to add two comment lines and almost
  none to delete asserts. Recorded for the next planner, not for this change.
- `nodes/SHA256SUMS` holds 107 rows for the index's 106; the extra row is the list's own record of
  `index.tsv` (`:1`), which `node_values` never asks for. Harmless, and the capture's own artifact.

## Nits (non-blocking)

- `src/cli/forward.zig:672-673` — a doc-comment fragment this task added, sitting above
  `const Named_slot` (`:677`): "The hyper-connection nodes of a block: `occurrence` 0 names the mix
  its mixer read and 1 the mix its feed-forward network read. `hc_combine` is the wide row after the
  first combine, and" — it ends mid-sentence and documents something other than the declaration it is
  attached to; the occurrence rule it trails off about is stated whole twice over, on
  `node_occurrence` (`:654-657`) and on `layer_attn_slots` (`:688-691`). Delete `:672-673` and leave
  `Named_slot`'s own sentence at `:674-676` as its doc comment.
