VERDICT: APPROVE

## Plan conformance

Three changed files, exactly as §3: `src/model.zig` (+1 registration line), `src/model/reference.zig`
(8 lines gaining `pub `, region deleted), new `src/model/reference_test.zig`. Nothing under `tests/`,
`bench/`, `build.zig`, `build.zig.zon`. The one addition beyond a pure move is Deviation 1's 6-line
positive case, which the mutation gate required (see below); the plan carries its
`Revised during the build` note at plan.md:122.

## Move proven by the inverse rename, not by reading

I reconstructed the base `reference.zig` from the shipped tree: strip the 8 `pub ` prefixes, revert
`[6]`→`[5]` and delete the 6 added lines from the moved region, re-append it at line 671 (the blank
the delete hunk `@@ -671,1126 +670,0 @@` also took, which `zig fmt` would strip at EOF anyway).
`cmp` against `git show a36b585:src/model/reference.zig` is byte-identical. So the 1124 other moved
lines carry zero edits, and the product file changed only in visibility. `grep -c '^test '` is 0 in
`reference.zig` (file ends at its `comptime` block) and 33 in the new file; tree-wide `git grep -c
'^test '` over `src tests`: 856 → 856.

## Tests really run, and the helpers are pinned (hand plants, this session, in a copy under $TMPDIR)

`zig build test` with fresh caches: exit 0, 15 steps, 1008 tests; the main binary runs 682 and the
log names 33 `reference_test` blocks, all OK. (A rerun with a warm cache printed nothing and exited 0
having run nothing — the "run test cached" trap — so every number below is from a run that ran.)

The round's gate planted 7 of 8 generated mutants, killed 7, and skipped 182 `/// Test helper` lines,
so I planted what the tool cannot reach or did not:

1. `list_row` format string `…\n` → `…\n_` (reference_test.zig:285, the Deviation-1 mutant): the
   suite fails 1 test — `a digest list written in another shape is refused before it can match`,
   `slices differ`. Deviation 1 is exactly the input that separates it; claiming equivalence would
   have been wrong (I confirmed all 5 base callers hand the reader a malformed row, so every
   refusal stands with the `_`).
2. `digest_list` two-space separator → one space (:69): 17 failures.
3. Swapped the right-hand sides of aliases `checksum_list_name` ↔ `token_list_name` (:19,:37 — no
   operator plants an alias line): 24 failures. The alias block's wiring is pinned.
4. `.little` → `.big` at all four fixture-writer sites (inside skipped helper bodies): 21 crashes.
5. Deleted the `model.zig` registration line: `zig build test` stays green (the 33 blocks silently
   leave the binary). That is the designed defense of the `registered-files` gate, which reads
   precisely this line; no code change needed.

All 24 aliases are used (min 1 body use each; `Trace` once, at reference_test.zig:419); no fixture
constant is inert. No line > 100 chars in the new file.

## Deviations audited (all three grepped)

- Deviation 1 cites §7 — exists, and the plan's revised note (plan.md:122-129) matches what shipped.
  Verified by plant 1 above.
- Deviation 2 cites §7's counts. My own `awk` over the base at 1064/1377 reproduces `16 7 10 33`,
  matching the shipped plan. (The earlier "13/9/11" draft is not in the plan; nothing cites it now.)
- Deviation 3 cites no plan section ("the draft said" quotes its own draft; the plan never printed
  that header). Harmless, and its substance is true: I measured 25 of 33 blocks using `tmpDir`, 8
  not, so the shipped "Most write a capture directory" header is truthful.

## Acceptance

Behaviour equality rests on the byte-identity of the product code (proven above — `pub` changes no
semantics) plus the round's `forward-check` gates, whose layer-0 figure matches the base exactly;
the implementer pasted the `cmp`/`sha256sum` of both runs (23575 bytes, `d012c970…` equal). I did
not re-run the 2.5-minute real-model check myself.

## Nits (non-blocking)

- None

## Notes

- Plan §4 (plan.md:55-58) is wrong about two alias names: it lists `Trace` as comment-only (it is
  aliased and used in code at reference_test.zig:419, so the alias is required to compile), and it
  lists `Error` among the names to alias (the shipped file does not alias it, and does not need to —
  the moved text never names it; compilation proves this). The shipped tree is correct; the plan
  prose is not. Not a Deviation — my finding about the plan, not a tree difference.
- Plan.md:124's revised note says "all seven of [`list_row`'s] callers"; the measured count at the
  base is five (`grep -n 'list_row(' src/model/reference_test.zig` minus definition and the added
  line). The implementer's report says five, and five is right. Correcting the number here so the
  record holds it once.
- Plan §2/§6 predict the shrunk file at 671 lines; it ships at 670 because the deletion hunk also
  removed base line 671 (the blank before the region). Self-consistent; no action.
- Fitness footer tension: the footer says the 182 `/// Test helper` lines are "never mutated", yet
  the first pass planted a string mutant inside `list_row`'s body (a `/// Test helper` body at
  current line 285). One of those two tool descriptions is imprecise — a retro observation about
  how the skip counter attributes lines, not about this change.
- This round's mutation gate was thin for the diff (8 generated over a 1177-line change, because
  most lines sit in test blocks and helper bodies); the five hand plants above, all killed, are the
  evidence the APPROVE rests on for the parts the tool could not reach. The 25/8 tmpDir split, the
  16/7/10 block split, and the move equality were all re-measured in this session, not quoted.
