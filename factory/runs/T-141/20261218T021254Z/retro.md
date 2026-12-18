# Retro T-141 — Split `src/model/testing.zig` (approved, 1 round)

## Outcome

One round, approved, every gate green, `plan_prediction_off: 0`. The builder moved the
model-image writer (base `testing.zig` lines 573-891) into `src/model/image_writer.zig` (343
lines), leaving the config fixture at 566, byte-for-byte: the evaluator replayed
`app forward --check` on both revisions and got the same 12 599-byte stdout and the same sha256,
and five hand plants because the tool planted only 3 mutants (91 changed lines are `/// Test
helper` bodies it never touches).

## What went well

- The plan was fully measured: both `forward --check` captures, a pasted prediction block, and a
  §3 that named exactly the six files the diff touched (`plan_files_applied: 0` — a prose plan
  with no appendix, and the diff cost no round). All four implementer deviations were real plan
  lines, each grepped by the evaluator; the two `Revised during the build` notes followed the
  convention.
- The evaluator is what this approval rests on: it reproduced the behaviour replay in `$TMPDIR`
  itself, refused a `run test cached` run as evidence, planted five times, and turned the one
  surviving plant into a nit naming the exact input that kills it.

## What went wrong

- **A dead alias shipped in the plan's dictation.** §4 dictated "five aliases"; the fifth,
  `const Array_elements = model_testing.Array_elements;`, is named by nothing in the file — the
  plan wrote the borrowed-name list from memory instead of grepping each name out of the moved
  block. Nothing in the pipeline could see it: Zig does not error on an unused file-scope
  declaration, and no gate measures one; only the evaluator's plant 5 (delete the line, still
  green) proved it dead. This is the second failure of the planner lesson "Nothing declared may
  be inert" (T-101's fence held a fixture builder no test called).
- **`dims[3]` weighs nothing — pre-existing, and the report overstated it.** All six `Image_row`
  fixtures in the tree are `.{ a, b, 3, 1 }`, so the plant `row.dims[0..3]` passes the whole
  suite; the mutation tool cannot plant inside the helper the plant targets. The implementer's
  summary sentence — "Every fixture row in the tree has `dims = .{ rows, cols, 1, 1 }`" — is
  false (six rows are `.{a, b, 3, 1}`); the true fact, "dims[3] is 1 in every row", is what
  matters. A quantifier authored from memory rather than from the one `git grep` that measures
  it — a lesson that already exists in both roles' sections, and the evaluator caught it.
- **A carried false comment.** `tiny_ple`'s doc comment says "The walk fixture below declares the
  head" — false at the base, and the task's acceptance made the move byte-identical, so the
  implementer was not allowed to fix it. Not a role's fault; the nit flows to the nits-followup
  backlog task like the other two.

## Changes made

- `fitness/manifest.json` — `comment-ratio` threshold 0.305 → 0.303 (ratchet: the merged tasks
  since 0.305 was set all ran 0.302, so the ceiling again excluded nothing; 0.001 ≈ 25 comment
  lines of headroom). Prevents: comment creep back to the old ceiling.
- `fitness/manifest.json` — new gated function `forward-check-layer0-gate`: the already-measured
  `forward_rel_l2_layer0` gated at `<= 1e-3`, the tolerance `fitness/holistic/m3/README.md` sets
  now that T-138 is done; it measures 7.81e-8, four orders of headroom. Prevents: a round that
  re-breaks block 0's arithmetic moving only a tracked row — the ground T-156 spent five failed
  rounds on and T-158 won. `ratchet.sh` reports the whole manifest edit as pure tightening.
- `factory/lessons.md`, `factory/agents/*.md` — no change. Both real defects (inert dictated
  declaration; quantifier not from a command) already have lessons; the inert rule's second
  failure goes to Proposals as a gate rather than a longer paragraph.

## Proposals

1. **Analyzer: count dead file-scope declarations, then gate at zero.** A non-`pub` file-scope
   `const`/alias whose identifier appears exactly once in its own file (the definition) is dead:
   the compiler and every gate are blind to it, so T-141 shipped one dictated by a plan list
   (`image_writer.zig:21`, `Array_elements`) and only an evaluator's delete-plant found it. This
   is the second failure of "Nothing declared may be inert" (T-101, T-141); a machine count
   (`dead_declarations`, gate `<= 0` after the one-line sweep) ends the third. Needs a new
   metric, so it is a human call.

No further refactoring task is proposed from `hotspots.sh`: `src/model/testing.zig`'s refactor
quadrant is what this task fixed, and both files now sit under the task's 600-line bar. The
implementer's note that 566 lines is mostly PLE literal rows is a candidate the humans can price
if the next `src/model/` task chokes on it.
