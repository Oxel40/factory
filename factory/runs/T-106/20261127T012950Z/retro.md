# Retro — T-106 (Layer kinds and the PLE scalars in the model configuration)

## Outcome

Approved in one round, every gate green on the first fitness run, `## Nits: None`, 40 mutants
planted and 39 killed with one claimed equivalence the evaluator accepted. All five reported
deviations were **true** and each named something the plan actually got wrong: three dictated
sentences that are false in the tree, one line of Appendix A's own code that panics, and one §3
prohibition that forbade the path the contract requires. Nothing cost a round; the cost was the
implementer's measurement passes (2 295 s, its highest recent figure) and the evaluator's re-check
of every one of those five.

## What went well

- The implementer did not paper over the plan: it measured the real shard with a bounded KV dump in
  `$TMPDIR`, rewrote `ple.image_token_id`'s and PLE's layer-0 comments to what it could derive, kept
  the plan's independent entry count and added only the missing term, and pasted the command that
  proves each correction. The evaluator re-ran all of it against the real file (`image_token_id`
  `uint32` 248056, `recurrent_layers` absent, `ple.layers` `array<int32>` `[1]`) and against both
  reference copies, and reproduced the acceptance probe independently (attention at 3, 7, …, 47;
  36 DeltaNet).
- The mutation pass carried information (40 planted against the base's 6, 39 killed, 2 invalid), and
  the single claim was a real one the evaluator checked with numbers (`fixture_infos_end` 1501,
  1504 bytes written, 1552 padded, 544 bytes of slack nobody reads). The four hand plants went
  where the operators cannot: call order, the `layer_kind` prongs, the row order that feeds the
  EOS fallback, and a dropped `defer` inside a `/// Test helper` body.
- §9 held: one product file changed, no array key named, the PLE block deliberately left at
  presence-only for T-107, and the deviation on the claims file was argued rather than hidden.

## What went wrong

- **The plan asserted what the real model file contains without opening it.** "`qwen4exp.ple.layers`
  and the image id are the two rows the real shard does not have" is false: shard 1 holds
  `ple.image_token_id` as `uint32` 248056. Root cause is not carelessness — the reference tolerates
  that key's absence and `task.md` calls it optional, so absence *looked* like the fact; and no
  existing tool prints key presence for a key `Config` does not read yet, so only a probe the
  planner writes itself can answer it. Same shape on the reference side: "PLE injects at layer 0"
  was written from the gate key's name, while `qwen4exp.cpp:73-77` reads a list of layer indices and
  the file's holds `1`.
- **Appendix A's code and §7's tests were never run together.** `build_fixture` asserted
  `entries == fixture_entry_count - omitted + added` while its loop counted only the
  `fixture_specs` rows: the fence parses, compiles and passes `zig build test` at the plan's own
  commit because no committed test used `added_key`, and the first §7 item-10 case panicked. A
  formula term with no line that writes it is dead by construction, and no existing checker
  (`plan_problems`, `zig ast-check`, the line-length sweep) sees that.
- **§3's "`tests/**` stay as they are" covered the path the contract requires**, so the implementer
  had to deviate to file its one mutant claim — and, having no append mechanism named anywhere it
  reads, it used `write` on the tracked claims file, briefly destroying 12 earlier tasks' claims and
  restoring them from `git show <base>:…`. A near-miss with no gate: `mutants_equivalent` counts
  what a run claims, not what the file lost.
- **A false line still shipped, in a `## Notes` bullet that weighed it and kept it**: the
  `fixture_specs` doc still says "every one of them `uint32` or `float32` in the real file", false
  for `general.architecture` (a string) and now for `ple.layers` (`array<int32>` there). The
  evaluator's reasoning is sound (base wording, corrected two lines below) but `nits_followup` reads
  only `## Nits`, so no mechanism carries it.

## Changes made

- `factory/lessons.md` (Planner, the dictated-comment claim paragraph): a claim about what the **real
  model file** holds is read from that file (`app inspect`, or a bounded KV dump in `$TMPDIR`), never
  inferred from what the reference tolerates, and a claim about what the reference *does* comes from
  the lines that do it. Prevents: Deviations 1 and 3 — two false sentences and a fixture doc that had
  to be rewritten mid-round.
- `factory/lessons.md` (Planner, "an appendix fence is graded *code*"): the fence is graded
  semantically too — every term of a formula it asserts needs the line that writes it. Prevents:
  Deviation 2, the `build_fixture` panic at the plan's own commit.
- `factory/lessons.md` (Planner, §9/§3 exclusions): write §3's "no other file changes" last and leave
  out what the contract needs (`tests/equivalent_mutants.jsonl`), and a count over a numbered list
  counts what *runs*. Prevents: Deviations 4 and 5.
- `factory/lessons.md` (Implementer): claim an equivalent mutant by **appending** to
  `tests/equivalent_mutants.jsonl`, never by rewriting it. Prevents: the silent loss of every earlier
  task's claims.
- `fitness/manifest.json`: new gated fitness function `citations-never-grow` (metric
  `citations_bad`, op `no_increase`, gate `true`; the advisory `citations-bad` row stays for the
  trend). The tree sits at 9, all of it pre-existing debt in files no recent task touched, so it
  passes today and fails the first round that dictates a new blank-line or off-the-end citation —
  the one nit class ten retros named (T-059, T-079, T-080, T-083, T-087, T-088, T-089, T-091, T-094,
  T-095) after the humans built the checker for it. Verified: `factory/ratchet.sh` accepts the
  change, and `previous` 9 passes at 9 and fails at 10.
- No agent prompt changed (`factory/agents/planner.md` is at 9 095 of 9 100 words; every fix above
  merges into a lesson it refines).

## Proposals

- **Backlog: move `src/model/config.zig`'s synthetic-GGUF fixture out of the product file.** It is the
  9th hotspot (2 tasks, 871 lines changed, 1505 lines now) and holds ~280 lines of `fixture_specs`,
  `build_fixture`, `parse_fixture`, `config_of`, `expect_config_error` plus their `fixture_buffer_bytes`
  and price helpers (lines ~424–700). T-067 did exactly this for quant (`src/quant/testing.zig`), and
  this round's only plan-code defect lived in this fixture; T-107 adds ~300 more lines to the same file.
- **Backlog: pay the 9 bad citations `citations_bad` lists** (listed in `round-1/fitness.md`:
  `src/ops/delta_net.zig:43`, `src/ops/hyper.zig:15`, `src/ops/ple_rows.zig:39`, `src/ops/rope.zig:119`,
  `tests/golden/gdn_step_test.zig:173`, `gen/dense_attn.c:334` and `:549`, `gen/gdn_step.c:100`,
  `ops/README.md:428`). Until they are fixed the new gate's floor is 9, i.e. it permits exactly zero new
  but forgives all of these forever.
- **The false clause at `src/model/config.zig:441`** (Notes-only, so no role carries it): in "every one
  of them `uint32` or `float32` in the real file, as `docs/ROADMAP.md` records them", replace
  "every one of them" with "every one of them but `general.architecture`, a string, and
  `qwen4exp.ple.layers`, `array<int32>` there".
- **`assert_density` is 2.018867924528302 against its fixed 2.0 gate**, down because T-106's 255 added
  lines carry no `assert` (Zig test bodies answer with `std.testing.expect*`, which the metric does not
  count). A `fixed` function only humans may change, and T-107 grows the same file; if it fails the
  gate the decision is the style contract's, not a role's.
- **Two boundary questions T-106's Notes recorded belong in T-107's text**: `layer_kind` answers for any
  `layer`, including `layer >= block_count`, where the reference's `:133` is `(i < n_layer()) && ((i + 1)
  % interval != 0)` (`config.zig:1208` pins the modulo-only answer one past `block_count`); and a
  zero-element `ple.layers` array opens the PLE block here while `qwen4exp.cpp:73-77` refuses it.
