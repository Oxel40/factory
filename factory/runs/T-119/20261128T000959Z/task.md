## T-119: `Config.validate` checks the PLE head count against the n-gram counts
status: in-progress

From T-109's review. `validate` bounds `ple.head_count` by the arrays' length but never checks it
against the two counts it is derived from, `(ngram_size - 1) * heads_per_ngram`, so a hand-built
`Config` can carry an inconsistent set (T-109's own baseline fixture does). T-100 to T-103 will
index arrays by these counts and must be able to trust `validate`. Separately,
`check_ple_head_ranges` is `pub` and asserts `head_count <= head_offsets.len`: a caller that
reaches it without `validate` gets a panic instead of an error, the class T-109 set out to end.

- `validate` refuses a PLE block whose `head_count` differs from
  `(ngram_size - 1) * heads_per_ngram`, with an error of its own, after the `ngram_size` guard
  (so the subtraction cannot underflow) and before any walk of the per-head arrays.
- `check_ple_head_ranges` either answers `PleHeadCountInvalid` for a head count past the arrays'
  length, or stops being `pub`. Choose by its callers (`grep -rn check_ple_head_ranges src`): if
  nothing outside `config.zig` needs it, make it private.
- Fix fixtures that carry an inconsistent set, so each states a real model shape.

### Acceptance
- A hand-built `Config` with `head_count` one more and one less than the derived count is refused
  with the new error; one that matches passes. A `Config` with `ngram_size` 0 or 1 still answers
  `PleNgramSizeInvalid`, not the new error.
- No input reaches a panic in `check_ple_head_ranges`: either a test shows the error, or the
  function is no longer `pub`.
- `app inspect` on the real model is unchanged (`real-model-inspect` passes).

