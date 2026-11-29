## T-128: `error.ShapeOutOfRange` names the quantity that is out of range
status: in-progress

The weight binder in `src/model/weights.zig` prices its tensor groups one after another
(`price_stream`, `price_attention`, `price_delta_net`, `price_experts`, `price_ple`), and
`dimension_range` and `product` return `error.ShapeOutOfRange` without saying which quantity
failed. A `Config` with two out-of-range counts is refused either way, so no test can pin the
order of the checks: T-120's evaluator reordered the five calls and every test still passed.
T-100 to T-103 add groups to this chain.

Record the failing quantity the way the binder already records `last_missing`: a field in the
binder's trace naming the dimension or product that went out of range, written on every
`ShapeOutOfRange` return path. Tests read it.

### Acceptance
- Every `return error.ShapeOutOfRange` in `src/model/weights.zig` writes the quantity first.
- One test per pricing group: a `Config` whose only bad count is in that group, expecting
  `ShapeOutOfRange` with that group's quantity in the trace.
- One test with bad counts in two adjacent groups for each pair in call order, expecting the
  earlier group's quantity (`factory/lessons.md`: a chain of n guards needs n−1 such inputs).
- Every gate passes, and the mutation score of `src/model/weights.zig` does not fall.

