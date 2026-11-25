## T-083: DeltaNet recurrent step reference op
status: in-progress

The op behind T-082's golden. `src/ops/delta_net.zig` does one token of the gated delta rule for
each value head: scale `q` by `1/sqrt(128)`, decay the state by `exp(g)`, compute
`d = beta * (v - state·k)`, add `k ⊗ d` to the state, and output `state·q`. The order of
operations follows `build_delta_net_autoregressive` (Strata's `delta-net-base.cpp:289-372`), and
the head mapping follows T-082's README. The state is updated in place, in a buffer the caller
owns. No allocation.

### Acceptance
- Every case of T-082's golden matches, the output and the state after. It is bit for bit if the
  order of operations allows it. Otherwise the test uses a ULP bound that the report justifies
  (`exp`, or a different summation order in `sum_rows`).
- Unit tests cover: `beta = 0` leaves the state only decayed, `g = 0` with `beta = 0` leaves it
  unchanged, and a zero state outputs zero.

