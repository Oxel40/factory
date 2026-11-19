## T-028: Follow up the evaluator nits from T-027
status: in-progress
origin: nits of T-027

The evaluator approved T-027 (Golden dequantization data for the 13 weight formats) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `tests/golden/framing_test.zig:110` — `assert(count * header_bytes <= all.len)` cannot fire:
>    every sample the walk counts consumed at least `header_bytes`, so the sum is always ≤
>    `all.len`. Deleting it changed nothing (survivor), unlike its sibling at `:95`. Drop it, or
>    pin something an input can actually violate.
> 2. Model-sample *contents* are unprotected: a flipped block byte or value byte in any of the 26
>    model samples, or a swapped sample pair, passes the whole suite (5 data survivors). The task
>    scoped this test to framing, so this is not blocking — but the goldens are M1's instrument.
>    The cheapest content guard that checks something independent of the writer is the F32 rule:
>    in `f32.bin` the value bytes must equal the block bytes of each sample.
> 3. `tests/golden/gen/dequant.c:142` `assert(ne[dim] >= 1)` and
>    `dequant.c:109` `assert(elements >= 1)` are the generator's only aborts. `gguf.cpp`
>    does accept a zero-element tensor (the block-size guard passes at 0), so a malformed shard
>    would abort rather than take the message-and-nonzero-exit path used everywhere else. Loud
>    either way for a generator run on two known files; convert if it ever sees untrusted input.
> 4. `tests/golden/gen/dequant.c:176-179` `model_ggml_call` returns "ggml gives F32 no to_float …" for
>    *any* type whose `to_float` is NULL; only the `assert(type == GGML_TYPE_F32)` in
>    `emit_model_sample` (`dequant.c:219`) keeps that README text honest. Word it from the type at hand.
> 5. `tests/golden/framing_test.zig:251` — `expectEqual(@as(u64, 538_260), total)` restates the
>    sum of the thirteen `file_bytes` literals the same loop just pinned against `bytes.len`; only
>    the following `total < file_bytes_max` is a real bound. (Dictated by plan §4.3.)

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

