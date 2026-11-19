## T-024: Follow up the evaluator nits from T-022
status: in-progress
origin: nits of T-022

The evaluator approved T-022 (Kill or explain every surviving mutant in M0) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/model_files.zig:288` (boundary, guard-delete) and `:65` (limit): the report's reason
>    — "needs real GGUF files on disk" — is wrong for these three. `open`'s length guard runs
>    before any filesystem access, so the distinguishing input is a 4097-byte path plus any
>    `std.Io` and *no file at all*. The honest reason is the plan's ban on `std.Io` in tests; say
>    that, so the file-I/O backlog task knows these three cost one call, not a fixture on disk.
> 2. `src/model/config.zig:844` — T10 pins `head_count == 24` and `expert_used_count == 10` in the
>    plain fixture but not `expert_count == 512` (cf. `:516`); pinning it would show that the
>    *second* replacement is what creates the second broken relation, which today only the byte-map
>    test proves indirectly.
> 3. `src/gguf/metadata.zig:492,500` — the two `position == 0` checks restate the existing
>    "consumes nothing" test at `:454`; the ordering claim this test exists for is the error name.
> 4. `src/model/config.zig:408,425` — the comment "the third key a test may rewrite, in a file of
>    its own" is duplicated verbatim and restates the line it sits on; keep one, delete the other.
> 5. `src/gguf/file.zig:494,497` — `@as(u64, 288)` against `@as(u64, empty.bytes.len)`: the second
>    cast is noise (`@intCast(empty.bytes.len)` reads better, and the literal already does the
>    pinning).

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

