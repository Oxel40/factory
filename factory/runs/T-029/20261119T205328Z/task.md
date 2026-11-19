## T-029: Follow up the evaluator nits from T-026
status: in-progress
origin: nits of T-026

The evaluator approved T-026 (Comments say what the code does, not where it came from) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> - Nothing to fix in this change. For the retro's flip to `<= 0`: the analyzer's phrase list at
>   `fitness/analyzer/src/main.zig` counts `the acceptance` but not the new `the example file`
>   naming, which is correct — the new phrases describe the fixture; noted only so the flip is not
>   mistaken for over-permissiveness.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.
