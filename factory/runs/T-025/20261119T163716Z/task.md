## T-025: Follow up the evaluator nits from T-023
status: in-progress
origin: nits of T-023

The evaluator approved T-023 (Remove M0's vacuous asserts, stale workarounds and history comments) with these non-blocking nits. Fix the ones that still hold; drop the others with a reason.

> 
> 1. `src/gguf/model_files.zig:113-115` — "the 20 below is the whole length of the shard name that
>    document spells out": 20 is the length of the shard **suffix** (`-00001-of-00002.gguf`), not of a
>    shard name, which `docs/GGUF.md:81` writes as `<prefix>-00001-of-00002.gguf`. Say "the whole
>    `-00001-of-00002.gguf` suffix that document spells out".
> 2. Three comments still point at an external document by the veiled noun "the acceptance":
>    `src/gguf/builder.zig:307` ("this is the file the acceptance names"), `:372` ("The acceptance's
>    requirement"), `src/gguf/tensor_info.zig:690` ("The three cases the acceptance names"). Same
>    class as round 1's "the task names", though here it reads as the fixture's own name ("the
>    acceptance file", `acceptance_*` constants, test names), which the plan forbids renaming. Not
>    worth a round; a retro grep candidate (`the acceptance`) for the next clean-up.
> 3. `src/gguf/tensor_type.zig:55` — "its id limit is the table's own **widest** tag": `q2_0` is the
>    *highest* tag (42), not the widest (all are `u32`). "highest tag" is the word.
> 4. Nothing distinguishes `deinit`'s two limits (see the surviving swap above), and nothing in the
>    suite calls `open`/`close`, so the loop rewrite and `slot.* = null` rest on the real-model CLI
>    run. Accepted: same shape as `find_tensor`'s invariant assert, and the plan forbids file-reading
>    tests. Worth a backlog entry for a CLI-level holistic check if the factory grows one.
> 5. `src/gguf/file.zig:735,752` still spell `192` twice (`var buffer: [192 + data.len]`,
>    `expectEqual(@as(u64, 192), file.data_start)`) while `second_offset` names the same number.
> 6. After §4.1(b), nothing pins `alignment_max == 4_096` except the refused literals in the
>    negative-space test. Conscious (a constant against its own literal is the flagged shape); record
>    it so nobody re-adds one, and note that `assert(std.math.isPowerOfTwo(alignment_max))` is a
>    diagnostic assert — the loop's own parse errors would also catch a bad ceiling.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.
