## T-062: Fix the evaluator nits of recent tasks
status: in-progress
origin: nits of T-056, T-057, T-058, T-063, T-059, T-064, T-065, T-061

The evaluator approved each task below with non-blocking nits. Fix the ones that
still hold; drop the others with a reason. Line numbers are from when each nit was
written, and later tasks move them: find each place by its text.

### Nits from T-056 (RMSNorm, the first reference op)

> - `tests/golden/ops_test.zig:609`: the value of `rms_norm_epsilon` is pinned by nothing, and the
>   comment above it ("the op is handed the value `ops.c` handed ggml") reads as if the golden
>   validated it. Measured in this session's scratch copy: changing the constant to `1.0e-4` —
>   100× the recorded epsilon — leaves `246/246 tests passed`, exit 0, because for this row
>   `epsilon / mean = 3e-12` (the plan measured the same for four variants). The output is insensitive
>   to it, so no op-side test can pin it; the independent source is already in the file. Fix in
>   `tests/`: read the epsilon out of the embedded `ops_readme` (`:23`; `README.md:50` records
>   `Epsilon: \`9.99999997e-07\``), `std.fmt.parseFloat` it, and
>   `expectEqual(@as(u32, @bitCast(rms_norm_epsilon)), @as(u32, @bitCast(recorded)))` — then that
>   plant fails. Pre-existing at the base in the sense that the op case header carries no epsilon;
>   T-059's format work may make it moot.

### Nits from T-057 (SwiGLU reference op)

> - `tests/golden/ops_test.zig:747` — nothing pins `report.worst_index`, so weakening
>   `if (apart > report.worst_ulp)` to `>=` survives (planted in a copy: `zig build test` exits 0),
>   even though two comments (lines 695 and 819) state the element as a fact ("3 ulps at element
>   585"). Add `try std.testing.expectEqual(@as(u32, 585), report.worst_index);` beside the
>   `worst_ulp`/`differing_elements` pins in the SwiGLU walk test: 585 is measured (the bound-lowered
>   run prints it), and it kills that plant and pins the index the failure print reports.
> - (The `-mcpu=baseline` nit about `tests/golden/gen/run.sh` moved to its own task, T-063.)

### Nits from T-058 (Quantized matvec reference op)

> - `src/ops/matvec.zig:256-257`: "No other input in the suite hands `matvec` an `x` longer than one
>   row" is false as written — `matvec(&made, empty_row, 0, &short_x, &empty)` at
>   `src/ops/matvec.zig:318` hands a 7-element `x` to a tensor whose rows hold 0 elements. The
>   conclusion survives, so state that instead: no other input *reaches the length comparison* with
>   a long `x`, because that call is answered `NotWholeRows` at line 40, before line 51. Suggested
>   wording: "No other input in the suite reaches that comparison with an `x` longer than one row -
>   the zero-element row case is refused as `NotWholeRows` first - so this test's crash is what
>   kills the weakening."

### Nits from T-063 (Pin the SIMD width of the golden generator)

> - `tests/golden/gen/run.sh:137-138` (written out at `tests/golden/ops/README.md:18-19`): "each pair
>   is a different polynomial" is false for the `__m256` pair — `ggml_v_expf` at `vec.h:1215` and at
>   `vec.h:1278` use the identical coefficient set and the identical sequence, differing only in that
>   the `__m256` one fuses (`_mm256_fmadd_ps`) while the `__m128` one expands `MADD128`/`NMADD128` to
>   `_mm_add_ps(_mm_mul_ps(…))` when `__FMA__` is off (`vec.h:1266-1272`); the pair that really is a
>   different polynomial is `__m512` (`vec.h:1172`, `_mm512_scalef_ps` instead of the `k`/`s1`/`s2`
>   scaling). The implementer's own rebuild agrees: 0 of 640 words differ under `-mavx2 -mfma`, 3 of
>   640 under `-mavx512f -mavx512dq`. Say that instead — the `__m512` pair is another polynomial and
>   moves words, the `__m256` pair is the same polynomial with fused multiply-add — then regenerate
>   `tests/golden/ops/README.md` and re-run the hash loop.

### Nits from T-059 (Golden data for mRoPE)

> - `tests/golden/gen/ops.c:466` prints, and `tests/golden/ops/README.md:118` therefore records,
>   `n_rot: … passed at src/models/qwen4exp.cpp:823`. That is one line off: `grep -n "n_rot, sections,
>   rope_type" src/models/qwen4exp.cpp` prints `824` (and `830` for the key call), and `plan.md:24`,
>   `:393` and `:791` all say `824`. Line 823 is `ctx0, Qcur, inp_pos, nullptr,`. Put `:824` in the
>   literal (or cite the whole call, `822-826`) and regenerate `tests/golden/ops/README.md` with
>   `tests/golden/gen/run.sh` rather than editing the README by hand, since the README is that
>   generator's stdout.
> - `tests/golden/sample.zig:390` bounds the walk with `if (self.walked == op_case_count_max)`, and
>   `tests/golden/mrope_test.zig:510-520` tries only 2 cases (must drain) and 4 cases (must refuse);
>   `op_case_count_max` is 3, so nothing pins that a file of exactly 3 cases is accepted. Measured this
>   session: planting `if (self.walked == op_case_count_max - 1)` leaves `zig build test` at exit 0,
>   294/294. Add to that test a drain of `mrope_bin ++ mrope_bin[0..196_688]` — three cases, exactly
>   `sample.op_case_count_max`, which must drain with `walk.rest.len == 0` and `walk.walked ==
>   sample.op_case_count_max` — so the limit is pinned from both sides and `op_case_count_max`'s "most
>   cases one file may hold" means what it says.

### Nits from T-064 (Golden data for the MoE router's top-k gating)

> - `tests/golden/router_test.zig:260` — `assert(is_kept(ids, id));` sits inside `for (ids) |id|`, so
>   `id` is one of the array `is_kept` scans: the assert cannot ever fire, and its comment ("each id
>   of the section is one of the ten") reads like a check. `tests/golden/router_test.zig:268` —
>   `assert(id_at(got.aux, 0) != id_at(got.aux, experts_used - 1)); // not ten of one expert` is
>   entailed by the pairwise-distinct loop three lines above (`:263`). Delete both: `is_kept` stays
>   for its two real uses (`:391` and the tie test's `!is_kept(ids, tied_second)`), and the range and
>   distinctness pins at `:257-258` and `:262-264` carry this test's negative space.

### Nits from T-065 (Golden data for the DeltaNet causal conv1d)

> - `tests/golden/conv1d_test.zig:500-512`: the needle list pins the tuple of that generated sentence
>   but not the three section counts it goes on to state, so the same `printf` can still contradict
>   itself. Measured: `tests/golden/gen/ops.c:1487`'s fifth argument
>   (`conv_window_elements`, "the first section holds the %u values") → `conv_head_channels` makes
>   `README.md:233` read "section holds the 128 values of the window ggml read" while line 232 still
>   says `{2, 512, 512, 128}`, and a fully cold `zig build test` (fresh `.zig-cache`, fresh
>   `ZIG_LOCAL_CACHE_DIR`/`ZIG_GLOBAL_CACHE_DIR`) passes 72/72 and exits 0; the control plant above
>   shows the same tree does fail for a removed needle. Add two more needles taken verbatim from
>   `README.md:233-234` — `"section holds the 512 values of the window ggml read"` and
>   `"the third the 128 values ggml wrote"`. The same class covers the rest of the paragraph's
>   generated numbers: `ops.c:1481` (the paragraph's `%u channels`, `%u columns`) and the per-case
>   table row `ops.c:1557-1560` (`README.md:250-251`, `` `128` | `4` | `512` | `512` ``) are numbers
>   no needle reads; one needle for the row text covers both cases.

### Nits from T-061 (Fuzz the GGUF writer through the parser)

> - `src/gguf/fuzz.zig:1102-1103` — `counts.data_bytes += 1` sits outside the comparison, so this is the
>   one round-trip comparison in the section whose comparison can be deleted with nothing failing: I
>   replaced :1103 with `_ = byte; _ = at;` and `zig build fuzz` exited 0 with 112/112 tests passing (the
>   same tree fails for plants 1, 3 and 5, so the copy is not at fault). Do it as one counted call
>   instead, `try compare_u64(&counts.data_bytes, data_byte(item.offsets[index] +% at), byte);`, so the
>   increment and the comparison cannot be pulled apart — which is what the `Counts` doc comment at
>   `src/gguf/fuzz.zig:722` ("Every counter moves inside the same call as the comparison it belongs to")
>   claims and today is false for this one field.
> - `src/gguf/fuzz.zig:966-974` — nothing pins that the two comparison helpers compare anything:
>   replacing `compare_u64`'s `expectEqual(expected, actual)` with `expectEqual(expected, expected)`
>   (which neuters every numeric round-trip check in the 1132-line section, counters still moving) left
>   `zig build fuzz` at exit 0, 112/112. Pin the helpers at one call site, e.g. at the top of
>   `test "fuzz the GGUF writer through the parser"`, before `run_sweep()`:
>   `try std.testing.expectError(error.TestExpectedEqual, compare_u64(&counts.built, 1, 2));` and the
>   matching `expectError(error.TestExpectedEqualSlices, compare_bytes(&counts.built, "a", "b"));`.
> - `src/gguf/fuzz.zig:1381,1386,1441` — the corpus entry's `.alignment = 256` never reaches a declared
>   `general.alignment`: `draw_shape` (`src/gguf/fuzz.zig:629`) takes the declared arm only when the
>   word's bit 0 is set, and 256 is even, so the replayed shape declares none. The comment at :1381
>   ("six tensors, and an alignment entry") is false, and `alignment_keys`/`alignment_values`/
>   `declared_alignments` are pinned only by the sweep, never by fixed bytes — the implementer's own
>   dump shows it (`declared_alignments` stays 13 across the replay; `default_alignments` 60 -> 62).
>   Either write a word that lands on the declared arm (17 -> `(17 >> 1) % 13 == 8` -> 256) or restate
>   the comment as "no alignment entry: the 13 alignment rows of `sweep_shapes` are what reach it".
> - `src/gguf/fuzz.zig:872` — the `assert(item.lengths[index][element] <= string_bytes_max)` loop runs
>   before this entry's element lengths are written (they are written at :876-886), so it judges the
>   previous entry's lengths and never the entry it documents; the last entry's lengths are never
>   checked. Move the loop after the writes, or delete it and let `element_length`'s `@min` at :790
>   carry the claim.

### Acceptance
- Every nit above is fixed, or dropped with a reason in the report.

