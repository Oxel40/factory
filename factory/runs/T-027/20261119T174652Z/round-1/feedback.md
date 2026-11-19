# Evaluation — T-027 round 1

VERDICT: APPROVE

## 1. Plan conformance

Every step of plan §6 is done and nothing was added beyond it.

- `git diff --stat 8c55beb` touches only `build.zig` (+17), `tests/golden/framing_test.zig`,
  `tests/golden/gen/{dequant.c,run.sh}`, `tests/golden/quant/{README.md,13 .bin}`. **No `src/`
  change, no `build.zig.zon` change** — acceptance item 5 holds.
- Files match plan §3 exactly. `zig build test` = 131 tests (124 + 7); the golden module reports
  `7 pass` in the build summary, so the 7 tests really run, and the module imports
  `src/main.zig` so `tensor_type_module.row_bytes` is the product's own function.
- Framing matches §4.1 (`u32/u32/u64/LE`); the writer (`dequant.c:66-73`) and the reader
  (`framing_test.zig:71-73`) agree, and the synthetic samples are the plan's §4.4 samples.

The two reported deviations are both **corrections of wrong plan literals, verified by me**:

- §4.3's literals are wrong for 10 of 13 formats (`file_bytes_max = 600_000` is below the real
  538 260 only by luck of the sum; q4_k is 18 704, not 18 688; iq4_xs 37 408, not 37 184;
  iq3_xxs 28 800, not 28 608; iq2_s 34 944, not 34 736). The committed table equals the real file
  sizes; test 2 pins each literal against `bytes.len` and the plan's numbers would all fail.
- §4.4's bf16 patterns are not IEEE round-trips: `0x41BD8000` is f32 23.6875, not 0.109375, and
  `0x3F8B0000` is 1.0898. The committed `0x00010000 / 0x3F8B8000 / 0x7F7F0000` are what ggml's
  `to_float` emits for block patterns `0x0001 / 0x3F8B / 0x7F7F` — I verified bit-exactly
  (bits ≪ 16), and test 3 checks those three values, so the wrong plan values would fail.

## 2. Correctness of the goldens (independent re-derivation)

- **Regeneration is byte for byte.** I copied `run.sh` + `dequant.c` to a scratch dir and ran them
  twice against the real shards: all 13 `.bin` files and `README.md` `cmp`-identical to the
  committed ones.
- **The bytes are the model's own bytes at the documented offsets.** A Python GGUF parser of both
  shards reproduced, for all 26 model samples, `byte_count == ggml_row_size(type, element_count)`
  (2304/16 384 q4_k, 26 112/57 344 iq3_xxs, 32 768 iq2_s, …) and matched every block byte at the
  README's element offset, and the README's tensor name and element offset for all 28 rows.
- **The values are real dequantizations, not copies of copies.** Independently of ggml I
  recomputed, bit-exactly over whole 4096-element samples: `f32` values == block bytes; `f16`
  values == IEEE half→float; `bf16` values == bits ≪ 16; `q8_0` values == `d·int8` (0 of 4096
  disagree); `q4_k` values == a Python transcription of `dequantize_row_q4_K` +
  `get_scale_min_k4` (0 of 4096 disagree). So `element_count`, `byte_count`, block framing and the
  value stream are consistent end to end.
- **F32 is the one honest exception**, and it is not a shortcut: `ggml_type_traits_t` has no
  `to_float` for `GGML_TYPE_F32` (`ggml.c:1043-1052`), so ggml offers nothing to call; the C
  asserts `type == GGML_TYPE_F32` before copying, and the README states it per row.
- The C guards are ordered sanely (usage before `argc` use, `shard_count_max` before indexing
  `contexts[]`, `gguf_get_n_tensors` bound before the scan loop, `sample_elements` bounding both
  static buffers, `blocks_before` computed at `offset` *before* the sample loop advances it), and
  every failure path prints and returns non-zero. `scan_shard`'s tie rule (strict `>`) and
  first-seen ordering reproduce the README exactly.
- `zig build test` green; the framing test's guards all run before any slicing, and
  `read_sample`'s guards are the plan's §4.3 set.

## 3. Mutants (this session only)

The tool saw nothing to plant, so I planted my own:

- `fitness/mutate.sh . "$TMPDIR/mutation" 8c55beb` → **"0 of 0 mutants killed (lines changed
  since 8c55beb)"**: it only edits `src/*.zig`, and no `src/` line changed. Its "no mutant
  survived" is therefore vacuous, not evidence.
- **17 hand-planted Zig mutants in `tests/golden/framing_test.zig`** (scratch tree, `zig build
  test` each): **11 killed** — drop `EmptySample`, drop `TooManyElements`, `!=`→`>` on
  `byte_count`, `>`→`>=` on truncation, off-by-one on `sample_count_max`, drop the empty-file
  guard, `>`→`>=` on the element limit, weakened header-length check, `f32_bytes_per_element`
  4→8, element-limit moved *below* `row_bytes`, swapped block/value slices; **2 invalid** (delete
  the type check → unused parameter; a duplicate of the above); **4 survived**:
  - `:75` moved after `row_bytes`, and `:76` moved after `row_bytes` — **equivalent**:
    `row_bytes` is pure and accepts 0 and `element_count_max`, so no input distinguishes them.
  - `:95 assert(sample.block_bytes.len <= sample.value_bytes.len)` deletion — **earns its
    keep**: with the two slices swapped the suite fails *only* because of this assert (swap with
    the assert deleted survives). Keep it.
  - `:110 assert(count * header_bytes <= all.len)` — see nit 1.
- **12 data mutants against the embedded `.bin` copies**: **7 killed** — truncate `q6_k.bin`,
  append a byte to `iq2_s.bin`, corrupt a `type_id`, `element_count` 4095, empty `f32.bin`, and
  either byte of the synthetic f16 sample (pattern byte or value byte). **5 survived**, all one
  class: flipping any block byte or any f32 value byte of a *model* sample, and swapping a file's
  two samples. See nit 2.
- TigerStyle: 2.43 assert density, 98 columns, no recursion, bounded loops, no swallowed errors,
  0 `usize`, no todo markers, no history refs; the new comments explain *why* (the two ggml.cpp
  facts they rest on are true — unused dims are filled with 1, and `ne[0] % blck_size != 0` is
  refused), and no function is split to dodge the length limit.

## Nits (non-blocking)

1. `tests/golden/framing_test.zig:110` — `assert(count * header_bytes <= all.len)` cannot fire:
   every sample the walk counts consumed at least `header_bytes`, so the sum is always ≤
   `all.len`. Deleting it changed nothing (survivor), unlike its sibling at `:95`. Drop it, or
   pin something an input can actually violate.
2. Model-sample *contents* are unprotected: a flipped block byte or value byte in any of the 26
   model samples, or a swapped sample pair, passes the whole suite (5 data survivors). The task
   scoped this test to framing, so this is not blocking — but the goldens are M1's instrument.
   The cheapest content guard that checks something independent of the writer is the F32 rule:
   in `f32.bin` the value bytes must equal the block bytes of each sample.
3. `tests/golden/gen/dequant.c:142` `assert(ne[dim] >= 1)` and
   `dequant.c:109` `assert(elements >= 1)` are the generator's only aborts. `gguf.cpp`
   does accept a zero-element tensor (the block-size guard passes at 0), so a malformed shard
   would abort rather than take the message-and-nonzero-exit path used everywhere else. Loud
   either way for a generator run on two known files; convert if it ever sees untrusted input.
4. `tests/golden/gen/dequant.c:176-179` `model_ggml_call` returns "ggml gives F32 no to_float …" for
   *any* type whose `to_float` is NULL; only the `assert(type == GGML_TYPE_F32)` in
   `emit_model_sample` (`dequant.c:219`) keeps that README text honest. Word it from the type at hand.
5. `tests/golden/framing_test.zig:251` — `expectEqual(@as(u64, 538_260), total)` restates the
   sum of the thirteen `file_bytes` literals the same loop just pinned against `bytes.len`; only
   the following `total < file_bytes_max` is a real bound. (Dictated by plan §4.3.)
