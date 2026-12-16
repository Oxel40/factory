# The GGUF format (the parts this project needs)

Condensed from the [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), with
the facts of our model file. Reference implementation:
`/home/erik/Documents/gits/Strata/source/engine/third_party/strata-ggml/ggml/src/gguf.cpp`.

## Layout

Everything is **little-endian**.

```
header
  magic             u32   0x46554747, the bytes "GGUF" (0x47 0x47 0x55 0x46)
  version           u32   3 (the only version we accept)
  tensor_count      u64
  metadata_count    u64
metadata_count × metadata entry
  key               string
  value_type        u32   (table below)
  value             (depends on value_type)
tensor_count × tensor info
  name              string
  dimension_count   u32   1 to 4
  dimensions        u64 × dimension_count; dimensions[0] is the row length (fastest-varying)
  type              u32   (tensor type table below)
  offset            u64   from the start of the data section; a multiple of the alignment
padding             to the next multiple of the alignment
tensor data
```

- **string**: `u64` byte length, then that many UTF-8 bytes, no terminator.
- **alignment**: the `general.alignment` metadata value (u32) if present, otherwise **32**.
- The data section starts at the first multiple of the alignment after the last tensor info.

## Metadata value types

| id | type | size in bytes |
|---|---|---|
| 0 | uint8 | 1 |
| 1 | int8 | 1 |
| 2 | uint16 | 2 |
| 3 | int16 | 2 |
| 4 | uint32 | 4 |
| 5 | int32 | 4 |
| 6 | float32 | 4 |
| 7 | bool | 1 (0 or 1) |
| 8 | string | 8 + length |
| 9 | array | `u32` element type, `u64` count, then the elements |
| 10 | uint64 | 8 |
| 11 | int64 | 8 |
| 12 | float64 | 8 |

Arrays in our model are never nested. The largest are the tokenizer's: 248,320 tokens and
247,587 merges (arrays of strings).

## Tensor types in our model

Exact values from ggml (`ggml.c` type traits, sizes measured with `sizeof`):

| id | type | elements per block | bytes per block |
|---|---|---|---|
| 0 | F32 | 1 | 4 |
| 1 | F16 | 1 | 2 |
| 8 | Q8_0 | 32 | 34 |
| 12 | Q4_K | 256 | 144 |
| 13 | Q5_K | 256 | 176 |
| 14 | Q6_K | 256 | 210 |
| 18 | IQ3_XXS | 256 | 98 |
| 20 | IQ4_NL | 32 | 18 |
| 21 | IQ3_S | 256 | 110 |
| 22 | IQ2_S | 256 | 82 |
| 23 | IQ4_XS | 256 | 136 |
| 30 | BF16 | 1 | 2 |
| 42 | Q2_0 | 64 | 18 |

A row of `n` elements takes `n / elements_per_block × bytes_per_block` bytes; `n` is always a
multiple of the block size.

## Split files

A model can be split into shards: `<prefix>-00001-of-00002.gguf`, `<prefix>-00002-of-00002.gguf`
(5-digit, 1-based). Each shard is a complete GGUF with its own header, metadata and tensors.
The first shard's metadata holds `split.no` (u16, 0-based), `split.count` (u16) and
`split.tensors.count` (i32, the total over all shards).

## Our model file

- Shard 1 (54.8 GB): 1,223 tensors, 67 metadata entries, `general.architecture = qwen4exp`.
- Shard 2 (28.8 GB): 1 tensor, `per_layer_token_embd.weight` [160, 320001536] IQ4_NL, and 3
  metadata entries (`split.no = 1`, `split.count = 2`, `split.tensors.count = 1224`).
- Key metadata (shard 1): `qwen4exp.block_count = 48`, `qwen4exp.embedding_length = 2560`,
  `qwen4exp.attention.head_count = 24`, `qwen4exp.attention.head_count_kv = 2`,
  `qwen4exp.expert_count = 512`, `qwen4exp.expert_used_count = 10`,
  `qwen4exp.full_attention_interval = 4`. See `docs/ROADMAP.md` for the rest.
