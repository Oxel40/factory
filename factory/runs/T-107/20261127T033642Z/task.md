## T-107: The model configuration's array keys, and where PLE injects
status: in-progress

Milestone M3. Needs T-106. Read the array-valued keys Strata reads (`qwen4exp.cpp:31` and
`:64-125`), checked when read:
- `rope.dimension_sections`: 4 `int32`, the last 0 on the real model (11, 11, 10, 0);
- `ple.layers`: exactly one layer, below `block_count` (Strata refuses more), and
  `injects_ple(il)` from it;
- `ple.head_offsets` and `ple.head_vocab_sizes` (`uint64` in the file, one per PLE head) with
  Strata's int32 range check per head (`:115-121`), and `ple.layer_multipliers` (one per n-gram
  position).

The fixture writer cannot write an integer array yet: add one to `src/gguf/builder.zig`, with
tests, beside `add_string_array`. The parser already reads arrays.

### Acceptance
- Each array is a `Config` field read from the synthetic fixture. A wrong element type, a wrong
  length, or a value out of range fails with an error naming the key.
- `injects_ple` is true for exactly the layers Strata's `is_ple` sets: a probe on the real model
  in `$TMPDIR` shows which layer that is (layer 1), and that it is a DeltaNet layer.
- `app inspect`'s output does not change.

