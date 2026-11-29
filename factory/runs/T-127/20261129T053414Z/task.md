## T-127: `inspect --metadata`: print every metadata key of the real model
status: in-progress

Planners and evaluators keep needing to know what the real shards' metadata holds. In T-114 both
roles wrote their own scratch GGUF parsers to find out, and the implementer's read an 8 MiB window
and produced the false sentence that cost a round. T-100 to T-103 index arrays by the PLE counts,
and no command prints them.

Add a `--metadata` flag to `app inspect`. With it, `inspect` prints one line per metadata key of the
first shard, in file order: `key: type = value`. A string value prints quoted. An array prints its
element type, its length and its first 8 elements: `key: [u32; 48] = 0, 1, 2, 3, 4, 5, 6, 7, ...`.
It reads through the existing GGUF parser, not a new one.

Without `--metadata`, the output is byte-identical to today's: the `real-model-inspect` gate
compares it with `fitness/holistic/inspect.expected`. Once this lands, the humans pin the
`--metadata` output as a second holistic file.

### Acceptance
- `app inspect --metadata` on the real model lists every key of shard 1, including
  `qwen4exp.ple.ngram_size` and `qwen4exp.ple.heads_per_ngram`. The report pastes those two lines
  and the line count.
- Tests on a synthetic GGUF from `src/gguf/builder.zig` cover each value type, an empty string, an
  empty array, an array of exactly 8 elements (no `...`) and one of 9 (with `...`).
- `app inspect` without the flag prints exactly what it printed before. `real-model-inspect` passes.
- Every gate passes.

