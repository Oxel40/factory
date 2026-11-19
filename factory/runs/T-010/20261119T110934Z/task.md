## T-010: `inspect` command
status: in-progress

Milestone M0, the last task: the first command that touches the real model.

Make `src/main.zig` parse its arguments: `app inspect <path-to-first-shard.gguf>` opens the
model with T-018, reads the config with T-009, and prints:

- the architecture, shard count, and total tensor count over all shards;
- every `Config` field, one per line, as `name = value`;
- bytes per tensor type over all shards, in GiB with 2 decimals, sorted by bytes, descending.

Any other arguments print a one-line usage message and exit with status 2.

### Acceptance
- A test of argument parsing: `inspect` with a path, no arguments, and an unknown command.
- On the real model (`AGENTS.md` has the path), `zig build run -- inspect <path>` prints 2
  shards, 1,224 tensors, `block_count = 48`, `embedding_length = 2560`, `expert_count = 512`,
  `expert_used_count = 10`, `full_attention_interval = 4`. The implementer and the evaluator
  both run it.

