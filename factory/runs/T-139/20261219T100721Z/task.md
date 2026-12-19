## T-139: `app forward` runs every layer: the attention mixer in the walk
status: in-progress

Milestone M3. Run T-104's attention mixer (T-144 gave it any position and a growing KV cache) in
the session (T-146) and so in `app forward`'s walk, so that every layer of the model runs for one
token at position 0. Today the session carves the twelve KV caches and runs no attention mixer,
and `--check` prints `missing` for blocks 3, 7, ..., 47.

The first attempt (2026-12-14, branch `factory/T-139-20261214T025054Z`) wired the mixer into the
walk that T-146 has since rebuilt. Build on main, not on that branch; its plan and its evaluations
(`factory/runs/T-139/20261214T025054Z/`) say what it measured: 48 of 48 layer lines with numbers,
32 routes matching in order, layers 0 to 2 unchanged, and the 33 other layers the old walk ran
closer to the capture.

Block 1 is over the 1e-3 tolerance (`layer 1` rel_l2 1.194e-3) on main with no attention block
run before it, so that error is T-167's and T-168's, not this task's.

### Acceptance
- `app forward --check` prints numbers on every one of the 48 layer lines (none `missing`) and a
  route line for every block. Layers 0, 1 and 2 print the same bytes as before, and no layer the
  walk ran before moves further from the capture. Paste the whole output, before and after.
- A unit test runs an attention block on the synthetic model image (T-133). The image holds the
  attention norms the way the real model stores them, rank 1 (`blk.3.attn_q_norm.weight` and
  `attn_k_norm.weight` are `n_dims 1, dims [256]`; the image writer today writes four dimensions
  for every tensor), and that block's `layer N` line carries numbers.
- A model with more blocks than the capture records is refused with an error that names both
  counts, and a test covers it: `write_report`'s `assert(checkpoints.len <= 48)` must not fire on a
  number read from the model file.
- `attention.cache_elements` is `pub` and asserts `rows >= 1`. Where the session passes it a row
  count read from the model or chosen by a caller, that case is an error with a test; otherwise it
  loses `pub` and stays internal to `attention.zig` (T-104 retro).
- A ULP bound a golden test pins is listed beside the others in that golden set's README: the first
  attempt pinned softmax bounds (240, and 50 per branch) in a new test that no README listed.

