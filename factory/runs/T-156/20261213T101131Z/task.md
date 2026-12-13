## T-156: Compare every node of blocks 0 and 1 with the capture
status: in-progress

Milestone M3. T-103 measured layer 0 at `rel_l2` 8e-8 and every PLE stage of block 1 at rounding
size, but layer 1 at 1.19e-3 and layer 2 at 3.3e-3, over the M3 tolerance of `1e-3`
(`fitness/holistic/m3/README.md`). The reference holds every named node of blocks 0 and 1 in
`nodes/`, in the order llama.cpp's graph computed them (the README lists them). This task builds
the instrument that compares them; T-158 finds and fixes the cause with it (humans, 2026-12-13:
the first attempt built the instrument in 5 rounds and never reached a fix, so the task is split).

1. Make `app forward --check` compare each node of `nodes/` that the walk computes with its file,
   one line per node and in `--json` (`"node"`), in the capture's order, each file checked against
   `nodes/SHA256SUMS` (a list of its own: the top one stays flat). A node the walk has no buffer
   for prints `missing`; the plan says which and why.
2. A reference the reader refuses prints the file and the error before the exit status 1: today a
   digest list with a path in it, or one over 32 KiB, exits 1 with no output at all.

### Acceptance
- `app forward --check` prints a line for each of the 106 nodes, compared or `missing`, and layers
  0 to 2, the PLE stages and the routes of blocks 0 to 2 as before. Layers 1 and 2 are reported,
  not judged. Paste the node lines of blocks 0 and 1.
- A refused reference (a digest list over 32 KiB, a digest list naming a path, an empty
  `nodes/index.tsv`) prints one line naming the file and the error, and exits 1; a test covers each.
- No invalid capture reaches an assertion: every refusal is an error with a test.

