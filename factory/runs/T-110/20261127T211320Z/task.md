## T-110: Fix the nine bad source citations
status: in-progress

`fitness/citations.sh . /home/erik/Documents/gits/Strata` reports 9 bad citations, all of them
older than the gate that now stops the count rising (`citations-never-grow`). Fixing them brings
that gate's floor to 0, so every later bad citation fails it.

```
src/ops/delta_net.zig:43             ggml/src/ggml-cpu/ops.cpp:1479-1488   line 1479 is blank
src/ops/hyper.zig:15                 qwen4exp.cpp:284                      line 284 is blank
src/ops/ple_rows.zig:39              src/models/qwen4exp.cpp:94            line 94 is blank
src/ops/rope.zig:119                 ops.cpp:6063-6080                     line 6080 is blank
tests/golden/gdn_step_test.zig:173   ggml/src/ggml-cpu/ops.cpp:1479-1488   line 1479 is blank
tests/golden/gen/dense_attn.c:334    ggml/src/ggml-cpu/ops.cpp:5645-5683   line 5645 is blank
tests/golden/gen/dense_attn.c:549    ggml/src/ggml-cpu/ops.cpp:5645-5657   line 5645 is blank
tests/golden/gen/gdn_step.c:100      src/models/qwen4exp.cpp:912-913       line 912 is blank
tests/golden/ops/README.md:428       ggml/src/ggml-cpu/ops.cpp:5645-5657   line 5645 is blank
```

For each one, read the cited lines and the sentence that cites them, and point the citation at the
lines that say what the sentence claims. Where a short name (`ops.cpp`, `qwen4exp.cpp`) matches two
files in the reference trees, write the longer path that names one. Change nothing but citations:
if a sentence turns out to be false, fix the sentence too and say so in the report.

### Acceptance
- `fitness/citations.sh` reports `bad 0`, and `citations_bad` is 0.
- The report lists each citation before and after, with the line the new one points at.
- Only comment and Markdown lines change; `tests/golden/gen/*.c` changes leave the golden files
  byte-identical (`golden-regen` passes).

