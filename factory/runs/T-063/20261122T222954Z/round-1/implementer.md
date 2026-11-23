# T-063 round 1 — implementer

## Summary

`tests/golden/gen/run.sh` now compiles ggml with `-mno-avx -mno-avx2 -mno-avx512f -mno-fma
-mno-sse3 -ffp-contract=off` instead of the rejected `-mcpu=baseline`, and a guard above the first
compile probes `zig c++ "${cflags[@]}" -E -dM -`, refuses (exit 1, message on stderr, nothing
written) unless the target defines `__SSE2__` and none of the wider SIMD macros ggml branches on.
The CPU-objects comment and the ops README paragraph now say what is actually true: x86-64 always
defines `__SSE2__`, and with no `__AVX512F__`, `__AVX2__` or `__FMA__` the first branch
`ggml_vec_swiglu_f32` can take is its `__SSE2__` one.

The generator was run (Appendix A's flag set) and every regenerated file under `tests/golden/`
hashes equal to HEAD: no golden byte moved.

```
$ rm -rf "${TMPDIR:-/tmp}/golden-gen" && time bash tests/golden/gen/run.sh   # cold Zig cache
real	0m21.755s  user	0m20.401s  sys	0m1.355s     exit=0   (no output)
$ time bash tests/golden/gen/run.sh                                          # warm cache
real	0m0.840s   user	0m0.444s   sys	0m0.483s     exit=0   (no output)
$ for f in $(git ls-files tests/golden | grep -vE "run.sh$|README.md$"); do \
    [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$(git show HEAD:"$f" | sha256sum | cut -d' ' -f1)" ] \
      && echo same || echo "DIFF $f"; done | sort | uniq -c
     27 same
$ git status --porcelain tests/golden
 M tests/golden/gen/run.sh
 M tests/golden/ops/README.md
$ git diff --numstat -- tests/golden
37	8	tests/golden/gen/run.sh
11	0	tests/golden/ops/README.md
$ wc -l tests/golden/gen/run.sh tests/golden/ops/README.md
  175 tests/golden/gen/run.sh
   93 tests/golden/ops/README.md
```

§7 checks, each with the input that reaches it:

1. *27 goldens reproduce byte for byte* — the block above; 27 `same`, no `DIFF`; the only `M`
   lines are the two text files.
2. *the guard accepts exactly the array the compiles use* — line 37 expands `"${cflags[@]}"`, so
   the probe and the compiles cannot drift. The `$build/macros.txt` the accepted run wrote:
   ```
   $ grep -E "^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$" "${TMPDIR:-/tmp}/golden-gen/macros.txt"
   #define __SSE2_MATH__ 1
   #define __SSE2__ 1
   #define __SSE_MATH__ 1
   #define __SSE__ 1
   ```
   Same four lines from the step-3 grep of `-O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma
   -mno-sse3 -ffp-contract=off` through `zig cc` and through `zig c++`.
3. *one wider macro is refused: `-mavx2`* — probe with `-mavx2` added: exit 1 in 0.020 s, offenders
   include `#define __AVX2__ 1` and `#define __AVX__ 1`. `-mavx512f` likewise (lists
   `__AVX512F__`, `__FMA__`).
4. *a missing `__SSE2__` is refused: `-mno-sse -mno-sse2`* — exit 1 in 0.019 s, no offenders
   listed (the second clause of the `if` is what fires).
5. *the refusal writes nothing* — mtimes of `tests/golden/ops/README.md`, the three ops `.bin`
   files and `tests/golden/quant/q6_k.bin` unchanged across the four refusals:
   `diff "$TMPDIR/mt_before.txt" "$TMPDIR/mt_after.txt"` printed nothing; each refusal ends in
   0.02 s against 21.8 s cold / 0.84 s warm for a whole run. `probe.sh` was removed afterwards;
   `ls tests/golden/gen/` is `dequant.c ops.c run.sh`.
6. *`-mno-sse3` and the SSE3 arm of `wider` are both load-bearing* — with `-march=native` the four
   AVX flags leave `__SSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__ __SSSE3__` defined; adding `-mno-sse3`
   leaves only the four `__SSE*__` baseline macros. Which regex alternatives are load-bearing,
   measured by running each captured macro set against the shipped regex and three weakenings
   (`ACCEPT` = the guard would let it compile):
   ```
   macro set               shipped  AVX512-only  no-AMX   no-SSE3-family
   -mavx2                  refuse   ACCEPT       refuse   refuse
   -mavx512f               refuse   refuse       refuse   refuse
   -mamx-tile              refuse   ACCEPT       ACCEPT   refuse
   -march=native +4 AVX    refuse   ACCEPT       refuse   ACCEPT
   ```
   `-mamx-tile` is a fourth refusal I added to the probe set (exit 1 in 0.019 s, listing only
   `#define __AMX_TILE__ 1` plus the four baseline macros): it is the input that pins the
   `AMX[A-Z_]*` alternative alone.
7. *the README and the script name the flags and the selected path* —
   `grep -c 'mno-avx512f' tests/golden/ops/README.md` → 1; `grep -c '__SSE2__'
   tests/golden/ops/README.md` → 2; `grep -c 'no SIMD path'` → 0 in both files;
   `grep -c mcpu tests/golden/gen/run.sh` → 0.
8. *the quant side does not move* — `git diff --stat -- tests/golden/quant` printed nothing
   (includes `quant/README.md`, which the script also writes).
9. *no task id in the new prose* — `grep -nE 'T-[0-9]{3}' tests/golden/gen/run.sh
   tests/golden/ops/README.md` printed nothing (exit 1).

Guard-comment reachability, checked rather than copied: over the 20 `.c`/`.cpp` files the script
compiles, the macros in `#if`s are `__AMX_INT8__ __AVX2__ __AVX512BF16__ __AVX512DQ__ __AVX512F__
__AVX512VBMI__ __AVX512VL__ __AVX512VNNI__ __AVXVNNIINT8__ __AVXVNNI__ __AVX__ __BMI2__ __F16C__
__FMA__ __SSE2__ __SSE3__ __SSSE3__ __VXE__ __VXE2__`. Every clang flag that turns one of the wider
ones on also turns a refused one on (`-mavxvnni` → `__AVX2__ __AVX__ __SSE3__ __SSSE3__
__SSE4_1__ __SSE4_2__`; `-mavx512dq` and `-mavx512vnni` → `__AVX512F__ …`; `-msse3` →
`__SSE3__`; `-mavx` → `__AVX__ __SSE3__`), so the guard cannot accept a target that puts ggml on a
wider branch. `__BMI2__` (one `#if`, `ggml-cpu/ggml-cpu.c:3708` of `ggml_cpu_has_bmi2`) and the
non-x86 `__VXE*__` select no kernel here.

## Files changed

- `tests/golden/gen/run.sh` — modified: `cflags` array (Appendix A lines 26-28), the guard
  (29-42: comment, `wider` regex, the `-E -dM` probe at 37, the `if` at 38-42), the cflags comment
  (21-25), the CPU-objects comment (52-60), and the new ops-README paragraph inside the heredoc
  (131-140). `git diff --numstat`: `37 8`; 146 → 175 lines.
- `tests/golden/ops/README.md` — rewritten by the script: 11 lines added (the paragraph, at its
  lines 12-21), nothing else. `git diff --numstat`: `11 0`; 82 → 93 lines.
- Nothing else: `git status --porcelain` (whole tree) is those two `M` lines.

## Deviations from the plan

Appendix A was applied as bytes (`sed -n '291,465p' plan.md`, 175 lines, `diff` against the base
showing exactly the described hunks), then three dictated passages were rewritten because they are
false, and two because they are false *in this script's own comment*. Line counts and both numstat
predictions are unchanged.

1. **cflags comment** — the plan's "zig cc otherwise targets the machine that runs it, and ggml
   chooses its code paths from the macros that target defines" is refuted by the plan's own
   Appendix B row 1: on this AVX-512 host the default target defines no AVX macro.
   ```
   $ printf '\n' | zig cc -E -dM - | grep -E '^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$'
   #define __SSE2_MATH__ 1
   #define __SSE2__ 1
   #define __SSE_MATH__ 1
   #define __SSE__ 1
   $ printf '\n' | zig cc -march=native -E -dM - | grep -cE '^#define __AVX512F__ 1$'
   1
   ```
   Now: "the SIMD macros pinned to the SSE2 of the x86-64 baseline: zig cc derives those macros
   from the target it is handed, and ggml chooses its code paths by #if on them."
2. **guard comment** — `-mno-sse3` also drops `__SSE4A__`, one of the five §7 item 6 counts, so
   `__SSE4A__` was added to that list (measured: `-march=native -mno-sse3` leaves only
   `__SSE2_MATH__ __SSE2__ __SSE_MATH__ __SSE__`). And "a compiler that defines it was told to
   target a CPU by name" is the wrong reason for refusing `__AMX*__`: `-mamx-tile` defines it with
   no CPU named, and `-mno-amx-*` flags *do* remove it, so it is droppable. Now: "these five flags
   do not remove it, and a target that defines it is not the baseline these bytes were made on" —
   that is what was measured:
   ```
   $ printf '\n' | zig cc -march=sapphirerapids -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -E -dM - | grep -E '^#define __AMX'
   #define __AMX_BF16__ 1
   #define __AMX_INT8__ 1
   #define __AMX_TILE__ 1
   $ printf '\n' | zig cc -march=sapphirerapids -mno-amx-tile -mno-amx-bf16 -mno-amx-int8 -E -dM - | grep -cE '^#define __AMX'
   0
   ```
3. **ops-README paragraph** — two false claims.
   - "each pair is a different polynomial, and each moves every output word" is false. I rebuilt
     the whole generator twice in `$TMPDIR` (outputs redirected there, never the tree) with the
     five `-mno-*` replaced by a wider target, and compared `swiglu.bin`'s output section (bytes
     5136..7696 of the 7696-byte file: framing 16 + `a_bytes` 2560 + operand b 2560 = 5136,
     640 words):
     ```
     avx2real  (-O2 -mavx2 -mfma)     ymm lines in ggml-cpu_vec_cpp.o: 228  → 0 of 640 words differ
     avx512real(-O2 -mavx512f -mavx512dq) zmm lines: 195              → 3 of 640 words differ
     ```
     (the wide paths really were taken: `objdump -d … | grep -c ymm/zmm` as above; the SSE2 build
     has 0 of each). Now: "each pair is a different polynomial, so the words depend on the target
     the compiler was given."
   - "`GGML_SIMD` … is defined there only in its `__AVX512F__`, `__AVX__` and `__SSE3__` branches"
     is false unqualified — `grep -n "define GGML_SIMD" ggml-cpu/simd-mappings.h` gives 11 sites,
     174, 333, 448, 583, 687, 790, 902, 1000, 1086, 1171, 1282; the other eight are ARM SVE/NEON,
     POWER9, wasm, LoongArch ×2, z16 VXE and RISC-V. Now "only in its x86-64 `__AVX512F__`,
     `__AVX__` and `__SSE3__` branches" (448, 583, 902 are the three x86-64 ones).
   - The paragraph also lost ", the macro ggml's f32 vector helpers are built on" and now names the
     guard's required macro; both to keep it at the plan's 10 lines so the README numstat stays
     `11 0`.
4. Not a change: the plan's §6 step 4 "about 30 s when it does not [have a warm cache]" measured
   21.8 s here; Appendix C's own first run measured 22.9 s.

## Feedback addressed

Round 1 — no prior feedback.

## Fitness

`zig build` exit 0, `zig build test` exit 0, `zig fmt --check src build.zig` exit 0 (no `.zig`
line is in the diff, so nothing to format).

`/home/erik/factory/fitness/run.sh . "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0.
Every analyzer value equals the base and the plan's §8 prediction: `loc 14364`, `tests 278`,
`assert_density 2.064516129032258`, `fn_lines_max 48`, `line_length_max 100`, `vacuous_asserts 0`,
`todo_count 0`, `history_refs 0`, `usize_count 0`, `layer_violations 0`, `import_cycles 0`,
`unreferenced_files 0`, `unregistered_files 0`, `fuzz_tests 5`, `fuzz_edges 697` (track),
`build_ok 1`, `test_ok 1`, `fmt_ok 1`, `inspect_real_ok 1`, `fuzz_ok 1`.

`FITNESS_MUTATION_BASE=692c739d3f2b3407abc3b1cd0a0bfb812104dea4 /home/erik/factory/fitness/run.sh
. "$TMPDIR/fitness"` → `### Fitness: all gates pass`, exit 0, and

```
### Mutation: not applicable (no src/ or tests/ line changed since `692c739d3f2b` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

with `"mutants_generated": 0, "mutants_planted": 0, "mutants_killed": 0, "mutants_survived": 0,
"mutants_equivalent": 0, "survivors": []` in `$TMPDIR/fitness.json` — the tool plants only on Zig
lines, and this diff is a shell script and the markdown it writes. So there is no survivor to kill
and nothing to claim as equivalent; the §7 list above is the coverage this diff gets, and the
plants an evaluator would want (a widened `wider`, a guard moved below the first compile, one
flipped golden byte) are answered by items 3/6, 5 and 1 respectively. No equivalent-mutant file
was written.

## Concerns

- **The flags pin the macros, not the encodings.** With this `zig cc`, `-march=native` plus the five
  `-mno-*` leaves the macro set at the SSE2 baseline but still emits AVX-encoded SSE
  (`vmulss`), and without `-ffp-contract=off` even a `vfmadd213ss`; conversely
  `-mno-avx … -mavx2` defines `__AVX2__` while codegen stays `mulss`. Both were measured on a
  two-line C file. That does not move a byte today (AVX-encoded SSE has the same semantics, no
  reassociation at `-O2`), and ggml chooses its kernels only from the macros, which the guard
  checks — but a future ggml that dispatches on `__builtin_cpu_supports` would not be pinned by
  this guard, and a wider probe would not see it.
- **`-mno-sse3` is what actually pins the SSE3 arm.** `-mno-avx -mno-avx2 -mno-avx512f -mno-fma`
  alone leaves `__SSE3__ __SSSE3__ __SSE4_1__ __SSE4_2__ __SSE4A__` defined on a native default,
  and `__SSE3__` is the branch `simd-mappings.h` uses for `GGML_SIMD` — so dropping that one flag
  would let the guard accept a `GGML_SIMD` path no golden was made with. That is the plan's §7
  item 6, confirmed by measurement rather than assertion.
- **Stale `-mcpu=baseline` prose elsewhere** (finding, not an edit — plan §9 leaves these):
  `docs/ROADMAP.md:118` ("reproduced byte for byte with `-mcpu=baseline -ffp-contract=off`") and
  `BACKLOG.md:961`. Both are false for the flags this script now uses; `BACKLOG.md:1194-1202` is
  T-063's own entry and reads correctly.
- The regeneration touched mtimes only; nothing is committed and no golden was checked out or
  re-tuned. The `$TMPDIR` copies of the generator used for the wide-target measurements wrote their
  samples under `$TMPDIR/{avx2real,avx512real,avx2out,avx512out}out/`, never under
  `tests/golden/`; the tree's 27 data files still hash equal to HEAD.
