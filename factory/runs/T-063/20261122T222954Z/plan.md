PLAN
## T-063: Pin the SIMD width of the golden generator

Every number, every line number and every quoted output below is command output from a scratch copy
of this tree at `$TMPDIR/t063` (`HEAD` = `692c739`) with the change applied. Appendix A is the
finished `tests/golden/gen/run.sh` (175 lines) as bytes; Appendix B is the measured command output.
§4 cites Appendix A lines; do not retype the code, paste the appendix.

## 1. Goal

`tests/golden/gen/run.sh` builds ggml with flags this toolchain accepts and that pin its SIMD path
to the x86-64 SSE2 baseline, refuses to write a golden when the compiler picks a wider path, and
regenerates every file under `tests/golden/` byte for byte as checked in.

## 2. Assumptions

1. The task's flag list is an example ("for example `-mno-avx -mno-avx2 -mno-avx512f -mno-fma`").
   `-mno-sse3` is added: `__SSE3__` is a fourth macro ggml branches on (`ggml-cpu/simd-mappings.h:900`
   for `GGML_SIMD`, `ggml-cpu/ggml-cpu.c:3779` for `ggml_cpu_has_sse3`), and the four AVX flags leave
   it defined when the toolchain defaults to the native CPU (Appendix B, rows 3 and 4 of the table).
2. `-mcpu=` and `-march=` cannot pin it because `zig cc` intercepts them (Appendix B, row A):
   `zig cc -mcpu=x86-64 -c t.c -o t.o` prints `zig: error: unsupported option '-mcpu=' for target
   'x86_64-pc-linux-gnu'` (the same error the backlog quotes for `-mcpu=baseline`), and `zig cc
   -march=x86-64 -c t.c -o t.o` prints `error: unknown CPU: 'x86'` followed by zig's own CPU list.
   `zig cc -march=native -c t.c -o t.o` is accepted by zig's driver, and on this host it defines
   `__AVX512F__`, `__AVX2__`, `__FMA__`, `__SSE3__` and more (Appendix B row 2) - which is exactly
   the drift the new flags are there to survive, so no `-march=`/`-mcpu=` flag goes in.
3. The check the task asks for ("check with `zig c++ <flags> -E -dM -` that the macros are off") goes
   inside `run.sh`, above every `zig cc` call, and exits 1 when the macro set is not the pinned one.
   A check done once in a report cannot fail later; a check in the generator can, and it is then the
   acceptance's first line ("run.sh reproduces all checked-in files") backed by a refusal instead of
   by the current toolchain happening to default narrow. The probe uses `zig c++` because the `.cpp`
   objects are compiled with it; both drivers emit the same macro set for the same target.
4. `__BMI__`, `__BMI2__`, `__POPCNT__` and `__LZCNT__` stay defined under `-march=native` plus the
   five flags and are neither dropped nor refused (Appendix B rows 4 and G). Over the 20 `.c`/`.cpp`
   files `run.sh` compiles, `__POPCNT__` and `__LZCNT__` occur 0 times, `__BMI__` 0 and `__BMI2__`
   once: `ggml-cpu/ggml-cpu.c:3708`, the `#if defined(__BMI2__)` of `ggml_cpu_has_bmi2()` (`:3707`),
   which reports a property and selects no kernel. The refused list is the macros ggml branches on
   for code, and it covers `__SSE3__` (1 use in those files, plus `simd-mappings.h:900` in the
   headers) and every AVX arm (Appendix B row G).
5. `__AMX*__` cannot be dropped by these flags: `-march=sapphirerapids` plus all five still defines
   `__AMX_BF16__ __AMX_INT8__ __AMX_TILE__` (Appendix B row F). It is refused instead, and the
   comment says so, because ggml's amx kernels are behind `GGML_USE_AMX`, which this script never
   defines.
6. Only `tests/golden/ops/README.md` gains prose. All 27 tracked files under `tests/golden/` other
   than `run.sh` and the two READMEs hash equal to HEAD after a regeneration, and so does
   `tests/golden/quant/README.md`, so the quant heredoc of `run.sh` is left alone.
7. Regenerating changes mtimes and no bytes. The check of the acceptance's first line is
   `git status --porcelain tests/golden`, which then lists only the two modified text files.

## 3. Files

| file | what happens to it | measured size change |
|---|---|---|
| `tests/golden/gen/run.sh` | modified by hand, Appendix A: the `cflags` array, one new comment above it, the new macro guard, the rewritten CPU-objects comment, one new paragraph in the ops README heredoc | `git diff --numstat`: `37 8`; 146 lines to 175 |
| `tests/golden/ops/README.md` | rewritten by `run.sh`: the new paragraph from that heredoc, nothing else | `git diff --numstat`: `11 0`; 82 lines to 93 |
| the other 27 tracked files under `tests/golden/` (22 `.bin`, 5 `.zig`, incl. `quant/README.md` among the READMEs) | rewritten by `run.sh`, byte-identical to HEAD | no diff; hashes in Appendix B row E |

No other file may change. `docs/ROADMAP.md:118` and `BACKLOG.md:961` still say
`-mcpu=baseline -ffp-contract=off`, and `src/ops/swiglu.zig:19-25` already claims the goldens were
made with "`__SSE2__` and no wider SIMD macro" and cites `vec.cpp:427`: all three are left untouched
(§9); this change is what makes `src/ops/swiglu.zig`'s sentence true rather than hopeful.

## 4. Design

No `.zig` file changes, so no type, signature or constant of the product changes and no analyzer
metric moves (Appendix B row H). The change is one flag array, one guard block and four blocks of
prose. Line numbers are those of Appendix A.

### 4.1 `cflags` (Appendix A lines 26-28)

```
cflags=( -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off
	-ffunction-sections -fdata-sections
	-I"$ggml/src" -I"$ggml/include" -I"$build" )
```

`-O2`, `-ffp-contract=off`, the section flags and the three `-I` keep their base meaning and their
base order; the five `-mno-*` are new. Every compile and link in the file uses the array: the four
`zig c[+]+ -c` calls at Appendix A lines 43-46, the `dequant` link at 49, `cpu_cflags=(
"${cflags[@]}" … )` at 61 and the ten CPU compiles at 63 and 68, and the `ops` link at 72. The
`-mno-*` therefore also apply to `ops.c` and `dequant.c` - which the base comment already asserted
of `-mcpu=baseline`.

### 4.2 The guard (Appendix A lines 29-42)

Placed after `cflags` and before the first compile. Named parts:

- `wider` (line 36) - the regex of macros wider than the pinned path:
  `^#define __(SSE3|SSSE3|SSE4_1|SSE4_2|SSE4A|FMA|F16C|AVX|AVX2|AVX512[A-Z0-9_]*|AMX[A-Z_]*)__ 1$`
- the required macro, inline because it is used once: `^#define __SSE2__ 1$`
- `$build/macros.txt` - the probe's output, written in the scratch dir the script already creates
  (`$TMPDIR/golden-gen`); it is not a golden and never lands under `tests/golden/`.

Checks, each with the input that reaches it (all measured, Appendix B rows D1-D3):

- C1 the probe: `printf '\n' | zig c++ "${cflags[@]}" -E -dM - > "$build/macros.txt"`. It takes the
  array, not a copy of the flags, so the check cannot drift from what the compiles use.
- C2 refuses when any macro matching `wider` is defined. Reached by `cflags` with `-mavx2` added:
  exit 1 in 0.02 s, offenders listed include `__AVX2__` and `__AVX__`.
- C3 refuses when `__SSE2__` is not defined. Reached by `cflags` with `-mno-sse -mno-sse2` added:
  exit 1, no offenders listed.
- C4 the refusal happens before any object is compiled, so no golden is written: in D1 the mtimes of
  `tests/golden/ops/README.md` and of every `.bin` are unchanged, and the script ends in 0.02 s
  against 30 s for a run with an empty Zig compile cache (Appendix C) and 0.8 s with that cache warm
  (Appendix B row C).
- C5 accepts the array as Appendix A has it: exit 0, and the SSE/AVX/FMA/AMX macros of
  `$build/macros.txt` are exactly `__SSE__`, `__SSE2__`, `__SSE_MATH__`, `__SSE2_MATH__`.

Postcondition, checked in §6 step 6 rather than inside the script: the 27 data files hash equal to
HEAD and `git status --porcelain tests/golden` lists only the two modified text files. C5 alone would
also pass if a golden byte moved, so the hash check is the one that says "pinned *and* unchanged".

### 4.3 Prose

- Appendix A lines 21-25, a new comment above `cflags`. The base has no comment there (base
  `run.sh:20` is the `ggml-version.h` printf, `run.sh:21` is the `cflags` line), so the words
  "no fused multiply-add" and "must not depend on the machine that ran it" are re-written here, and
  the `-mcpu=baseline` mention is gone.
- Appendix A lines 29-35, the guard's comment. It states only what was measured (Appendix B rows
  1-5, F): `-mno-avx` alone drops `__AVX2__`, `__FMA__`, `__F16C__` and the whole `__AVX512*__`
  family with `__AVX__`; `-mno-sse3` drops `__SSE3__` and with it `__SSSE3__`, `__SSE4_1__` and
  `__SSE4_2__`; `__AMX*__` is refused rather than dropped.
- Appendix A lines 52-60, replacing the base comment at base `run.sh:33-42`. The sentence
  "`-mcpu=baseline` asks for no SIMD path in the first place" (base `run.sh:40`) is deleted; the
  replacement says x86-64 always defines `__SSE2__` and that with no `__AVX512F__`, `__AVX2__` or
  `__FMA__` the first branch `ggml_vec_swiglu_f32` can take is its `__SSE2__` one, at
  `ggml-cpu/vec.cpp:427` (grep: `#elif defined(__SSE2__)`).
- Appendix A lines 131-141, inside the `cat > "$out_ops/README.md"` heredoc, so it lands in
  `tests/golden/ops/README.md` at lines 12-22. Its claims, each verified in the reference tree:
  `ggml_vec_swiglu_f32`'s chain is `vec.cpp:419` `__AVX512F__ && __AVX512DQ__`, `vec.cpp:423`
  `__AVX2__ && __FMA__`, `vec.cpp:427` `__SSE2__`; the `__m128` `ggml_v_expf` and `ggml_v_silu` are
  at `ggml-cpu/vec.h:1278` and `vec.h:1309`, under `#elif defined(__SSE2__)` at `vec.h:1264`;
  `GGML_SIMD` of `ggml-cpu/simd-mappings.h` is defined in that file's three x86-64 branches
  `__AVX512F__` (`:446`), `__AVX__` (`:581`), `__SSE3__` (`:900`). "all 640 words of `swiglu.bin`":
  `stat -c %s tests/golden/ops/swiglu.bin` is 7696 (Appendix B row J); the framing of that README
  ("One case is `16 + a_bytes + 4 × vector_elements + 4 × output_values` bytes, where `a_bytes` is
  `ggml_row_size(type_id, vector_elements × row_count)`", its lines 19-21) and the swiglu row of its
  Cases table (line 46: `vector_elements` 640, `row_count` 1, `f32`) give `a_bytes` = 4 × 640 × 1 =
  2560 and `output_values = (7696 - 16 - 2560 - 2560) / 4 = 640`. The paragraph's order -
  AVX512, then AVX2, then SSE2 - is the `#if`/`#elif` order of `vec.cpp:419-427` and the order of the
  guard's own alternatives in §7.

## 5. Template

`fitness/mutate.sh:die()` (line 39, `printf 'mutate: %s\n' "$*" >&2; exit 2`) and the preflight
comment at `fitness/mutate.sh:209`, "Checked first: a bad claim costs no mutant runs": print to
stderr with the script's name as prefix, and do the cheap check before the expensive work. The guard
copies that shape (message on stderr, `exit 1`, before any compile) inside the structure `run.sh`
already has (`set -euo pipefail`, the `$build` scratch dir, the flag arrays). Nothing is imported
between the two scripts. Because the whole finished file is Appendix A, the implementer pastes it;
base text that must stay byte-for-byte is base `run.sh:1-20` and everything from base `run.sh:43`
(`# -DGGML_CPU_NO_REPACK: …`) to the end except the ops heredoc paragraph inserted at 131.

## 6. Steps

1. Replace `tests/golden/gen/run.sh` with Appendix A (175 lines; `wc -l` after: 175).
2. `bash -n tests/golden/gen/run.sh` prints nothing and exits 0.
3. Guard accepts, without running the generator:
   `printf '\n' | zig cc -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off -E -dM - | grep -E '^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$'`
   prints the four `__SSE*__` lines of Appendix B row 1 and nothing else.
4. `time bash tests/golden/gen/run.sh` exits 0 with no output: about 0.8 s when Zig's compile cache
   already holds the objects of this flag set, and about 30 s when it does not (Appendix B row C,
   Appendix C). The first run after step 1 is the cold one on the round's machine.
5. `git status --porcelain tests/golden` prints exactly
   ` M tests/golden/gen/run.sh` and ` M tests/golden/ops/README.md`;
   `git diff --numstat -- tests/golden` prints `37	8	tests/golden/gen/run.sh` and
   `11	0	tests/golden/ops/README.md`.
6. The hash loop of Appendix B row E over the 27 files: 27 `same`, no `DIFF`. If any file differs,
   stop and report the file name and its two hashes - do not commit, do not "fix" the flags further.
7. Negative check of the guard: `sed 's/-mno-sse3 -ffp-contract=off/-mno-sse3 -mavx2 -ffp-contract=off/'
   tests/golden/gen/run.sh > tests/golden/gen/probe.sh; bash tests/golden/gen/probe.sh; echo $?`
   → the Appendix B row D1 message and `1`, in 0.02 s, and `git status --porcelain tests/golden`
   unchanged from step 5. Then `rm tests/golden/gen/probe.sh` - it is not a product file and must not
   survive in the tree. Appendix B rows D1-D3 are the three refusals; run at least D1.
8. `fitness/run.sh . "$TMPDIR/fit"` → header `### Fitness: all gates pass`; the analyzer numbers of
   §8's block. `fitness/mutate.sh` prints `### Mutation: not applicable (no src/ or tests/ line
   changed …)`; that is expected, see §8.
9. Write `round-N/implementer.md`: the commands of steps 2-8 with their output, and note the stale
   `docs/ROADMAP.md:118` mention as a finding, not an edit.

## 7. Tests

This task adds no Zig test and must not add one (`tests/*.zig` is out of scope, §9). These are the
checks of the script itself, each with the input that reaches it.

1. `the 27 goldens reproduce byte for byte after the flags change` - step 6: each regenerated file's
   sha256 equals its `git show HEAD:<path>` sha256, and `git status --porcelain tests/golden` shows
   only the two text files. Negative space: any moved byte shows as a third ` M` line and a `DIFF`;
   the task's own rule then is to stop and report, not to re-tune the flags.
2. `the guard accepts exactly the flag array the compiles use` - C5, and the grep of step 3: only
   `__SSE__`, `__SSE2__`, `__SSE_MATH__`, `__SSE2_MATH__` match. It pins the array, not a transcription
   of it: line 37 expands `"${cflags[@]}"`, so a flag added to the array is a flag the guard saw.
3. `one wider macro is refused: -mavx2` - C2/D1: exit 1, offenders include `__AVX2__` and `__AVX__`.
   Weakening `wider` to `AVX512[A-Z0-9_]*` only lets this input through, so the alternative list is
   pinned by this case, not only by the AVX512 one.
4. `a missing __SSE2__ is refused: -mno-sse -mno-sse2` - C3/D3: exit 1. Deleting the
   `! grep -q '^#define __SSE2__ 1$'` clause lets a target with no SSE2 at all through, which is a
   path no checked-in byte was made with.
5. `the refusal writes nothing` - step 7: mtimes of `tests/golden/ops/README.md` and of the `.bin`
   files unchanged, exit in 0.02 s against the 30 s cold / 0.8 s warm of a whole run. This pins the guard's *position* (above the
   first `zig cc -c` at Appendix A line 43); a guard moved below the compiles passes the refusal
   check and still writes goldens.
6. `-mno-sse3` and the SSE3 arm of `wider` are both load-bearing` - Appendix B rows 3 and 4: under a
   native default the four AVX flags leave `__SSE3__`, `__SSSE3__`, `__SSE4A__`, `__SSE4_1__`,
   `__SSE4_2__` defined, and adding `-mno-sse3` removes all five. So dropping `-mno-sse3` makes the
   script refuse on such a toolchain instead of pinning it, and dropping `SSE3` from `wider` makes it
   accept a `GGML_SIMD` path no golden was made with. The two halves are separate, and each is
   reached by a different edit.
7. `the README and the script name the flags and the selected path` - `grep -c 'mno-avx512f'
   tests/golden/ops/README.md` is 1 and `grep -c '__SSE2__' tests/golden/ops/README.md` is at least
   2, while `grep -c 'no SIMD path' tests/golden/ops/README.md` and
   `grep -c 'no SIMD path' tests/golden/gen/run.sh` are both 0; `grep -c 'mcpu' tests/golden/gen/run.sh`
   is 0. (Run the greps; do not assume the counts - the last three are negative-space pins.)
8. `the quant side does not move` - `git diff --stat -- tests/golden/quant` is empty, including
   `tests/golden/quant/README.md`, whose text `run.sh` also writes.
9. `no task id in the new prose` - `grep -nE 'T-[0-9]{3}' tests/golden/gen/run.sh
   tests/golden/ops/README.md` prints nothing.

## 8. Fitness risks

Measured on the scratch copy with Appendix A applied: `fitness/run.sh "$TMPDIR/t063"
"$TMPDIR/fit"` printed `### Fitness: all gates pass`, with the analyzer values of the block below
(Appendix B row H).

- Every analyzer metric is unchanged because no `.zig` file changes: `loc`, `files`, `functions`,
  `tests`, `asserts`, `assert_density`, `fn_lines_max`, `line_length_max`, `vacuous_asserts`,
  `todo_count`, `history_refs` all keep their base values. Do not touch a Zig file to look busy.
- `referenced-files` / `registered-files`: only `.zig` files are scanned; no new file is added. The
  step-7 `probe.sh` must be deleted (it is a `.sh`, but leaving a stray file in `tests/golden/gen/`
  is a diff the acceptance forbids).
- `no-history-comments` (`history_refs`, `history_refs` patterns include the `T-NNN` form): the scan
  is over `.zig`, but §7 item 9 greps the two prose files as well, so no dictated comment names a task.
- `tests-never-shrink`, `fuzz-tests-never-shrink` (5), `real-model-inspect` (1),
  `allocation-failure-tests`, `layering`, `no-import-cycles`: untouched by this diff.
- `no-surviving-mutants` / `mutation-score`: `fitness/mutate.sh` plants on changed `src/*.zig` and
  `tests/*.zig` lines only; measured on the scratch copy it printed
  `### Mutation: not applicable (no src/ or tests/ line changed since `HEAD` is mutable: …)`
  (Appendix B row I). So the tool cannot cover this diff, and the judgment is the evaluator's: the
  plants to expect are a widened `wider` regex, a guard moved below the first compile, and one
  flipped byte of a golden `.bin` - each named in §7 items 3, 5 and 1 respectively.
- The one way this change fails the round: a golden byte moves. It does not, and the numbers say why:
  today's `zig cc` default already defines only `__SSE__`, `__SSE2__`, `__SSE_MATH__`,
  `__SSE2_MATH__` (Appendix B row 1), so the five new flags change no macro this compiler defines
  and the 27 hashes are unchanged (Appendix B row E); the flags bite only if a future toolchain
  defaults wider, where the guard refuses instead of writing different bytes (Appendix B rows 3-4).
- No mutation run is asked of the implementer beyond what the prompt shows (§9). `fitness/run.sh`
  runs whatever pass it runs by itself.

```fitness-prediction
{"files": 37, "functions": 190, "tests": 278, "loc": 14364, "fn_lines_max": 48, "line_length_max": 100, "asserts": 322, "assert_density": 2.064516129032258, "density_functions": 155, "recursive_fns": 0, "usize_count": 0, "todo_count": 0, "history_refs": 0, "parse_errors": 0, "unbounded_loops": 0, "swallowed_errors": 0, "allocation_sites": 3, "vacuous_asserts": 0, "layer_violations": 0, "import_cycles": 0, "unlisted_areas": 0, "alloc_untested_files": 0, "fuzz_tests": 5, "unreferenced_files": 0, "unregistered_files": 0, "build_ok": 1, "test_ok": 1, "fmt_ok": 1, "dependencies": 0, "inspect_real_ok": 1, "fuzz_ok": 1, "mutation_ok": 1, "mutants_planted": 0, "mutants_survived": 0, "mutants_killed": 0, "mutants_equivalent": 0}
```

`fuzz_edges` is left out (its value moved between 614 and 641 across scratch runs of the same tree).
`mutation_ok`, `mutants_planted`, `mutants_survived`, `mutants_killed` and `mutants_equivalent` are
predicted as `1 / 0 / 0 / 0 / 0`: with the round's base commit the diff changes no `.zig` line, so
nothing is planted (the scratch measurement above reported them as `null` only because no
`FITNESS_MUTATION_BASE` was set for it).

## 9. Out of scope

- Nothing outside `tests/golden/gen/run.sh` and the `tests/golden/ops/README.md` it writes. `src/`,
  `tests/*.zig`, `bench/`, `build.zig`, `build.zig.zon`, `fitness/`, `docs/`, `BACKLOG.md`,
  `factory/` are not touched.
- `src/ops/swiglu.zig` (its `__SSE2__` paragraph, lines 19-25), `docs/ROADMAP.md:118` and
  `BACKLOG.md:961`: not edited. The stale `-mcpu=baseline` wording in `docs/ROADMAP.md` is a finding
  for the report, and a nits task, not this one.
- `tests/golden/gen/ops.c`, `tests/golden/gen/dequant.c`, the quant heredoc of `run.sh`, every `.bin`
  under `tests/golden/ops/`, `tests/golden/quant/` and `tests/golden/quant/tables/`: never edited by
  hand. If a byte of one of them moves, stop and report; do not commit it and do not "improve" the
  flags to make it move back.
- No change to the SwiGLU ulp tolerance in `src/ops/swiglu.zig` or its test, and no port of ggml's
  SSE2 `ggml_v_expf` polynomial into Zig: decided in
  `factory/proposals/T-057-20261121T230528Z.md`, and this task is the pinning that decision deferred.
- No `-march=` or `-mcpu=` flag anywhere, including `-march=native` (§2 item 2). No
  `-mno-sse4.1`/`-mno-f16c`/`-mno-amx-*` style flags either: `-mno-sse3` already removes
  `__SSSE3__`, `__SSE4_1__` and `__SSE4_2__`, `-mno-avx` already removes `__F16C__` and the
  `__AVX512*__` family, and `__AMX*__` is refused by the guard.
- No new test declaration anywhere, no `_ = &fn;` anchor (there is no new Zig function), and no
  mutation run of any kind beyond what the round's own prompt shows.
- Do not commit the regenerated files, do not `git checkout` them, and do not delete
  `$build/macros.txt` handling from the script - it lives in `${TMPDIR:-/tmp}/golden-gen`, outside
  the tree.

## Appendix A: `tests/golden/gen/run.sh` as the change leaves it

The whole file, 175 lines, pasted from the scratch copy (`wc -l tests/golden/gen/run.sh` = 175,
base 146). Replace the file with these bytes; §4 cites its line numbers.

```bash
#!/usr/bin/env bash
# Rebuild the golden samples of tests/golden/: the dequantization samples of quant/ and the op
# outputs of ops/.
#
# Reads the model in place (only the sampled blocks) and Strata's ggml in place (never a build
# dependency of the Zig program), and writes nothing into the repository except the sample files,
# the ggml lookup tables under tables/, and the README that documents them all.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
strata=/home/erik/Documents/gits/Strata
ggml=$strata/third_party/llama.cpp/ggml
model_dir=/home/erik/Documents/gits/Strata-data/models/IQ3_S
out=$root/tests/golden/quant
out_ops=$root/tests/golden/ops
build=${TMPDIR:-/tmp}/golden-gen # objects and the binary, never inside the tree

mkdir -p "$build" "$build/cpu" "$out" "$out/tables" "$out_ops"
# ggml.c includes the generated ggml-version.h; the checkout has only the .in file.
printf '#pragma once\n#define GGML_VERSION ""\n#define GGML_COMMIT ""\n' > "$build/ggml-version.h"
# A fixed optimization level, no fused multiply-add, and an instruction set pinned to the SSE2 of
# the x86-64 baseline: zig cc otherwise targets the machine that runs it, and ggml chooses its code
# paths from the macros that target defines. The dequantizers ggml compiles, and so every byte
# this writes, must not depend on the machine that ran it, and must follow plain C float semantics
# that a Zig port reproduces operation for operation.
cflags=( -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -ffp-contract=off
	-ffunction-sections -fdata-sections
	-I"$ggml/src" -I"$ggml/include" -I"$build" )
# The pin, checked against the compiler before a byte is written: __SSE2__ is the SIMD macro of the
# x86-64 baseline, defined on every x86-64 target, and any wider macro that ggml branches on is
# refused. -mno-avx alone drops __AVX2__, __FMA__, __F16C__ and the whole __AVX512*__ family with
# __AVX__, and -mno-sse3 drops __SSE3__ and with it __SSSE3__, __SSE4_1__ and __SSE4_2__; the four
# AVX flags are named anyway because those are the macros of ggml's own branches. __AMX*__ is
# refused rather than dropped: a compiler that defines it was told to target a CPU by name, and
# that is not the baseline these bytes were made on.
wider='^#define __(SSE3|SSSE3|SSE4_1|SSE4_2|SSE4A|FMA|F16C|AVX|AVX2|AVX512[A-Z0-9_]*|AMX[A-Z_]*)__ 1$'
printf '\n' | zig c++ "${cflags[@]}" -E -dM - > "$build/macros.txt"
if grep -qE "$wider" "$build/macros.txt" || ! grep -q '^#define __SSE2__ 1$' "$build/macros.txt"; then
	printf 'run.sh: %s must define __SSE2__ and no wider SIMD macro. It defines:\n' "${cflags[*]}" >&2
	grep -E '^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$' "$build/macros.txt" >&2 || true
	exit 1
fi
zig cc "${cflags[@]}" -c "$ggml/src/ggml.c" -o "$build/ggml.o"
zig cc "${cflags[@]}" -c "$ggml/src/ggml-quants.c" -o "$build/ggml-quants.o"
zig c++ "${cflags[@]}" -c "$ggml/src/gguf.cpp" -o "$build/gguf.o"
zig c++ "${cflags[@]}" -c "$ggml/src/ggml-threading.cpp" -o "$build/ggml-threading.o"
# ggml.c references backend functions that live in ggml-backend.cpp and are never called here;
# the section pair lets the linker drop them instead of failing on them.
zig cc "${cflags[@]}" "$root/tests/golden/gen/dequant.c" "$build"/*.o \
	-o "$build/dequant" -lm -lc++ -Wl,--gc-sections

# The objects of ggml's CPU backend. `ops.c` runs ggml's own op implementations through
# `ggml_graph_compute`, which lives in ggml-cpu/ggml-cpu.c, where `dequant.c` needs only the
# dequantizers of ggml-quants.c. `-D_GNU_SOURCE` for the thread-affinity calls of ggml-cpu.c, and
# `-DGGML_CPU_GENERIC` so the reference dot products of ggml-cpu/quants.c keep their plain names
# (`ggml-cpu/arch-fallback.h` renames the `_generic` ones). The flags of `cflags` are the same
# here: x86-64 always defines `__SSE2__`, and with no `__AVX512F__`, `__AVX2__` or `__FMA__` the
# first branch `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` can take is its `__SSE2__` one.
# `dequant.c` still links the objects above alone, so the bytes of quant/ cannot move when these
# appear.
cpu_cflags=( "${cflags[@]}" -I"$ggml/src/ggml-cpu" -D_GNU_SOURCE -DGGML_CPU_GENERIC )
for source in ggml-cpu/ggml-cpu.c ggml-cpu/quants.c ggml-alloc.c; do
	zig cc "${cpu_cflags[@]}" -c "$ggml/src/$source" -o "$build/cpu/${source//[\/.]/_}.o"
done
for source in ggml-cpu/ggml-cpu.cpp ggml-cpu/repack.cpp ggml-cpu/iqp.cpp ggml-cpu/hbm.cpp \
	ggml-cpu/traits.cpp ggml-cpu/binary-ops.cpp ggml-cpu/unary-ops.cpp ggml-cpu/vec.cpp \
	ggml-cpu/ops.cpp ggml-cpu/amx/amx.cpp ggml-cpu/amx/mmq.cpp ggml-backend.cpp ggml-opt.cpp; do
	zig c++ "${cpu_cflags[@]}" -c "$ggml/src/$source" -o "$build/cpu/${source//[\/.]/_}.o"
done
# -UNDEBUG: the generator's assertions are checks on the values it writes, so they have to be live
# when it runs.
zig cc "${cpu_cflags[@]}" -UNDEBUG "$root/tests/golden/gen/ops.c" "$build"/*.o "$build/cpu"/*.o \
	-o "$build/ops" -lm -lc++ -Wl,--gc-sections

{
	cat << 'README'
# Golden dequantization samples

One file per weight format of `src/gguf/tensor_type.zig`, holding the samples that
`tests/golden/framing_test.zig` checks its framing against and that the dequantizers of
`src/quant/` will be measured bit-exact against.

Generated by `tests/golden/gen/run.sh`, which compiles `tests/golden/gen/dequant.c` against
Strata's ggml (`third_party/llama.cpp/ggml`) and runs it on the model files. Every f32 value in
these files is what ggml made of the model's own bytes: ggml's
`ggml_get_type_traits(type)->to_float` (the `dequantize_row_*` of `ggml-quants.c`), or
`ggml_fp16_to_fp32` / `ggml_bf16_to_fp32` for the synthetic samples. F32 is the one format ggml
gives no `to_float` - an F32 to f32 conversion is a byte copy - so its sample's values are the
block bytes themselves. Re-running `run.sh` reproduces these bytes.

## Sample framing

Samples back to back, little-endian, no padding. One sample is `16 + byte_count + 4 ×
element_count` bytes:

| field | width | meaning |
| --- | --- | --- |
| `type_id` | `u32` | the ggml/GGUF tensor type id, the value a GGUF tensor info stores |
| `element_count` | `u32` | elements in this sample |
| `byte_count` | `u64` | raw block bytes that follow |
| block bytes | `byte_count` bytes | the model's own block bytes, copied unchanged |
| f32 values | `element_count` × 4 bytes | what ggml dequantized those bytes to |

`element_count` is 4096 for every model sample - a whole number of blocks of every format - or,
for the two synthetic samples, the number of boundary values written.

## Samples

README
	printf '| file | sample | tensor | element offset | ggml call |\n'
	printf '| --- | --- | --- | --- | --- |\n'
} > "$out/README.md"
"$build/dequant" "$out" "$model_dir"/*-00001-of-00002.gguf "$model_dir"/*-00002-of-00002.gguf \
	>> "$out/README.md"

printf '\nStrata commit: `%s`\n' "$(git -C "$strata" rev-parse HEAD)" >> "$out/README.md"

{
	cat << 'README'
# Golden op outputs

One file per reference op of milestone M2: `rms_norm.bin`, `matvec.bin` and `swiglu.bin`, the
outputs that the ops of M2, which will live in `src/ops/`, are measured against. Every f32 value in
them is what ggml made: `ggml_rms_norm` and `ggml_mul`, `ggml_mul_mat`, and `ggml_swiglu_split`,
each built as a ggml graph and computed by `ggml_graph_plan` and `ggml_graph_compute` on one
thread, which run ggml's own CPU implementations (`ggml_graph_compute` of `ggml-cpu/ggml-cpu.c`
reaching the op kernels of `ggml-cpu/ops.cpp`). Generated by `tests/golden/gen/run.sh`, which
compiles `tests/golden/gen/ops.c` against Strata's ggml (`third_party/llama.cpp/ggml`) and runs it
on the model files. Re-running `run.sh` reproduces these bytes.

Those bytes are what ggml's SSE2 paths made. `run.sh` compiles ggml with `-mno-avx -mno-avx2
-mno-avx512f -mno-fma -mno-sse3` and refuses to write anything when the compiler still defines a
SIMD macro wider than `__SSE2__`, the SIMD macro of the x86-64 baseline that every x86-64 target
defines. So `ggml_vec_swiglu_f32` of `ggml-cpu/vec.cpp` takes its `__SSE2__` branch, and all 640
words of `swiglu.bin` come from the `__m128` `ggml_v_expf` and `ggml_v_silu` of `ggml-cpu/vec.h`.
Had `__AVX512F__` and `__AVX512DQ__` been defined it would take the `__m512` pair of those
overloads, and with `__AVX2__` and `__FMA__` defined the `__m256` pair; each pair is a different
polynomial, and each moves every output word. `GGML_SIMD` of `ggml-cpu/simd-mappings.h`, the macro
ggml's f32 vector helpers are built on, is defined there only in its `__AVX512F__`, `__AVX__` and
`__SSE3__` branches, and none of those macros is defined, so it is off.

The one value not made by ggml is the second output array of a matvec case: each of its rows is
dequantized with ggml's `ggml_get_type_traits(type)->to_float` and then dotted with the input
vector in `double`, which is what the case's `vec_dot_type` column and the Matvec accuracy table
below are about.

## Case framing

Cases back to back, little-endian, no padding. One case is `16 + a_bytes + 4 × vector_elements +
4 × output_values` bytes, where `a_bytes` is `ggml_row_size(type_id, vector_elements ×
row_count)`:

| field | width | meaning |
| --- | --- | --- |
| `type_id` | `u32` | the ggml/GGUF tensor type id of operand a, 0 (F32) for RMSNorm and SwiGLU |
| `vector_elements` | `u32` | elements of operand b, and of one row of operand a |
| `row_count` | `u32` | rows of operand a: 1 for RMSNorm and SwiGLU, 16 for a matvec case |
| `output_values` | `u32` | f32 values in the output section |
| operand a | `a_bytes` | the model's own block bytes of `row_count` rows from element 0 of the named tensor; for RMSNorm the norm weight and for SwiGLU the gate vector, both f32 |
| operand b | `vector_elements` × 4 bytes | the vector RMSNorm normalizes, the input vector of a matvec case, the up vector of SwiGLU |
| output | `output_values` × 4 bytes | ggml's result; for a matvec case, ggml's `row_count` values followed by the `row_count` exact dot products |

`vector_elements` is 2560, `qwen4exp.embedding_length`, for RMSNorm and for every matvec case, and
640, `qwen4exp.expert_feed_forward_length`, for the SwiGLU case.

## Cases

README
	printf '| file | op | operand a | element range | vector elements | rows | operand a type | ggml call |\n'
	printf '| --- | --- | --- | --- | --- | --- | --- | --- |\n'
} > "$out_ops/README.md"
"$build/ops" "$out_ops" "$model_dir"/*-00001-of-00002.gguf "$model_dir"/*-00002-of-00002.gguf \
	>> "$out_ops/README.md"

printf '\nStrata commit: `%s`\n' "$(git -C "$strata" rev-parse HEAD)" >> "$out_ops/README.md"
```

## Appendix B: measured command output

Every block below is the output of the command printed on its `$` line, from this session: the
scratch copy at `$TMPDIR/t063` (`HEAD` = `692c739`, `run.sh` = Appendix A) unless the line says
otherwise. The row labels are the ones §2, §4, §6 and §8 cite.

Row A. `-mcpu=` and `-march=` in compile mode, on `$TMPDIR/t.c` = `int main(void) { return 0; }`.
```
$ printf "\n" | zig c++ -mcpu=baseline -E -dM -
zig: error: unsupported option '-mcpu=' for target 'x86_64-pc-linux-gnu'
$ zig cc -mcpu=x86-64 -c t.c -o t.o
info: available CPUs for architecture 'x86_64':
 alderlake
 amdfam10
$ zig cc -march=x86-64 -c t.c -o t.o
info: available CPUs for architecture 'x86_64':
 alderlake
 amdfam10
$ zig cc -march=native -c t.c -o t.o; echo $?
exit=0
```

Rows 1-5. The SIMD macros of the target, `printf "\n" | zig cc <flags> -E -dM -` piped through
the same two filters: `grep -E "$GREP"` with
`GREP=^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$`, then `sed s/#define.//;s/ 1//`.
(the row labels below are the ones §2, §4 and §8 cite).
```
row 1: DEFAULT: no flag
  __SSE2_MATH__ __SSE2__ __SSE_MATH__ __SSE__ 
row 2: -march=native
  __AVX2__ __AVX512BF16__ __AVX512BITALG__ __AVX512BW__ __AVX512CD__ __AVX512DQ__ __AVX512F__ __AVX512IFMA__ __AVX512VBMI2__ __AVX512VBMI__ __AVX512VL__ __AVX512VNNI__ __AVX512VPOPCNTDQ__ __AVX__ __FMA__ __SSE2_MATH__ __SSE2__ __SSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__ __SSE_MATH__ __SSE__ __SSSE3__ 
row 3: -march=native -mno-avx -mno-avx2 -mno-avx512f -mno-fma
  __SSE2_MATH__ __SSE2__ __SSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__ __SSE_MATH__ __SSE__ __SSSE3__ 
row 4: -march=native -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3
  __SSE2_MATH__ __SSE2__ __SSE_MATH__ __SSE__ 
row 5: -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3
  __SSE2_MATH__ __SSE2__ __SSE_MATH__ __SSE__ 
attribution, on top of -march=native:
  -mno-avx alone:      __SSE2_MATH__ __SSE2__ __SSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__ __SSE_MATH__ __SSE__ __SSSE3__ 
  -mno-avx512f alone:  __AVX2__ __AVX__ __FMA__ __SSE2_MATH__ __SSE2__ __SSE3__ __SSE4A__ __SSE4_1__ __SSE4_2__ __SSE_MATH__ __SSE__ __SSSE3__ 
```

Row F. `__AMX*__` is not dropped by the five flags (`-march=sapphirerapids` stands for a compiler
told to target a CPU by name; the same grep as rows 1-5).
```
$ printf "\n" | zig cc -march=sapphirerapids -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -E -dM -
__AMX_BF16__ __AMX_INT8__ __AMX_TILE__ __SSE2_MATH__ __SSE2__ __SSE_MATH__ __SSE__ 
```

Row G. Occurrences of each macro over the 20 `.c`/`.cpp` files `run.sh` compiles (`grep -c`,
summed; headers are not in this count), and the one `__BMI2__` line of those files.
```
__SSE3__      1
__AVX__       7
__AVX2__      27
__AVX512F__   16
__FMA__       5
__F16C__      3
__AMX_INT8__  6
__BMI__       0
__BMI2__      1
__POPCNT__    0
__LZCNT__     0
$ cd ggml/src && grep -n "__BMI2__" ggml-cpu/ggml-cpu.c
3708:#if defined(__BMI2__)
```

Row C. The generator run and the tree after it, in the scratch copy with Appendix A applied.
```
$ rm -rf "${TMPDIR:-/tmp}/golden-gen" && time bash tests/golden/gen/run.sh; echo $?

real	0m0.812s
user	0m0.453s
sys	0m0.440s
exit=0
$ time bash tests/golden/gen/run.sh; echo $?

real	0m0.813s
user	0m0.433s
sys	0m0.471s
exit=0
$ wc -l tests/golden/gen/run.sh tests/golden/ops/README.md
  175 tests/golden/gen/run.sh
   93 tests/golden/ops/README.md
  268 total
$ git show HEAD:tests/golden/gen/run.sh | wc -l; git show HEAD:tests/golden/ops/README.md | wc -l
146
82
$ git status --porcelain tests/golden
 M tests/golden/gen/run.sh
 M tests/golden/ops/README.md
$ git diff --numstat -- tests/golden
37	8	tests/golden/gen/run.sh
11	0	tests/golden/ops/README.md
```

Row D. The guard refusals, D1 (`-mavx2`), D2 (`-mavx512f`) and D3 (`-mno-sse -mno-sse2`): `run.sh`
copied beside itself with one flag added to `cflags`, run, then removed. They reach §4.2 C2 and C3.
```
$ sed 's/-mno-sse3 -ffp-contract=off/-mno-sse3 -mavx2 -ffp-contract=off/' run.sh > probe.sh
$ time bash tests/golden/gen/probe.sh; echo $?
run.sh: -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -mavx2 -ffp-contract=off -ffunction-sections -fdata-sections -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/include -I/home/erik/.local/state/factory/tmp/planner-T-063-20261122T222954Z/golden-gen must define __SSE2__ and no wider SIMD macro. It defines:
#define __AVX2__ 1
#define __AVX__ 1
#define __SSE2_MATH__ 1
#define __SSE2__ 1
#define __SSE3__ 1
#define __SSE4_1__ 1
#define __SSE4_2__ 1
#define __SSE_MATH__ 1
#define __SSE__ 1
#define __SSSE3__ 1

real	0m0.020s
user	0m0.010s
sys	0m0.010s
exit=1

$ sed 's/-mno-sse3 -ffp-contract=off/-mno-sse3 -mavx512f -ffp-contract=off/' run.sh > probe.sh
$ time bash tests/golden/gen/probe.sh; echo $?
run.sh: -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -mavx512f -ffp-contract=off -ffunction-sections -fdata-sections -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/include -I/home/erik/.local/state/factory/tmp/planner-T-063-20261122T222954Z/golden-gen must define __SSE2__ and no wider SIMD macro. It defines:
#define __AVX2__ 1
#define __AVX512F__ 1
#define __AVX__ 1
#define __FMA__ 1
#define __SSE2_MATH__ 1
#define __SSE2__ 1
#define __SSE3__ 1
#define __SSE4_1__ 1
#define __SSE4_2__ 1
#define __SSE_MATH__ 1
#define __SSE__ 1
#define __SSSE3__ 1

real	0m0.020s
user	0m0.009s
sys	0m0.011s
exit=1

$ sed 's/-mno-sse3 -ffp-contract=off/-mno-sse3 -mno-sse -mno-sse2 -ffp-contract=off/' run.sh > probe.sh
$ time bash tests/golden/gen/probe.sh; echo $?
run.sh: -O2 -mno-avx -mno-avx2 -mno-avx512f -mno-fma -mno-sse3 -mno-sse -mno-sse2 -ffp-contract=off -ffunction-sections -fdata-sections -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src -I/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/include -I/home/erik/.local/state/factory/tmp/planner-T-063-20261122T222954Z/golden-gen must define __SSE2__ and no wider SIMD macro. It defines:

real	0m0.019s
user	0m0.013s
sys	0m0.006s
exit=1

$ git status --porcelain tests/golden   # unchanged by the three refusals
 M tests/golden/gen/run.sh
 M tests/golden/ops/README.md
```

Row E. The 27 tracked files under `tests/golden/` that are not `run.sh` or a README:
regenerated sha256 (16 hex), `git show HEAD:` sha256 (16 hex), path.
```
119c3a5bdaaa9e50  119c3a5bdaaa9e50  tests/golden/dequantize_test.zig
740c2a244ffcfc88  740c2a244ffcfc88  tests/golden/framing_test.zig
a0c05c604d105d13  a0c05c604d105d13  tests/golden/gen/dequant.c
1d04baeadd0f229c  1d04baeadd0f229c  tests/golden/gen/ops.c
2cf772dcf1a6dec0  2cf772dcf1a6dec0  tests/golden/ops/matvec.bin
61c52a2856e2ed7c  61c52a2856e2ed7c  tests/golden/ops/rms_norm.bin
8864179e6c102499  8864179e6c102499  tests/golden/ops/swiglu.bin
96967eaa6db259ea  96967eaa6db259ea  tests/golden/ops_test.zig
b79267b9b7c34755  b79267b9b7c34755  tests/golden/quant/bf16.bin
f2a26a5cebe714c8  f2a26a5cebe714c8  tests/golden/quant/f16.bin
6d00db0ee72d8473  6d00db0ee72d8473  tests/golden/quant/f32.bin
cc5d3f6b24d69dd6  cc5d3f6b24d69dd6  tests/golden/quant/iq2_s.bin
54058600d3731d8c  54058600d3731d8c  tests/golden/quant/iq3_s.bin
5b4f2845c9b465bd  5b4f2845c9b465bd  tests/golden/quant/iq3_xxs.bin
e8473778f1f9924d  e8473778f1f9924d  tests/golden/quant/iq4_nl.bin
c03592dd657d1947  c03592dd657d1947  tests/golden/quant/iq4_xs.bin
0557af1602a9f045  0557af1602a9f045  tests/golden/quant/q2_0.bin
42012bb60dc92667  42012bb60dc92667  tests/golden/quant/q4_k.bin
0fa3d15d5f64ed44  0fa3d15d5f64ed44  tests/golden/quant/q5_k.bin
046d503441e92b66  046d503441e92b66  tests/golden/quant/q6_k.bin
208ddbcbce4ff06e  208ddbcbce4ff06e  tests/golden/quant/q8_0.bin
e1aa1473412b0552  e1aa1473412b0552  tests/golden/quant/tables/iq2s_grid.bin
bd1af4945a1717c6  bd1af4945a1717c6  tests/golden/quant/tables/iq3s_grid.bin
46e35f5a997efdee  46e35f5a997efdee  tests/golden/quant/tables/iq3xxs_grid.bin
5ac9831b2e30eb28  5ac9831b2e30eb28  tests/golden/quant/tables/kmask_iq2xs.bin
a76742a603f8beca  a76742a603f8beca  tests/golden/quant/tables/ksigns_iq2xs.bin
772998118dff3c77  772998118dff3c77  tests/golden/sample.zig
$ for f in $(git ls-files tests/golden | grep -vE "run.sh$|README.md$"); do [ "$(sha256sum "$f" | cut -d" " -f1)" = "$(git show HEAD:"$f" | sha256sum | cut -d" " -f1)" ] && echo same || echo "DIFF $f"; done | sort | uniq -c
     27 same
$ git diff --stat -- tests/golden/quant
(no output)
```

Row B. The guard accepting the array as Appendix A leaves it: the `$build/macros.txt` the run of
row C wrote, and the greps of §7 items 7 and 9 on the regenerated files.
```
$ bash tests/golden/gen/run.sh > /dev/null 2>&1; echo $?   # the row D probes left their own macros.txt behind
0
$ grep -E "^#define __[A-Z0-9_]*(SSE|AVX|FMA|AMX)[A-Z0-9_]*__ 1$" "${TMPDIR:-/tmp}/golden-gen/macros.txt"
#define __SSE2_MATH__ 1
#define __SSE2__ 1
#define __SSE_MATH__ 1
#define __SSE__ 1
$ grep -c "mno-avx512f" tests/golden/ops/README.md; grep -c "__SSE2__" tests/golden/ops/README.md
1
2
$ grep -c "no SIMD path" tests/golden/ops/README.md; grep -c "no SIMD path" tests/golden/gen/run.sh; grep -c mcpu tests/golden/gen/run.sh
0
0
0
$ grep -nE "T-[0-9]{3}" tests/golden/gen/run.sh tests/golden/ops/README.md; echo $?
exit=1
```

Row H. `fitness/run.sh "$TMPDIR/t063" "$TMPDIR/fit"`, Appendix A applied, no `.zig` line
changed: the header of its table and the `.metrics` of the JSON it writes.
```
### Fitness: all gates pass
files=37 functions=190 tests=278 loc=14364 fn_lines_max=48 line_length_max=100 asserts=322 assert_density=2.064516129032258 density_functions=155 recursive_fns=0 usize_count=0 todo_count=0 history_refs=0 parse_errors=0 unbounded_loops=0 swallowed_errors=0 allocation_sites=3 vacuous_asserts=0 layer_violations=0 import_cycles=0 unlisted_areas=0 alloc_untested_files=0 fuzz_tests=5 unreferenced_files=0 unregistered_files=0 build_ok=1 test_ok=1 fmt_ok=1 dependencies=0 inspect_real_ok=1 mutation_ok=null fuzz_ok=1 fuzz_edges=639
```

Row I. `fitness/mutate.sh "$TMPDIR/t063" "$TMPDIR/mut" HEAD` in the same copy: its Mutation line.
```
### Mutation: not applicable (no src/ or tests/ line changed since `HEAD` is mutable: only test blocks, `comptime` blocks, `/// Test helper` bodies, declarations and asserts changed)
```

Row J. The ggml line numbers the prose of Appendix A cites, copied from `grep -n` in
/home/erik/Documents/gits/Strata/third_party/llama.cpp/ggml/src.
```
$ grep -n "defined(__AVX512F__) && defined(__AVX512DQ__)\|defined(__AVX2__) && defined(__FMA__)\|defined(__SSE2__)" ggml-cpu/vec.cpp
382:#if defined(__AVX512F__) && defined(__AVX512DQ__)
386:#elif defined(__AVX2__) && defined(__FMA__)
390:#elif defined(__SSE2__)
419:#if defined(__AVX512F__) && defined(__AVX512DQ__)
423:#elif defined(__AVX2__) && defined(__FMA__)
427:#elif defined(__SSE2__)
460:#if defined(__AVX512F__) && defined(__AVX512DQ__)
467:#elif defined(__AVX2__) && defined(__FMA__)
479:#elif defined(__SSE2__)
534:#if defined(__AVX512F__) && defined(__AVX512DQ__)
541:#elif defined(__AVX2__) && defined(__FMA__)
552:#elif defined(__SSE2__)
$ grep -n "^#elif defined(__SSE2__) // __AVX2__ / __ARM_NEON$" ggml-cpu/vec.h
1264:#elif defined(__SSE2__) // __AVX2__ / __ARM_NEON
$ grep -n "^inline static __m128 ggml_v_expf\|^inline static __m128 ggml_v_silu" ggml-cpu/vec.h
1278:inline static __m128 ggml_v_expf(__m128 x) {
1309:inline static __m128 ggml_v_silu(__m128 x) {
$ grep -n "^#elif defined(__AVX512F__)\|^#elif defined(__AVX__)\|^#elif defined(__SSE3__)" ggml-cpu/simd-mappings.h
446:#elif defined(__AVX512F__)
581:#elif defined(__AVX__)
900:#elif defined(__SSE3__)
$ grep -n "int ggml_cpu_has_sse3\|int ggml_cpu_has_bmi2" ggml-cpu/ggml-cpu.c
3707:int ggml_cpu_has_bmi2(void) {
3779:int ggml_cpu_has_sse3(void) {
$ stat -c "%s %n" tests/golden/ops/swiglu.bin   # in the worktree, not the reference tree
7696 /home/erik/.local/state/factory/worktrees/T-063/tests/golden/ops/swiglu.bin
$ sed -n "17,22p" tests/golden/ops/README.md   # the case framing, in the worktree
## Case framing

Cases back to back, little-endian, no padding. One case is `16 + a_bytes + 4 × vector_elements +
4 × output_values` bytes, where `a_bytes` is `ggml_row_size(type_id, vector_elements ×
row_count)`:

$ grep -n "vector_elements | u32\|output_values | u32\|swiglu" tests/golden/ops/README.md | head -4
26:| `vector_elements` | `u32` | elements of operand b, and of one row of operand a |
28:| `output_values` | `u32` | f32 values in the output section |
```

## Appendix C: the same run with an empty Zig compile cache

A from-scratch build of every object, to size step 4 and §4.2 C4. `ZIG_GLOBAL_CACHE_DIR` points
at an empty directory; the flag set is Appendix A's.

```
$ rm -rf "${TMPDIR:-/tmp}/golden-gen" && time env ZIG_GLOBAL_CACHE_DIR="$TMPDIR/coldcache" bash tests/golden/gen/run.sh; echo $?

real	0m10.727s
user	0m41.398s
sys	0m4.465s
exit=0
$ for f in $(git ls-files tests/golden | grep -vE "run.sh$|README.md$"); do [ "$(sha256sum "$f" | cut -d" " -f1)" = "$(git show HEAD:"$f" | sha256sum | cut -d" " -f1)" ] && echo same || echo "DIFF $f"; done | sort | uniq -c
     27 same
(the first run of the generator in this session, also after the flag edit and with a cold
model page cache, measured `real 0m22.877s`; the objects it built were the same ones.)
```
