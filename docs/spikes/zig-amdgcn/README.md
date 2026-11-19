# Spike: Zig kernels on gfx1101 through HIP

Human work queue item 2 (`docs/ROADMAP.md`), done 2026-11-19 on the factory host: Zig 0.17.0,
ROCm/HIP 7.2.4, RX 7800 XT (gfx1101). **Result: feasible, with no C code and no ROCm
toolchain at build time.** This is reference code for M6, not product code: it does not follow
TigerStyle and is not built by `build.zig`.

## Build and run

```sh
zig build-lib -dynamic -target amdgcn-amdhsa-none -mcpu=gfx1101 -O ReleaseFast \
    matvec.zig -femit-bin=matvec.co
zig build-exe matvec_host.zig -O ReleaseSafe -lc -L/opt/rocm/lib -lamdhip64 -rpath /opt/rocm/lib
./matvec_host
# matvec 8192x2560: worst abs error vs f64 7.96e-6; 248 us per launch = 338 GB/s
```

## What it shows

- **Kernels:** `export fn ... callconv(.amdgcn_kernel)` with `[*]addrspace(.global)` pointer
  arguments, and `@workGroupId`, `@workGroupSize`, `@workItemId`. Zig emits a code object with
  correct HSA metadata (kernel-argument size, wave32, VGPR/SGPR counts, LDS size).
- **Linking:** `zig build-lib -dynamic` links the code object itself. ROCm's `ld.lld -shared`
  works as well, but it isn't needed.
- **Host:** about 15 `extern fn hip*` declarations against `libamdhip64.so`, with no
  `@cImport`. The code object is embedded with `@embedFile` and loaded with
  `hipModuleLoadData`, then launched with `hipModuleLaunchKernel`, with `kernelParams` as an
  array of pointers to the arguments.
- **Device choice:** HIP lists two devices, the 7800 XT (gfx1101) and the Ryzen's integrated
  GPU (gfx1036). Taking the first device that accepts the gfx1101 code object picks the right
  one, without depending on device order.
- **LDS:** `var partial: [256]f32 addrspace(.shared)` becomes workgroup memory
  (`group_segment_fixed_size: 1024`).
- **LLVM intrinsics:** `extern fn @"llvm.amdgcn.readfirstlane.i32"(i32) i32` works for any
  amdgcn intrinsic.

## Pitfalls

1. **A bare `llvm.amdgcn.s.barrier` is not `__syncthreads()`.** LLVM marks it as touching no
   memory, so LDS loads and stores move across it. The first matvec gave an error of 4.3
   instead of 1e-5. HIP puts workgroup fences around the barrier, and Zig 0.17 has no `@fence`,
   so use inline assembly with a memory clobber:
   `asm volatile ("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: .{ .memory = true });`
2. **No implicit FMA.** Zig emitted `v_mul_f32` and `v_add_f32` for `sum += w * x`, not
   `v_fma_f32`. That is good for bit-exactness against the CPU reference, but fast kernels must
   use `@mulAdd` on purpose.
3. **VRAM is full while Strata runs.** 16.40 of 17.16 GB were in use and about 760 MB free.
   Tier-2 GPU benchmarks need Strata's `--vram-reserve-mib` (human work queue item 6).
4. **Measurements are shared with Strata.** Bandwidth was 237-338 GB/s across runs, depending
   on what Strata was doing (the ceiling is about 620 GB/s). Treat these as "it works", not as
   roofline numbers; real ones need the exclusive window (item 3).

## Still open for M6

Not tested: f16 and packed integer math (`v_dot4`, WMMA), several kernels per code object
built from `build.zig` (`b.addLibrary` with an amdgcn target, emitted and embedded), streams
and events, and launch overhead at decode-sized work. None of these looks risky after this
spike.
