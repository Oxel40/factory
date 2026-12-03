const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe = b.addExecutable(.{
        .name = "app",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    const tests = b.addTest(.{ .root_module = exe.root_module });
    const test_step = b.step("test", "Run all tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    // `zig build fuzz --fuzz=N` runs N generated inputs through every `std.testing.fuzz` test.
    // Its root is `src/gguf.zig`, the GGUF area root, so the step fuzzes the parser's tests and
    // nothing else. `.use_llvm = true` because Zig's own x86 backend emits no coverage counters,
    // and the fuzzer generates nothing without them (it fails with "pcs_len was zero").
    const fuzz_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/gguf.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .use_llvm = true,
    });
    const fuzz_step = b.step("fuzz", "Fuzz the GGUF parser with generated inputs");
    fuzz_step.dependOn(&b.addRunArtifact(fuzz_tests).step);

    // The ops of `src/ops/`, handed to every module that reads a golden: the RMSNorm case of
    // `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
    // runs `src/ops/rms_norm.zig` on them. It comes in as `src/ops.zig`, the area root that
    // re-exports the op's name, for the reason `golden_roots` spells out: a second module rooted at
    // `src/ops/rms_norm.zig` would put one file in two modules. It re-exports the size table's and
    // the dequantizer's names too, so this one module is all a golden test needs and the wiring
    // below has no per-file choice to make.
    const ops_module = b.createModule(.{
        .root_source_file = b.path("src/ops.zig"),
        .target = target,
        .optimize = optimize,
    });

    // One path per test module rooted in `tests/golden/`, in the order of the golden set: the
    // framing of the samples and of the op files (`framing_test.zig`, `ops_test.zig`), and one file
    // per golden op, which hands that op the operands of its own case. This list is the only owner
    // of the golden test modules, and the `referenced-files` gate reads it: its roots are exactly
    // the `.zig` paths `build.zig` spells out, so a golden test file named nowhere is a file no
    // root reaches and the gate fails on it. A new golden test is one new file and one row here.
    //
    // Both names the test files import, `ops` and `quant`, name this one module, and no row
    // carries a flag saying which wiring it wants. That is a module-graph fact, not a preference:
    // `src/ops/matvec.zig` imports `src/quant/dequantize.zig` by path, so both roots reach files of
    // the quant area and files below `src/gguf/`, and Zig keeps one file in one module: handing a
    // test module a second module rooted at `src/quant.zig` alongside it reads `error: file exists
    // in modules 'ops' and 'quant'`, which is why the area root re-exports the names of both areas
    // and this one module serves all fifteen golden tests.
    //
    // The paths are spelled out in full because a value read out of a `const` array by a runtime
    // `for` is not comptime-known, and `"tests/golden/" ++ root` would need it to be.
    const golden_roots = [_][]const u8{
        "tests/golden/framing_test.zig",
        "tests/golden/dequantize_test.zig",
        "tests/golden/ops_test.zig",
        "tests/golden/rms_norm_test.zig",
        "tests/golden/swiglu_test.zig",
        "tests/golden/matvec_test.zig",
        "tests/golden/mrope_test.zig",
        "tests/golden/router_test.zig",
        "tests/golden/conv1d_test.zig",
        "tests/golden/gdn_step_test.zig",
        "tests/golden/dense_attn_test.zig",
        "tests/golden/hc_mix_test.zig",
        "tests/golden/ple_rows_test.zig",
        "tests/golden/moe_route_test.zig",
        "tests/golden/vec_dot_test.zig",
    };
    for (golden_roots) |root| {
        const golden_tests = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path(root),
                .target = target,
                .optimize = optimize,
            }),
        });
        golden_tests.root_module.addImport("ops", ops_module);
        golden_tests.root_module.addImport("quant", ops_module);
        test_step.dependOn(&b.addRunArtifact(golden_tests).step);
    }
}
