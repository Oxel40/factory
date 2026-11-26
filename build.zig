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

    // The golden samples of `tests/golden/quant/` are embedded by test modules rooted in
    // `tests/golden/`, which need the size table of the format each sample declares handed to
    // them. It comes in as part of `src/quant.zig`, the area root that re-exports the table's
    // names: `src/quant.zig` imports the table file by path, so a second module rooted there
    // would put one file in two modules and no test that takes both would compile. Both test
    // modules read their samples through the shared `tests/golden/sample.zig`, whose guards name a
    // format with `from_u32` and price its block section with `row_bytes`, both re-exported by
    // this root.
    const quant_module = b.createModule(.{
        .root_source_file = b.path("src/quant.zig"),
        .target = target,
        .optimize = optimize,
    });

    // The ops of `src/ops/`, handed to the module that reads the CPU op goldens: the RMSNorm case
    // of `tests/golden/ops/rms_norm.bin` holds its two input vectors as f32 operands, and the test
    // runs `src/ops/rms_norm.zig` on them. It comes in as `src/ops.zig`, the area root that
    // re-exports the op's name, for the same reason `quant_module` does: a second module rooted at
    // `src/ops/rms_norm.zig` would put one file in two modules.
    const ops_module = b.createModule(.{
        .root_source_file = b.path("src/ops.zig"),
        .target = target,
        .optimize = optimize,
    });

    // One entry per test module rooted in `tests/golden/`, in the order of the golden set: the
    // framing of the samples and of the op files (`framing_test.zig`, `ops_test.zig`), and one file
    // per golden op, which hands that op the operands of its own case. `takes_ops` is the
    // module-graph fact, not a preference: a test file that imports the name `ops` must take the
    // name `quant` from `ops_module`, because `src/ops/matvec.zig` imports
    // `src/quant/dequantize.zig` by path, so the `ops` module already roots every file the quant
    // module roots, and Zig keeps one file in one module. The paths are spelled out in full because
    // a value read out of a `const` array by a runtime `for` is not comptime-known, and
    // `"tests/golden/" ++ root` would need it to be.
    const GoldenModule = struct { root: []const u8, takes_ops: bool };
    const golden_modules = [_]GoldenModule{
        .{ .root = "tests/golden/framing_test.zig", .takes_ops = false },
        .{ .root = "tests/golden/dequantize_test.zig", .takes_ops = false },
        .{ .root = "tests/golden/ops_test.zig", .takes_ops = false },
        .{ .root = "tests/golden/rms_norm_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/swiglu_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/matvec_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/mrope_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/router_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/conv1d_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/gdn_step_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/dense_attn_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/hc_mix_test.zig", .takes_ops = true },
        .{ .root = "tests/golden/ple_rows_test.zig", .takes_ops = false },
    };
    for (golden_modules) |module| {
        const golden_tests = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path(module.root),
                .target = target,
                .optimize = optimize,
            }),
        });
        if (module.takes_ops) {
            golden_tests.root_module.addImport("ops", ops_module);
            golden_tests.root_module.addImport("quant", ops_module);
        } else {
            golden_tests.root_module.addImport("quant", quant_module);
        }
        test_step.dependOn(&b.addRunArtifact(golden_tests).step);
    }
}
