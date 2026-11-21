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

    // The golden samples of `tests/golden/quant/` are embedded by a test module rooted in
    // `tests/golden/`, which needs the size table of `src/gguf/tensor_type.zig` handed to it.
    const tensor_type_module = b.createModule(.{
        .root_source_file = b.path("src/gguf/tensor_type.zig"),
        .target = target,
        .optimize = optimize,
    });
    const golden_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/framing_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    golden_tests.root_module.addImport("tensor_type", tensor_type_module);
    test_step.dependOn(&b.addRunArtifact(golden_tests).step);

    // The same samples, read by a test module rooted in `tests/golden/` and handed `src/` as the
    // module root `src/quant.zig`, which is where the dequantizers and the size table meet them.
    const quant_module = b.createModule(.{
        .root_source_file = b.path("src/quant.zig"),
        .target = target,
        .optimize = optimize,
    });
    const dequantize_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/dequantize_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    dequantize_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(dequantize_tests).step);
}
