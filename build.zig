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
    const golden_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/framing_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    golden_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(golden_tests).step);

    // The same samples, read by a test module rooted in `tests/golden/` and handed `src/` as the
    // module root `src/quant.zig`, which is where the dequantizers and the size table meet them.
    const dequantize_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/dequantize_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    dequantize_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(dequantize_tests).step);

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

    // What the CPU op goldens of `tests/golden/ops/` *are*: the case tables' byte ranges, the
    // refusals of the case reader `tests/golden/sample.zig` implements, and the bit-for-bit pins
    // of the files and their output sections. `tests/golden/compare.zig` holds the case tables and
    // the comparison helpers, reached by a relative `@import`, and the name `quant` comes from the
    // quant area root for the reason the note above `quant_module` gives.
    const ops_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/ops_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    ops_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(ops_tests).step);

    // The comparison tests, one module per op file of `src/ops/`: each hands the operands of its
    // own golden case to that op and compares what it writes with the bytes ggml wrote, so an op
    // task changes its own test file and at most `tests/golden/compare.zig`. Each of the three
    // takes `ops_module` under both names: `src/ops/matvec.zig` imports `src/quant/dequantize.zig`
    // by path, so the `ops` module already roots every file `quant_module` roots, and Zig keeps one
    // file in one module - while `compare.zig` and `sample.zig`, which all three reach, import the
    // name `quant` to price a case's sections with.
    const rms_norm_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/rms_norm_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    rms_norm_tests.root_module.addImport("ops", ops_module);
    rms_norm_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(rms_norm_tests).step);

    const swiglu_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/swiglu_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    swiglu_tests.root_module.addImport("ops", ops_module);
    swiglu_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(swiglu_tests).step);

    const matvec_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/matvec_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    matvec_tests.root_module.addImport("ops", ops_module);
    matvec_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(matvec_tests).step);

    // The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
    // `sample.zig`: what each case declares, the byte ranges the generated file gives its three
    // sections, the refusals of that framing's reader, and the checksum pins of the file and of one
    // case's three sections. `sample.zig` is reached by a relative `@import` as it is in the
    // modules above, and the name `quant` comes from the quant area root because `sample.zig`
    // imports it.
    const mrope_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/mrope_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    mrope_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(mrope_tests).step);

    // The MoE router golden of `tests/golden/ops/router.bin`, also read through the second op
    // framing of `tests/golden/sample.zig`; it is rooted here and nowhere else.
    const router_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/router_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    router_tests.root_module.addImport("quant", quant_module);
    test_step.dependOn(&b.addRunArtifact(router_tests).step);

    // The rope golden of `tests/golden/ops/mrope.bin`, read through the second op framing of
    // `tests/golden/sample.zig` and handed to `src/ops/rope.zig`; it is rooted here and nowhere
    // else, and it takes the name `quant` from the ops area root because `sample.zig` imports it
    // and the ops module already roots every file the quant module roots.
    const rope_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/rope_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    rope_tests.root_module.addImport("ops", ops_module);
    rope_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(rope_tests).step);

    // The MoE router golden of `tests/golden/ops/router.bin` handed to `src/ops/router.zig`: the
    // ids and the weights of both cases compared with what the op writes. It is rooted here and
    // nowhere else, and it takes the name `quant` from the ops area root because `sample.zig`
    // imports it and the ops module already roots every file the quant module roots.
    const router_gate_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/moe_router_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    router_gate_tests.root_module.addImport("ops", ops_module);
    router_gate_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(router_gate_tests).step);

    // The DeltaNet conv1d golden of `tests/golden/ops/conv1d.bin` handed to
    // `src/ops/conv1d.zig`: the 128 outputs of both cases compared bit for bit with what ggml
    // wrote, and the state the op leaves. It is rooted here and nowhere else, and it takes the
    // name `quant` from the ops area root because `sample.zig` imports it and the ops module
    // already roots every file the quant module roots.
    const conv1d_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/golden/conv1d_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    conv1d_tests.root_module.addImport("ops", ops_module);
    conv1d_tests.root_module.addImport("quant", ops_module);
    test_step.dependOn(&b.addRunArtifact(conv1d_tests).step);
}
