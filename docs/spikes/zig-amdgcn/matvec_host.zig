// Spike: launch the Zig vector_add kernel through the HIP runtime, without @cImport.
const std = @import("std");

const Error = c_int; // hipError_t; 0 is hipSuccess
const Module = ?*opaque {};
const Function = ?*opaque {};
extern fn hipInit(flags: c_uint) Error;
extern fn hipGetDeviceCount(count: *c_int) Error;
extern fn hipSetDevice(device: c_int) Error;
extern fn hipDeviceGetName(name: [*]u8, len: c_int, device: c_int) Error;
extern fn hipModuleLoadData(module: *Module, image: *const anyopaque) Error;
extern fn hipModuleGetFunction(function: *Function, module: Module, name: [*:0]const u8) Error;
extern fn hipMalloc(pointer: *?*anyopaque, size: usize) Error;
extern fn hipFree(pointer: ?*anyopaque) Error;
extern fn hipMemcpy(dst: ?*anyopaque, src: ?*const anyopaque, size: usize, kind: c_int) Error;
extern fn hipModuleLaunchKernel(f: Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, stream: ?*anyopaque, params: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) Error;
extern fn hipDeviceSynchronize() Error;
extern fn hipGetErrorString(e: Error) [*:0]const u8;
const host_to_device = 1;
const device_to_host = 2;

const code_object align(4096) = @embedFile("matvec.co").*;

fn check(e: Error, what: []const u8) !void {
    if (e == 0) return;
    std.debug.print("{s}: {s}\n", .{ what, hipGetErrorString(e) });
    return error.Hip;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    try check(hipInit(0), "hipInit");
    var device_count: c_int = 0;
    try check(hipGetDeviceCount(&device_count), "hipGetDeviceCount");
    var module: Module = null;
    var device: c_int = 0;
    while (device < device_count) : (device += 1) {
        try check(hipSetDevice(device), "hipSetDevice");
        if (hipModuleLoadData(&module, &code_object) == 0) break;
    } else return error.NoGfx1101Device;
    var function: Function = null;
    try check(hipModuleGetFunction(&function, module, "matvec"), "hipModuleGetFunction");

    const rows: u32 = 8192;
    const columns: u32 = 2560;
    const w = try gpa.alloc(f32, @as(usize, rows) * columns);
    defer gpa.free(w);
    const x = try gpa.alloc(f32, columns);
    defer gpa.free(x);
    const out = try gpa.alloc(f32, rows);
    defer gpa.free(out);
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    for (w) |*v| v.* = random.float(f32) * 2 - 1;
    for (x) |*v| v.* = random.float(f32) * 2 - 1;

    var dw: ?*anyopaque = null;
    var dx: ?*anyopaque = null;
    var dout: ?*anyopaque = null;
    try check(hipMalloc(&dw, w.len * 4), "hipMalloc w");
    try check(hipMalloc(&dx, x.len * 4), "hipMalloc x");
    try check(hipMalloc(&dout, out.len * 4), "hipMalloc out");
    defer _ = hipFree(dw);
    defer _ = hipFree(dx);
    defer _ = hipFree(dout);
    try check(hipMemcpy(dw, w.ptr, w.len * 4, host_to_device), "copy w");
    try check(hipMemcpy(dx, x.ptr, x.len * 4, host_to_device), "copy x");

    var columns_arg = columns;
    var params = [_]?*anyopaque{ @ptrCast(&dw), @ptrCast(&dx), @ptrCast(&dout), @ptrCast(&columns_arg) };
    try check(hipModuleLaunchKernel(function, rows, 1, 1, 256, 1, 1, 0, null, &params, null), "launch");
    try check(hipDeviceSynchronize(), "sync");
    const runs = 50;
    const start = std.Io.Timestamp.now(io, .awake);
    for (0..runs) |_| try check(hipModuleLaunchKernel(function, rows, 1, 1, 256, 1, 1, 0, null, &params, null), "launch");
    try check(hipDeviceSynchronize(), "sync");
    const ns: u64 = @as(u64, @intCast(start.untilNow(io, .awake).nanoseconds)) / runs;
    try check(hipMemcpy(out.ptr, dout, out.len * 4, device_to_host), "copy out");

    var worst: f64 = 0;
    for (0..rows) |r| {
        var reference: f64 = 0;
        for (0..columns) |c| reference += @as(f64, w[r * columns + c]) * @as(f64, x[c]);
        worst = @max(worst, @abs(reference - out[r]));
    }
    std.debug.print("matvec {d}x{d}: worst abs error vs f64 {e:.2}; {d} us per launch = {d:.0} GB/s\n", .{
        rows, columns, worst, ns / 1000, @as(f64, @floatFromInt(w.len * 4)) / @as(f64, @floatFromInt(ns)),
    });
    if (worst > 1e-3) return error.WrongResults;
}
