// Spike: out[row] = dot(w[row, :], x), one 256-thread workgroup per row, reduced in LDS.
const block = 256;

extern fn @"llvm.amdgcn.readfirstlane.i32"(value: i32) i32;

/// Workgroup barrier: wait for this wave's LDS operations, then s_barrier. The memory clobber
/// keeps the compiler from moving LDS accesses across it (the bare intrinsic is IntrNoMem).
inline fn barrier() void {
    asm volatile ("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: .{ .memory = true });
}

var partial: [block]f32 addrspace(.shared) = undefined;

export fn matvec(
    w: [*]addrspace(.global) const f32,
    x: [*]addrspace(.global) const f32,
    out: [*]addrspace(.global) f32,
    columns: u32,
) callconv(.amdgcn_kernel) void {
    const row = @workGroupId(0);
    const lane = @workItemId(0);
    var sum: f32 = 0;
    var column = lane;
    while (column < columns) : (column += block) sum += w[row * columns + column] * x[column];
    partial[lane] = sum;
    barrier();
    var stride: u32 = block / 2;
    while (stride > 0) : (stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        barrier();
    }
    // A wave-uniform value through a scalar register, to show the intrinsic path works.
    const uniform_row: u32 = @bitCast(@"llvm.amdgcn.readfirstlane.i32"(@bitCast(row)));
    if (lane == 0) out[uniform_row] = partial[0];
}
