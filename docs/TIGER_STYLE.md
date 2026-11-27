# TigerStyle for this project

A condensed version of [TigerBeetle's TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md),
adapted to this factory. The design goals, in order: **safety, performance, developer
experience.** Every rule below says how it is enforced: by a **fitness function** (automated,
blocks approval) or by the **evaluator** (judgment).

## Safety

- **Simple, explicit control flow. No recursion.** All executions must be bounded.
  *Fitness: `no-recursion` (any call cycle, direct or mutual, that the analyzer can resolve).*
- **Put a limit on everything.** Every loop and every queue has a fixed upper bound, named as a
  constant. Where a loop cannot terminate (an event loop), assert that, and mark the line with
  an `// unbounded: <why>` comment. *Fitness: `bounded-loops` (no unmarked `while (true)`);
  evaluator for every other loop.*
- **Explicitly-sized integers** (`u32`, `i64`) instead of `usize`, except where std forces
  `usize` at an API boundary. *Fitness (advisory trend): `explicit-int-sizes`.*
- **Assertions: at least two per function on average.** Assert arguments, return values,
  preconditions, postconditions and invariants. A function must not run blind. *Fitness:
  `assertion-density`; the evaluator checks that the assertions are meaningful.*
  - **Pair assertions:** check a property in at least two places, e.g. before writing and
    after reading.
  - **Assert the positive and the negative space:** what you expect, and what you do not.
  - **Split compound assertions:** `assert(a); assert(b);` over `assert(a and b);`.
  - **Assert compile-time relationships** with `comptime assert(...)`, e.g. sizes and
    constant relationships.
  - Assertions catch programmer errors. Operating errors (bad input, I/O failure) are handled
    as errors, never asserted away.
- **Static allocation:** allocate at startup; no dynamic allocation after initialization.
  *Evaluator; fitness (advisory trend): `allocation-sites`.*
- **Smallest possible scope** for every variable. Declare and compute values close to their use.
  *Evaluator.*
- **Functions of at most 70 lines.** Push `if`s up and `for`s down: the parent function keeps
  control flow, helpers stay pure and leaf-like. *Fitness: `function-length`.*
- **All compiler warnings matter; handle every error.** No ignored error unions. *Fitness:
  `build`, `handled-errors` (no `catch {}`); evaluator.*
- **State invariants positively:** `if (index < length)` over `if (!(index >= length))`.
- **No external dependencies.** The standard library and the Zig toolchain only. *Fitness:
  `zero-dependencies`.*

## Performance

- **Think about performance at design time**, with napkin math over the four resources
  (network, disk, memory, CPU) and their two characteristics (bandwidth, latency).
- **Batch** work to amortize costs. Separate the control plane from the data plane.
- **Optimize the slowest resource first**, after compensating for how often it is used.
- **Be explicit** at call sites rather than relying on the compiler to infer intent.

## Developer experience

- **Naming:** `snake_case` for functions, variables and files. Types are `PascalCase`. No
  abbreviations (`index`, not `idx`). Units and qualifiers go last, sorted by descending
  significance: `latency_ms_max`, not `max_latency_ms`. Prefer names of equal length for
  related variables (`source`/`target` over `src`/`dest`).
- **Get the nouns and verbs right.** A good name says what the thing is and how it is used.
- **Comments are sentences** that explain *why*, not *what*. They describe the code as it is,
  not how it came to be: no task ids, review rounds, mutants or retro history in `src/`
  ("as of T-018", "the evaluator found", "counted, not derived"). That history lives in the run
  journals and goes stale in code. Comment the non-obvious line, not every line: a doc comment
  on each public declaration says what it is for, and a line comment explains a *why* the code
  cannot. Every comment is a claim a reader must be able to trust, so write fewer, shorter ones.
  *Fitness: `comment-ratio`.*
- **Cite ported code by file and function, never by line number:** one doc-comment line such as
  `Ported from ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32.` Line numbers go stale with
  every upstream edit; a function name can be grepped. *Fitness: `line-citations-never-grow`,
  `symbols-never-grow`.*
- **Off-by-one:** `index` is 0-based, `count` is 1-based, `size` is in bytes. Keep them
  distinct in names and in arithmetic. Use `@divExact`, `@divFloor` or `@divTrunc` to show
  intent.
- **Formatting:** `zig fmt`, at most 100 columns per line. *Fitness: `format`, `line-length`.*
- **Simpler return types:** `void` over `bool` over `u64` over `?u64` over `!u64`.
- **Pass large structs by `*const`**, and initialize larger structs in place through an out
  pointer.
- **Order matters:** put the important things near the top of a file. `main` first.

## Evaluator checklist

The evaluator judges what the fitness functions cannot:

1. Every loop has a bound, and every buffer and queue has a named limit.
2. Assertions are meaningful: preconditions, postconditions, invariants, paired where data
   crosses a boundary. None are tautologies.
3. No allocation after initialization, unless the plan explicitly justifies it.
4. Errors are handled, not swallowed. Invalid input is an error, not an assertion.
5. Names follow the naming rules above. Units are explicit.
6. Tests cover the negative space: invalid input, limits, boundaries.
7. Comments explain why, about the code as it is now. No commented-out code, no task or review
   history, no comment that restates the line it sits on, no line-by-line narration of the
   reference. Deleting a comment is a valid fix.

## Example

```zig
/// A fixed-capacity FIFO queue. Capacity is a comptime limit: no allocation, ever.
pub fn RingBuffer(comptime T: type, comptime capacity: u32) type {
    comptime assert(capacity > 0);
    comptime assert(std.math.isPowerOfTwo(capacity));

    return struct {
        items: [capacity]T = undefined,
        head: u32 = 0,
        count: u32 = 0,

        const Self = @This();

        pub fn push(self: *Self, item: T) error{Full}!void {
            assert(self.count <= capacity);
            if (self.count == capacity) return error.Full;
            self.items[(self.head + self.count) % capacity] = item;
            self.count += 1;
            assert(self.count <= capacity);
        }
    };
}
```
