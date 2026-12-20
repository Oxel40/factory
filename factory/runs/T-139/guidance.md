## Guidance received 2026-12-18

### T-139: `app forward` runs every layer: the attention mixer in the walk

asked: 2026-12-14T05:38:37Z
reason: the evaluator needs guidance

Run journal: `factory/runs/T-139/20261214T025054Z` (on main once the retro lands). Branch: `factory/T-139-20261214T025054Z`.

#### Question

> VERDICT: NEEDS_GUIDANCE
> 
> The change itself passes my checks: every acceptance item but one is met and measured, the round-1
> survivors are dead, and nothing in the diff is wrong. What cannot be settled by an implementer is
> the first half of acceptance item 1 — "`app forward --check` reports **all 48 layers within the
> tolerance** in `fitness/holistic/m3/README.md`, and **every route matches**" — because the model
> walk leaves the live tolerance at **block 1**, a block this task never touches, with numbers that
> are bit-identical at the task base. `fitness/holistic/m3/README.md` already says what a task in
> that position does: "A task that cannot reach this asks the humans, with the numbers it measured.
> It does not propose a looser bound itself." So the code needs no revision; the acceptance clause
> does.
> 
> ## Measured this session (my own runs, not the implementer's)
> 
> `model_path` (`src/cli/forward.zig:33`) names a directory that does not exist on this host, so no
> forward-check gate ran this round. I patched only that constant, in two scratch copies (task base
> `3e5c658` and this round's tree), built both with `zig build --prefix` and ran
> `app forward --check /home/erik/.local/share/factory/reference/m3` on
> `/home/erik/Documents/gits/Strata/data/models/IQ3_S/…-00001-of-00002.gguf` (54 817 524 448 bytes).
> Both exit 0. My round-2 output is byte-identical to the paste in `round-2/implementer.md`
> (`diff` prints 0 lines), so that evidence is real.
> 
> | | task base `3e5c658` | this round | README bound (T-138 merged: `git log` shows `factory: T-138 done`) |
> | --- | --- | --- | --- |
> | layer lines with numbers | 36 of 48 (`layer 3/7/…/47 missing`, interval 4) | **48 of 48, none `missing`** | all 48 required |
> | routes | 3 `match`, 2 `reordered`, 31 `differ`, 12 `missing` | **32 `match`, 11 `reordered`, 5 `differ`** | every route `match` in order |
> | `layer 0` rel_l2 | 7.8104485826178e-8 | 7.8104485826178e-8 (identical) | ≤ 1e-3: passes |
> | `layer 1` rel_l2 | **1.194217504342637e-3** | **1.194217504342637e-3** (bit-identical) | ≤ 1e-3: **fails, and block 1 is not an attention block** |
> | `layer 2` rel_l2 | 3.314519530684321e-3 | 3.314519530684321e-3 (bit-identical) | fails |
> | worst layer | 4.0e-1 (layer 44) | 1.9e-2 (layer 46) | fails |
> 
> Of the 36 layer lines both revisions report, 3 are identical (0, 1, 2) and all 33 others moved
> strictly closer to the capture — e.g. layer 8 `2.129091882728552e-1 → 8.375059401263351e-3`, layer
> 44 `3.4966775877462475e-1 → 1.2700021069342626e-2`, layer 46 `3.260648822623959e-1 →
> 1.9146342779966363e-2`. `fitness/history.jsonl` for T-138 records `forward_layers 36`,
> `forward_routes_matched 0`; this round measures 48 and 32. The chain error is therefore born at
> block 1 — a DeltaNet + PLE block, upstream of every full-attention block (the base skipped blocks
> 3, 7, 11, …, 47) — and no change confined to wiring the attention mixer into the walk can put
> `layer 1` inside 1e-3.
> 
> ## Questions for the humans
> 
> 1. **Split acceptance item 1, or hold it?** Its wiring half is met and improved (48/48 layer lines
>    with numbers, `missing` 12 → 0; routes matching in order 0/3 → 32; every compared layer closer).
>    Its tolerance half needs block 1's chain error fixed, which is out of T-139's plan. If you
>    split it — merging this round and opening one task for the chain error — the code as it stands is
>    what I would merge.
> 2. **If the chain error becomes its own task, where does it start?** In block 1 of my run the
>    DeltaNet chain stays under 5e-6 (`0074-attn_output-1` rel_l2 4.218880192256586e-6) and the
>    router is small (`0084-ffn_moe_logits-1` 1.1586512231340393e-5,
>    `0089-ffn_moe_weights_norm-1` 5.331947646434546e-5), but the FFN path lands at
>    `0095-ffn_moe_out-1` 3.3908409875629364e-3, `0099-ffn_shexp-1` 3.249773931791966e-3 and
>    `0103-ffn_out-1` 3.3045404846327926e-3, and `0105-l_last-1` 1.194217504342637e-3. Is the suspect
>    the expert weighting, the shared expert, or an amplification the capture's own node values
>    already explain (a cancellation, not a wrong op)?
> 3. **Which model path is authoritative?** `src/cli/forward.zig:33` and `fitness/run.sh:71` (and
>    `AGENTS.md`) name `/home/erik/Documents/gits/Strata-data/models/IQ3_S/`, which does not exist;
>    the shards are at `/home/erik/Documents/gits/Strata/data/models/IQ3_S/`. Because of that,
>    `inspect_real_ok` and all five `forward-check*` rows printed `-` this round and their gates
>    (`real-model-inspect`, `forward-check-runs-gate`, `forward-layers-never-shrink`,
>    `forward-check-routes`) passed on nulls — that whole family is currently measuring nothing.
>    May an implementer edit those two constants, or is the data directory moving?
> 
> ## Nits (non-blocking)
> 
> - `src/model/testing.zig:612` (`Image_row.dims: [4]u64`) and `:689`
>   (`builder.add_tensor(row.name, &row.dims, .f32, start)`) write **four** dimensions for every
>   tensor of every model image, so no test in `src` or `tests` holds a rank-1 tensor — and the real
>   model's attention norms are exactly that: parsing `…-00001-of-00002.gguf`'s tensor-info list
>   gives `blk.3.attn_q_norm.weight` and `blk.3.attn_k_norm.weight` as `n_dims 1, dims [256]`, type
>   0. The task base died there with `assert(tensor.info.dimension_count == 2)`
>   (`src/model/attention.zig:289` at `3e5c658`) while 790 tests passed; this round deletes that
>   assert, and nothing pins that a rank-1 norm tensor is still accepted. Give `Image_row` a
>   dimension count (keep `dims: [4]u64`, add e.g. `dimensions: u8`, and pass
>   `row.dims[0..row.dimensions]` at `:689`, pricing `image_row_bytes` from the same prefix), hold
>   one image's `attn_q_norm.weight` at `n_dims 1`, and assert that block's `layer N` line carries
>   numbers instead of `missing`.
> 
> ## Notes
> 
> - Round-1 feedback items 1–8 are all addressed, and I re-planted rather than trusted:
>   (1) deleting `.attention => if (blocks.attention) |at| at.cache.reset()` (`src/model/layer.zig`)
>   fails `cli.forward_test.test.two full-attention blocks run one after the other over the walk's
>   one cache row`; (2) deleting `gpa.free(self.attention.memory)` leaks
>   (`…walks, and every layer line carries numbers… leaked 4 allocations`); (3) deleting
>   `try check_block_count(@intCast(config.block_count), refused);` fails
>   `expected error.TooManyBlocks, found error.MissingChecksum`, and
>   `src/cli/forward.zig:446-450` pins 48 accepted, 47 accepted, 49 refused;
>   (4) re-pointing the residual at the mixer
>   (`combine(wide, wide, blocks.mixer.out, …)`) fails
>   `layer 2 max_abs 1.0191696882247925e0 rel_l2 1.2252746520561811e-1` vs the printed
>   `7.410519123077393e-1 / 2.1490155899887933e-1`. The new tests assert real values
>   (`scale == 0.5`, `cache.rows == 1`, `memory.len == 47 + 9`, the whole report text, the refusal
>   text), not restatements; the mutation pass reported 20 of 20 killed and I found no gaming.
> - `assert_density` is at 2 exactly (`density_asserts 1152 / density_functions 576`). The four rank
>   asserts in `dequantize_vector` (`src/model/attention.zig:300-303`) restate what
>   `Binder::lookup` (`src/model/weights.zig:241-267`) already refuses for
>   `attn_q_norm.weight` at `{key_len, 1, 1, 1}` (`src/model/weights.zig:596`), but deleting one
>   gives 1151/576 = 1.998 and fails `assertion-density` — the floor, not the implementer, keeps
>   them. Same for `assert(check_model == 26)` at `src/cli/forward_test.zig:1523`, which restates
>   the 14 + 4 + 8 `image_*_specs` lists just above.
> - Plan-deviation audit (all four grepped): `plan.md` is 192 lines; §3 is at line 27, §6 at 88, §7
>   at 104, so Deviation 1's "§3 line 53", "§6 step C line 174" and "§7 C.4 line 575" cite lines
>   that do not exist (the real ones are plan.md:35, :92, :117-119). Its cited `plan.md:119` text
>   *is* real, and the actual printed line is `forward: 49 blocks, the capture records a residual
>   for 48` (measured by running the refusal). Its claimed contradiction is false: §3 and §6 agree,
>   since 48 ≤ 48 refuses nothing, and the task text — not the plan — is what binds, and it is met.
>   Deviation 2 (dropping `check_model == 15` for `== 26`, with the 14/4/8 split measured) is a
>   legitimate fix of a round-2 test's own broken precondition. Deviation 3 over-states its change:
>   `git diff 3e5c658 -- src` does not touch `weights.zig` at all, so nothing was "relaxed in
>   `check_model`" — the fix is the deleted `dimension_count == 2` assert in `dequantize_vector`.
>   Deviation 4 (`@embedFile` of `tests/golden/model_files/README.md` into `src/cli/forward.zig:517`)
>   is real and is exactly what `plan.md:131` dictated; I ran `bash fitness/run.sh . "$TMPDIR/gold"`
>   and `golden-regen` passes.
> - Two numbers in `round-2/implementer.md` are wrong as facts and I did not repeat them: the norm
>   tensors are `{256}`, not `{512}`/`{128}` (parsed above; `app inspect` reports
>   `attention_key_length = 256`, `head_count = 24`, `head_count_kv = 2`), and "the first one that
>   moves is the first full-attention block (`layer 1`)" is false — the base skipped blocks
>   3, 7, …, 47, so block 1 is recurrent, which is precisely why layer 1 is identical in both runs.
>   The two attention-run tests are in `src/cli/forward.zig:410` and `:433`, not
>   `src/model/attention.zig`; only `reset hands the next token…` (`src/model/attention.zig:816`)
>   and `step_one_at_zero` (`:799`) are in the model file. The round's own `## Fitness` table prints
>   `fuzz_edges 867` while the orchestrator's pass measured 844 (base 843); it is a `track` row, so
>   nothing turns on it.

#### Answer

Answered by the humans on 2026-12-18.

1. **Split it, and start again from main.** The wiring is T-139; block 1's error becomes two new
   tasks, T-167 and T-168. Do not merge or apply the 2026-12-14 branch: T-146 has since rebuilt the
   walk around a session (`src/model/session.zig`), which carves the KV caches and runs no attention
   mixer yet. T-139 is rewritten in `BACKLOG.md` without the tolerance clause: every one of the 48
   layer lines carries numbers, every block prints its route, layers 0 to 2 print the same bytes, and
   no layer the walk already ran moves away from the capture. The branch's plan and evaluations are
   the record of what the wiring needed and measured: read them, then build on main.
2. **Both, in order.** T-167 gives `--check` a mode that runs each block on the capture's own input,
   so a layer's number is that block's own error and not every earlier block's. T-168 then runs block
   1's FFN matvecs on the capture's own input nodes (the routed experts' IQ2_S and Q2_0, the shared
   expert's IQ4_XS and Q4_K), which T-158 never did, measures each stage's amplification if every op
   is exact, and settles T-158's open `hyper.combine` pairing for block 1. If the error is
   amplification and not a wrong op, it asks us with the numbers, and we set the tolerance from them.
3. **Fixed on main.** The shards are at `/home/erik/Documents/gits/Strata/data/models/IQ3_S/`, and
   `src/cli/forward.zig`, `fitness/run.sh` and `AGENTS.md` name that path. Since 2026-12-18 the
   orchestrator's gate runs also fail a gate that measured nothing, so a missing model fails
   `real-model-inspect` and the forward-check gates instead of passing on nulls.

The nit is part of the rewritten task: the synthetic image holds the attention norms at rank 1, as
the real model stores them, and the attention block's `layer N` line carries numbers.

## Resumed after a Strata engine fault (2026-12-20)

The attempt on branch `origin/factory/T-139-20261219T100721Z` stopped on a Strata engine fault, not on its work. Its product changes (15 files) are still there. Start from them, then check them as your own: main may have moved, and the last round may be unfinished.

```sh
git diff 9d1859b2bad6 origin/factory/T-139-20261219T100721Z -- src tests bench build.zig build.zig.zon | git apply
git show origin/factory/T-139-20261219T100721Z:factory/runs/T-139/  # its plan, reports and feedback
```

