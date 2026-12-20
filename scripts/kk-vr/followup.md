# M5 follow-up · 20 December 2026

This updates the [first investigation](README.md) with longer warmups,
graphics controls and two additional changes. All times are ms. All tests
were offscreen with the same Monado WIP, Mac, build options and loader.
[Follow-up results](followup.csv) contain n, component medians, total
p50/p95 and population SD. Paths in that CSV are relative to the original
local snapshot `build/kk-vr/20261220`. Process logs, samples.csv (ns) and
meta.json (including environment context and SHA-256) are in each directory.
Use the case name and directory together. Diagnostic probes with shorter
shaders deliberately change workload and cannot establish image equivalence.

## Current result

Four interleaved processes per driver, 300 fresh/repeat pairs of warmup
then 30 measured pairs per phase per process. Original phase order, n=120
per cell, p50 / p95. See `followup/ordered/steady-1797759094461732000`.

| Stereo 2000 × 2040 per eye | Original KK | Previous KK | Current KK | MVK 1.4.2 |
| --- | --- | --- | --- | --- |
| Fresh off | 1.775 / 1.820 | 1.777 / 1.821 | 1.443 / 1.483 | 1.291 / 1.345 |
| Repeat off | 1.001 / 1.054 | .694 / .762 | .702 / .775 | .754 / .795 |
| Fresh on | 2.157 / 2.192 | 1.917 / 1.967 | 1.576 / 1.630 | 1.356 / 1.419 |
| Repeat on | 1.421 / 1.461 | .888 / .939 | .898 / .942 | .814 / .865 |
| GPU ingest and flow | 1.794 / 1.835 | 1.625 / 1.651 | 1.275 / 1.306 | .983 / .994 |
| GPU warp | 1.107 / 1.146 | .584 / .604 | .585 / .604 | .449 / .468 |

The query-free sum of medians for one fresh and one repeat is 2.146 ms
vs 2.776 originally and 2.045 on MVK. This closes about 86% of the
original pair gap. A median sum is only a comparison of serialized costs.
No game frame rate or presentation inference follows. Repeat alone varied
slightly across runs. The new compute pass shows no consistent repeat gain.

The old ledger's **final** manifest remains the previous KK control.
The builds are identified as follows.

| Label | Mesa revision | Snapshot manifest |
| --- | --- | --- |
| base | 9b8a68d11a1b | base.json |
| before or kk | 564124f92bb4 | final.json |
| late | c0e07d4d1e5fb79cbc0ab6cb6b4ac56631850630 | followup/late.json |
| orderedts | a15062322c6f7b3981e0e6bf587971a795c90945 | followup/orderedts.json |

## Why optical flow and filtering improved

The M5 keeps KK_WORKAROUND_2, which emits a 64-bit counter around a
surviving loop to avoid a Metal compiler crash. The M5 device setup
re-enables this workaround even if index 2 was requested off. The first
environment-only A/B was therefore a null control. The generated flow
shader retained the inner 3-tap loop and the filter its 5-tap loop.

In isolated diagnostic builds, changing to a 32-bit guard or an unguarded
native loop moved fresh p50 from 1.767 to 1.685 or 1.480. Their p95s
were unstable at 3.011 and 2.421. A compiler unroll pragma gave 1.772.
Neither shortening the general loop limit nor dropping the crash
workaround is suitable. Forcing only short loops suggested a useful
direction. See `followup/asw-1797758469493299000` and
`followup/asw-1797758549421031000`. These trials changed optimizer
opportunities too. They cannot price the counter arithmetic alone.

**c0e07d4d1e5** runs one late NIR unroll pass at the compute optimization
fixed point. Only small innermost texture loops with exact known counts,
no explicit loop control and cost at most 64 receive the hint. It reuses
NIR's existing iteration limit. NIR counts back edges, so four can allow
a five-tap body. The normal optimization loop cleans up constant branches
before type inference. An earlier candidate doing only partial cleanup
emitted invalid MSL in two depth tests and was discarded. All remaining
loops retain the existing workaround.

With the debug dumps split at each Mesa shader header and trimmed to the
last closing brace, four of 38 emitted sections changed. The two flow
copies grew from 144473 to 248203 characters and retained 10 vs 18
guarded loops. Filter grew from 25954 to 49150 and retained one vs two.
See `followup/before.log` and `late.log`. Extra source and possible
compilation cost are real tradeoffs. Register counts, occupancy and
cold-start cost were not established. Other game shaders need coverage.

Using the four extra overwrite dispatches per site from the original
stage test with 300 warmups, n=60, in
`followup/kernels-1797758909534149000`:

| Fresh work | Previous | Compiler change |
| --- | ---: | ---: |
| Normal | 1.776 | 1.444 |
| Four extra flow passes | 5.906 | 4.658 |
| Four extra filtering passes | 3.282 | 2.479 |
| Marginal flow | 1.033 | .803 |
| Marginal filtering | .377 | .259 |

The .229 and .118 ms marginal savings explain the scale of the fresh
gain. This includes synchronization and changes to overlap. The MVK
normal row in this sweep was unstable (1.717 p50, 2.539 p95), so use
the four-way result for the overall driver comparison. The original
.628/.264 marginal MVK estimates suggest flow still warrants attention.

Default depth ASW fresh improved from 8.128 / 8.255 to 6.610 / 6.745,
with reuse 1.480 / 1.524 to 1.392 / 1.426. MVK gave 5.796 / 5.841 and
1.301 / 1.355. See `followup/default-1797758959303997000`, n=60.
Unrelated full-size draw latency was .359 / .398 before and .359 / .396
after, ring throughput .153 and .152 per submission, empty .023 on both
(`micro-1797758988805027000`). Depth performance and repeat timings do
not establish usability at 120 Hz under concurrent game load.

## Ordinary distortion and load sensitivity

The original 60-frame warmup overstates the stable difference for this
fixture. At 300 warmups one BGRA8 sRGB identity stereo pass with no
queries gave .497 KK and .415 MVK. Simple single-tap and constant
controls sometimes ran more slowly than the full shader. Power state
is a plausible confounder. The machine did not expose a fixed clock.
See `followup/graphics/distort-1797758599983790000`, n=90.

To raise load without changing the render targets, the burst fixture
records six complete stereo passes per command buffer, separated by
explicit write dependencies. It keeps the vertex shader, geometry, resource
bindings, render-target clear/store and command submission path. The
fragment controls replace only the mesh fragment body. Times below are
**per six-pass submission**, n=60, queries off,
`followup/extended/burst-1797758815992975000`.

| BGRA8 sRGB | KK p50 / p95 | MVK p50 / p95 |
| --- | ---: | ---: |
| Full mesh | 1.693 / 1.705 | 1.670 / 1.686 |
| Three direct channel taps | 1.664 / 1.699 | 1.639 / 1.663 |
| One direct tap | 1.233 / 1.305 | 1.248 / 1.307 |
| Constant | 1.164 / 1.203 | 1.282 / 1.371 |

The full BGRA8 UNORM case was 1.944 / 2.277 vs 1.946 / 2.314.
The formats can also change Monado's encoding specialization. There is
no large repeatable KK-specific sRGB or mesh penalty here. Three taps cost
both drivers more than one. These results do not isolate tile traffic
or justify changing load/store actions, lens quality or filtering. Six
passes in one submission are a load control, separate from pipelined
WSI. Real PS VR2 lens geometry, other source formats, foveation and
competing DXVK work still need physical testing.

## Ordinary timestamps and the missing render dependency

Brackets use the rotational path with .05 radian yaw. Reset, top,
bottom and both cost .501, .556, .545 and .569 on previous KK vs .492
without queries (`followup/graphics/brackets-1797758585417201000`,
n=90). In six-pass runs the pair added .129 ms vs .011 on MVK
(`followup/extended/burstmarks-1797758837149768000`, n=60). Reset alone
added .007 on KK. Both timestamps have distinct time points and different
encoders, so the earlier shared-value optimization cannot merge them.
No safe two-query speedup was demonstrated.

A separate accuracy problem emerged. Single-pass GPU intervals on KK
were much shorter than expected from the load sweep. Adding an execution
dependency from ALL_GRAPHICS to ALL_COMMANDS just before the bottom
timestamp changed the GPU bracket significantly. Readback happens after
queue idle and outside host timing. All pairs must be available and
strictly increasing. The Monado application draws are otherwise identical.

| Single-pass GPU bracket | Normal | Explicit barrier |
| --- | ---: | ---: |
| Previous KK | .086 | .333 |
| Previous KK + precise_timestamps | .091 | .343 |
| MVK | .239 | .238 |
| Compiler change only | .085 | .328 |
| Current KK | .330 | .334 |
| Current KK + precise_timestamps | .342 | .342 |

First three rows n=90 from `followup/ordered/ordering-1797758964691543000`.
Last three n=60 from `followup/ordered/ordering-1797759045679658000`.
Six-pass normal intervals in the latter run were 1.617 and 1.625 on
compiler-only and current KK. The five intervening dependencies already
order much of this work. The new median single-pass wall time was .578
vs .595 before in that run. A repeat with explicit marker controls gave
.587 vs .578 and .504 vs .503 without queries
(`followup/ordered/brackets-1797759125113568000`, n=90). Some rows have
large tails. Do not count these small wall differences as a speedup.

**a15062322c6** addresses the observed missing dependency. A full-area
render pass can close via cs_end_unordered. The following out-of-pass
timestamp opens a compute encoder and triggers a dispatch. Precise
sampling orders compute work but cannot supply the missing render
dependency. The fix adds the requested prior graphics stages to the
pending execution dependency before opening that encoder. It keeps
existing barriers, precision presets, counter resolves and availability.
Top-of-pipe has no source scope. This change is scoped to timestamps
opening compute encoders. It does not guarantee precise intervals inside
an already open relaxed encoder or solve every cross-command-buffer case.

Revisit previous Monado **ordinary graphics** GPU budgets as well as
query-heavy ASW measurements. An early end sample can underreport cost
while resolve work can inflate it. Recollect matched traces. Do not
correct historical results by adding a constant. Neither effect changes
the definition of valid display feedback.

## Verification and reproduction

Each follow-up driver passed the 10 focused cases, 2179 assertions in
both presets. Each still had the seven baseline assertions in the same
two cases in the full suite. The original, compiler-only and corrected
stereo colour output had the same SHA-256 as the first investigation.
The final verify probe passed under default, precise and conformance.
The Metal debug layer graphics check logged no error. See
`followup/{late,orderedts}-*.log`, `followup/metalcheck.log` and
`verify-1797759092933348000`. No full CTS or game corpus was run.

An independent 633-target git archive build of a15062322c6 passed all
2179 focused assertions. With freshly linked probes, n=60, query-free
fresh changed from 1.786 to 1.453 ms and default depth fresh from 8.119
to 6.630. Its normal and explicitly ordered GPU medians were .32958
and .33031 ms. See `followup/recheck`, `followup/archive.log` and
`followup/archive-tests.log`. The archive build was temporary. The
retained orderedts.dylib SHA-256 is
32c8a825e47f3a110f85514ae316c6e3626c06fe43c7c107d7fa57a68c8dff54.

Run from the Mesa root. The first ledger lists build prerequisites.
Each driver build needs a fresh subdirectory. Alternatively use the
three saved manifests from the table above. The results folder is
created by prepare.py. The runner sets probe-only VR_* variables,
clears inherited driver overrides and records each process environment.

```bash
H="$PWD/scripts/kk-vr"
E="$PWD/build/kk-vr/20261220"
T="$E/followup"
M="$HOME/Code/monado-2"
V=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
W=$(mktemp -d)
bash "$H/driver.sh" "$W/previous" 564124f92bb4
bash "$H/driver.sh" "$W/compiler" c0e07d4d1e5
bash "$H/driver.sh" "$W/current" a15062322c6
icd=obj/src/kosmickrisp/vulkan/kosmickrisp_mesa_devenv_icd.aarch64.json
P="$W/previous/$icd"
L="$W/compiler/$icd"
X="$W/current/$icd"
bash "$H/build.sh" "$W"
python3 "$H/prepare.py" "$M" "$W"
python3 "$H/run.py" "$W" steady 4 "base=$E/base.json" "before=$P" "orderedts=$X" "mvk=$V"
for suite in kernels default micro; do
  python3 "$H/run.py" "$W" "$suite" 2 "before=$P" "late=$L" "mvk=$V"
done
for suite in distort burst brackets burstmarks; do
  python3 "$H/run.py" "$W" "$suite" 3 "before=$P" "orderedts=$X" "mvk=$V"
done
python3 "$H/run.py" "$W" ordering 3 "late=$L" "late+precise=$L" "orderedts=$X" "orderedts+precise=$X" "mvk=$V"
python3 "$H/run.py" "$W" verify 1 "current=$X" "current+precise=$X" "current+conformance=$X"
for variant in previous compiler current; do
  VR_WIDTH=2000 VR_HEIGHT=2040 VR_OUTPUT="$W/$variant.raw" MESA_SHADER_CACHE_DISABLE=true \
    MESA_KK_DEBUG=msl XRT_COMPOSITOR_COMPUTE=0 VK_DRIVER_FILES="$W/$variant/$icd" \
    "$W/probe" '[.asw_benchmark]' > "$W/$variant.log" 2>&1
done
shasum -a 256 "$W"/*.raw
```

For operator-only replay use the [headset instructions](README.md#operator-only-headset-comparison)
with `$T/orderedts.json` as current KK. Keep `$E/final.json` as the
previous control. Prioritize query-free host comparisons, valid WSI
feedback and counting distinct displayed client frames. A fresh test of
default depth ASW, fixed foveation and game contention remains necessary.
