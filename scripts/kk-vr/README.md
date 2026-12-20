# KosmicKrisp VR evidence ledger · 20 December 2026

Apple M5 MacBook Air, 10 GPU cores, Metal 4, arm64, macOS 27.2.1 (26B131), AC power.
All new measurements are offscreen. No change to the installed runtime or other checkouts.
The last section covers operator-only headset testing.

**[Updated M5 results and reproduction](followup.md)** cover the subsequent
compute optimization and corrected graphics timestamp ordering. The original
tables below describe the first two commits. The current driver manifest
is `build/kk-vr/20261220/followup/orderedts.json`. Use it for new headset
comparisons. The earlier `final.json` remains the previous control.

## Decision

Keep KK for implicit foveation and as the graphics WSI integration target.
Retain MVK as a control and an unfoveated option. Prefer MVK for isolated
fresh optical flow and depth work on this machine if compatible. Neither
the normal mesh test nor these ASW tests decide which driver delivers
more distinct game frames. No new evidence justifies changing DXMT,
DXVK game defaults, interop, pacing, refresh policy or presentation mode.

### Primary result

Stereo colour ASW, 2000 × 2040 per eye. Times are ms as **p50 / p95**
with population SD in parentheses. Four processes per driver, 30 fresh
and 30 repeat samples each per phase, n=120 per cell. Pooling measures
within-run and between-run variation. The samples are serially correlated.

| Measurement | Local baseline | Both changes | MVK 1.4.2 |
| --- | --- | --- | --- |
| Fresh, queries off | 1.770 / 1.810 (.025) | 1.770 / 1.813 (.026) | 1.288 / 1.338 (.028) |
| Repeat, queries off | 1.001 / 1.054 (.027) | .705 / .750 (.027) | .756 / .791 (.045) |
| Fresh, seven writes | 2.165 / 2.205 (.020) | 1.920 / 1.964 (.030) | 1.354 / 1.383 (.020) |
| Repeat, seven writes | 1.435 / 1.473 (.026) | .902 / .934 (.026) | .814 / .867 (.034) |
| GPU ingest/flow bracket | 1.795 / 1.828 (.017) | 1.624 / 1.644 (.017) | .982 / .991 (.007) |
| GPU warp bracket | 1.115 / 1.167 (.031) | .585 / .600 (.018) | .448 / .535 (.024) |

Source run `asw-1797757639704576000`. Host timing ends after completion and
command buffer release, before query readback. The simulated timestamps
advance at 45→90 Hz. There is no real-time sleep. The GPU brackets cover
different portions of the work from the host clock.

* Fresh profiling cost was .395 ms KK and .066 ms MVK. The excess .329 ms
  explains 41% of the .811 ms **instrumented host** gap. Repeat costs were
  .434 and .058 ms. The excess .376 ms explains 61% of .621 ms. These
  are differences of medians, not per-query constants. After both changes
  KK's premiums are .149 and .197 ms.
* Query-free repeat improves .296 ms (30%). Fresh is flat. Instrumented
  fresh improves .245 ms and repeat .534 ms. At one repeat per fresh frame,
  the sum of query-free medians falls from 2.772 to 2.475 ms vs 2.045 ms MVK.
  This is an illustrative pair, not an FPS estimate.
* Fresh median CPU recording including allocation and end was .052 ms KK
  vs .007 MVK. Submission was .003 vs .080. Waiting for queue idle took
  1.709 vs 1.201. Repeat recording/submission/wait was .035/.003/.960 vs
  .003/.049/.708. Drivers encode at different times. Waiting includes queue
  delay, GPU execution and host wakeup. Shorter vkQueueSubmit alone says little.

### Reproduction against installed binaries

A separate interleaved five-way run `asw-1797757796482419000` gave these
medians (n=60 each). The original unmodified Catch2 binary also reproduced
the result in reverse order pairs, saved in `stock.log`.

| Build | Fresh off | Repeat off | Fresh on | Repeat on |
| --- | ---: | ---: | ---: | ---: |
| Installed KK | 1.763 | 1.000 | 2.161 | 1.435 |
| CI KK 9b8a68d11a1b | 1.755 | .996 | 2.161 | 1.423 |
| Local KK 9b8a68d11a1b | 1.772 | 1.012 | 2.170 | 1.431 |
| Local KK with both changes | 1.777 | .700 | 1.915 | .904 |
| MVK | 1.291 | .742 | 1.341 | .828 |

The installed package label `upstream-20261217-2b65a3187` includes a
**Monado** revision. The KK library embeds Mesa 27.0.0-devel
`git-3141ff5b82`. Neither the local Mesa repository nor the fork commit
lookup resolved that abbreviation. Exact installed build flags and full
Mesa SHA remain unknown. The local control matches the available CI tip
and timing, not necessarily that binary's source. KK reported a 41.667 ns
timestamp period vs MVK 1 ns, both with 64 valid bits. Raw driverVersion
on the local KK and MVK probes was 109457507 and 10402 respectively.

## Experimental attribution

### Shared timestamp resolves · df7032c7065

The benchmark resets nine entries and writes seven timestamps. In
`kk_CmdWriteTimestamp2`, the default performance preset takes one relaxed
sample per compute encoder and reuses it. Each write also dispatches a
sentinel write. Each destination used to issue a Metal counter resolve,
since the existing range merge requires adjacent **source** indices too.
Precise timestamps wait for earlier work and use independent indices.
Adjacent precise writes can therefore be cheaper than relaxed writes.
A relaxed sample cannot distinguish work within one compute encoder.
No preset or sample placement changed.

1. Removing just the repeated sentinel dispatches failed to improve
   instrumented repeats (1.430 → 1.443 ms) or seven bottom writes
   (.966 → 1.007 ms). Discarded. See `asw-1797729589430373000` and
   `query-1797729583204372000`.
2. For at least three destinations of one relaxed sample, resolve its first
   value and copy eight bytes to each other slot after a BLIT→BLIT queue
   barrier with alias visibility. The query BO remains owned by the pool.
   The existing reset and result-copy waits cover the BLIT stage. Render
   and precise samples and shorter lists use the original path. None of
   the query writes, availability rules or existing barriers were removed.
3. In `query-1797729628272647000` (120 samples) reset-only took .291/.290
   ms before/after, two bottom writes .405/.403, seven .946/.387,
   16 1.955/.491 and 64 4.244/.760. Seven top and compute writes each
   fell from about .679 to .385. The test always resets 64 slots and
   checks results after completion. Short tests vary with power state.
4. In `asw-1797729632928431000` (120 samples), instrumented fresh/repeat
   went from 2.160/1.430 to 1.922/1.190. Baseline with only
   `KK_EMULATION=performance,+precise_timestamps` gave 2.074/1.359.
   The GPU warp bracket alone fell from 1.098 to .882 with the copy change
   while uninstrumented repeats stayed near 1.01. This isolates profiling
   work inside the reported duration. Trace counts below support the cause.

[MoltenVK 1.4.2 query implementation](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/MoltenVK/MoltenVK/GPUObjects/MVKQueryPool.mm#L340-L424)
can resolve a sample-buffer range on host retrieval and has a separate
device-copy path. Its no-counter fallback records completion time. The
trace here shows GPU counter samples. Host retrieval lies outside the timed
submission, so relative costs may differ for synchronous consumers.
No MVK code was incorporated.

### Repeated frame warp · 564124f92bb

KK called NIR loop unrolling with a zero default budget. The synthetic
warp includes a four-candidate motion search with constant offsets and
conditional verification in Monado's `depth_mesh_asw_color.frag`. Allowing
up to four iterations exposes constant offsets and independent taps to
Metal while preserving NIR's cost checks and explicit loop controls.
This applies to KK shaders generally. Other workloads may trade code size
and compilation time for throughput.

* With the timestamp change held fixed, limits 0/4/8/16 yielded
  1.002/.715/.701/.708 ms uninstrumented repeat and 1.768/1.771/1.766/1.766
  fresh (60 samples, `asw-1797729905373714000`). A separate 32 trial
  gave 1.000 → .716, n=120. Limits through 128 produced identical warp
  MSL hashes to 4. Kept the smallest successful limit.
* Comparing the generated shader set in `shaders.log` and
  `u4-shaders.log`, only two fragment variants changed, growing from
  33064/33000 to 46867/46803 bytes. Compute flow and filter MSL hashes
  stayed fixed. Metal instruction scheduling, register pressure and
  occupancy remain unmeasured. Source length alone cannot establish them.
* The final synthetic repeat read back from **both eyes**, 32,640,000
  bytes, matched byte for byte on baseline, resolve-only and combined KK.
  SHA-256 was `8b28c5877d07ab640b3462a6059df907a4674f46b114af7da44d9ffcb64f0cf8`.

### Fresh frames and depth

In `stage-1797729711698525000` repeat only the selected production
overwrite dispatch four extra times at each matching site on each eye,
with write-after-write barriers before the extra dispatches. The original
consumer barrier remains. Subtract the ordinary fresh median and divide
by four. These marginal costs include barriers and changed overlap.
They do not partition a frame exactly. 60 fresh samples per variant.

| Extra work per stereo fresh frame | KK ms | MVK ms |
| --- | ---: | ---: |
| Luminance extraction | .041 | .043 |
| Pyramid downsampling | .020 | .040 |
| Two-level optical flow | 1.035 | .628 |
| Motion filtering | .382 | .264 |

Flow and filtering explain the scale of the .47 ms fresh gap. The
specific hardware or compiler reason for their lower efficiency remains
open. Do not attribute it to descriptor handling or register pressure
without another controlled change. In `groups-1797757624152567000`
changing just those two colour kernels and matching dispatch dimensions
gave 8×8, 8×4, 16×8, 16×16 fresh medians 1.746/1.792/1.708/1.733 KK
vs 1.290/1.342/1.220/1.293 MVK. 16×8 is a Monado experiment worth
repeating. It does not explain the driver gap. Monado was left untouched.

Depth tests alternate moving cards, add 10 mm target translation and
use the shared render prepass. Full target per eye, 60 samples per cell.
Fresh includes mesh generation and reprojection. Reuse measures reprojection
with cached inputs. The difference is not a pure mesh timer.

| Mode | Local KK fresh/repeat | Combined KK | MVK |
| --- | --- | --- | --- |
| Depth only, decimation 1 | 4.951/1.746 | 4.955/1.745 | 3.639/1.471 |
| Depth ASW, decimation 1 | 25.464/1.828 | 25.541/1.825 | 17.298/1.518 |
| Depth ASW, default decimation 2 | 8.110/1.487 | 8.143/1.493 | 5.740/1.308 |

See `all-1797730053643625000` and `default-1797730163149934000`.
The default fresh result leaves little serial margin at 120 Hz even
before distortion and game competition. Do not enable depth ASW by
default on the strength of this test.

### Ordinary graphics and throughput

`rotation-1797757742344967000` drives Monado's graphics projection fast
path with two views, identity distortion mesh, shared square 2000²
RGBA16 UNORM gradient source, 4000 × 2040 target. Yaw is .05 radians.
Two queries are the normal frame brackets even with pass profiling off.
The zero-query variant intercepts only timestamp and reset in the scratch
fixture. No production call changes. n=120 per row and driver, p50/p95 ms.

| Graphics case | Baseline | Combined | MVK |
| --- | --- | --- | --- |
| BGRA8 sRGB mesh, zero queries | 1.291/1.319 | 1.292/1.312 | .942/1.418 |
| BGRA8 sRGB yaw, zero queries | 1.312/1.330 | 1.313/1.351 | 1.143/1.466 |
| BGRA8 sRGB yaw, two queries | 1.481/1.503 | 1.484/1.520 | 1.010/1.465 |
| RGBA16 UNORM yaw, zero queries | 1.324/1.436 | 1.316/1.394 | 1.461/1.537 |

KK has an ordinary graphics cost in some cases, including about .17 ms
for two timestamps here. MVK has variable tails and the order reverses
in the 16-bit yaw run. The lower MVK median with two queries is not
evidence for negative query cost. Neither patch materially changes mesh
performance. This is a shader path test without the real lens mesh or WSI.

In `micro-1797730250384403000`, one empty submission took .022/.024/.015
ms (baseline/final/MVK), vs .014 native Metal. Fullscreen RGBA8 linear
draw took .366/.360/.357. Eight render/compute switches with small
draws, dispatches and barriers took .574/.566/.505. Thirty-two ordered
tiny compute dispatches took .277/.277/.562. Tests of barriers alone do
not measure synchronization of real producers. Simple sampling, storage,
gather or fixed submit overhead fails to explain the full ASW deficit.

With eight in-flight slots recycled by fences, fullscreen draws sustained
.151/.151/.149 ms per submission and bilinear compute .144/.145/.144.
These are 60 block averages of 32 submissions after 160 warmups per
process. There is no idle between measured blocks. Eight-submit batches
drained to idle cost .171/.167/.170 ms per bilinear dispatch vs .169
native Metal, whose GPU span per dispatch was .143 ms. Native uses a
tracked Metal queue and constant sampler. No pipelined ASW claim is
made because a single fixture mutates shared history and descriptors.

## Method and limitations

The original Catch2 test times fence completion. The scratch ASW version
uses steady_clock around recording, vkQueueSubmit, queue idle and cleanup.
Columns record, submit and wait are separate medians. Zero indicates an
unmeasured component for bracket-only and unsplit tests. Depth keeps
the fixture finish helper. ASW warms 60 pairs then measures 30 pairs
per phase. Graphics uses 60/30 frames, depth 30/30 pairs, serial micro
30/30 batches and native 60/30. Pipelines are created before timing.
The runner reverses driver order on alternating rounds and cases. With
odd driver counts the middle position stays fixed. p95 uses nearest rank.
No pipeline cache purge, frequency lock or cold compilation comparison.
AC power and pmset thermal reports were recorded. No thermal warning was
observed. Instruments showed multiple GPU performance states.

At quarter, approximately half and full stereo pixel counts the dimensions
per eye were 1000×1020, 1414×1442 and 2000×2040. Micro uses double width.
The normal sweep gave combined KK query-free fresh/repeat medians of
3.026/.922, 1.758/.683 and 1.780/.717. With 300 warmup pairs and the
query phase first, results changed substantially. See
`long-1797730167777263000` for this sensitivity check.

| Pixels | Baseline | Combined | MVK |
| --- | --- | --- | --- |
| Quarter | .812/.416 | .803/.342 | 1.010/.444 |
| Half | 1.105/.605 | 1.080/.451 | 1.153/.555 |
| Full | 1.776/1.008 | 1.783/.695 | 1.296/.746 |

Warmup and phase order changed together. The smaller cases cannot
support a reliable fixed intercept or a driver ranking. The main full
resolution finding survived the longer run and independent rebuilds.

### Trace cross-check

Metal System Trace recorded 1260 TimestampCounterResolve events on KK
and 447 with both patches. MVK showed 1260 Record GPU Counter Sample
BlitEncoder events. In the queries-on phase, median fresh Compute
channel sums were 1.528/1.523/1.003 ms and repeat Fragment sums were
.784/.476/.472 ms for base/final/MVK. Channels overlap. Frame alignment
is inferred from the alternating last 30 pairs ending at frame 373.
See `trace-summary.txt`, the exported XML tables and the three .trace
bundles. GPU counter and performance-state exports did not yield reliable
per-shader occupancy. No frame capture or register-level attribution
was established.

The traced baseline host medians rose to 1.906/1.087 ms off and
2.800/1.996 on. Traced MVK off was 1.476/.806. Traced final off was
an anomalous 3.594/1.384. Use untraced runs for change estimates.
Revisit Monado's historical per-pass budgets and cross-driver GPU
comparisons where timestamp counts differ or relaxed writes share an
encoder. Deferred readback still incurs GPU writes. Even with pass
profiling off the two frame brackets can matter. Existing observations
of cadence and valid presentation feedback stand on their own. There
is no basis here for subtracting a constant from historical timings.

### Correctness and independent builds

Both commits rebuilt from separate archives. Each passed 2179 assertions
in 10 focused cases. The same focused tests passed on combined KK with
both performance and conformance presets. In `asw-1797757960593281000`
(n=60), baseline / rebuilt resolve / rebuilt combined medians were
1.000/1.004/.697 ms for repeat off, 1.430/1.204/.905 for repeat on and
2.163/1.928/1.919 for fresh on.

The full non-hidden suite passed 33/35 on baseline, resolve and combined,
with the same seven failures in tests_render_camera.cpp lines 524, 525,
529, 530 (pending storage) and tests_render_output.cpp lines 286, 288,
289 (private blocked slot). MVK passed 35/35. See *-suite.log.
The query probe checks monotonicity, cross-pool scattered writes,
availability, device WAIT copy vs host values and reset within one
command buffer. KK checks passed including precise and conformance runs.
The final Metal debug layer check logged no errors. MVK failed the
extra device-copy assertion with zero device value and availability
despite available host data (`mvk-check.log`). Cause unresolved. ASW
uses host retrieval. No full CTS, game shader corpus or headset coverage.

## Reproducing the measurements

Run from the Mesa root on this Mac. The durable local snapshot is
`build/kk-vr/20261220` (ignored). [results.csv](results.csv) consolidates
run summaries in ms. Use the directory column to locate each experiment,
including exploratory runs. Each directory contains samples.csv in ns,
summary.csv, meta.json with binary SHA-256 and source context, and process
logs with driver settings. Earlier scratch paths under /private/tmp/kkvr20
may expire. The snapshot contains relocated base, fan (resolve trial)
and final manifests and libraries, probes, shader dumps, hashes.txt,
stock.log, build logs and Monado patches. Use the independent rebuild
run for commit-specific checks.

Monado arm64 RelWithDebInfo was 72d1e0af4ccbc16d68915d7b5f24acdb4e4a595f
plus local edits saved as monado-wip.patch (git diff HEAD SHA-256
e39c37d80bb2773aea7a8528524a70f41a115be0160274d6662808b01d166cbc).
The loader was Homebrew 1.4.363.0. Mesa release builds used Meson
1.12.1, Ninja 1.13.2, Apple Clang 21 C/C++, LLVM 23.1.7 Objective-C
and threshold-foveation install-api2 0.6.0, checkout
7265ebc54f754253f99fff6daf869dedebefdd8e. See driver.sh for exact
Meson switches. No installation step is needed.

```bash
H="$PWD/scripts/kk-vr"
E="$PWD/build/kk-vr/20261220"
M="$HOME/Code/monado-2"
B="$M/build/arm64"
V=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
I="$HOME/Code/Builds/upstream-20261217-2b65a3187/kosmickrisp/macos-arm64/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json"
C="$HOME/Library/Application Support/Threshold XR/Components/kosmickrisp/ci-9b8a68d11a1b/macos-arm64/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json"
VK_DRIVER_FILES="$I" XRT_COMPOSITOR_COMPUTE=0 "$B/tests/tests_render_compute" '[.asw_benchmark]'
python3 "$H/run.py" "$E" asw 4 "base=$E/base.json" "final=$E/final.json" "mvk=$V"
python3 "$H/run.py" "$E" asw 2 "installed=$I" "ci=$C" "base=$E/base.json" "final=$E/final.json" "mvk=$V"
```

For fresh builds use an existing matching Monado Ninja build with the
local shaders and objects already compiled. prepare.py checks three
source hashes and relinks modified scratch fixtures using Ninja's command
listing. It does not build in the Monado directory. The driver builds
use git archive and the local Homebrew and Mesa Python environments.

```bash
W=$(mktemp -d)
bash "$H/driver.sh" "$W/base" 9b8a68d11a1b47709df8095665e9b79f75609e62
bash "$H/driver.sh" "$W/first" df7032c70653af99581c69eb440cee56d29a86f0
bash "$H/driver.sh" "$W/final" 564124f92bb44f6379a5ff1b08a58ba08daac139
icd=obj/src/kosmickrisp/vulkan/kosmickrisp_mesa_devenv_icd.aarch64.json
A="$W/base/$icd"
R="$W/first/$icd"
F="$W/final/$icd"
bash "$H/build.sh" "$W"
python3 "$H/prepare.py" "$M" "$W"
python3 "$H/run.py" "$W" asw 4 "base=$A" "first=$R" "final=$F" "mvk=$V"
for suite in all long default rotation groups stage query; do
  python3 "$H/run.py" "$W" "$suite" 2 "base=$A" "final=$F" "mvk=$V"
done
python3 "$H/run.py" "$W" micro 2 "base=$A" "final=$F" "mvk=$V" metal=native
python3 "$H/run.py" "$W" verify 1 "first=$R" "final=$F" "final+precise=$F" "final+conformance=$F"
for preset in performance conformance; do
  KK_EMULATION="$preset" XRT_COMPOSITOR_COMPUTE=0 VK_DRIVER_FILES="$F" \
    "$B/tests/tests_render_compute" '[asw_graphics],[timestamps],[render_depth_mesh],[foveation],[.asw_benchmark]'
done
for variant in base first final; do
  VR_WIDTH=2000 VR_HEIGHT=2040 VR_OUTPUT="$W/$variant.raw" XRT_COMPOSITOR_COMPUTE=0 \
    VK_DRIVER_FILES="$W/$variant/$icd" "$W/probe" '[.asw_benchmark]'
done
shasum -a 256 "$W"/*.raw
```

For a separate diagnostic capture with Xcode Instruments access use
a new output name per driver. The existing exports can be reanalysed
directly with the last command.

```bash
OUT="$W/metal"
xcrun xctrace record --template 'Metal System Trace' --output "$OUT.trace" --time-limit 5s \
  --env VK_DRIVER_FILES="$A" --env XRT_COMPOSITOR_COMPUTE=0 --target-stdout "$OUT.log" \
  --launch -- "$B/tests/tests_render_compute" '[.asw_benchmark]'
for key in metal-gpu-intervals metal-application-encoders-list; do
  xcrun xctrace export --input "$OUT.trace" --xpath "/trace-toc/run[@number='1']/data/table[@schema='$key']" > "$W/$key.xml"
done
python3 "$H/trace.py" "$E" '' final- mvk-
```

## Operator-only headset comparison

No headset or active game was launched in this investigation. The private
Monado replay build uses 1e110627dd5bde55feb40602a1aab257f514736d with
the src difference from eeacc34e77177e590a9382cae9907dd8177b5db4 to
the current ASW tree applied in scratch. The built service and asw2.patch
are in the snapshot. To rebuild separately use the command below.

```bash
bash "$H/replay-build.sh" "$W"
# Service at "$W/replay-build/src/xrt/targets/service/monado-service"
```

The launcher depends on the local Threshold XR Regression/probe.py
and helper scripts recorded in hashes.txt. It checks the launcher and
session-20261125-001925/session.jsonl hashes and service capabilities.
Use an idle installed service, unlocked desktop, connected PS VR2 and
signed-in Steam for HL2. Use a unique output directory per run. This
example prints the configuration. Only the headset operator should add
`--execute` to run with disposable game copies and a temporary per-run
launchd service. Leave installed agents, runtime and games unchanged.

```bash
D="/private/tmp/kk-hl2-90-colour-$(date +%s)"
python3 "$H/headset.py" "$D" "$E/followup/orderedts.json" "$E/monado-service" hl2vr 90 colour --profile
# After operator execution with tracing
python3 "$H/analyze.py" "$D"
```

* Start with graphics WSI 4000×2040 and no foveation. Use hl2vr and
  openbrush, 90 and 120 Hz. Swap the compositor manifest between
  "$E/base.json", "$E/followup/orderedts.json" and "$V". Keep the DXVK client and
  scene fixed. Reverse the order for successive repetitions. Check the
  actual selected driver, target, period and replay segment (25–27 s)
  in logs. Compare matched windows and repeat across thermal states.
* Use normal for ordinary pacing, half for forced half rate without
  motion, colour for forced motion and depth for requested depth support.
  Require matching bridge support, actual projection depth and recorded
  mesh mode 3 before crediting depth ASW. A game may supply no depth.
  Repeat HL2 with --fixed for matched client-side KK implicit foveation.
  Require pass-map evidence. This does not test MVK implicit foveation.
* First collect pacing traces without --profile. Repeat with --profile
  for mesh mode, motion and pass timings. Use --no-trace separately
  to check launcher-level perturbation. It lacks the CSVs for analyze.py.
* The analyser requires a completed run and three mapped checkpoints.
  It reports two windows of client IDs +11 through +70, application draw
  and GPU-done intervals, compositor GPU time and successful submissions.
  Only positive feedback after submit start counts. Metal callback
  requests must match a unique submit interval. Distinct presented clients
  count source IDs with feedback. Positive motion scale counts **requested**
  synthesis on displayed frames. Pixel-level verification is still needed
  for actual synthesized frames. Submit-to-display excludes input latency.
  Estimated missed refreshes require contiguous submissions and complete
  increasing feedback. With missing feedback leave physical outcomes open.
* Smoke checks against existing ~/Code/Builds/psvr2-bench-20261219
  unlockedOff6 and awake3 logs yielded 175 and zero valid first-window
  feedback records respectively. Incomplete unlocked6 was rejected.
  See analysis-*.json. These are parser checks only.
