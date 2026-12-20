"""Join one PID's Monado trace with positive display feedback. No inference from submission."""

import csv
import json
from collections import Counter
from math import ceil
from pathlib import Path
import re
from statistics import median
import sys

folder = Path(sys.argv[1])
log = (folder / "service.err").read_text(errors="replace")
(prefix,) = folder.glob("*_wsi.csv")


def read(key):
    p = prefix.with_name(prefix.name.removesuffix("wsi.csv") + key + ".csv")
    if not p.is_file():
        return []
    with p.open() as f:
        return [
            r for r in csv.DictReader(f) if None not in r.values() and None not in r
        ]


def stats(values):
    v = sorted(values)
    return (
        dict(
            n=len(v), p50=round(median(v), 3), p95=round(v[ceil(len(v) * 0.95) - 1], 3)
        )
        if v
        else None
    )


period = float(re.search(r"estimated_frame_period:\s*([0-9.]+)ms", log)[1])
report = json.loads((folder / "report.json").read_text())
if report.get("stage") != "complete" or report.get("failure"):
    sys.exit("Incomplete replay")
hz = report.get("benchSettings", {}).get("XRT_MACOS_REFRESH_RATE_HZ")
if hz and abs(period - 1000 / int(hz)) > 0.04:
    sys.exit("Logged period differs from requested refresh")
if "4000x2040" not in log:
    sys.exit("No 4000x2040 display confirmation")
app = {
    int(r["client_frame_id"]): r
    for r in read("app_pacing")
    if r["event"] == "gpu_done" and r["session_id"] == "1"
}
source = {
    int(r["system_frame_id"]): int(r["client_frame_id"])
    for r in read("client_frame_map")
    if int(r["client_frame_id"]) > 0
}
checkpoints = [
    source.get(int(x)) for x in re.findall(r"Replay stereo frame=(\d+)", log)
]
if len(checkpoints) != 3 or None in checkpoints:
    sys.exit("Need three mapped replay checkpoints for comparable windows")
passes = {int(r["frame_id"]): r for r in read("compositor_gpu_pass")}
gpu = {
    int(r["frame_id"]): (int(r["end_ns"]) - int(r["start_ns"])) / 1e6
    for r in read("compositor_gpu")
    if int(r["end_ns"]) > int(r["start_ns"])
}
wsi = read("wsi")
submits = {
    int(r["frame_id"]): r
    for r in wsi
    if r["event"] == "submit" and int(r["result"]) >= 0
}
feedback = {
    int(r["frame_id"]): int(r["actual_present_ns"])
    for r in wsi
    if r["event"] == "feedback" and int(r["actual_present_ns"]) > 0
}
callbacks = re.findall(
    r"wsi-metal-present: drawable=\d+ requested_s=([\d.]+) presented_s=([\d.]+)", log
)
# Only accept unambiguous containment in the host submit interval.
matched = {}
for requested, presented in callbacks:
    t = round(float(requested) * 1e9)
    candidates = [
        f for f, r in submits.items() if int(r["begin_ns"]) <= t <= int(r["end_ns"])
    ]
    if len(candidates) == 1:
        f = candidates[0]
        matched[f] = round(float(presented) * 1e9) if f not in matched else 0
if callbacks:
    feedback = {f: t for f, t in matched.items() if t > 0}
out = {
    "period_ms": period,
    "feedback": "Metal" if callbacks else "WSI feedback",
    "windows": [],
}
for c in checkpoints[:2]:
    ids = sorted(f for f in submits if c + 11 <= source.get(f, -1) <= c + 70)
    shown = [f for f in ids if feedback.get(f, 0) > int(submits[f]["begin_ns"])]
    times = [feedback[f] for f in shown]
    intervals = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
    result = dict(
        submitted=len(ids),
        mapped_clients=len({source[f] for f in ids}),
        valid_feedback=len(shown),
        app_draw_ms=stats(
            int(r["draw_actual_ns"]) / 1e6
            for i, r in app.items()
            if c + 11 <= i <= c + 70
        ),
        app_gpu_done_interval_ms=stats(
            (int(app[i]["event_ns"]) - int(app[i - 1]["event_ns"])) / 1e6
            for i in range(c + 11, c + 71)
            if i in app and i - 1 in app
        ),
        compositor_gpu_ms=stats(gpu[f] for f in ids if f in gpu),
        mesh_modes=Counter(passes[f]["mesh_mode"] for f in ids if f in passes),
    )
    if len(times) >= 2 and min(intervals) > 0:
        result.update(
            distinct_presented_clients=len({source[f] for f in shown}),
            submit_to_display_ms=stats(
                (feedback[f] - int(submits[f]["begin_ns"])) / 1e6 for f in shown
            ),
            requested_motion_shown=sum(
                float(passes[f]["motion_scale"]) > 0 for f in shown if f in passes
            )
            if all(f in passes for f in shown)
            else None,
        )
        if len(ids) == len(shown) and ids[-1] - ids[0] + 1 == len(ids):
            result.update(
                display_interval_ms=stats(intervals),
                estimated_empty_refreshes=sum(
                    max(0, round(v / period) - 1) for v in intervals
                ),
            )
    out["windows"].append(result)
print(json.dumps(out, indent=2))
