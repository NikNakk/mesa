"""Usage: run.py DIR SUITE ROUNDS label=icd.json ..."""

import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from math import ceil
from statistics import median, pstdev

base, suite, rounds, *drivers = sys.argv[1:]
if int(rounds) < 1 or not drivers:
    sys.exit(__doc__)
root = pathlib.Path(base).resolve()
out = root / (suite + "-" + str(time.time_ns()))
out.mkdir()
print(out, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def info(cmd):
    return subprocess.getoutput(cmd)


meta = {
    "os": info("sw_vers"),
    "gpu": info("system_profiler SPDisplaysDataType | head -10"),
    "git": info("git rev-parse HEAD"),
    "diff": info("git diff -- src/kosmickrisp"),
    "power": info("pmset -g batt"),
    "drivers": {},
}
micro_suites = {"verify", "query", "micro"}
exe = root / ("micro" if suite in micro_suites else "probe")
meta["exe"] = sha(exe)
meta["shaders"] = {p.name: sha(p) for p in root.glob("*.spv")}
meta["commands"] = sys.argv
meta["group_binaries"] = {p.parent.name: sha(p) for p in root.glob("group*/probe")}
meta["monado"] = info('git -C "$HOME/Code/monado-2" rev-parse HEAD')
meta["monado_diff_sha"] = info('git -C "$HOME/Code/monado-2" diff HEAD | shasum -a 256')
for arg in drivers:
    label, path = arg.split("=", 1)
    if "+" in label and label.split("+", 1)[1] not in {
        "performance",
        "precise",
        "conformance",
    }:
        sys.exit("Unknown KK preset")
    if (
        not label.replace("+", "").replace("-", "").replace("_", "").isalnum()
        or label in meta["drivers"]
    ):
        sys.exit("Use unique alphanumeric driver names")
    if path == "native":
        assert suite == "micro"
        meta["drivers"][label] = ["native", str(root / "native"), sha(root / "native")]
        continue
    p = pathlib.Path(path).resolve()
    lib = (p.parent / json.loads(p.read_text())["ICD"]["library_path"]).resolve()
    meta["drivers"][label] = [str(p), str(lib), sha(lib)]
(out / "meta.json").write_text(json.dumps(meta, indent=2))
cases = {
    "asw": [(".asw_benchmark", {})],
    "mesh": [
        ("asw_graphics", x)
        for x in [{}, {"VR_TW": "1"}, {"VR_TW": "1", "VR_QUERIES": "1"}]
    ],
    "depth": [("asw_motion", {}), ("asw_motion", {"VR_FLOW": "1"})],
}
cases["all"] = [case for group in cases.values() for case in group]
cases["long"] = [(".asw_benchmark", {"VR_LONG": "1", "VR_REVERSE": "1"})]
cases["default"] = [("asw_motion", {"VR_DEFAULT": "1", "VR_FLOW": "1"})]
cases["stage"] = [
    (".asw_benchmark", {"VR_STAGE": x})
    for x in ["normal", "luma", "pyramid", "flow", "filter"]
]
cases["groups"] = [
    (".asw_benchmark", {"VR_GROUP": name}) for name in ["8x8", "8x4", "16x8", "16x16"]
]
cases["rotation"] = [
    ("asw_graphics", env)
    for env in [
        {"VR_TW": "1", "VR_YAW": "1"},
        {"VR_SRGB": "1"},
        {"VR_TW": "1", "VR_SRGB": "1", "VR_YAW": "1"},
        {"VR_TW": "1", "VR_SRGB": "1", "VR_YAW": "1", "VR_QUERIES": "1"},
    ]
]
cases["steady"] = [(".asw_benchmark", {"VR_LONG": "1"})]
cases["kernels"] = [
    (".asw_benchmark", {"VR_LONG": "1", "VR_STAGE": x})
    for x in ("normal", "flow", "filter")
]
cases["distort"] = [
    ("asw_graphics", {"VR_STEADY": "1", "VR_VARIANT": name, fmt: "1"})
    for fmt in ["VR_SRGB", "VR_UNORM"]
    for name in ["full", "three", "one", "solid"]
]
cases["brackets"] = [
    (
        "asw_graphics",
        {
            "VR_SRGB": "1",
            "VR_STEADY": "1",
            "VR_TW": "1",
            "VR_YAW": "1",
            "VR_CASE": name,
            **settings,
        },
    )
    for name, settings in [
        ("none", {}),
        ("reset", {"VR_MARK": "r"}),
        ("top", {"VR_MARK": "0"}),
        ("bottom", {"VR_MARK": "1"}),
        ("pair", {"VR_QUERIES": "1"}),
    ]
]
for name, base_suite in (("burst", "distort"), ("burstmarks", "brackets")):
    cases[name] = [
        (tag, {**settings, "VR_BURST": "1"}) for tag, settings in cases[base_suite]
    ]
cases["ordering"] = [
    (
        "asw_graphics",
        {
            "VR_SRGB": "1",
            "VR_STEADY": "1",
            "VR_TW": "1",
            "VR_YAW": "1",
            "VR_CASE": passes + "_" + order,
            "VR_QUERIES": "1",
            **burst,
            **barrier,
        },
    )
    for passes, burst in [("one", {}), ("six", {"VR_BURST": "1"})]
    for order, barrier in [("normal", {}), ("ordered", {"VR_ORDER": "1"})]
]
if suite not in set(cases) | micro_suites:
    sys.exit("Unknown suite")
rows = {}
with open(out / "samples.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "run",
            "driver",
            "width",
            "height",
            "workload",
            "record",
            "submit",
            "wait",
            "total",
        ]
    )
    for r in range(int(rounds)):
        sizes = [(2000, 2040)]
        if suite in {"all", "mesh", "depth", "micro", "long"}:
            sizes = [(1000, 1020), (1414, 1442), *sizes]
        for width, height in sizes:
            for j, (tag, extra) in enumerate(cases.get(suite, [(suite, {})])):
                for label in list(meta["drivers"])[:: (-1) ** (r + j)]:
                    manifest = meta["drivers"][label][0]
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith(
                            (
                                "VR_",
                                "VK_",
                                "MVK_",
                                "KK_",
                                "MTL_",
                                "XRT_",
                                "MESA_",
                                "DYLD_",
                            )
                        )
                    }
                    env.update(
                        extra,
                        VR_WIDTH=str(width),
                        VR_HEIGHT=str(height),
                        XRT_COMPOSITOR_COMPUTE="0",
                        VK_DRIVER_FILES=manifest,
                    )
                    if "+" in label:
                        env["KK_EMULATION"] = label.split("+", 1)[1].replace(
                            "precise", "performance,+precise_timestamps"
                        )
                    program = exe
                    if suite == "groups" and extra["VR_GROUP"] != "8x8":
                        program = root / ("group" + extra["VR_GROUP"]) / "probe"
                    if suite in ("distort", "burst") and extra["VR_VARIANT"] != "full":
                        program = root / ("group" + extra["VR_VARIANT"]) / "probe"
                    if manifest == "native":
                        env.pop("VK_DRIVER_FILES")
                        program = root / "native"
                    log = out / f"{r}-{width}-{j}-{label}.log"
                    with log.open("w") as g:
                        print(time.time(), info("pmset -g therm"), file=g)
                        print(
                            json.dumps(
                                {
                                    k: v
                                    for k, v in env.items()
                                    if k.startswith(("VK_", "VR_", "XRT_", "KK_"))
                                }
                            ),
                            file=g,
                            flush=True,
                        )
                        ret = subprocess.run(
                            [program, "[" + tag + "]"],
                            check=False,
                            env=env,
                            stdout=g,
                            stderr=subprocess.STDOUT,
                        )
                    data = log.read_text()
                    if (
                        ret.returncode
                        or "VR," not in data
                        or "skipped" in data
                        or (exe.name == "probe" and "All tests passed" not in data)
                    ):
                        sys.exit(str(log) + " failed: " + data[-600:])
                    counts = {}
                    for line in data.splitlines():
                        if line.startswith("VR,"):
                            _, key, *nums = line.split(",")
                            if suite in ("distort", "burst"):
                                key = (
                                    "srgb_" if "VR_SRGB" in extra else "unorm_"
                                ) + extra["VR_VARIANT"]
                            if suite == "ordering":
                                key = extra["VR_CASE"] + (
                                    "_gpu" if key == "gpu_pair" else "_wall"
                                )
                            if (
                                suite in ("brackets", "burstmarks")
                                and key != "gpu_pair"
                            ):
                                key = extra["VR_CASE"]
                            if suite == "rotation":
                                key = (
                                    ("srgb_" if "VR_SRGB" in extra else "unorm16_")
                                    + ("yaw_" if "VR_YAW" in extra else "")
                                    + key
                                )
                            if suite == "groups":
                                key = extra["VR_GROUP"] + "_" + key
                            if suite in ("stage", "kernels"):
                                key = extra["VR_STAGE"] + "_" + key
                            counts[key] = counts.get(key, 0) + 1
                            w.writerow([r, label, width, height, key, *nums])
                            rows.setdefault((width, key, label), []).append(
                                [int(n) / 1e6 for n in nums]
                            )
                    if not counts or any(n != 30 for n in counts.values()):
                        sys.exit(f"Incomplete samples in {log}: {counts}")
                    f.flush()
with open(out / "summary.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["width", "case", "driver", "n", "record", "submit", "wait", "p50", "p95", "sd"]
    )
    for key, vals in sorted(rows.items()):
        total = sorted(x[-1] for x in vals)
        w.writerow(
            [
                *key,
                len(vals),
                *[
                    round(n, 5)
                    for n in [
                        *map(median, zip(*vals)),
                        total[ceil(0.95 * len(vals)) - 1],
                        pstdev(total),
                    ]
                ],
            ]
        )
