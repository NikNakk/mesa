"""Operator-only PS VR2 run. Default is a dry run. Preserve Threshold's private endpoint and disposable game copies."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

code = Path.home() / "Code"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("directory", type=Path)
p.add_argument("driver", type=Path)
p.add_argument("service", type=Path)
p.add_argument("game", choices=["hl2vr", "openbrush"])
p.add_argument("hz", choices=["90", "120"])
p.add_argument("mode", choices=["normal", "half", "colour", "depth"])
p.add_argument("--fixed", action="store_true")
p.add_argument("--profile", action="store_true")
p.add_argument("--no-trace", action="store_true")
p.add_argument("--execute", action="store_true")
a = p.parse_args()
if a.fixed and a.game != "hl2vr":
    p.error("Only the HL2 fixture verifies mapped passes")
if a.profile and a.no_trace:
    p.error("Pass diagnostics require tracing")
recording = code / "threshold-captures/session-20261125-001925/session.jsonl"
if (
    hashlib.sha256(recording.read_bytes()).hexdigest()
    != "fff7d591bb8c2886f5fb19a69b82bbd03f6482aefc19fbffd25dba1be99bbfda"
):
    p.error("Unexpected replay clip")
driver = str(a.driver.resolve(strict=True))
service = a.service.resolve(strict=True)
binary = service.read_bytes()
for token in (
    b"PSVR2_REPLAY_REMOTE_PORT",
    b"REMOTE_REPLAY_READY",
    b"motion_scale",
    b"XRT_COMPOSITOR_ASW_MOTION",
):
    if token not in binary:
        p.error("Missing replay service capability " + str(token))
settings = dict(
    P_OVERRIDE_ACTIVE_CONFIG="none",
    PSVR2_REPLAY_REMOTE_PORT="32147",
    PSVR2_CAMERA_STREAMS="0",
    PSVR2_GAZE_STREAMS="0",
    PSVR2_SENSE_6DOF="0",
    XRT_MACOS_SYSTEM_PASSTHROUGH="0",
    XRT_MACOS_WSI_PASSTHROUGH="0",
    XRT_MACOS_PRESENTER="wsi",
    XRT_MACOS_REFRESH_RATE_HZ=a.hz,
    XRT_MACOS_COMPOSITOR_PRIVATE_SCRATCH="1",
    XRT_COMPOSITOR_COMPUTE="0",
    XRT_COMPOSITOR_DEPTH_MESH=str(int(a.mode == "depth")),
    XRT_COMPOSITOR_ASW_MOTION="force" if a.mode in ["colour", "depth"] else "0",
    U_PACING_APP_ASW_MODE="0" if a.mode == "normal" else "force",
    XRT_MACOS_GPU_PASS_TIMING=str(int(a.profile)),
    MESA_VK_WSI_METAL_PRESENT_TRACE=str(int(not a.no_trace)),
    VK_DRIVER_FILES=driver,
)
src = code / "Threshold XR/Sources/ThresholdXRService/Resources/Regression"
probe = (src / "probe.py").read_text()
if hashlib.sha256(probe.encode()).hexdigest() != "fa8c95ef565a5158b3dc72991b8138096d7c19b9a0348ba131c8c6b6f68bc99b":
    p.error("Review changed Threshold launcher before injecting replay settings")
# Override the compositor after the launcher has constructed the client environment.
# Preserve its per-run IPC names, temp directory, Steam checks and teardown.
anchor = "    agent = tmp / 'sim.plist'"
if probe.count(anchor) != 1:
    p.error("Review changed Threshold launcher")
probe = probe.replace(
    anchor,
    f"""
    state=subprocess.check_output(['launchctl','print',domain+'/org.freedesktop.monado.service'],text=True)
    if 'state = not running' not in state:
        raise ValueError('Installed service busy')
    for k in list(settings):
        if k.startswith('SIMULATED_') or k=='XRT_COMPOSITOR_FORCE_DEBUG_IMAGE':
            del settings[k]
    settings.update({settings!r})
    report.update(icd={driver!r},benchSettings=settings,requestedMode={a.mode!r})
    components=dict(components,kk_icd={driver!r})
    env['MWXR_DEPTH_LAYERS']={str(int(a.mode == "depth"))!r}
"""
    + anchor,
)
compile(probe, "probe.py", "exec")
args = [
    a.game,
    "--replay",
    str(recording),
    "--replay-service",
    str(service),
    "--start",
    "25",
    "--seconds",
    "2",
    "--warmup",
    "120",
    "--app-period",
    "minimum",
    "--replay-comp-ms",
    "3",
    "--output",
    str(a.directory.resolve()),
]
if a.game == "hl2vr":
    args += ["--height-offset", "1.2"]
if a.fixed:
    args += ["--replay-foveation", "fixed"]
if not a.no_trace:
    args += ["--pacing-trace"]
print(settings, args, flush=True)
if a.execute:
    with tempfile.TemporaryDirectory(prefix="kk-headset-") as temp:
        launch = Path(temp) / "probe.py"
        launch.write_text(
            "import sys\nsys.path.insert(0," + repr(str(src)) + ")\n" + probe
        )
        subprocess.run(
            ["caffeinate", "-du", sys.executable, "-B", launch, *args], check=True
        )
