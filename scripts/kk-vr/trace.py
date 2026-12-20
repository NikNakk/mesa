"""Summarize exported xctrace Metal tables from the original 60+30 ASW pairs."""

import collections
from pathlib import Path
import statistics
import sys
import xml.etree.ElementTree as xml


def rows(path):
    table = xml.parse(path)
    ids = {node.get("id"): node for node in table.iter() if "id" in node.attrib}
    for row in table.findall(".//row"):
        yield [ids[node.get("ref")] if "ref" in node.attrib else node for node in row]


root = Path(sys.argv[1])
for prefix in sys.argv[2:]:
    print(prefix)
    print(
        collections.Counter(
            row[8].get("fmt")
            for row in rows(root / (prefix + "metal-application-encoders-list.xml"))
        ).most_common(4)
    )
    stages = collections.defaultdict(collections.Counter)
    for row in rows(root / (prefix + "metal-gpu-intervals.xml")):
        stages[int(row[3].text)][row[2].get("fmt")] += int(row[1].text)
    # These captures end at frame 373. Confirm index alignment before using
    # another OS/toolchain. Durations by channel can overlap.
    if max(stages) != 373:
        sys.exit("Unexpected trace length. Check alignment against the submission log.")
    for first in (134, 314):
        for parity in (0, 1):
            frames = [stages[i] for i in range(first + parity, first + 60, 2)]
            if any(not f["Fragment"] for f in frames):
                sys.exit("Incomplete frame coverage")
            print(
                first + parity,
                {
                    s: round(statistics.median(f[s] for f in frames) / 1e6, 4)
                    for s in ("Compute", "Vertex", "Fragment")
                },
            )
