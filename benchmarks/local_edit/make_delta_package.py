"""Pack what Delta needs for the local-edit benchmark campaign into one tarball (Linux line endings).

    python benchmarks/local_edit/make_delta_package.py [--out D:\\Papers\\Hood_Impact\\Code\\local_edit_benchmarks_delta.tar.gz]

Unpack it in the Code directory on Delta (tar -xzf ...); paths inside are relative to it.
Refuses to pack without a full plan (campaign.py plan) and checks that every module the
campaign imports is included.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
MODULES = ["campaign.py", "run_campaign.py", "campaign_report.py", "doe.py", "doe_b1_plate.py", "doe_b3_heatsink.py",
           "doe_b4_beam.py", "b1_plate.py", "b3_heatsink.py", "b4_cantilever.py", "common.py", "extract_odb.py"]
FILES = ([f"benchmarks/local_edit/{m}" for m in MODULES] +
         ["benchmarks/local_edit/meshes/B1_plate_base_mesh.npz",
          "benchmarks/local_edit/campaign_plan/manifest.csv",
          "benchmarks/local_edit/campaign_plan/designs_B1.jsonl",
          "benchmarks/local_edit/campaign_plan/designs_B3.jsonl",
          "benchmarks/local_edit/campaign_plan/designs_B4.jsonl",
          "benchmarks/local_edit/campaign_plan/summary.json",
          "benchmarks/local_edit/campaign_plan/reference_gateA.json",
          "abaqus_scripts/delta/local_edit_benchmarks.sbatch",
          "abaqus_scripts/delta/submit_local_edit_benchmarks.sh",
          "abaqus_scripts/delta/README_local_edit_benchmarks.md"])
TEXT = (".py", ".csv", ".jsonl", ".json", ".sbatch", ".sh", ".md")


def check_imports():
    """Every local module imported by the packed modules is packed too."""
    local = {p.stem for p in HERE.glob("*.py")}
    for m in MODULES:
        tree = ast.parse((HERE / m).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                if name.split(".")[0] in local and f"{name.split('.')[0]}.py" not in MODULES:
                    raise SystemExit(f"{m} imports {name}, which is not packed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=CODE / "local_edit_benchmarks_delta.tar.gz")
    args = parser.parse_args()
    summary = json.loads((HERE / "campaign_plan" / "summary.json").read_text())
    if summary["runs"] < 50_000:
        raise SystemExit(f"campaign_plan holds a {summary['runs']}-run plan; run `python campaign.py plan` first")
    check_imports()
    with tarfile.open(args.out, "w:gz") as tar:
        for rel in FILES:
            data = (CODE / rel).read_bytes()
            if rel.endswith(TEXT):
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(rel)
            info.size, info.mtime = len(data), int(time.time())
            info.mode = 0o755 if rel.endswith((".sh", ".sbatch")) else 0o644
            tar.addfile(info, io.BytesIO(data))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): {len(FILES)} files, "
          f"{summary['designs']} designs, {summary['runs']} runs")


if __name__ == "__main__":
    main()
