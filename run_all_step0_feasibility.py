#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "run_all_step0_feasibility.log"

SCRIPTS = [
    "00_environment_audit.py",
    "01_tcia_access_audit.py",
    "02_dicom_metadata_audit.py",
    "03_ct_seg_matching_audit.py",
    "04_seg_conversion_pilot.py",
    "05_pyradiomics_pilot.py",
    "99_generate_feasibility_report.py",
]


def main() -> int:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log:
        log.write("# Step 0 Feasibility Run Log\n\n")
        for script in SCRIPTS:
            script_path = PROJECT_ROOT / "scripts" / script
            log.write(f"## Running {script}\n")
            print(f"Running {script}")
            try:
                result = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=str(PROJECT_ROOT),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                log.write(f"returncode: {result.returncode}\n")
                if result.stdout:
                    log.write("stdout:\n")
                    log.write(result.stdout)
                    if not result.stdout.endswith("\n"):
                        log.write("\n")
                if result.stderr:
                    log.write("stderr:\n")
                    log.write(result.stderr)
                    if not result.stderr.endswith("\n"):
                        log.write("\n")
                print(result.stdout.strip() if result.stdout.strip() else f"{script} completed with returncode {result.returncode}")
                if result.returncode != 0:
                    print(f"BLOCKED_STEP: {script} returned {result.returncode}; continuing")
            except Exception as exc:
                log.write(f"exception: {type(exc).__name__}: {exc}\n")
                print(f"BLOCKED_STEP: {script} raised {type(exc).__name__}: {exc}; continuing")
            log.write("\n")
    report = PROJECT_ROOT / "outputs" / "logs" / "feasibility_audit_report.md"
    if report.exists():
        for line in report.read_text(encoding="utf-8").splitlines():
            if line.startswith("FINAL_FEASIBILITY_STATUS:"):
                print(line)
                break
    else:
        print("FINAL_FEASIBILITY_STATUS: FEASIBILITY_BLOCKED")
    print(f"Run log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
