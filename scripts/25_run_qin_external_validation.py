#!/usr/bin/env python3
"""Run QIN-LungCT-Seg external technical validation."""

from __future__ import annotations

import argparse
from pathlib import Path

from qin_external_validation import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_TCIA_MANIFEST,
    run,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tcia-manifest", type=Path, default=DEFAULT_TCIA_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    summary = run(args.data_root, args.tcia_manifest, args.output_root)
    print(f"QIN_EXTERNAL_VALIDATION_{summary['status']}")
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
