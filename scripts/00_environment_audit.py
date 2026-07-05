#!/usr/bin/env python3
from __future__ import annotations

from audit_utils import LOGS, TABLES, ensure_project_dirs, environment_rows, import_audit_rows, write_csv


PACKAGES = [
    ("pydicom", "pydicom", "pydicom"),
    ("SimpleITK", "SimpleITK", "SimpleITK"),
    ("numpy", "numpy", "numpy"),
    ("pandas", "pandas", "pandas"),
    ("pyradiomics", "radiomics", "pyradiomics"),
    ("highdicom", "highdicom", "highdicom"),
    ("pydicom-seg", "pydicom_seg", "pydicom-seg"),
    ("tcia_utils", "tcia_utils", "tcia_utils"),
    ("scipy", "scipy", "scipy"),
    ("statsmodels", "statsmodels", "statsmodels"),
    ("matplotlib", "matplotlib", "matplotlib"),
    ("seaborn", "seaborn", "seaborn"),
]


def main() -> int:
    ensure_project_dirs()
    env = environment_rows()
    package_rows = import_audit_rows(PACKAGES)
    log_path = LOGS / "environment_audit.txt"
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("# Environment Audit\n\n")
        handle.write("## Runtime\n")
        for row in env:
            handle.write(f"{row['key']}: {row['value']}\n")
        handle.write("\n## Packages\n")
        for row in package_rows:
            status = row["installed"]
            version = row["version"] or "NA"
            error = f" | {row['error']}" if row["error"] else ""
            handle.write(f"{row['package']}: {status} | version={version}{error}\n")
    csv_rows = []
    for row in env:
        csv_rows.append(
            {
                "item_type": "runtime",
                "name": row["key"],
                "import_name": "",
                "installed": "YES",
                "version": row["value"],
                "error": "",
            }
        )
    for row in package_rows:
        csv_rows.append(
            {
                "item_type": "package",
                "name": row["package"],
                "import_name": row["import_name"],
                "installed": row["installed"],
                "version": row["version"],
                "error": row["error"],
            }
        )
    write_csv(
        TABLES / "environment_audit.csv",
        csv_rows,
        ["item_type", "name", "import_name", "installed", "version", "error"],
    )
    print(f"Wrote {log_path}")
    print(f"Wrote {TABLES / 'environment_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
