from __future__ import annotations

import csv
import importlib
import importlib.metadata
import importlib.util
import logging
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_INTERIM = PROJECT_ROOT / "data_interim"
DATA_PROCESSED = PROJECT_ROOT / "data_processed"
OUTPUTS = PROJECT_ROOT / "outputs"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"
LOGS = OUTPUTS / "logs"
MANUSCRIPT_HANDOFF = PROJECT_ROOT / "manuscript_handoff"

REQUIRED_DIRS = [
    DATA_RAW,
    DATA_INTERIM,
    DATA_PROCESSED,
    PROJECT_ROOT / "scripts",
    TABLES,
    FIGURES,
    LOGS,
    MANUSCRIPT_HANDOFF,
]


def ensure_project_dirs(root: Path = PROJECT_ROOT) -> None:
    relative_dirs = [
        "data_raw",
        "data_interim",
        "data_processed",
        "scripts",
        "outputs/tables",
        "outputs/figures",
        "outputs/logs",
        "manuscript_handoff",
    ]
    for rel in relative_dirs:
        (root / rel).mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_csv(path: Path | str, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows = []
    for row in rows:
        normalized_rows.append({field: safe_str(row.get(field, "")) for field in fieldnames})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(normalized_rows)


def read_csv(path: Path | str) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def start_log(path: Path | str, title: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {title}\n")
        handle.write(f"started_at: {now_iso()}\n\n")


def setup_file_logger(name: str, path: Path | str) -> logging.Logger:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)
    return logger


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, tuple)):
        return "\\".join(safe_str(item) for item in value)
    return str(value)


def first_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)) and value:
        return value[0]
    return value


def get_attr(ds: Any, name: str, default: Any = "") -> Any:
    try:
        value = getattr(ds, name)
    except Exception:
        return default
    return default if value is None else value


def sequence_items(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def import_audit_rows(packages: Sequence[tuple[str, str, str]]) -> list[dict[str, str]]:
    rows = []
    for package, import_name, distribution_name in packages:
        row = {
            "package": package,
            "import_name": import_name,
            "distribution_name": distribution_name,
            "installed": "NO",
            "version": "",
            "error": "",
        }
        try:
            spec = importlib.util.find_spec(import_name)
            if spec is None:
                row["error"] = "importlib.util.find_spec returned None"
            else:
                importlib.import_module(import_name)
                row["installed"] = "YES"
                row["version"] = package_version(distribution_name, import_name)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def package_version(distribution_name: str, import_name: str) -> str:
    candidates = [distribution_name, import_name]
    aliases = {
        "radiomics": ["pyradiomics"],
        "pydicom_seg": ["pydicom-seg"],
        "SimpleITK": ["SimpleITK"],
        "tcia_utils": ["tcia_utils"],
    }
    candidates.extend(aliases.get(import_name, []))
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    module = sys.modules.get(import_name)
    return safe_str(getattr(module, "__version__", ""))


def environment_rows() -> list[dict[str, str]]:
    return [
        {"key": "python_version", "value": sys.version.replace("\n", " ")},
        {"key": "python_executable", "value": sys.executable},
        {"key": "platform", "value": platform.platform()},
        {"key": "system", "value": platform.system()},
        {"key": "release", "value": platform.release()},
        {"key": "machine", "value": platform.machine()},
        {"key": "cwd", "value": os.getcwd()},
    ]


def discover_candidate_dicom_files(root: Path | str) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    files = []
    for path in root.rglob("*"):
        if path.is_file() and not path.name.startswith("."):
            files.append(path)
    return sorted(files)


def dcmread_metadata(path: Path | str, stop_before_pixels: bool = True) -> Any:
    import pydicom

    return pydicom.dcmread(
        str(path),
        stop_before_pixels=stop_before_pixels,
        force=True,
        specific_tags=None,
    )


def classify_dicom_dataset(ds: Any) -> str:
    modality = safe_str(get_attr(ds, "Modality", "")).upper()
    if modality == "CT":
        return "CT"
    if modality == "SEG":
        return "SEG"
    sop_class_uid = safe_str(get_attr(ds, "SOPClassUID", ""))
    if sop_class_uid == "1.2.840.10008.5.1.4.1.1.66.4":
        return "SEG"
    return "OTHER"


def dicom_value(ds: Any, name: str, default: str = "") -> str:
    return safe_str(get_attr(ds, name, default))


def referenced_series_uid_from_seg(ds: Any) -> str:
    direct = dicom_value(ds, "ReferencedSeriesInstanceUID")
    if direct:
        return direct
    for ref_series in sequence_items(get_attr(ds, "ReferencedSeriesSequence", None)):
        value = dicom_value(ref_series, "SeriesInstanceUID")
        if value:
            return value
    for item in sequence_items(get_attr(ds, "ReferencedSeriesSequence", None)):
        value = dicom_value(item, "ReferencedSeriesInstanceUID")
        if value:
            return value
    for frame in sequence_items(get_attr(ds, "PerFrameFunctionalGroupsSequence", None)):
        for derivation in sequence_items(get_attr(frame, "DerivationImageSequence", None)):
            for source in sequence_items(get_attr(derivation, "SourceImageSequence", None)):
                for purpose in sequence_items(get_attr(source, "PurposeOfReferenceCodeSequence", None)):
                    _ = purpose
                value = dicom_value(source, "ReferencedSeriesInstanceUID")
                if value:
                    return value
    return ""


def referenced_sop_instances_from_seg(ds: Any, limit: int = 50) -> list[str]:
    values: list[str] = []
    for frame in sequence_items(get_attr(ds, "PerFrameFunctionalGroupsSequence", None)):
        for derivation in sequence_items(get_attr(frame, "DerivationImageSequence", None)):
            for source in sequence_items(get_attr(derivation, "SourceImageSequence", None)):
                sop_uid = dicom_value(source, "ReferencedSOPInstanceUID")
                if sop_uid:
                    values.append(sop_uid)
                    if len(values) >= limit:
                        return values
    for ref_series in sequence_items(get_attr(ds, "ReferencedSeriesSequence", None)):
        for ref_image in sequence_items(get_attr(ref_series, "ReferencedInstanceSequence", None)):
            sop_uid = dicom_value(ref_image, "ReferencedSOPInstanceUID")
            if sop_uid:
                values.append(sop_uid)
                if len(values) >= limit:
                    return values
    return values


def segment_rows_from_seg(ds: Any) -> list[dict[str, str]]:
    rows = []
    for segment in sequence_items(get_attr(ds, "SegmentSequence", None)):
        rows.append(
            {
                "segment_number": dicom_value(segment, "SegmentNumber"),
                "segment_label": dicom_value(segment, "SegmentLabel"),
                "segment_algorithm_type": dicom_value(segment, "SegmentAlgorithmType"),
            }
        )
    return rows or [{"segment_number": "", "segment_label": "", "segment_algorithm_type": ""}]
