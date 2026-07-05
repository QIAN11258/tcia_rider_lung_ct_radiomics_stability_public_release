#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from typing import Any

from audit_utils import LOGS, TABLES, ensure_project_dirs, setup_file_logger, safe_str, write_csv


NBIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
RIDER_CT_PAGE = "https://www.cancerimagingarchive.net/collection/rider-lung-ct/"
RIDER_SEG_PAGE = "https://www.cancerimagingarchive.net/analysis-result/rider-lungct-seg/"

COLLECTION_AUDIT_FIELDS = [
    "source_name",
    "requested_identifier",
    "resolved_identifier",
    "api_status",
    "patient_count",
    "study_count",
    "series_count",
    "modality_values",
    "can_query_series",
    "is_downloadable",
    "manual_download_url",
    "manual_download_note",
    "error",
]

SERIES_FIELDS = [
    "source_name",
    "queried_collection",
    "collection",
    "patient_id",
    "study_uid",
    "series_uid",
    "modality",
    "series_description",
    "body_part",
    "manufacturer",
    "slice_thickness",
    "convolution_kernel",
    "pixel_spacing",
    "sop_instance_count",
    "image_count",
    "is_downloadable",
    "download_test",
    "file_size",
    "license_name",
    "collection_uri",
    "metadata_source",
    "api_error",
]


def nbia_get_json(endpoint: str, params: dict[str, str] | None = None, timeout: int = 60) -> list[dict[str, Any]]:
    params = params or {}
    url = f"{NBIA_BASE}/{endpoint}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    return json.loads(text) if text else []


def try_nbia(endpoint: str, params: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], str]:
    try:
        return nbia_get_json(endpoint, params), ""
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        return [], f"HTTPError {exc.code}: {detail}"
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def choose_collection(candidate_names: list[str]) -> tuple[str, str]:
    values, error = try_nbia("getCollectionValues")
    available = {
        safe_str(item.get("Collection") or item.get("collection")): item
        for item in values
        if item.get("Collection") or item.get("collection")
    }
    for name in candidate_names:
        if name in available:
            return name, ""
    return candidate_names[0], error or "No candidate collection name found in getCollectionValues"


def series_row(source_name: str, queried_collection: str, item: dict[str, Any], detail: dict[str, Any] | None = None) -> dict[str, str]:
    detail = detail or {}
    image_count = safe_str(item.get("ImageCount") or detail.get("Number of Images"))
    return {
        "source_name": source_name,
        "queried_collection": queried_collection,
        "collection": safe_str(item.get("Collection") or detail.get("Collection")),
        "patient_id": safe_str(item.get("PatientID") or item.get("PatientId") or detail.get("Subject ID")),
        "study_uid": safe_str(item.get("StudyInstanceUID") or detail.get("Study UID")),
        "series_uid": safe_str(item.get("SeriesInstanceUID") or detail.get("Series UID")),
        "modality": safe_str(item.get("Modality") or detail.get("Modality")),
        "series_description": safe_str(item.get("SeriesDescription") or detail.get("Series Description")),
        "body_part": safe_str(item.get("BodyPartExamined") or detail.get("Body Part Examined")),
        "manufacturer": safe_str(item.get("Manufacturer") or detail.get("Manufacturer")),
        "slice_thickness": safe_str(item.get("SliceThickness") or detail.get("Slice Thickness")),
        "convolution_kernel": safe_str(
            item.get("ConvolutionKernel") or item.get("ReconstructionKernel") or detail.get("Convolution Kernel")
        ),
        "pixel_spacing": safe_str(item.get("PixelSpacing") or detail.get("Pixel Spacing")),
        "sop_instance_count": image_count,
        "image_count": image_count,
        "is_downloadable": "API_SERIES_AVAILABLE" if item.get("SeriesInstanceUID") or detail.get("Series UID") else "UNKNOWN",
        "download_test": "NOT_DOWNLOADED_METADATA_ONLY",
        "file_size": safe_str(item.get("FileSize") or detail.get("File Size")),
        "license_name": safe_str(item.get("LicenseName") or detail.get("License Name")),
        "collection_uri": safe_str(item.get("CollectionURI") or detail.get("Data Description URI")),
        "metadata_source": "getSeries+getSeriesMetaData" if detail else "getSeries",
        "api_error": "",
    }


def get_series_details(series_rows: list[dict[str, Any]], limit: int, logger) -> dict[str, dict[str, Any]]:
    details = {}
    for item in series_rows[:limit]:
        uid = safe_str(item.get("SeriesInstanceUID"))
        if not uid:
            continue
        rows, error = try_nbia("getSeriesMetaData", {"SeriesInstanceUID": uid})
        if error:
            logger.info("getSeriesMetaData failed for %s: %s", uid, error)
            continue
        if rows:
            details[uid] = rows[0]
    return details


def audit_collection(source_name: str, candidate_names: list[str], manual_url: str, logger) -> tuple[dict[str, str], list[dict[str, str]]]:
    resolved, resolution_error = choose_collection(candidate_names)
    logger.info("Auditing %s using identifier %s", source_name, resolved)
    patients, patient_error = try_nbia("getPatient", {"Collection": resolved})
    series, series_error = try_nbia("getSeries", {"Collection": resolved})
    modalities, modality_error = try_nbia("getModalityValues", {"Collection": resolved})
    detail_limit = int(os.environ.get("TCIA_SERIES_METADATA_DETAIL_LIMIT", "25"))
    details = get_series_details(series, detail_limit, logger) if series else {}
    series_output = []
    for item in series:
        uid = safe_str(item.get("SeriesInstanceUID"))
        series_output.append(series_row(source_name, resolved, item, details.get(uid)))
    unique_studies = {safe_str(row.get("study_uid")) for row in series_output if row.get("study_uid")}
    modality_values = sorted(
        {
            safe_str(item.get("Modality") or item.get("modality"))
            for item in modalities
            if item.get("Modality") or item.get("modality")
        }
    )
    errors = "; ".join(
        item
        for item in [resolution_error, patient_error, series_error, modality_error]
        if item
    )
    api_status = "OK" if series and not series_error else "FAILED_OR_EMPTY"
    collection_row = {
        "source_name": source_name,
        "requested_identifier": "; ".join(candidate_names),
        "resolved_identifier": resolved,
        "api_status": api_status,
        "patient_count": safe_str(len(patients)) if patients else "0",
        "study_count": safe_str(len(unique_studies)),
        "series_count": safe_str(len(series_output)),
        "modality_values": ";".join(modality_values),
        "can_query_series": "YES" if series else "NO",
        "is_downloadable": "LIKELY_PUBLIC_NBIA" if series else "UNKNOWN_MANUAL_CHECK_REQUIRED",
        "manual_download_url": manual_url,
        "manual_download_note": "Use NBIA Data Retriever or TCIA cart if automated API query/download is insufficient.",
        "error": errors,
    }
    return collection_row, series_output


def audit_analysis_result(logger, rider_series_rows: list[dict[str, str]]) -> tuple[dict[str, str], list[dict[str, str]]]:
    logger.info("Auditing RIDER-LUNGCT-SEG as an analysis result/manual package")
    candidate_collections = ["RIDER-LUNGCT-SEG", "RIDER Lung CT Seg", "RIDER LungCT SEG"]
    resolved, resolution_error = choose_collection(candidate_collections)
    series, series_error = try_nbia("getSeries", {"Collection": resolved})
    filtered_rows = [
        {**row, "source_name": "RIDER-LUNGCT-SEG", "queried_collection": "RIDER Lung CT filtered to annotation modalities"}
        for row in rider_series_rows
        if row.get("modality") in {"SEG", "RTSTRUCT", "SR", "PR"}
    ]
    if series:
        status = "OK_AS_COLLECTION"
        output_rows = [series_row("RIDER-LUNGCT-SEG", resolved, item) for item in series]
    elif filtered_rows:
        status = "FOUND_AS_MODALITIES_IN_RIDER_LUNG_CT"
        output_rows = filtered_rows
    else:
        status = "NOT_A_PUBLIC_NBIA_COLLECTION"
        output_rows = []
    error = "; ".join(item for item in [resolution_error, series_error] if item)
    patient_count = len({row.get("patient_id", "") for row in output_rows if row.get("patient_id")})
    study_count = len({row.get("study_uid", "") for row in output_rows if row.get("study_uid")})
    modalities = sorted({row.get("modality", "") for row in output_rows if row.get("modality")})
    return {
        "source_name": "RIDER-LUNGCT-SEG",
        "requested_identifier": "; ".join(candidate_collections),
        "resolved_identifier": resolved,
        "api_status": status,
        "patient_count": safe_str(patient_count),
        "study_count": safe_str(study_count),
        "series_count": safe_str(len(output_rows)),
        "modality_values": ";".join(modalities),
        "can_query_series": "YES" if output_rows else "NO",
        "is_downloadable": "MANUAL_OR_NBIA_CART_REQUIRED",
        "manual_download_url": RIDER_SEG_PAGE,
        "manual_download_note": "TCIA lists this as an analysis result containing DICOM RTSTRUCT and SEG objects; annotation modalities may also be discoverable under the public RIDER Lung CT collection. Download via TCIA/NBIA Data Retriever and place files under data_raw/.",
        "error": error,
    }, output_rows


def main() -> int:
    ensure_project_dirs()
    logger = setup_file_logger("tcia_access_audit", LOGS / "tcia_access_audit.txt")
    logger.info("# TCIA Access Audit")
    logger.info("NBIA base: %s", NBIA_BASE)
    collection_rows = []
    series_rows = []
    ct_row, ct_series = audit_collection("RIDER-LUNG-CT", ["RIDER Lung CT", "RIDER-LUNG-CT"], RIDER_CT_PAGE, logger)
    collection_rows.append(ct_row)
    series_rows.extend(ct_series)
    seg_row, seg_series = audit_analysis_result(logger, ct_series)
    collection_rows.append(seg_row)
    series_rows.extend(seg_series)
    modality_counts = Counter(row["modality"] for row in series_rows)
    logger.info("Series rows collected: %s", len(series_rows))
    logger.info("Modality counts: %s", dict(modality_counts))
    logger.info("Manual CT download page: %s", RIDER_CT_PAGE)
    logger.info("Manual SEG analysis-result page: %s", RIDER_SEG_PAGE)
    logger.info("No image payloads were downloaded by this metadata-only audit.")
    write_csv(TABLES / "tcia_collection_audit.csv", collection_rows, COLLECTION_AUDIT_FIELDS)
    write_csv(TABLES / "tcia_series_metadata_audit.csv", series_rows, SERIES_FIELDS)
    print(f"Wrote {TABLES / 'tcia_collection_audit.csv'}")
    print(f"Wrote {TABLES / 'tcia_series_metadata_audit.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
