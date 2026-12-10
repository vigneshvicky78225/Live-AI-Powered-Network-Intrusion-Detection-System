#!/usr/bin/env python3
"""
CICIDS2017 Dataset Discovery & Readiness Verification Script
============================================================
Checks `data/raw/` and `MachineLearningCVE/` for the 8 CICIDS2017 CSV files,
verifies readability and encoding (UTF-8 with cp1252/latin-1 fallback),
inspects expected columns, reports file sizes and row counts, and prints
clear setup instructions if any files are missing.

Never modifies original files. Uses Python standard library only.
"""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


EXPECTED_FILES: List[str] = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

EXPECTED_CORE_COLUMNS: List[str] = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Label",
]

CANDIDATE_ENCODINGS: List[str] = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]


def detect_encoding_and_count_rows(file_path: Path) -> Tuple[Optional[str], int, Optional[str]]:
    """
    Verify full-file readability using candidate encodings and count data rows
    (excluding header). Returns (encoding, data_row_count, error_message).
    """
    last_error = None
    for enc in CANDIDATE_ENCODINGS:
        try:
            with open(file_path, "r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is None:
                    return enc, 0, "Empty file (no header)"
                row_count = sum(1 for _ in reader)
            return enc, row_count, None
        except UnicodeDecodeError as exc:
            last_error = f"{enc}: {exc}"
            continue
        except Exception as exc:
            return None, 0, str(exc)

    return None, 0, f"Failed to decode with {CANDIDATE_ENCODINGS} ({last_error})"


def inspect_header(file_path: Path, encoding: str) -> Dict:
    """Inspect CSV header for expected columns, whitespace, and duplicates."""
    with open(file_path, "r", encoding=encoding, newline="") as f:
        reader = csv.reader(f)
        raw_columns = next(reader, [])

    stripped_columns = [col.strip() for col in raw_columns]
    whitespace_cols = [col for col in raw_columns if col != col.strip()]
    counts = Counter(stripped_columns)
    duplicate_cols = sorted([col for col, cnt in counts.items() if cnt > 1])

    stripped_set = set(stripped_columns)
    missing_expected = [col for col in EXPECTED_CORE_COLUMNS if col not in stripped_set]
    has_label = "Label" in stripped_set

    return {
        "raw_count": len(raw_columns),
        "stripped_count": len(stripped_columns),
        "whitespace_count": len(whitespace_cols),
        "duplicate_columns": duplicate_cols,
        "missing_expected_columns": missing_expected,
        "has_label": has_label,
    }


def match_expected_files(csv_files: List[Path]) -> Tuple[Dict[str, Path], List[str], List[Path]]:
    """
    Match discovered CSV files against EXPECTED_FILES (case-insensitive / flexible).
    Returns (matched_map, missing_expected_names, extra_files).
    """
    expected_lookup = {name.lower(): name for name in EXPECTED_FILES}
    expected_stems = {
        name.lower().replace(".pcap_iscx.csv", "").replace(".csv", ""): name
        for name in EXPECTED_FILES
    }

    matched: Dict[str, Path] = {}
    extra: List[Path] = []

    for path in sorted(csv_files, key=lambda p: p.name.lower()):
        lname = path.name.lower()
        lstem = lname.replace(".pcap_iscx.csv", "").replace(".csv", "")
        if lname in expected_lookup:
            canonical = expected_lookup[lname]
            matched[canonical] = path
        elif lstem in expected_stems and expected_stems[lstem] not in matched:
            canonical = expected_stems[lstem]
            matched[canonical] = path
        else:
            extra.append(path)

    missing = [name for name in EXPECTED_FILES if name not in matched]
    return matched, missing, extra


def inspect_directory(dir_path: Path, label: str) -> Dict:
    """Inspect a candidate dataset directory and return structured findings."""
    print(f"\n--- Checking {label}: {dir_path} ---")
    if not dir_path.exists():
        print(f"  [MISSING] Directory does not exist: {dir_path}")
        return {
            "exists": False,
            "csv_count": 0,
            "matched": {},
            "missing": list(EXPECTED_FILES),
            "extra": [],
            "total_bytes": 0,
            "total_rows": 0,
        }

    csv_files = sorted(
        [p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"],
        key=lambda p: p.name.lower(),
    )
    print(f"  Directory exists. Discovered {len(csv_files)} CSV file(s).")

    matched, missing, extra = match_expected_files(csv_files)
    total_bytes = 0
    total_rows = 0

    for canonical in EXPECTED_FILES:
        if canonical not in matched:
            continue
        fpath = matched[canonical]
        size_bytes = fpath.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        total_bytes += size_bytes

        enc, row_count, err = detect_encoding_and_count_rows(fpath)
        if err:
            print(f"  [ERROR] {fpath.name} ({size_mb:.2f} MB / {size_bytes:,} B): {err}")
            continue

        total_rows += row_count
        header_info = inspect_header(fpath, enc)
        dup_str = ", ".join(header_info["duplicate_columns"]) or "none"
        missing_cols = header_info["missing_expected_columns"]
        col_status = "OK" if not missing_cols else f"MISSING {missing_cols}"

        print(
            f"  [OK] {fpath.name} | {size_mb:.2f} MB ({size_bytes:,} B) | "
            f"rows={row_count:,} | cols={header_info['raw_count']} "
            f"(ws={header_info['whitespace_count']}, dup=[{dup_str}]) | "
            f"enc={enc} | schema={col_status}"
        )

    if extra:
        print(f"  Extra CSV file(s) found ({len(extra)}):")
        for fpath in extra:
            size_bytes = fpath.stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            enc, row_count, err = detect_encoding_and_count_rows(fpath)
            if err:
                print(f"    [EXTRA/ERR] {fpath.name} ({size_mb:.2f} MB): {err}")
            else:
                print(
                    f"    [EXTRA] {fpath.name} | {size_mb:.2f} MB ({size_bytes:,} B) | "
                    f"rows={row_count:,} | enc={enc}"
                )

    if missing:
        print(f"  Missing expected CICIDS2017 file(s) in {label} ({len(missing)}/{len(EXPECTED_FILES)}):")
        for m in missing:
            print(f"    - {m}")

    print(
        f"  Summary for {label}: {len(matched)}/{len(EXPECTED_FILES)} expected files present, "
        f"{total_rows:,} total data rows, {total_bytes / (1024 * 1024):.2f} MB ({total_bytes:,} B)"
    )

    return {
        "exists": True,
        "csv_count": len(csv_files),
        "matched": matched,
        "missing": missing,
        "extra": extra,
        "total_bytes": total_bytes,
        "total_rows": total_rows,
    }


def print_setup_instructions(project_root: Path) -> None:
    """Print clear manual download & placement instructions for CICIDS2017."""
    print("\n=== CICIDS2017 Dataset Setup Instructions ===")
    print("1. Source: Canadian Institute for Cybersecurity (UNB)")
    print("   URL: https://www.unb.ca/cic/datasets/ids-2017.html")
    print("2. Download `MachineLearningCVE.zip` (GeneratedLabelledFlows / MachineLearningCSV).")
    print("3. Extract all 8 `*.pcap_ISCX.csv` files into either:")
    print(f"   - {project_root / 'data' / 'raw'}")
    print(f"   - {project_root / 'MachineLearningCVE'}")
    print("4. Re-run this verification script:")
    print("   .venv/bin/python scripts/download_or_prepare_data.py")


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Discover and verify CICIDS2017 dataset files (read-only)."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="Path to data/raw directory (default: <repo>/data/raw)",
    )
    parser.add_argument(
        "--cve-dir",
        type=Path,
        default=project_root / "MachineLearningCVE",
        help="Path to MachineLearningCVE directory (default: <repo>/MachineLearningCVE)",
    )
    args = parser.parse_args()

    print("============================================================")
    print("AI-NIDS CICIDS2017 Dataset Discovery & Verification")
    print("============================================================")
    print(f"Repository root: {project_root}")

    raw_res = inspect_directory(args.raw_dir, "data/raw")
    cve_res = inspect_directory(args.cve_dir, "MachineLearningCVE")

    # Overall readiness
    all_in_raw = len(raw_res["missing"]) == 0
    all_in_cve = len(cve_res["missing"]) == 0

    print("\n============================================================")
    print("OVERALL READINESS")
    print("============================================================")
    if all_in_raw or all_in_cve:
        active_loc = "data/raw/" if all_in_raw else "MachineLearningCVE/"
        print(f"Status: READY (all 8 expected CICIDS2017 CSVs verified in {active_loc})")
        if not all_in_raw and all_in_cve:
            print(
                "Note: `data/raw/` has 0 CSVs while `MachineLearningCVE/` has all 8 files. "
                "Downstream scripts should target `MachineLearningCVE/` or symlink/copy without altering originals."
            )
        return 0

    print("Status: INCOMPLETE (missing one or more expected CICIDS2017 CSV files)")
    print_setup_instructions(project_root)
    return 1


if __name__ == "__main__":
    sys.exit(main())
