#!/usr/bin/env python3
"""
CICIDS2017 Dataset Analysis Script (Python stdlib only).

Discovers CSV files in data/raw/ or MachineLearningCVE/, analyzes schema,
data types, missing/infinite values, duplicates, constant columns,
identifiers, and label distributions without modifying raw data.

Outputs:
  - reports/dataset_analysis.json
  - reports/dataset_analysis.txt
"""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}
INF_TOKENS = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
IDENTIFIER_PATTERNS = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp",
    "source port",
    "src port",
    "destination port",
    "dst port",
}


def discover_csv_files(data_dir: Optional[Path], repo_root: Path) -> Tuple[Path, List[Path]]:
    """Discover CSV files in --data-dir, or data/raw/ if non-empty, else MachineLearningCVE/."""
    if data_dir is not None:
        resolved = data_dir if data_dir.is_absolute() else (repo_root / data_dir)
        files = sorted(resolved.glob("*.csv")) if resolved.exists() else []
        return resolved, files

    raw_dir = repo_root / "data" / "raw"
    raw_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if raw_files:
        return raw_dir, raw_files

    ml_cve_dir = repo_root / "MachineLearningCVE"
    ml_cve_files = sorted(ml_cve_dir.glob("*.csv")) if ml_cve_dir.exists() else []
    return ml_cve_dir, ml_cve_files


def detect_encoding_and_open(file_path: Path) -> Tuple[str, Optional[str]]:
    """
    Determine readable encoding (utf-8 -> cp1252 -> latin-1) by scanning raw bytes.
    Returns (encoding, decoding_note).
    """
    with open(file_path, "rb") as fb:
        data = fb.read()

    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            data.decode(enc, errors="strict")
            note = None if enc == "utf-8" else f"Fell back from utf-8 to {enc}"
            return enc, note
        except UnicodeDecodeError:
            continue

    return "latin-1", "Forced latin-1 fallback"


def infer_column_type(int_cnt: int, float_cnt: int, str_cnt: int) -> str:
    """Infer column type from observed non-missing/non-inf cell counts."""
    total = int_cnt + float_cnt + str_cnt
    if total == 0:
        return "empty"
    if str_cnt > 0 and (int_cnt > 0 or float_cnt > 0):
        return "mixed"
    if str_cnt > 0:
        return "string/categorical"
    if float_cnt > 0:
        return "float"
    return "integer"


def analyze_single_file(file_path: Path) -> Dict[str, Any]:
    """Analyze a single CSV file in a single streaming pass."""
    t0 = time.time()
    encoding, decoding_note = detect_encoding_and_open(file_path)
    file_size_bytes = file_path.stat().st_size

    with open(file_path, "r", encoding=encoding, errors="strict", newline="", buffering=1024 * 1024) as f:
        reader = csv.reader(f)
        try:
            raw_headers = next(reader)
        except StopIteration:
            return {
                "file": file_path.name,
                "size_bytes": file_size_bytes,
                "encoding": encoding,
                "decoding_note": decoding_note,
                "rows": 0,
                "columns_count": 0,
                "raw_headers": [],
                "stripped_headers": [],
                "error": "Empty CSV file",
            }

        num_cols = len(raw_headers)
        stripped_headers = [h.strip() for h in raw_headers]
        whitespace_headers = [
            {"index": i, "raw": h, "stripped": s}
            for i, (h, s) in enumerate(zip(raw_headers, stripped_headers))
            if h != s
        ]

        header_counts = Counter(stripped_headers)
        duplicate_headers = {h: c for h, c in header_counts.items() if c > 1}

        # Find target label column index
        label_col_idx: Optional[int] = None
        for i, s in enumerate(stripped_headers):
            if s.lower() == "label":
                label_col_idx = i
                break

        # Per-column accumulators
        missing_counts = [0] * num_cols
        inf_counts = [0] * num_cols
        int_counts = [0] * num_cols
        float_counts = [0] * num_cols
        str_counts = [0] * num_cols
        sample_values: List[List[str]] = [[] for _ in range(num_cols)]
        distinct_capped: List[set] = [set() for _ in range(num_cols)]

        raw_label_counts: Counter = Counter()
        stripped_label_counts: Counter = Counter()

        seen_row_hashes = set()
        duplicate_rows = 0
        malformed_rows = 0
        row_count = 0

        blake2b = hashlib.blake2b
        isinf = math.isinf
        isnan = math.isnan

        for row in reader:
            row_count += 1

            # Hash row for duplicate detection
            row_key = "\x1f".join(row).encode("utf-8", errors="replace")
            h = blake2b(row_key, digest_size=8).digest()
            if h in seen_row_hashes:
                duplicate_rows += 1
            else:
                seen_row_hashes.add(h)

            if len(row) != num_cols:
                malformed_rows += 1

            limit = min(len(row), num_cols)
            for i in range(limit):
                val = row[i]
                val_s = val.strip()
                val_low = val_s.lower()

                if val_low in MISSING_TOKENS:
                    missing_counts[i] += 1
                    continue

                if len(sample_values[i]) < 3:
                    sample_values[i].append(val_s)

                if len(distinct_capped[i]) < 5:
                    distinct_capped[i].add(val_s)

                if val_low in INF_TOKENS:
                    inf_counts[i] += 1
                    continue

                try:
                    fval = float(val_s)
                    if isinf(fval):
                        inf_counts[i] += 1
                    elif isnan(fval):
                        missing_counts[i] += 1
                    elif "." not in val_s and "e" not in val_low:
                        int_counts[i] += 1
                    else:
                        float_counts[i] += 1
                except ValueError:
                    str_counts[i] += 1

            if label_col_idx is not None and label_col_idx < len(row):
                raw_lbl = row[label_col_idx]
                raw_label_counts[raw_lbl] += 1
                stripped_label_counts[raw_lbl.strip()] += 1

    # Free hash set memory immediately
    seen_row_hashes.clear()

    columns_info = []
    constant_columns = []
    numerical_features = []
    categorical_features = []
    potential_identifiers = []

    for i in range(num_cols):
        inferred = infer_column_type(int_counts[i], float_counts[i], str_counts[i])
        is_constant = len(distinct_capped[i]) <= 1
        sname = stripped_headers[i]
        if is_constant:
            constant_columns.append({"index": i, "name": sname, "raw_name": raw_headers[i], "value": next(iter(distinct_capped[i]), None)})

        if i != label_col_idx:
            if inferred in ("integer", "float"):
                numerical_features.append(sname)
            else:
                categorical_features.append(sname)

        if sname.lower() in IDENTIFIER_PATTERNS or sname.lower().endswith(" id"):
            potential_identifiers.append({"index": i, "name": sname})

        columns_info.append({
            "index": i,
            "raw_name": raw_headers[i],
            "stripped_name": sname,
            "inferred_type": inferred,
            "missing_count": missing_counts[i],
            "inf_count": inf_counts[i],
            "is_constant": is_constant,
            "sample_values": sample_values[i],
        })

    elapsed = round(time.time() - t0, 2)
    return {
        "file": file_path.name,
        "path": str(file_path),
        "size_bytes": file_size_bytes,
        "size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "encoding": encoding,
        "decoding_note": decoding_note,
        "elapsed_seconds": elapsed,
        "rows": row_count,
        "columns_count": num_cols,
        "malformed_rows": malformed_rows,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round((duplicate_rows / row_count * 100.0) if row_count else 0.0, 2),
        "total_missing_cells": sum(missing_counts),
        "total_inf_cells": sum(inf_counts),
        "whitespace_headers": whitespace_headers,
        "duplicate_headers": duplicate_headers,
        "label_column": {
            "index": label_col_idx,
            "raw_name": raw_headers[label_col_idx] if label_col_idx is not None else None,
            "stripped_name": stripped_headers[label_col_idx] if label_col_idx is not None else None,
        },
        "raw_label_distribution": dict(raw_label_counts.most_common()),
        "stripped_label_distribution": dict(stripped_label_counts.most_common()),
        "constant_columns": constant_columns,
        "numerical_features_count": len(numerical_features),
        "categorical_features_count": len(categorical_features),
        "categorical_features": categorical_features,
        "potential_identifiers": potential_identifiers,
        "raw_headers": raw_headers,
        "stripped_headers": stripped_headers,
        "columns": columns_info,
    }


def analyze_dataset(data_dir: Optional[Path], output_dir: Path, repo_root: Path) -> Dict[str, Any]:
    """Run full dataset analysis across all discovered CSVs."""
    t_start = time.time()
    resolved_dir, csv_files = discover_csv_files(data_dir, repo_root)

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {resolved_dir}")

    file_reports = []
    overall_raw_labels: Counter = Counter()
    overall_stripped_labels: Counter = Counter()
    total_rows = 0
    total_duplicates = 0
    total_missing = 0
    total_inf = 0
    total_size_bytes = 0

    for fp in csv_files:
        print(f"Analyzing {fp.name}...", flush=True)
        rep = analyze_single_file(fp)
        file_reports.append(rep)
        total_rows += rep["rows"]
        total_duplicates += rep["duplicate_rows"]
        total_missing += rep["total_missing_cells"]
        total_inf += rep["total_inf_cells"]
        total_size_bytes += rep["size_bytes"]
        overall_raw_labels.update(rep["raw_label_distribution"])
        overall_stripped_labels.update(rep["stripped_label_distribution"])

    # Schema consistency check across files
    base_raw_headers = file_reports[0]["raw_headers"]
    base_stripped_headers = file_reports[0]["stripped_headers"]
    schema_diffs = []
    for rep in file_reports[1:]:
        if rep["raw_headers"] != base_raw_headers or rep["stripped_headers"] != base_stripped_headers:
            missing_vs_base = [h for h in base_stripped_headers if h not in rep["stripped_headers"]]
            extra_vs_base = [h for h in rep["stripped_headers"] if h not in base_stripped_headers]
            schema_diffs.append({
                "file": rep["file"],
                "columns_count": rep["columns_count"],
                "missing_vs_first": missing_vs_base,
                "extra_vs_first": extra_vs_base,
            })

    # Overall constant columns (constant in every file with the same single value)
    overall_constant_cols = []
    if all(rep["columns_count"] == len(base_stripped_headers) for rep in file_reports):
        for idx, name in enumerate(base_stripped_headers):
            vals = set()
            all_const = True
            for rep in file_reports:
                col_info = rep["columns"][idx]
                if not col_info["is_constant"]:
                    all_const = False
                    break
                if col_info["sample_values"]:
                    vals.add(col_info["sample_values"][0])
            if all_const and len(vals) <= 1:
                overall_constant_cols.append({
                    "index": idx,
                    "name": name,
                    "raw_name": base_raw_headers[idx],
                    "value": next(iter(vals), None),
                })

    # Label normalization anomalies (raw != stripped or non-ASCII characters)
    label_anomalies = []
    for raw_lbl, count in overall_raw_labels.items():
        stripped = raw_lbl.strip()
        has_non_ascii = any(ord(ch) > 127 for ch in raw_lbl)
        if raw_lbl != stripped or has_non_ascii:
            label_anomalies.append({
                "raw_repr": repr(raw_lbl),
                "stripped": stripped,
                "has_non_ascii": has_non_ascii,
                "count": count,
            })

    summary = {
        "data_directory": str(resolved_dir),
        "files_analyzed": len(file_reports),
        "total_size_bytes": total_size_bytes,
        "total_size_mb": round(total_size_bytes / (1024 * 1024), 2),
        "total_rows": total_rows,
        "total_duplicate_rows_within_files": total_duplicates,
        "total_missing_cells": total_missing,
        "total_inf_cells": total_inf,
        "schema_consistent_across_files": len(schema_diffs) == 0,
        "schema_diffs": schema_diffs,
        "overall_constant_columns": overall_constant_cols,
        "overall_raw_label_distribution": dict(overall_raw_labels.most_common()),
        "overall_stripped_label_distribution": dict(overall_stripped_labels.most_common()),
        "label_anomalies": label_anomalies,
        "total_elapsed_seconds": round(time.time() - t_start, 2),
        "files": file_reports,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_analysis.json"
    txt_path = output_dir / "dataset_analysis.txt"

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)

    txt_report = format_text_report(summary)
    with open(txt_path, "w", encoding="utf-8") as tf:
        tf.write(txt_report)

    return summary


def format_text_report(summary: Dict[str, Any]) -> str:
    """Format a human-readable text report from the analysis summary."""
    lines: List[str] = []
    lines.append("=" * 80)
    lines.append("CICIDS2017 DATASET ANALYSIS REPORT")
    lines.append("=" * 80)
    lines.append(f"Data directory : {summary['data_directory']}")
    lines.append(f"Files analyzed : {summary['files_analyzed']}")
    lines.append(f"Total size     : {summary['total_size_mb']} MB ({summary['total_size_bytes']:,} bytes)")
    lines.append(f"Total rows     : {summary['total_rows']:,}")
    lines.append(f"Duplicate rows : {summary['total_duplicate_rows_within_files']:,} (within-file exact row duplicates)")
    lines.append(f"Missing cells  : {summary['total_missing_cells']:,}")
    lines.append(f"Infinity cells : {summary['total_inf_cells']:,}")
    lines.append(f"Schema match   : {summary['schema_consistent_across_files']}")
    lines.append(f"Elapsed time   : {summary['total_elapsed_seconds']}s")
    lines.append("")

    lines.append("-" * 80)
    lines.append("PER-FILE SUMMARY")
    lines.append("-" * 80)
    for rep in summary["files"]:
        lines.append(
            f"- {rep['file']}: {rep['rows']:,} rows, {rep['columns_count']} cols, "
            f"{rep['size_mb']} MB, enc={rep['encoding']}, "
            f"dups={rep['duplicate_rows']:,} ({rep['duplicate_pct']}%), "
            f"missing={rep['total_missing_cells']:,}, inf={rep['total_inf_cells']:,}"
        )
        if rep["decoding_note"]:
            lines.append(f"    Encoding note: {rep['decoding_note']}")
        if rep["duplicate_headers"]:
            lines.append(f"    Duplicate headers (stripped): {rep['duplicate_headers']}")
        if rep["whitespace_headers"]:
            lines.append(f"    Headers with leading/trailing whitespace: {len(rep['whitespace_headers'])}")
        if rep["constant_columns"]:
            names = [c["name"] for c in rep["constant_columns"]]
            lines.append(f"    Constant columns ({len(names)}): {names}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("OVERALL LABEL DISTRIBUTION (STRIPPED)")
    lines.append("-" * 80)
    total_rows = summary["total_rows"] or 1
    for lbl, cnt in summary["overall_stripped_label_distribution"].items():
        pct = cnt / total_rows * 100.0
        lines.append(f"  {lbl:<40} {cnt:>10,} ({pct:6.3f}%)")
    lines.append("")

    if summary["label_anomalies"]:
        lines.append("-" * 80)
        lines.append("LABEL STRING ANOMALIES (RAW vs STRIPPED / NON-ASCII)")
        lines.append("-" * 80)
        for anom in summary["label_anomalies"]:
            lines.append(f"  raw={anom['raw_repr']} | stripped={anom['stripped']!r} | non_ascii={anom['has_non_ascii']} | count={anom['count']:,}")
        lines.append("")

    lines.append("-" * 80)
    lines.append(f"OVERALL CONSTANT COLUMNS ({len(summary['overall_constant_columns'])})")
    lines.append("-" * 80)
    for c in summary["overall_constant_columns"]:
        lines.append(f"  [{c['index']}] {c['name']} (raw: {c['raw_name']!r}) = {c['value']!r}")
    lines.append("")

    first = summary["files"][0]
    lines.append("-" * 80)
    lines.append("SCHEMA, TYPES & IDENTIFIERS (FROM FIRST FILE)")
    lines.append("-" * 80)
    lines.append(f"Target column        : {first['label_column']}")
    lines.append(f"Numerical features   : {first['numerical_features_count']}")
    lines.append(f"Categorical features : {first['categorical_features_count']} {first['categorical_features']}")
    lines.append(f"Potential identifiers: {[p['name'] for p in first['potential_identifiers']]}")
    lines.append(f"Duplicate headers    : {first['duplicate_headers']}")
    lines.append(f"Whitespace headers   : {len(first['whitespace_headers'])} / {first['columns_count']}")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze CICIDS2017 CSV dataset using Python stdlib.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing CSV files (defaults to data/raw/ if non-empty, else MachineLearningCVE/)")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Output directory for JSON and TXT reports (default: reports)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = args.output_dir if args.output_dir.is_absolute() else (repo_root / args.output_dir)

    summary = analyze_dataset(args.data_dir, out_dir, repo_root)
    print("\n" + format_text_report(summary))
    print(f"Reports written to: {out_dir / 'dataset_analysis.json'} and {out_dir / 'dataset_analysis.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
