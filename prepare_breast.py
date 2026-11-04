#!/usr/bin/env python3
"""Download and prepare the BrEaST breast-ultrasound dataset.

Usage:
    pip install openpyxl
    python prepare_breast.py [--output PATH]

In a notebook:
    from prepare_breast import prepare_breast_dataset, load_breast_records

    prepare_breast_dataset()  # Download and prepare only what is missing.
    records = load_breast_records()

Original images, masks, and clinical annotations are preserved. The generated
manifest.csv links each case to its files using portable, relative paths; it
performs no resizing, normalization, augmentation, or dataset splitting.

Source: https://www.cancerimagingarchive.net/collection/breast-lesions-usg/
DOI:    https://doi.org/10.7937/9WKK-Q141 (CC BY 4.0)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import unicodedata
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Union

PathLike = Union[str, Path]
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "BrEaST"
BASE_URL = "https://www.cancerimagingarchive.net/wp-content/uploads/"
ZIP_NAME = "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip"
XLSX_NAME = "BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx"
CLASS_LABELS = {"benign": 0, "malignant": 1, "normal": -1}
EXPECTED_COUNTS = {0: 154, 1: 98, -1: 4}

# Canonical names apply only to fields needed by this script. All original
# clinical columns are preserved, unchanged, in the output manifest.
COLUMN_ALIASES = {
    "caseid": "case_id", "patientid": "case_id", "caseidentifier": "case_id",
    "imagefilename": "image_filename", "imagefile": "image_filename",
    "imagefilepath": "image_filename", "filenameimage": "image_filename",
    "masktumorfilename": "mask_tumor_filename", "tumormaskfilename": "mask_tumor_filename",
    "masktumorfile": "mask_tumor_filename", "masktumor": "mask_tumor_filename",
    "maskotherfilename": "mask_other_filename", "othermaskfilename": "mask_other_filename",
    "maskotherfile": "mask_other_filename", "maskother": "mask_other_filename",
    "classification": "classification", "finaltumorclassification": "classification",
    "lesionclassification": "classification", "classlabel": "classification",
    "birads": "birads", "biradscategory": "birads",
}


def _root(data_dir: Optional[PathLike]) -> Path:
    """Resolve the dataset location independently of the working directory."""
    return Path(data_dir if data_dir is not None else DEFAULT_DATA_DIR).expanduser().resolve()


def _valid_archive(path: Path, suffix: Optional[str] = None) -> bool:
    """Check the ZIP integrity of a cached dataset ZIP or XLSX file."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if not names or ((suffix or path.suffix).lower() == ".xlsx"
                             and "xl/workbook.xml" not in names):
                return False
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile):
        return False


def _download_file(url: str, destination: Path) -> Path:
    """Reuse a verified download or atomically replace an incomplete one."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _valid_archive(destination):
        print(f"[cached] {destination.name}")
        return destination

    if destination.exists():
        print(f"[repair] Invalid download: {destination.name}")
    print(f"[download] {url}")
    temporary = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (BrEaST academic research)"})

    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise ValueError(f"Server returned HTML instead of a dataset file: {url}")
            expected = response.headers.get("Content-Length")
            size = 0
            while chunk := response.read(1024 * 1024):
                size += output.write(chunk)
            if expected and size != int(expected):
                raise IOError(f"Incomplete download: {size} of {expected} bytes")

        if not _valid_archive(temporary, destination.suffix):
            raise ValueError(f"Invalid downloaded ZIP/XLSX: {url}")
        temporary.replace(destination)
        print(f"           {size / 1048576:.2f} MiB")
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def download_breast_files(data_dir: Optional[PathLike] = None) -> tuple[Path, Path]:
    """Download (or reuse) the official image ZIP and clinical XLSX.

    Returns:
        Paths to ``(image_archive, clinical_spreadsheet)``.
    """
    directory = _root(data_dir) / "downloads"
    return (
        _download_file(BASE_URL + ZIP_NAME, directory / ZIP_NAME),
        _download_file(BASE_URL + XLSX_NAME, directory / XLSX_NAME),
    )


def _safe_zip_path(filename: str, destination: Path) -> Path:
    """Reject archive entries that could escape the extraction directory."""
    relative = PurePosixPath(filename.replace("\\", "/"))
    if (relative.is_absolute() or not relative.parts or ".." in relative.parts
            or any(":" in part for part in relative.parts)):
        raise ValueError(f"Unsafe ZIP member: {filename!r}")
    return destination.joinpath(*relative.parts)


def _matches_zip_member(path: Path, member: zipfile.ZipInfo) -> bool:
    """Use size and CRC to catch missing files and same-size corruption."""
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return (crc & 0xFFFFFFFF) == member.CRC


def extract_breast_images(archive_path: PathLike, data_dir: Optional[PathLike] = None) -> Path:
    """Extract only missing or damaged files, preserving existing valid PNGs.

    Args:
        archive_path: Path to the downloaded official ZIP.
        data_dir: Dataset root; defaults to ``data/BrEaST`` beside this script.

    Returns:
        Directory containing the extracted images and masks.
    """
    destination = _root(data_dir) / "images_and_masks"
    destination.mkdir(parents=True, exist_ok=True)
    cached = extracted = 0

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = _safe_zip_path(member.filename, destination)
            if member.is_dir():
                continue
            # ZIP entries may encode Unix symlinks; never extract those.
            if ((member.external_attr >> 16) & 0xF000) == 0xA000:
                raise ValueError(f"ZIP symlink not permitted: {member.filename}")
            if _matches_zip_member(target, member):
                cached += 1
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            try:
                with archive.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if temporary.stat().st_size != member.file_size:
                    raise IOError(f"Incomplete extraction: {member.filename}")
                temporary.replace(target)
                extracted += 1
            finally:
                temporary.unlink(missing_ok=True)

    print(f"[images] {cached} cached, {extracted} extracted/repaired")
    return destination


def _canonical_header(value: object) -> str:
    """Normalize spelling/spacing of known spreadsheet column names."""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    key = "".join(ch for ch in text if ch.isalnum() and unicodedata.category(ch) != "Cf")
    return COLUMN_ALIASES.get(key, key)


def _read_clinical_data(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Find the clinical-data table despite worksheet or header-row variations."""
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("Install the required dependency: pip install openpyxl") from exc

    required = {"case_id", "image_filename", "classification"}
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    candidates: list[tuple[int, str, int, list[str]]] = []
    try:
        for sheet in workbook:
            for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                if row_number > 100:
                    break
                headers = [str(cell).strip() if cell is not None else "" for cell in row]
                normalized = [_canonical_header(header) if header else "" for header in headers]
                candidates.append((len(set(normalized) & required), sheet.title, row_number, headers))
                if not required.issubset(normalized):
                    continue
                active = [name for name in normalized if name]
                if len(active) != len(set(active)):
                    raise ValueError(f"Duplicate clinical columns in {sheet.title!r}: {headers}")

                case_header = headers[normalized.index("case_id")]
                records = [
                    {header: "" if cell is None else str(cell).strip()
                     for header, cell in zip(headers, values) if header}
                    for values in sheet.iter_rows(min_row=row_number + 1, values_only=True)
                ]
                records = [record for record in records if record.get(case_header)]
                print(f"[clinical] {len(records)} records from worksheet {sheet.title!r}")
                return [header for header in headers if header], records

        nearest = sorted(candidates, reverse=True)[:3]
        details = "\n".join(f"  {sheet!r} row {line}: {headers}"
                            for _, sheet, line, headers in nearest)
        raise ValueError(f"Missing Case_ID, Image_filename, or Classification in {path}.\n"
                         f"Closest worksheet rows:\n{details}")
    finally:
        workbook.close()


def _image_index(images_dir: Path) -> dict[str, Path]:
    """Index PNGs by filename and reject ambiguous duplicates."""
    images = {}
    for path in images_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() == ".png":
            key = path.name.casefold()
            if key in images:
                raise ValueError(f"Duplicate PNG filename: {path.name}")
            images[key] = path
    if not images:
        raise FileNotFoundError(f"No PNG files in {images_dir}")
    return images


def _resolve_files(names: str, case_id: str, index: dict[str, Path], root: Path) -> list[str]:
    """Resolve an XLSX filename cell (possibly separated by '&') to relative paths."""
    paths = []
    for name in names.split("&"):
        name = name.strip()
        if not name or name.casefold() in {"nan", "none", "n/a", "-"}:
            continue
        filename = PurePosixPath(name.replace("\\", "/")).name.casefold()
        if filename not in index:
            raise FileNotFoundError(f"Case {case_id}: missing PNG {name!r}")
        paths.append(index[filename].relative_to(root).as_posix())
    return paths


def build_breast_manifest(data_dir: Optional[PathLike] = None) -> Path:
    """Combine clinical metadata and image/mask paths in ``manifest.csv``.

    Original spreadsheet columns are retained; added columns are ``case_id``,
    ``label``, ``image_path``, ``tumor_mask_path``, ``tumor_mask_paths``, and
    ``other_mask_paths``. Multiple mask paths are stored as JSON arrays.

    Returns:
        Absolute path to the validated manifest CSV.
    """
    root = _root(data_dir)
    headers, records = _read_clinical_data(root / "downloads" / XLSX_NAME)
    index = _image_index(root / "images_and_masks")
    columns = {_canonical_header(header): header for header in headers}

    def field(record: dict[str, str], name: str) -> str:
        return record.get(columns.get(name, ""), "")

    output_rows = []
    for record in records:
        case_id = field(record, "case_id")
        images = _resolve_files(field(record, "image_filename"), case_id, index, root)
        tumors = _resolve_files(field(record, "mask_tumor_filename"), case_id, index, root)
        others = _resolve_files(field(record, "mask_other_filename"), case_id, index, root)
        if len(images) != 1:
            raise ValueError(f"Case {case_id}: expected one image, got {len(images)}")

        classification = field(record, "classification").casefold().strip()
        if classification not in CLASS_LABELS:
            # The published spreadsheet may omit classification for normal BI-RADS 1 scans.
            if classification in {"", "not applicable", "n/a"} and field(record, "birads") == "1":
                classification = "normal"
            else:
                raise ValueError(f"Case {case_id}: unknown Classification {classification!r}")

        output_rows.append({
            **record,
            "case_id": case_id,
            "label": CLASS_LABELS[classification],
            "image_path": images[0],
            "tumor_mask_path": tumors[0] if tumors else "",
            "tumor_mask_paths": json.dumps(tumors),
            "other_mask_paths": json.dumps(others),
        })

    manifest = root / "manifest.csv"
    columns_out = ["case_id", "label", "image_path", "tumor_mask_path",
                   "tumor_mask_paths", "other_mask_paths"]
    columns_out.extend(header for header in headers if header not in columns_out)
    temporary = manifest.with_suffix(".csv.part")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=columns_out, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(output_rows)
        _validate_manifest(temporary, root)  # Never overwrite a valid manifest with a bad one.
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"[manifest] created {manifest}")
    return manifest


def _absolute_path(root: Path, relative_path: str) -> Path:
    """Resolve a stored path, rejecting references outside the dataset root."""
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes dataset directory: {relative_path}") from exc
    return path


def _validate_manifest(manifest: Path, root: Path) -> dict[str, int]:
    """Check expected case counts, labels, and every referenced file."""
    with manifest.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"case_id", "label", "image_path", "tumor_mask_paths", "other_mask_paths"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        rows = list(reader)

    if len(rows) != 256:
        raise ValueError(f"Expected 256 cases, found {len(rows)}")
    case_ids = [row["case_id"] for row in rows]
    if any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(case_ids):
        raise ValueError("Missing or duplicate case IDs")
    counts = Counter(int(row["label"]) for row in rows)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected class counts: {dict(counts)}; expected {EXPECTED_COUNTS}")

    tumor_count = other_count = 0
    for row in rows:
        tumors = json.loads(row["tumor_mask_paths"])
        others = json.loads(row["other_mask_paths"])
        if not isinstance(tumors, list) or not isinstance(others, list):
            raise ValueError(f"Case {row['case_id']}: mask paths must be JSON lists")
        if row.get("tumor_mask_path", "") != (tumors[0] if tumors else ""):
            raise ValueError(f"Case {row['case_id']}: inconsistent primary tumor mask")
        for filename in [row["image_path"], *tumors, *others]:
            if not filename or not _absolute_path(root, filename).is_file():
                raise FileNotFoundError(f"Case {row['case_id']}: missing image/mask {filename!r}")
        tumor_count += len(tumors)
        other_count += len(others)

    return {
        "cases": len(rows), "benign": counts[0], "malignant": counts[1],
        "normal": counts[-1], "tumor_masks": tumor_count, "other_masks": other_count,
    }


def validate_dataset(data_dir: Optional[PathLike] = None) -> dict[str, int]:
    """Validate a prepared dataset without downloading or modifying anything."""
    root = _root(data_dir)
    summary = _validate_manifest(root / "manifest.csv", root)
    summary["png_files"] = len(_image_index(root / "images_and_masks"))
    return summary


def prepare_breast_dataset(data_dir: Optional[PathLike] = None) -> Path:
    """Download, extract, and index BrEaST; automatically reuse valid files.

    Safe to call repeatedly from Python, Jupyter, or the CLI. Missing/corrupted
    downloads and extracted files are repaired; a valid manifest is reused.

    Returns:
        Absolute path to ``manifest.csv``.
    """
    root = _root(data_dir)
    archive, clinical = download_breast_files(root)
    extract_breast_images(archive, root)

    manifest = root / "manifest.csv"
    if manifest.is_file() and manifest.stat().st_mtime >= clinical.stat().st_mtime:
        try:
            summary = _validate_manifest(manifest, root)
        except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
            print(f"[repair] Invalid manifest: {exc}")
        else:
            print(f"[cached] {manifest.name}")
            print(f"[ready] {summary}")
            return manifest

    build_breast_manifest(root)
    print(f"[ready] {validate_dataset(root)}")
    return manifest


def load_breast_records(data_dir: Optional[PathLike] = None) -> list[dict[str, Any]]:
    """Load prepared cases as dictionaries; does not download the dataset.

    Each record includes the original clinical fields, an integer ``label``
    (benign=0, malignant=1, normal=-1), absolute ``image_path``, optional
    ``tumor_mask_path``, and lists of absolute mask Paths.
    """
    root = _root(data_dir)
    with (root / "manifest.csv").open("r", newline="", encoding="utf-8-sig") as source:
        records: list[dict[str, Any]] = list(csv.DictReader(source))

    for record in records:
        record["label"] = int(record["label"])
        record["image_path"] = _absolute_path(root, record["image_path"])
        record["tumor_mask_path"] = (
            _absolute_path(root, record["tumor_mask_path"])
            if record["tumor_mask_path"] else None
        )
        for field in ("tumor_mask_paths", "other_mask_paths"):
            record[field] = [_absolute_path(root, path) for path in json.loads(record[field])]
    return records


def main() -> None:
    """CLI entry point; uses the same preparation function as notebooks."""
    parser = argparse.ArgumentParser(description="Download and prepare BrEaST (automatically cached)")
    parser.add_argument("--output", type=Path, help="Dataset directory (default: data/BrEaST)")
    args = parser.parse_args()
    print(f"Manifest ready: {prepare_breast_dataset(args.output)}")


if __name__ == "__main__":
    main()
