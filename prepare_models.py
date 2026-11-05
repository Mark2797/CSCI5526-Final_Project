#!/usr/bin/env python3
"""Download and verify the pretrained models in the CSCI 5526 proposal.

Setup:
    pip install gdown  # For the official Google Drive checkpoints.
    python prepare_models.py                 # Prepare every proposed model.
    python prepare_models.py --list          # Show available models and sources.
    python prepare_models.py --models usfm openus

Notebook usage:
    from prepare_models import prepare_models, download_model, get_model_path

    paths = prepare_models()                 # Cached automatically.
    usfm_path = get_model_path("usfm")      # Returns a Path, or None.

Weights are saved under models/<model_name>/ beside this script. No models are
instantiated or fine-tuned here; architecture code and preprocessing are handled
separately. Files are checked for plausible PyTorch serialization, ZIP integrity
(where applicable), and SHA-256 cache consistency. This does not prove that
weights can be loaded into a particular model: test that in the later notebook.
Source links are from the authors' published repositories.

Note: The official EchoCare weight link currently redirects to Microsoft sign-in.
Download its checkpoint manually and save it as
models/echocare/echocare_encoder.pth. Baselines (ImageNet ResNet-50, U-Net)
are intentionally excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union

PathLike = Union[str, Path]
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"
MIB = 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    """Source and local filename for one proposed model/checkpoint."""

    task: str
    repository: str
    source: str                 # 'gdrive', 'url', or 'manual'
    locator: str = ""           # Google Drive file ID or direct download URL
    filename: str = ""          # Local archive/checkpoint name
    min_bytes: int = MIB        # Reject empty, HTML, or implausibly small files
    member: str = ""            # File to extract from a ZIP, when applicable
    sha256_prefix: str = ""     # Only for checksums published by the provider
    note: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "usfm": ModelSpec(
        task="classification", repository="https://github.com/openmedlab/USFM",
        source="gdrive", locator="1KRwXZgYterH895Z8EpXpR1L1eSMMJo4q",
        filename="USFM_latest.pth",
    ),
    "echocare": ModelSpec(
        task="classification", repository="https://github.com/CAIR-HKISI/EchoCare",
        source="manual", filename="echocare_encoder.pth",
        note="Open the repository's 'pre-trained weights' SharePoint link, then save the file here.",
    ),
    "openus": ModelSpec(
        task="classification", repository="https://github.com/XZheng0427/OpenUS",
        source="gdrive", locator="1UXXoQKWzB03m_tRlTh9rbdUciX1rAk8E",
        filename="openus_cpt0150.pth",
        note="Authors list BrEaST in their pretraining/validation corpus; audit data overlap.",
    ),
    "radimagenet": ModelSpec(
        task="classification", repository="https://github.com/BMEII-AI/RadImageNet",
        source="gdrive", locator="1RHt2GnuOYlc_gcoTETtBDSW73mFyRAtR",
        filename="RadImageNet_pytorch.zip", member="ResNet50.pt",
        note="Uses the official RadImageNet PyTorch ResNet-50 backbone weights.",
    ),
    "samus": ModelSpec(
        task="segmentation", repository="https://github.com/xianlin7/SAMUS",
        source="gdrive", locator="1nQjMAvbPeolNpCxQyU_HTiOiB5704pkH",
        filename="SAMUS.pth",
    ),
    "ultrasam": ModelSpec(
        task="segmentation", repository="https://github.com/CAMMA-public/UltraSam",
        source="url", locator="https://s3.unistra.fr/camma_public/github/ultrasam/UltraSam.pth",
        filename="UltraSam.pth",
        note="Authors include BrEaST in the US-43d data collection; audit data overlap.",
    ),
}


def _models_dir(models_dir: Optional[PathLike]) -> Path:
    """Use a stable location, regardless of the current working directory."""
    return Path(models_dir or DEFAULT_MODELS_DIR).expanduser().resolve()


def _model_spec(name: str) -> ModelSpec:
    key = name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}; choose from: {', '.join(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * MIB):
            digest.update(chunk)
    return digest.hexdigest()


def _looks_like_weights(path: Path) -> bool:
    """Check PyTorch serialization headers without importing/deserializing torch."""
    with path.open("rb") as stream:
        header = stream.read(8)
    if header.startswith(b"\x80"):  # Legacy torch.save (pickle) checkpoint.
        return True
    if zipfile.is_zipfile(path):    # Modern torch.save ZIP-based checkpoint.
        try:
            with zipfile.ZipFile(path) as archive:
                return any(item.endswith("data.pkl") for item in archive.namelist())
        except (OSError, zipfile.BadZipFile):
            return False
    return False


def _valid_file(path: Path, spec: ModelSpec, archive: bool = False) -> bool:
    """Reject missing, truncated-looking, or non-checkpoint downloads."""
    if not path.is_file() or path.stat().st_size < spec.min_bytes:
        return False
    if archive:
        try:
            with zipfile.ZipFile(path) as zipped:
                if not any(Path(n).name == spec.member for n in zipped.namelist()):
                    return False
                # A full CRC check is performed only on newly downloaded archives.
                return True
        except (OSError, zipfile.BadZipFile):
            return False
    return _looks_like_weights(path)


def _cache_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256.json")


def _verify_cache(path: Path, spec: ModelSpec, *, archive: bool = False) -> bool:
    """Verify a cached file against its recorded SHA-256, if present.

    For manually copied/legacy files, accept plausible checkpoints once and
    record their first-seen digest. Only the ResNet-50 prefix is author-sourced;
    other recorded hashes detect *later* corruption, not upstream provenance.
    """
    if not _valid_file(path, spec, archive=archive):
        return False
    checksum = _sha256(path)
    if spec.sha256_prefix and not checksum.startswith(spec.sha256_prefix):
        return False

    metadata = _cache_path(path)
    if metadata.exists():
        try:
            record = json.loads(metadata.read_text(encoding="utf-8"))
            return (record["sha256"] == checksum and record["size"] == path.stat().st_size
                    and record["filename"] == path.name)
        except (ValueError, KeyError, TypeError, OSError):
            return False

    _write_cache(path, checksum)
    return True


def _write_cache(path: Path, checksum: Optional[str] = None) -> None:
    """Save a small integrity record alongside each successfully prepared file."""
    target = _cache_path(path)
    info = {"filename": path.name, "size": path.stat().st_size,
            "sha256": checksum or _sha256(path)}
    temporary = target.with_name(target.name + ".part")
    try:
        temporary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _download_http(url: str, target: Path) -> None:
    """Stream a direct checkpoint to disk without keeping it in memory."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (academic research)"})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as output:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise ValueError("Received an HTML page, not the requested checkpoint")
        expected = response.headers.get("Content-Length")
        size = 0
        while chunk := response.read(MIB):
            size += output.write(chunk)
        if expected and size != int(expected):
            raise IOError(f"Incomplete HTTP download: {size} of {expected} bytes")


def _download_gdrive(file_id: str, target: Path) -> None:
    """Use gdown to handle Google Drive's confirmation/large-file workflow."""
    try:
        import gdown
    except ImportError as exc:
        raise ImportError("Google Drive weights require: pip install gdown") from exc
    result = gdown.download(id=file_id, output=str(target), quiet=False)
    if not result or not target.is_file():
        raise RuntimeError("Google Drive download failed (possibly access or quota restrictions)")


def _download_checkpoint(spec: ModelSpec, path: Path) -> None:
    """Download atomically and validate before replacing an existing checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    archive = bool(spec.member)
    print(f"[download] {path.name} ({spec.source})")
    try:
        if spec.source == "gdrive":
            _download_gdrive(spec.locator, temporary)
        else:
            _download_http(spec.locator, temporary)
        if not _valid_file(temporary, spec, archive=archive):
            raise ValueError(f"Downloaded content is not a valid {path.suffix} checkpoint/archive")
        if archive:
            with zipfile.ZipFile(temporary) as zipped:
                damaged = zipped.testzip()
                if damaged:
                    raise ValueError(f"Damaged ZIP member: {damaged}")
        checksum = _sha256(temporary)
        if spec.sha256_prefix and not checksum.startswith(spec.sha256_prefix):
            raise ValueError("Checkpoint failed the publisher's SHA-256 prefix check")
        temporary.replace(path)
        _write_cache(path, checksum)
        print(f"[saved] {path} ({path.stat().st_size / MIB:.1f} MiB)")
    finally:
        temporary.unlink(missing_ok=True)


def _extract_checkpoint(archive_path: Path, spec: ModelSpec, target: Path) -> Path:
    """Extract only the chosen RadImageNet backbone, not the full archive."""
    if _verify_cache(target, spec):
        print(f"[cached] {target.name}")
        return target

    with zipfile.ZipFile(archive_path) as zipped:
        names = [n for n in zipped.namelist() if Path(n).name == spec.member]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one {spec.member} in {archive_path}")
        # Only extract the known weight file; do not unpack arbitrary ZIP paths.
        if zipped.getinfo(names[0]).is_dir():
            raise ValueError(f"Expected checkpoint file, found a directory: {names[0]}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        try:
            with zipped.open(names[0]) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output)
            if not _valid_file(temporary, spec):
                raise ValueError(f"Extracted file is not a valid checkpoint: {names[0]}")
            temporary.replace(target)
            _write_cache(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"[extract] {target}")
    return target


def get_model_path(name: str, models_dir: Optional[PathLike] = None) -> Optional[Path]:
    """Return a verified local checkpoint path, or None if not yet available.

    This never downloads files. An unavailable checkpoint returns None.
    """
    spec = _model_spec(name)
    folder = _models_dir(models_dir) / name.lower().strip()
    filename = spec.member or spec.filename
    path = folder / filename
    return path if _verify_cache(path, spec) else None


def download_model(name: str, models_dir: Optional[PathLike] = None) -> Optional[Path]:
    """Prepare one model, reusing verified checkpoints automatically.

    Returns:
        Local checkpoint Path, or None when manual access is required.
        Download/verification errors raise exceptions for the caller to handle.
    """
    name = name.lower().strip()
    spec = _model_spec(name)
    folder = _models_dir(models_dir) / name

    cached = get_model_path(name, models_dir)
    if cached:
        print(f"[cached] {name}: {cached}")
        return cached
    if spec.source == "manual":
        print(f"[manual] {name}: {spec.note}\n         {spec.repository}")
        print(f"         Expected location: {folder / spec.filename}")
        return None

    archive = folder / spec.filename
    if not _verify_cache(archive, spec, archive=bool(spec.member)):
        _download_checkpoint(spec, archive)
    else:
        print(f"[cached] {name}: {archive.name}")

    if spec.member:
        return _extract_checkpoint(archive, spec, folder / spec.member)
    return archive


def prepare_models(
    model_names: Optional[Iterable[str]] = None, models_dir: Optional[PathLike] = None
) -> dict[str, Optional[Path]]:
    """Prepare all (or selected) proposed models; continue if one source fails.

    The mapping contains verified file paths and None for models requiring
    manual access or whose downloads failed.
    """
    names = list(model_names) if model_names is not None else list(MODEL_REGISTRY)
    results: dict[str, Optional[Path]] = {}
    for name in names:
        key = name.lower().strip()
        _model_spec(key)  # Fail early on typos rather than silently ignoring them.
        try:
            results[key] = download_model(key, models_dir)
        except (OSError, RuntimeError, ValueError, ImportError, zipfile.BadZipFile) as exc:
            # One unavailable host should not prevent other downloads.
            results[key] = None
            print(f"[error] {key}: {exc}")
            print(f"        Source: {MODEL_REGISTRY[key].repository}")
    return results


def validate_models(models_dir: Optional[PathLike] = None) -> dict[str, str]:
    """Report which model checkpoints are ready, without accessing the network."""
    results = {}
    for name, spec in MODEL_REGISTRY.items():
        if get_model_path(name, models_dir):
            status = "ready"
        elif spec.source == "manual":
            status = "manual download required"
        else:
            status = "missing / invalid"
        results[name] = status
    return results


def main() -> None:
    """Command-line entry point (same implementation as the notebook API)."""
    parser = argparse.ArgumentParser(description="Download the CSCI 5526 proposed pretrained models")
    parser.add_argument("--output", type=Path, help="Destination (default: models/ beside this script)")
    parser.add_argument("--models", nargs="+", metavar="NAME", help="Download only selected model(s)")
    parser.add_argument("--list", action="store_true", help="List available models without downloading")
    args = parser.parse_args()

    if args.list:
        for name, spec in MODEL_REGISTRY.items():
            print(f"{name:12} {spec.task:15} {spec.source:8} {spec.repository}")
        return

    prepared = prepare_models(args.models, args.output)
    statuses = validate_models(args.output)
    print("\n[summary]")
    for name, path in prepared.items():
        print(f"  {name:12} {path if path else statuses[name]}")
    failed = [name for name, path in prepared.items()
              if path is None and MODEL_REGISTRY[name].source != "manual"]
    if failed:
        parser.exit(1, f"\nFailed to prepare: {', '.join(failed)}\n")


if __name__ == "__main__":
    main()
