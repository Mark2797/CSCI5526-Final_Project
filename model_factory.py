#!/usr/bin/env python3
"""Load the six pretrained ultrasound foundation models used in CSCI 5526.

The factory hides model-specific setup behind one entry point::

    from model_factory import get_foundation_model

    model = get_foundation_model("usfm")
    model = get_foundation_model("openus", device="auto")
    model, report = get_foundation_model("samus", return_report=True)

Supported names: ``usfm``, ``echocare``, ``openus``, ``radimagenet``,
``samus``, and ``ultrasam``. Use :func:`list_foundation_models` to enumerate them.

Model checkpoints are managed by ``prepare_models.py``. On demand, this module
may download missing checkpoints, clone official source repositories into
``third_party/``, or install missing dependencies in the active environment.
Importing this module alone does **not** do those operations.

Models are returned in evaluation mode, on CPU by default. ``device="auto"``
selects CUDA, then MPS, then CPU. The factory does not perform preprocessing or
inference, and models retain their *native* interfaces: OpenUS, for example,
returns the authors' pretraining teacher, not a binary classification head.

Checkpoint safety:
    Restricted PyTorch deserialization is used by default, with a narrow
    metadata allowlist for OpenUS. To preserve the team's verified workflow,
    UltraSam permits legacy pickle loading by default. This can execute
    arbitrary code: use only checkpoints from a source you have verified,
    or pass ``trust_checkpoint=False`` to prohibit unrestricted loading.

Platform note:
    UltraSam may require compiling MMCV's native operators. OpenUS uses
    optional CUDA/Triton kernels when installed; the non-CUDA path is not
    intentionally forced on NVIDIA systems.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import pickle
import re
import subprocess
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from prepare_models import (
    DEFAULT_MODELS_DIR,
    MODEL_REGISTRY,
    download_model,
    get_model_path,
)

# Only models with non-packaged upstream Python source need a checkout.
REPOSITORIES = {
    "openus": ("https://github.com/XZheng0427/OpenUS.git", "OpenUS"),
    "samus": ("https://github.com/xianlin7/SAMUS.git", "SAMUS"),
    "ultrasam": ("https://github.com/CAMMA-public/UltraSam.git", "UltraSam"),
}

# Backward-compatible trust policy. Override with trust_checkpoint=False when needed.
DEFAULT_TRUSTED_PICKLE_MODELS = frozenset({"ultrasam"})

# (import name, pip distribution); installation is deferred until model loading.
MODEL_DEPENDENCIES = {
    "usfm": (("timm", "timm"),),
    "echocare": (("monai", "monai"),),
    "radimagenet": (("torchvision", "torchvision"),),
    "samus": (("einops", "einops"), ("monai", "monai")),
    "openus": (("timm", "timm"), ("einops", "einops"),
               ("fvcore", "fvcore")),
    "ultrasam": (("importlib_metadata", "importlib-metadata"),),
}


def list_foundation_models() -> tuple[str, ...]:
    """List the model names accepted by :func:`get_foundation_model`.

    Returns:
        Names in the project's checkpoint registry order.
    """
    return tuple(MODEL_REGISTRY)


def _install_missing(model_name: str, *, install_dependencies: bool) -> None:
    """Ensure a model's Python-level dependencies are importable.

    Packages are installed into the current interpreter only when missing and
    ``install_dependencies`` is enabled. PyTorch is not explicitly reinstalled.
    """
    for module, package in MODEL_DEPENDENCIES[model_name]:
        if importlib.util.find_spec(module) is not None:
            continue
        if not install_dependencies:
            raise ImportError(
                f"{model_name} requires {package!r}; "
                "install it or use install_dependencies=True"
            )
        print(f"[dependency] installing {package} for {model_name}")
        subprocess.run([sys.executable, "-m", "pip", "install", package], check=True)
        importlib.invalidate_caches()


def _source_directory(models_dir: Path) -> Path:
    """Place upstream source checkouts beside the model checkpoint directory."""
    return models_dir.parent / "third_party"


def _checkpoint_path(name: str, *, models_dir: Path, download: bool) -> Path:
    """Resolve a checkpoint path, optionally downloading it if absent.

    EchoCare is distributed manually; its nonempty-file fallback does not itself
    prove checksum or publisher authenticity. The other paths use the downloader's
    existing validation rules.
    """
    path = get_model_path(name, models_dir=models_dir)
    if path is None and name == "echocare":
        # The authors provide EchoCare through a manually obtained SharePoint file.
        candidate = models_dir / "echocare" / "echocare_encoder.pth"
        if candidate.is_file() and candidate.stat().st_size > 0:
            path = candidate
    if path is None and download:
        path = download_model(name, models_dir=models_dir)
    if path is None:
        hint = ("Download echocare_encoder.pth from the authors and place it under "
                "models/echocare/." if name == "echocare" else
                "Run prepare_models.py or set download=True.")
        raise FileNotFoundError(f"Checkpoint for {name!r} not available. {hint}")
    return path


# ---------------------------------------------------------------------------
# OpenMMLab setup (used only when UltraSam is requested)
# ---------------------------------------------------------------------------

def installed_version(distribution: str) -> str | None:
    """Return an installed distribution's version, or ``None`` if absent."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def mmcv_ready() -> bool:
    """Check that full MMCV 2.1.0 and its native operators can be imported."""
    try:
        import mmcv
        import mmcv.ops
        return mmcv.__version__ == "2.1.0"
    except (ImportError, OSError, AttributeError):
        return False


def run_install(command: list[str], *, cwd: Path | None = None,
                env: dict | None = None, log: Path | None = None) -> None:
    """Run a setup command and optionally capture its combined output.

    When ``log`` is supplied, failures include the last 35 log lines. Without a
    log file, subprocess errors are propagated directly.
    """
    if log is None:
        subprocess.run(command, cwd=cwd, env=env, check=True)
        return
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=cwd, env=env,
                                   stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-35:])
        raise RuntimeError(f"Build failed (exit {completed.returncode}). Log: {log}\n{tail}")


def patch_mmcv_setup(path: Path) -> int:
    """Update MMCV's C++17 compiler flags to C++20 in its local ``setup.py``.

    The patch is idempotent and refuses unfamiliar source layouts. It affects
    only the local checkout, not an upstream repository or installed PyTorch.

    Returns:
        Number of C++17 occurrences replaced during this call.
    """
    original = path.read_text(encoding="utf-8")
    count = original.count("'-std=c++17'")
    if count:
        path.write_text(original.replace("'-std=c++17'", "'-std=c++20'"),
                        encoding="utf-8")
    elif "'-std=c++20'" not in original:
        raise RuntimeError("Unexpected MMCV setup.py; refusing to patch")
    return count


def install_mmcv_macos(source_dir: Path) -> None:
    """Build MMCV 2.1.0 with native operators for the active macOS Python.

    Reuses a working installation. Otherwise checks out the pinned source tag,
    patches compiler flags, and writes build output to ``build.log``. Compilation
    may still fail for unsupported PyTorch/compiler combinations.
    """
    if mmcv_ready():
        print("[cached] mmcv 2.1.0 with compiled ops")
        return

    checkout = source_dir / "mmcv-v2.1.0"
    if not checkout.exists():
        run_install(["git", "clone", "--depth", "1", "--branch", "v2.1.0",
                     "https://github.com/open-mmlab/mmcv.git", str(checkout)])
    if not (checkout / ".git").is_dir():
        raise RuntimeError(f"Not a valid MMCV checkout: {checkout}")

    patched = patch_mmcv_setup(checkout / "setup.py")
    print(f"[source] MMCV 2.1.0: patched {patched} C++17 flag(s)")

    # Build isolation would ignore this environment's pinned setuptools.
    run_install([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                 "--no-deps", "--force-reinstall", "."],
                cwd=checkout,
                env={**os.environ, "MMCV_WITH_OPS": "1", "MAX_JOBS": "2",
                     "CC": "clang", "CXX": "clang++"},
                log=checkout / "build.log")

    # A fresh interpreter avoids stale imports in the active notebook kernel.
    run_install([sys.executable, "-c",
                 "import mmcv, mmcv.ops; assert mmcv.__version__ == '2.1.0'"])
    print("[ready] mmcv 2.1.0 compiled operators")


def mim_command() -> Path:
    """Locate the OpenMIM executable belonging to this Python interpreter."""
    executable = Path(sys.executable)
    mim = executable.with_name("mim.exe" if os.name == "nt" else "mim")
    if not mim.is_file():
        raise FileNotFoundError(f"mim not found beside {executable}")
    return mim


def install_openmmlab(source_dir: Path) -> list[dict]:
    """Install or reuse UltraSam's OpenMMLab dependencies.

    On macOS, build full MMCV from source when necessary; other platforms use
    OpenMIM. Installation happens in the active environment and may pin legacy
    ``setuptools`` for build compatibility.

    Returns:
        Per-package dictionaries with ``Package``, ``Status``, and either
        ``Version`` or an ``Error`` description. The first failure stops setup.
    """
    records = []
    source_dir.mkdir(parents=True, exist_ok=True)
    if installed_version("mmcv-lite"):
        print("WARNING: mmcv-lite conflicts with full mmcv; remove it first.")
        return [{"Package": "mmcv", "Status": "BLOCKED",
                 "Error": "mmcv-lite is installed alongside/in place of full mmcv"}]

    packages = (("mmengine", "mmengine"), ("mmcv==2.1.0", "mmcv"),
                ("mmdet", "mmdet"), ("mmpretrain", "mmpretrain"))
    if (mmcv_ready() and all(installed_version(name) for name in
                             ("mmengine", "mmdet", "mmpretrain"))):
        return [{"Package": name, "Status": "installed",
                 "Version": installed_version(name)} for _, name in packages]

    # Install build tools only when a dependency is missing. MIM still uses
    # pkg_resources, which setuptools 82+ removes.
    needed = []
    if installed_version("setuptools") != "80.9.0":
        needed.append("setuptools==80.9.0")
    for name, distribution in (("wheel", "wheel"), ("ninja", "ninja"),
                               ("psutil", "psutil"), ("openmim", "openmim")):
        if installed_version(distribution) is None:
            needed.append(distribution)
    if needed:
        try:
            run_install([sys.executable, "-m", "pip", "install", *needed])
        except (OSError, subprocess.CalledProcessError) as exc:
            return [{"Package": "build tools", "Status": "FAILED", "Error": str(exc)}]

    for requirement, name in packages:
        try:
            if name == "mmcv":
                if mmcv_ready():
                    print("[cached] mmcv 2.1.0 with compiled ops")
                elif sys.platform == "darwin":
                    # Install runtime dependencies first; build itself runs without isolation.
                    run_install([sys.executable, "-m", "pip", "install", "addict",
                                 "mmengine>=0.3.0", "numpy", "packaging", "Pillow",
                                 "pyyaml", "yapf", "opencv-python"])
                    install_mmcv_macos(source_dir)
                else:
                    print(f"[mim install] {requirement}")
                    run_install([str(mim_command()), "install", requirement])
            elif installed_version(name) is None:
                print(f"[mim install] {requirement}")
                run_install([str(mim_command()), "install", requirement])
            else:
                print(f"[cached] {name} {installed_version(name)}")
            importlib.invalidate_caches()
            records.append({"Package": name, "Status": "installed",
                            "Version": installed_version(name)})
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            records.append({"Package": name, "Status": "FAILED", "Error": str(exc)})
            break  # Later packages depend on the failed one.
    return records



# ---------------------------------------------------------------------------
# Shared source management, secure checkpoint reading, and weight auditing
# ---------------------------------------------------------------------------

def ensure_source(name: str, source_dir: Path) -> Path:
    """Reuse or shallow-clone the official source tree for a model.

    Existing nonempty directories are reused without fetching upstream updates;
    source files (other than the separately documented compatibility patches) are
    not modified by this helper.
    """
    url, directory = REPOSITORIES[name]
    source_dir.mkdir(parents=True, exist_ok=True)
    target = source_dir / directory
    if target.is_dir() and any(target.iterdir()):
        return target
    if target.exists():
        raise RuntimeError(f"Source directory exists but is empty: {target}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)
    return target


@contextmanager
def use_source(*directories: Path):
    """Temporarily prepend upstream directories to ``sys.path``.

    Some research repositories use absolute imports relative to their own root.
    Only paths inserted by this context manager are removed on exit; imported
    modules may remain cached in ``sys.modules``.
    """
    inserted = []
    try:
        for directory in directories:
            if directory.is_dir() and str(directory) not in sys.path:
                sys.path.insert(0, str(directory))
                inserted.append(str(directory))
        yield
    finally:
        for directory in inserted:
            sys.path.remove(directory)



def _read_openus_safe_metadata(path: Path):
    """Read an OpenUS checkpoint with a restricted metadata allowlist.

    Accepts the known NumPy and argparse classes required by the released
    checkpoint. Unknown globals are rejected rather than dynamically imported,
    preserving the restricted-deserialization security boundary.
    """
    import argparse
    import numpy as np

    supported = {"argparse.Namespace": argparse.Namespace}
    for module_name in ("numpy.core.multiarray", "numpy._core.multiarray"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for symbol in ("scalar", "_reconstruct"):
            if hasattr(module, symbol):
                supported[f"{module_name}.{symbol}"] = getattr(module, symbol)
    supported.update({
        "numpy.dtype": np.dtype,
        "numpy.ndarray": np.ndarray,
    })

    # Some NumPy dtype classes are created dynamically and aren't reported
    # by get_unsafe_globals_in_checkpoint(). Include just common scalar types.
    dtype_types = {type(np.dtype(kind)) for kind in
                   ("float16", "float32", "float64", "int32", "int64", "bool")}

    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    unknown = sorted(unsafe - supported.keys())
    if unknown:
        raise RuntimeError(
            "OpenUS checkpoint contains unrecognized pickle globals: "
            + ", ".join(unknown)
        )

    approved = [(supported[name], name) for name in sorted(unsafe)]
    with torch.serialization.safe_globals(approved + list(dtype_types)):
        return torch.load(path, map_location="cpu", weights_only=True)


def read_checkpoint(name: str, path: Path, *, trust_checkpoint: bool = False):
    """Deserialize a checkpoint onto CPU without changing model weights.

    Restricted ``weights_only=True`` is attempted first. OpenUS then permits
    reviewed NumPy/argparse metadata types. ``trust_checkpoint=True`` allows an
    unrestricted pickle fallback for a checkpoint from a verified publisher.

    Warning:
        Unrestricted pickle deserialization can execute arbitrary code.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        reason = str(error).splitlines()[0]
        if name == "openus":
            try:
                checkpoint = _read_openus_safe_metadata(path)
                print("[openus] loaded using restricted NumPy/argparse metadata allowlist")
                return checkpoint
            except (pickle.UnpicklingError, RuntimeError, AttributeError, ValueError) as exc:
                reason = f"{reason}; allowlist attempt: {exc}"

        if trust_checkpoint:
            # Unrestricted pickle can execute code. Only enable after checking
            # the checkpoint's provenance and accepting that risk.
            print(f"[warning] unrestricted pickle load for verified {name} checkpoint")
            return torch.load(path, map_location="cpu", weights_only=False)

        raise RuntimeError(
            f"{name}: restricted checkpoint loading failed. {reason}. "
            "If you verified the publisher, pass trust_checkpoint=True "
            "(unsafe pickle execution)."
        ) from error

def tensor_weights(obj, preferred_keys=("state_dict", "model", "teacher")):
    """Extract a tensor state dictionary from a research checkpoint.

    Searches known container keys in priority order and omits non-tensor metadata.
    Raises if the loaded object contains no usable tensor mapping.
    """
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected checkpoint mapping; got {type(obj).__name__}")
    for key in preferred_keys:
        if isinstance(obj.get(key), Mapping):
            return tensor_weights(obj[key], ())
    weights = {key: value for key, value in obj.items()
               if isinstance(key, str) and isinstance(value, torch.Tensor)}
    if not weights:
        raise ValueError(f"No tensor state dict; checkpoint keys: {list(obj)[:10]}")
    return weights


def audit_weights(model: torch.nn.Module, weights: Mapping) -> dict:
    """Load matching state tensors and describe any key/shape mismatches.

    Only tensors with matching names and shapes are loaded. Coverage is measured
    by state-dictionary *elements* (including buffers), not simply by tensor
    count, and does not validate numerical inference correctness.

    Returns:
        Counts, element-level coverage percentage, and examples of missing,
        unexpected, or shape-incompatible keys. The factory enforces strictness
        separately after receiving this report.
    """
    target = model.state_dict()
    matched = {key: value for key, value in weights.items()
               if key in target and value.shape == target[key].shape}
    missing = sorted(set(target) - set(matched))
    unexpected = sorted(set(weights) - set(target))
    shape_errors = sorted(key for key in weights if key in target
                          and weights[key].shape != target[key].shape)
    if not matched:
        raise ValueError(f"No matching parameters: checkpoint={list(weights)[:4]}, "
                         f"model={list(target)[:4]}")

    model.load_state_dict(matched, strict=False)
    total = sum(t.numel() for t in target.values())
    coverage = sum(target[key].numel() for key in matched) / max(1, total)
    return {
        "Matched tensors": len(matched),
        "Model tensors": len(target),
        "Coverage (%)": round(100 * coverage, 2),
        "Missing": len(missing),
        "Unexpected": len(unexpected),
        "Shape mismatches": len(shape_errors),
        "Examples": {"missing": missing[:12], "unexpected": unexpected[:12],
                     "shape": shape_errors[:12]},
    }


class RadImageNetBackbone(torch.nn.Module):
    """ResNet-50 feature extractor preserving RadImageNet's checkpoint key names.

    The original classification layer is omitted; ``forward`` returns flattened
    pooled image features, not class predictions.
    """

    def __init__(self):
        """Construct the matching ResNet-50 trunk without ImageNet weights."""
        super().__init__()
        from torchvision.models import resnet50
        self.backbone = torch.nn.Sequential(*list(resnet50(weights=None).children())[:-1])

    def forward(self, x):
        """Return pooled feature vectors with shape ``(batch, channels)``."""
        return self.backbone(x).flatten(1)
# ---------------------------------------------------------------------------
# Model-specific architecture constructors
# ---------------------------------------------------------------------------

def build_usfm(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Construct the BEiT encoder with settings inferred from the USFM weights.

    The saved relative-position index is a deterministic buffer; remove it only
    after confirming that it matches the index generated by the current ``timm``.
    This function returns a model, an audit report, and an implementation label.
    """
    from timm.models.beit import Beit

    weights = tensor_weights(
        read_checkpoint("usfm", path, trust_checkpoint=trust_checkpoint),
        ("model", "state_dict"),
    )
    # Masked-image pretraining adds a token unused by the encoder itself.
    weights.pop("mask_token", None)
    block_ids = [int(m.group(1)) for key in weights
                 if (m := re.match(r"blocks\.(\d+)\.", key))]
    depth = max(block_ids) + 1 if block_ids else 12
    embed_dim = weights["patch_embed.proj.weight"].shape[0]
    in_chans = weights["patch_embed.proj.weight"].shape[1]
    patch_size = weights["patch_embed.proj.weight"].shape[-1]

    shared_bias = "rel_pos_bias.relative_position_bias_table" in weights
    block_bias = any(key.endswith("attn.relative_position_bias_table") for key in weights)
    bias_key = ("rel_pos_bias.relative_position_bias_table" if shared_bias
                else "blocks.0.attn.relative_position_bias_table")
    heads = weights[bias_key].shape[-1] if bias_key in weights else 12
    has_gamma = any("gamma_1" in key or "ls1.gamma" in key for key in weights)

    model = Beit(
        img_size=224, patch_size=patch_size, in_chans=in_chans, num_classes=0,
        global_pool="avg" if "fc_norm.weight" in weights else "",
        embed_dim=embed_dim, depth=depth, num_heads=heads, mlp_ratio=4.0,
        use_abs_pos_emb="pos_embed" in weights,
        use_rel_pos_bias=block_bias,
        use_shared_rel_pos_bias=shared_bias,
        init_values=0.1 if has_gamma else None,
    )
    # Older BEiT checkpoints serialize the deterministic position-index
    # buffer. Modern timm regenerates it and does not put it in state_dict().
    # Ignore the saved copy only if it agrees with the model's own index.
    index_key = "rel_pos_bias.relative_position_index"
    if index_key in weights and index_key not in model.state_dict():
        current_index = dict(model.named_buffers()).get(index_key)
        stored_index = weights[index_key]
        if (current_index is None or stored_index.shape != current_index.shape
                or not torch.equal(stored_index.cpu(), current_index.cpu())):
            raise ValueError(f"USFM: {index_key} differs from the model-generated index")
        weights.pop(index_key)

    report = audit_weights(model, weights)
    detail = f"timm BEiT ({'shared' if shared_bias else 'block' if block_bias else 'no'} relative bias)"
    return model, report, detail


def build_echocare(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Build EchoCare's published 2D MONAI SwinTransformer encoder."""
    from monai.networks.nets.swin_unetr import SwinTransformer
    model = SwinTransformer(
        in_chans=3, embed_dim=128, window_size=[8, 8], patch_size=[2, 2],
        depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], mlp_ratio=4.0,
        qkv_bias=True, use_checkpoint=False, spatial_dims=2, use_v2=True,
    )
    weights = tensor_weights(
        read_checkpoint("echocare", path, trust_checkpoint=trust_checkpoint),
        ("state_dict", "model"),
    )
    weights.pop("mask_token", None)
    return model, audit_weights(model, weights), "MONAI SwinTransformer (EchoCare config)"


def build_radimagenet(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Build RadImageNet's ResNet-50 feature trunk and audit its weights."""
    model = RadImageNetBackbone()
    weights = tensor_weights(read_checkpoint("radimagenet", path, trust_checkpoint=trust_checkpoint))
    return model, audit_weights(model, weights), "RadImageNet ResNet-50 Sequential backbone"


def build_samus(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Create SAMUS ViT-B through the authors' model registry."""
    source = ensure_source("samus", source_dir)
    with use_source(source):
        from models.segment_anything_samus import samus_model_registry
        model = samus_model_registry["vit_b"](SimpleNamespace(encoder_input_size=256))
    weights = tensor_weights(
        read_checkpoint("samus", path, trust_checkpoint=trust_checkpoint),
        ("state_dict", "model"),
    )
    return model, audit_weights(model, weights), "Official SAMUS ViT-B"



def patch_openus_optional_triton(source: Path) -> bool:
    """Guard Triton-only functions when the optional dependency is absent.

    The upstream fallback exists but otherwise evaluates ``@triton.jit`` even
    when Triton is unavailable. This idempotent patch preserves the Triton branch
    for NVIDIA systems where the dependency is installed.

    Returns:
        ``True`` if the local source was patched, otherwise ``False``.
    """
    from textwrap import indent

    path = source / "vmamba_models" / "csm_triton.py"
    code = path.read_text(encoding="utf-8")
    start = code.find("# triton implements")
    end = code.find("\ndef cross_scan_fn(", start)
    if start < 0 or end < 0:
        raise RuntimeError(f"Unexpected OpenUS Triton source layout: {path}")
    # A previous run has already guarded this entire block.
    line_start = code.rfind("\n", 0, start) + 1
    previous_line = code[:line_start].rstrip().splitlines()[-1].strip()
    if previous_line == "if WITH_TRITON:":
        return False

    block = code[line_start:end]
    patched = code[:line_start] + "if WITH_TRITON:\n" + indent(block, "    ") + code[end:]
    compile(patched, str(path), "exec")
    path.write_text(patched, encoding="utf-8")
    return True


def patch_openus_device_dispatch(source: Path) -> bool:
    """Fix upstream OpenUS dispatch for non-CUDA tensors without disabling CUDA.

    Upstream csm_triton.py always enters ``torch.cuda.device(tensor.device)``,
    even when it selected its pure-PyTorch fallback for CPU/MPS. In addition,
    csms6s.py chooses CUDA based on *extension availability* rather than the
    actual tensor device. Both behaviors prevent MPS inference.

    Apply narrowly targeted, idempotent edits to the local third-party checkout.
    CUDA tensors still use the authors' compiled or Triton kernels where available;
    non-CUDA tensors use the original PyTorch scan/merge implementations.

    Returns:
        ``True`` when at least one source file was modified.

    Raises:
        RuntimeError: The upstream source differs from the supported layout.
            No changes are written unless both source files can be validated.
    """
    triton_path = source / "vmamba_models" / "csm_triton.py"
    scan_path = source / "vmamba_models" / "csms6s.py"
    triton = triton_path.read_text(encoding="utf-8")
    scan = scan_path.read_text(encoding="utf-8")

    # The native CUDA context is only needed when the input resides on CUDA.
    # On CPU/MPS, CrossScanF and CrossMergeF already implement the same operation.
    replacements = (
        (
            "    with torch.cuda.device(x.device):\n"
            "        return CSF.apply(x, in_channel_first, out_channel_first, one_by_one, scans)",
            "    if x.is_cuda:\n"
            "        with torch.cuda.device(x.device):\n"
            "            return CSF.apply(x, in_channel_first, out_channel_first, one_by_one, scans)\n"
            "    return CrossScanF.apply(x, in_channel_first, out_channel_first, one_by_one, scans)",
        ),
        (
            "    with torch.cuda.device(y.device):\n"
            "        return CMF.apply(y, in_channel_first, out_channel_first, one_by_one, scans)",
            "    if y.is_cuda:\n"
            "        with torch.cuda.device(y.device):\n"
            "            return CMF.apply(y, in_channel_first, out_channel_first, one_by_one, scans)\n"
            "    return CrossMergeF.apply(y, in_channel_first, out_channel_first, one_by_one, scans)",
        ),
    )
    triton_fixed = triton
    for before, after in replacements:
        if before in triton_fixed:
            triton_fixed = triton_fixed.replace(before, after, 1)
        elif after not in triton_fixed:
            raise RuntimeError(f"Unsupported OpenUS cross-scan source: {triton_path}")

    old_dispatch = (
        '    fn = selective_scan_torch if backend == "torch" or (not WITH_CUDA) '
        'else SelectiveScanCuda.apply'
    )
    new_dispatch = (
        '    fn = selective_scan_torch if (backend == "torch" or not WITH_CUDA '
        'or not u.is_cuda) else SelectiveScanCuda.apply'
    )
    if old_dispatch in scan:
        scan_fixed = scan.replace(old_dispatch, new_dispatch, 1)
    elif new_dispatch in scan:
        scan_fixed = scan
    else:
        raise RuntimeError(f"Unsupported OpenUS selective-scan source: {scan_path}")

    # Check both edits before writing either file; repeat calls are safe.
    compile(triton_fixed, str(triton_path), "exec")
    compile(scan_fixed, str(scan_path), "exec")
    if triton_fixed != triton:
        triton_path.write_text(triton_fixed, encoding="utf-8")
    if scan_fixed != scan:
        scan_path.write_text(scan_fixed, encoding="utf-8")
    return triton_fixed != triton or scan_fixed != scan


def openus_backend_status() -> str:
    """Describe installed OpenUS selective-scan backends without changing dispatch.

    The availability of CUDA alone does not install the optional scan kernels;
    OpenUS can use them only when its compiled extensions are present.
    """
    import vmamba_models.csms6s as scan
    import vmamba_models.csm_triton as cross

    kernels = [name for name, available in (
        ("oflex", scan.WITH_SELECTIVESCAN_OFLEX),
        ("core", scan.WITH_SELECTIVESCAN_CORE),
        ("mamba", scan.WITH_SELECTIVESCAN_MAMBA),
    ) if available]
    triton = bool(getattr(cross, "WITH_TRITON", False))
    print(f"[openus] selective-scan kernels: {kernels or 'PyTorch only'}; "
          f"Triton: {'available' if triton else 'unavailable'}")
    if torch.cuda.is_available() and not kernels:
        print("[openus] CUDA is available, but optional selective-scan CUDA "
              "extensions are missing. Install the upstream CUDA kernels "
              "for accelerated inference; no fallback is forced by this notebook.")
    return ", ".join(kernels) if kernels else "PyTorch fallback"


def build_openus(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Build the official OpenUS pretraining teacher, not a classifier.

    The teacher includes masked embeddings, reconstruction decoders and output
    normalization layers absent from the downstream classification wrapper.
    The conditional Triton compatibility patch does not disable CUDA kernels.
    CPU/MPS use the slow pure-PyTorch selective scan; large datasets can take
    much longer on Apple Silicon than on an NVIDIA GPU with compiled kernels.
    """
    source = ensure_source("openus", source_dir)
    if patch_openus_optional_triton(source):
        print("[patched] guarded optional Triton code (CUDA remains enabled)")
    if patch_openus_device_dispatch(source):
        print("[patched] OpenUS non-CUDA scan dispatch (NVIDIA CUDA remains enabled)")

    weights = tensor_weights(
        read_checkpoint("openus", path, trust_checkpoint=trust_checkpoint),
        ("teacher",),
    )
    cleaned = {key.removeprefix("module."): value for key, value in weights.items()}
    backbone = {key.removeprefix("backbone."): value for key, value in cleaned.items()
                if key.startswith("backbone.")}
    if not backbone:
        raise ValueError("OpenUS teacher checkpoint has no 'backbone.' tensors")

    # This is the authors' teacher model used during pretraining, not a
    # fine-tuned classification head. Its decoder layers are kept for auditing.
    with use_source(source, source / "vmamba_models"):
        from vmamba_models.dino_vmamba import Backbone_DINOv2_VSSM_2
        backend = openus_backend_status()
        model = Backbone_DINOv2_VSSM_2(
            pretrained=None,
            masked_im_modeling="masked_embed" in backbone,
        )

    report = audit_weights(model, backbone)
    return model, report, f"Official OpenUS V-Mamba-S teacher ({backend})"



def fix_ultrasam_attention(model: torch.nn.Module) -> int:
    """Adapt UltraSam's downsampled attention to modern PyTorch, in-place.

    Upstream ``SAMAttention`` initializes ``nn.MultiheadAttention`` with an
    internal dimension of 128, then replaces its Q/K/V projection weights with
    128-by-256 matrices to accept 256-dimensional SAM tokens. Recent PyTorch
    checks that the *unprojected* query is 128-dimensional and raises instead.

    The adapter explicitly projects Q/K/V with the **original checkpoint
    parameters**, uses PyTorch's scaled-dot-product attention, and projects
    the result back to 256 channels. The native SAMAttention uses a ZERO
    internal residual (the outer decoder adds its own), which must be matched
    exactly. This patch does not introduce, rename, or modify parameters; the
    rest of UltraSam's code and state_dict are unchanged.
    SDPA dispatches to supported backends on CUDA, MPS, and CPU.

    Only affected UltraSam attention modules are patched, and repeated calls
    are safe. No global PyTorch or MMCV behavior is modified.

    Returns:
        Number of individual attention layers patched.
    """
    import types
    import torch.nn.functional as F

    def _forward(self, query, key=None, value=None, identity=None,
                 query_pos=None, key_pos=None, attn_mask=None,
                 key_padding_mask=None, **kwargs):
        if key is None:
            key = query
        if value is None:
            value = key
        # Upstream SAMAttention.forward explicitly passes zeros_like(query) as
        # identity to MMCV MultiheadAttention. Its decoder layers add the skip
        # connection themselves; adding query here would double that residual
        # and change predictions despite 100% checkpoint weight coverage.
        # Do not use the default MMCV identity=query in this compatibility path.
        identity = torch.zeros_like(query)
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos

        # The official UltraSam decoder passes B,N,256 tokens (batch_first).
        if not self.batch_first or query.ndim != 3:
            raise ValueError("UltraSam SDPA adapter expects batch-first [B,N,C] tokens")
        batch, nq, input_dim = query.shape
        nk = key.shape[1]
        mha = self.attn
        inner_dim = mha.embed_dim                # 128 for downsampled attention
        heads = mha.num_heads
        if inner_dim % heads or input_dim != mha.q_proj_weight.shape[1]:
            raise ValueError("Unexpected UltraSam Q/K/V embedding dimensions")
        if key.shape[-1] != mha.k_proj_weight.shape[1] or value.shape[-1] != mha.v_proj_weight.shape[1]:
            raise ValueError("Unexpected UltraSam key/value embedding dimensions")

        # Apply the pretrained 256 -> 128 Q/K/V matrices and their biases.
        bias = mha.in_proj_bias
        q = F.linear(query, mha.q_proj_weight, bias[:inner_dim] if bias is not None else None)
        k = F.linear(key, mha.k_proj_weight, bias[inner_dim:2 * inner_dim] if bias is not None else None)
        v = F.linear(value, mha.v_proj_weight, bias[2 * inner_dim:] if bias is not None else None)
        head_dim = inner_dim // heads
        q = q.reshape(batch, nq, heads, head_dim).transpose(1, 2)
        k = k.reshape(batch, nk, heads, head_dim).transpose(1, 2)
        v = v.reshape(batch, nk, heads, head_dim).transpose(1, 2)

        # Convert PyTorch MHA's True=masked semantics to SDPA's additive mask.
        # UltraSam's standard inference supplies no masks, but support them to
        # avoid changing behavior if a prompt protocol is extended later.
        mask = None
        if attn_mask is not None or key_padding_mask is not None:
            mask = q.new_zeros((batch, heads, nq, nk))
            if attn_mask is not None:
                a = attn_mask.to(q.device)
                if a.ndim == 2:
                    a = a[None, None]
                elif a.ndim == 3 and a.shape[0] == batch * heads:
                    a = a.reshape(batch, heads, nq, nk)
                elif a.ndim != 4:
                    raise ValueError("Unsupported UltraSam attention-mask dimensions")
                if a.dtype == torch.bool:
                    mask = mask.masked_fill(a, float("-inf"))
                else:
                    mask = mask + a
            if key_padding_mask is not None:
                p = key_padding_mask.to(q.device)
                if p.shape != (batch, nk):
                    raise ValueError("Unexpected UltraSam padding-mask shape")
                if p.dtype == torch.bool:
                    mask = mask.masked_fill(p[:, None, None, :], float("-inf"))
                else:
                    mask = mask + p[:, None, None, :]

        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=(mha.dropout if self.training else 0.0),
        )
        attention = attention.transpose(1, 2).reshape(batch, nq, inner_dim)
        output = mha.out_proj(attention)         # 128 -> 256, original weights
        return identity + self.dropout_layer(self.proj_drop(output))

    patched = 0
    for module in model.modules():
        if type(module).__name__ != "SAMAttention" or not hasattr(module, "attn"):
            continue
        mha = module.attn
        if not hasattr(mha, "q_proj_weight") or mha.q_proj_weight is None:
            continue
        # Self-attention uses 256 -> 256 and still works unmodified; cross-
        # attention uses 256 -> 128 and needs compatibility handling.
        if mha.q_proj_weight.shape[1] == mha.embed_dim:
            continue
        if getattr(module, "_ultrasam_attention_compatible", False):
            continue
        module.forward = types.MethodType(_forward, module)
        module._ultrasam_attention_compatible = True
        patched += 1
    return patched


def build_ultrasam(path: Path, *, source_dir: Path, trust_checkpoint: bool):
    """Build UltraSam from its official MMDetection config and checkpoint.

    Registers MMDetection and the model's custom modules before constructing the
    architecture. Explicitly scopes its data preprocessor to the ``mmdet`` registry.
    """
    source = ensure_source("ultrasam", source_dir)
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    config_path = source / "configs/UltraSAM/UltraSAM_full/UltraSAM_box_refine.py"
    # UltraSam's inherited config sets default_scope='mmdet'. Its detector
    # base class builds the preprocessor through the MMEngine parent registry,
    # so both the default scope and the preprocessor's scope must be correct.
    with use_source(source):
        importlib.invalidate_caches()
        cfg = Config.fromfile(str(config_path), import_custom_modules=False)
        register_all_modules(init_default_scope=True)
        init_default_scope("mmdet")
        for module_name in cfg.get("custom_imports", {}).get("imports", []):
            try:
                importlib.import_module(module_name)
            except Exception as exc:
                raise ImportError(
                    f"UltraSam custom import '{module_name}' failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

        cfg.model.data_preprocessor.type = "mmdet.DetDataPreprocessor"
        if MODELS.get("DetDataPreprocessor") is None:
            raise RuntimeError("MMDetection's DetDataPreprocessor was not registered")
        model = MODELS.build(cfg.model)

    weights = tensor_weights(read_checkpoint("ultrasam", path, trust_checkpoint=trust_checkpoint),
                             ("state_dict", "model"))
    if weights and all(key.startswith("module.") for key in weights):
        weights = {key.removeprefix("module."): value for key, value in weights.items()}
    report = audit_weights(model, weights)
    adjusted = fix_ultrasam_attention(model)
    if adjusted:
        print(f"[ultrasam] adapted {adjusted} downsampled attention layers for modern PyTorch")
    return model, report, "Official UltraSam MMDetection config (SDPA-compatible attention)"


# Dispatch table: each builder returns (model, audit, implementation label).
LOADERS = {
    "usfm": build_usfm,
    "echocare": build_echocare,
    "radimagenet": build_radimagenet,
    "samus": build_samus,
    "openus": build_openus,
    "ultrasam": build_ultrasam,
}

def _device(requested: str | torch.device) -> torch.device:
    """Resolve CPU, CUDA, MPS, or ``auto`` (CUDA > MPS > CPU).

    Checks explicitly requested accelerators for availability; choosing a device
    does not install OpenUS's optional acceleration kernels.
    """
    if str(requested).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable in this PyTorch environment")
    return device


def get_foundation_model(
    name: str,
    *,
    device: str | torch.device = "cpu",
    models_dir: str | Path | None = None,
    download: bool = True,
    install_dependencies: bool = True,
    trust_checkpoint: bool | None = None,
    strict: bool = True,
    return_report: bool = False,
) -> torch.nn.Module | tuple[torch.nn.Module, dict[str, Any]]:
    """Instantiate a supported foundation model and load its pretrained weights.

    Args:
        name: Case-insensitive model name from :func:`list_foundation_models`.
        device: ``"cpu"`` (default), ``"auto"``, ``"cuda"``, ``"mps"``, or a
            :class:`torch.device`. ``"auto"`` prefers CUDA, then MPS, then CPU.
        models_dir: Checkpoint directory; defaults to ``prepare_models.py``'s
            ``DEFAULT_MODELS_DIR``. Source checkouts live in its sibling
            ``third_party/`` directory.
        download: Download missing checkpoint files. Model-specific upstream source
            may also be cloned when needed, independently of this option.
        install_dependencies: Install missing packages in the *current* Python
            environment, including native OpenMMLab dependencies for UltraSam.
        trust_checkpoint: Enable unrestricted pickle loading (unsafe). ``None``
            retains the existing UltraSam opt-in; all other models default to
            restricted deserialization. Set ``False`` to prohibit the fallback.
        strict: Raise if any state tensors are missing, unexpected, or shape
            incompatible. Set ``False`` to inspect partial checkpoint loading.
        return_report: Return a weight-audit dictionary alongside the model.

    Returns:
        The native :class:`torch.nn.Module` in evaluation mode, optionally paired
        with a report of tensor matches, coverage and checkpoint provenance.

    Raises:
        ValueError: Unsupported model name or incompatible model metadata.
        FileNotFoundError: Required checkpoint is unavailable.
        ImportError: Required dependencies are unavailable and cannot be installed.
        RuntimeError: Checkpoint loading or strict compatibility checks fail.

    Notes:
        This is model initialization, not image preprocessing or inference. Native
        model outputs differ. A PASS audit confirms state-dictionary compatibility,
        not that a forward pass has been verified on the selected device.
    """
    key = name.lower().strip()
    if key not in LOADERS:
        raise ValueError(f"Unknown foundation model {name!r}; choose from: {', '.join(LOADERS)}")

    root = Path(models_dir or DEFAULT_MODELS_DIR).expanduser().resolve()
    source_dir = _source_directory(root)
    checkpoint = _checkpoint_path(key, models_dir=root, download=download)

    _install_missing(key, install_dependencies=install_dependencies)
    if key == "ultrasam":
        if install_dependencies:
            setup = install_openmmlab(source_dir)
            failed = [row for row in setup if row["Status"] != "installed"]
            if failed:
                raise RuntimeError(f"UltraSam dependencies failed: {failed}")
        else:
            for module in ("mmengine", "mmcv", "mmdet", "mmpretrain"):
                if importlib.util.find_spec(module) is None:
                    raise ImportError(f"UltraSam requires {module}; enable install_dependencies")

    trusted = (key in DEFAULT_TRUSTED_PICKLE_MODELS if trust_checkpoint is None
               else trust_checkpoint)
    model, audit, implementation = LOADERS[key](
        checkpoint, source_dir=source_dir, trust_checkpoint=trusted
    )
    # Coverage alone can round to 100%; any unmatched key still fails strict mode.
    complete = not (audit["Missing"] or audit["Unexpected"] or audit["Shape mismatches"])
    audit = {"Model": key, "Status": "PASS" if complete else "PARTIAL",
             "Implementation": implementation, "Checkpoint": str(checkpoint), **audit}
    if strict and not complete:
        del model
        raise RuntimeError(f"{key} checkpoint mismatches: {audit['Examples']}; "
                           f"coverage {audit['Coverage (%)']}%. "
                           "Use strict=False to inspect a partially initialized model.")

    model.eval()
    target = _device(device)
    if target.type != "cpu":
        model = model.to(target)
    if return_report:
        return model, audit
    return model


# Convenience alias; both names share exactly the same behavior.
get_model = get_foundation_model
