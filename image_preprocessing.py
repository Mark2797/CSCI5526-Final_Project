#!/usr/bin/env python3
"""Deterministic ultrasound image preprocessing for the six project foundation models.

One entry point mirrors :func:`model_factory.get_foundation_model`::

    from model_factory import get_foundation_model
    from image_preprocessing import preprocess_image

    model = get_foundation_model("usfm", device="auto")
    x = preprocess_image("usfm", "data/BrEaST/images_and_masks/scan.png", device="auto")
    features = model(x)  # USFM is a feature encoder, not a malignancy classifier.

    # Segmentation: preserve spatial metadata for masks and prompt coordinates.
    sample = preprocess_image("samus", image_path, return_info=True)
    points_in_model_pixels = sample.transform_points([(x, y)])

The default return value is an NCHW, float32, batch-size-one tensor, with
three RGB-equivalent channels. Path, Pillow, NumPy and PyTorch images are
supported. No training-time augmentation or random intensity changes occur.

IMPORTANT INFERENCE BOUNDARIES:
* USFM, EchoCare, OpenUS and RadImageNet are pretrained feature encoders in
  this project's model_factory.py. They do NOT output benign/malignant scores.
* SAMUS.forward(imgs, pt, ...) requires point prompts separately.
* UltraSam is an MMDetection SAM detector requiring image *and* prompt-bearing
  DetDataSample objects. Its usual test_step invokes its own data_preprocessor.
  The default UltraSam tensor here is already normalized/padded for its IMAGE
  ENCODER, not suitable for test_step (which would normalize it twice).
  Set ultrasam_stage="detector" to get an unnormalized BGR uint8-range tensor
  for the MMDetection data_preprocessor; build data_samples separately.

Source / precision notes:
* SAMUS direct-forward data loading: authors' utils/data_us.py (256x256,
  ToTensor => [0, 1]); its forward(imgs, pt) bypasses its SAM-style preprocess.
* UltraSam config: FixScaleResize(1024, keep_ratio=True), RGB ImageNet mean/std
  in [0,255] and 1024-divisor padding inside DetDataPreprocessor.
* EchoCare: authors demonstrate RGB 256x256 inputs, without a published
  mandatory pixel normalization for their encoder usage example.
* USFM, OpenUS, RadImageNet: standardized ImageNet mean/std and square resizing
  are transparent, sensible DOWNSTREAM evaluation defaults. They must not be
  represented as verified byte-exact reproductions of each pretraining pipeline.
  If reproducing a published result, consult and lock that task's original config.

Image conversions intentionally avoid dynamic per-image min-max scaling. If a
floating-point image's range is ambiguous, pass input_range explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

ImageSource = str | Path | Image.Image | np.ndarray | torch.Tensor
InputRange = Literal["auto", "0_1", "0_255"]
ImageColor = Literal["rgb", "bgr"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessingSpec:
    """A model's deterministic image tensor contract (not a training pipeline)."""

    size: int
    geometry: Literal["square", "fit_pad"]
    normalization: Literal["imagenet", "none"]
    description: str


# Model factory's USFM instance has a fixed 224-pixel BEiT position embedding.
# EchoCare's 256 input follows the authors' example; SAMUS's 256 follows its
# data loader and configured encoder size. UltraSam's 1024 follows its config.
PREPROCESSING_SPECS: dict[str, PreprocessingSpec] = {
    "usfm": PreprocessingSpec(224, "square", "imagenet", "BEiT encoder; downstream ImageNet-normalized default"),
    "echocare": PreprocessingSpec(256, "square", "none", "MONAI Swin encoder; 0–1 RGB image"),
    "openus": PreprocessingSpec(224, "square", "imagenet", "V-Mamba teacher; downstream ImageNet-normalized default"),
    "radimagenet": PreprocessingSpec(224, "square", "imagenet", "ResNet-50 trunk; downstream ImageNet-normalized default"),
    "samus": PreprocessingSpec(256, "square", "none", "SAMUS direct forward; raw 0–1 RGB image, separate point prompts"),
    "ultrasam": PreprocessingSpec(1024, "fit_pad", "imagenet", "UltraSam SAM encoder; detector stage available separately"),
}


def list_image_preprocessors() -> tuple[str, ...]:
    """List supported model names in the same order as model_factory."""
    return tuple(PREPROCESSING_SPECS)


def get_preprocessing_spec(name: str) -> PreprocessingSpec:
    """Return a model's documented image-size, geometry and normalization rules."""
    key = name.strip().lower()
    if key not in PREPROCESSING_SPECS:
        raise ValueError(f"Unknown model {name!r}; expected one of {', '.join(PREPROCESSING_SPECS)}")
    return PREPROCESSING_SPECS[key]


def _device(value: str | torch.device) -> torch.device:
    """Match the factory's auto device preference without importing models."""
    if str(value).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if result.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return result


def _as_rgb(image: ImageSource, *, color_order: ImageColor, input_range: InputRange) -> Image.Image:
    """Decode a single 2-D image as RGB uint8 without per-image contrast changes.

    PIL inputs always follow their own color mode and are interpreted as RGB.
    color_order is relevant only for NumPy and torch arrays with 3/4 channels.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")

    if isinstance(image, torch.Tensor):
        if image.requires_grad:
            image = image.detach()
        array = image.cpu().numpy()
    elif isinstance(image, np.ndarray):
        array = image
    else:
        raise TypeError("image must be a path, Pillow image, NumPy array, or torch tensor")

    # Explicitly reject batches: the public API preprocesses one image at a time.
    if array.ndim == 4:
        raise ValueError("Expected one HxW image, not a batch; process each image separately")
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)  # CHW -> HWC
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] not in (3, 4)):
        raise ValueError(f"Expected HxW, HxWx3, HxWx4 or CHW image; got shape {array.shape}")
    if array.size == 0:
        raise ValueError("Image is empty")

    if array.dtype == np.uint8:
        pixels = array
    elif np.issubdtype(array.dtype, np.integer):
        # Never quietly clip high-bit-depth ultrasound images to uint8.
        if array.min() < 0 or array.max() > 255:
            raise ValueError("Non-uint8 integer image is outside [0,255]; convert it explicitly")
        pixels = array.astype(np.uint8)
    elif np.issubdtype(array.dtype, np.floating):
        if not np.isfinite(array).all():
            raise ValueError("Image contains NaN or infinite values")
        minimum, maximum = float(array.min()), float(array.max())
        if minimum < 0:
            raise ValueError("Input image contains negative intensities; pass an unnormalized image")
        inferred = "0_1" if maximum <= 1.0 else "0_255"
        scale = input_range if input_range != "auto" else inferred
        maximum_allowed = 1.0 if scale == "0_1" else 255.0
        if maximum > maximum_allowed:
            raise ValueError(f"Image exceeds declared input_range={scale!r}: maximum {maximum}")
        pixels = np.rint(array * (255 if scale == "0_1" else 1)).astype(np.uint8)
    else:
        raise TypeError(f"Unsupported pixel dtype {array.dtype}; use uint8 or a float array")

    if array.ndim == 3 and color_order == "bgr":
        if pixels.shape[2] == 4:
            pixels = pixels[..., [2, 1, 0, 3]]
        else:
            pixels = pixels[..., ::-1]
    return Image.fromarray(np.ascontiguousarray(pixels)).convert("RGB")


@dataclass(frozen=True)
class ProcessedImage:
    """Preprocessed tensor and geometry needed for segmentation evaluation.

    Attributes:
        tensor: Float32 image of shape (1, 3, H, W) on the chosen device.
        original_size: Original image size in (height, width) order.
        resized_size: Content size before any right/bottom padding (height, width).
        input_size: Actual model-input image dimensions (height, width).
        scale_xy: Multipliers mapping original x,y coordinates to resized pixels.
        pad_ltrb: Padding in (left, top, right, bottom) order.
        stage: ``"encoder"`` for all models, or ``"detector"`` for UltraSam.

    Notes:
        ``transform_points()`` and ``transform_boxes()`` accept coordinates
        in the ORIGINAL image reference frame. No GT-derived prompts are made.
    """

    tensor: torch.Tensor
    model_name: str
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    input_size: tuple[int, int]
    scale_xy: tuple[float, float]
    pad_ltrb: tuple[int, int, int, int]
    stage: str = "encoder"

    def transform_points(self, points: Any) -> torch.Tensor:
        """Map Nx2 (x, y) original pixels into model-pixel coordinates."""
        coords = torch.as_tensor(points, dtype=torch.float32, device=self.tensor.device)
        if coords.ndim != 2 or coords.shape[-1] != 2:
            raise ValueError("points must have shape (N,2) in (x,y) order")
        factor = coords.new_tensor(self.scale_xy)
        offset = coords.new_tensor(self.pad_ltrb[:2])
        return coords * factor + offset

    def transform_boxes(self, boxes: Any) -> torch.Tensor:
        """Map Nx4 (x1,y1,x2,y2) original boxes into model pixels."""
        coords = torch.as_tensor(boxes, dtype=torch.float32, device=self.tensor.device)
        if coords.ndim != 2 or coords.shape[-1] != 4:
            raise ValueError("boxes must have shape (N,4) in xyxy order")
        sx, sy = self.scale_xy
        left, top, _, _ = self.pad_ltrb
        return coords * coords.new_tensor((sx, sy, sx, sy)) + coords.new_tensor((left, top, left, top))

    def preprocess_mask(self, mask: ImageSource) -> torch.Tensor:
        """Nearest-neighbor resize/pad a GT mask using identical geometry.

        Returns a (1,1,H,W) tensor, preserving categorical mask values. This
        should only be used to align labels for evaluation, never to generate
        segmentation prompts if the aim is prompt-free performance.
        """
        if isinstance(mask, (str, Path)):
            with Image.open(mask) as im:
                raw = np.array(im)
        elif isinstance(mask, Image.Image):
            raw = np.array(mask)
        elif isinstance(mask, torch.Tensor):
            raw = mask.detach().cpu().numpy()
        else:
            raw = np.asarray(mask)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        if raw.ndim != 2:
            raise ValueError("Masks must be single-channel HxW arrays")
        if tuple(raw.shape) != self.original_size:
            raise ValueError(f"Mask shape {raw.shape} differs from original image {self.original_size}")
        if not np.issubdtype(raw.dtype, np.number) and raw.dtype != np.bool_:
            raise TypeError("Masks must contain numeric or boolean values")
        tensor = torch.from_numpy(np.array(raw, dtype=np.float32, copy=True))[None, None]
        tensor = F.interpolate(tensor, size=self.resized_size, mode="nearest-exact")
        left, top, right, bottom = self.pad_ltrb
        tensor = F.pad(tensor, (left, right, top, bottom))
        return tensor.to(self.tensor.device)

    def restore_mask(self, prediction: torch.Tensor, *, mode: str = "bilinear") -> torch.Tensor:
        """Undo padding/resize on predicted masks, returning original HxW.

        Accepts [H,W], [C,H,W] or [B,C,H,W]; returns NCHW. Use ``nearest`` for
        discrete labels, ``bilinear`` for probabilities/logits.
        """
        if mode not in ("bilinear", "nearest", "nearest-exact"):
            raise ValueError("mode must be bilinear, nearest, or nearest-exact")
        y = torch.as_tensor(prediction)
        if y.ndim == 2:
            y = y[None, None]
        elif y.ndim == 3:
            y = y[None]
        elif y.ndim != 4:
            raise ValueError("prediction must have 2, 3, or 4 dimensions")
        if tuple(y.shape[-2:]) != self.input_size:
            interpolation = {"size": self.input_size, "mode": mode}
            if mode == "bilinear":
                interpolation["align_corners"] = False
            y = F.interpolate(y.float(), **interpolation)
        left, top, _, _ = self.pad_ltrb
        rh, rw = self.resized_size
        y = y[..., top:top + rh, left:left + rw]
        interpolation = {"size": self.original_size, "mode": mode}
        if mode == "bilinear":
            interpolation["align_corners"] = False
        return F.interpolate(y.float(), **interpolation)


def preprocess_image(
    model_name: str,
    image: ImageSource,
    *,
    device: str | torch.device = "cpu",
    input_range: InputRange = "auto",
    color_order: ImageColor = "rgb",
    ultrasam_stage: Literal["encoder", "detector"] = "encoder",
    return_info: bool = False,
) -> torch.Tensor | ProcessedImage:
    """Convert one ultrasound image to the named model's deterministic input.

    Args:
        model_name: One of the six names in :func:`list_image_preprocessors`.
        image: Image filepath, PIL image, NumPy HWC/HW, or PyTorch CHW/HWC/HW.
        device: ``"cpu"`` (default), ``"auto"``, ``"cuda"``, ``"mps"``.
        input_range: For floating array/tensor inputs: ``"0_1"``, ``"0_255"``,
            or infer by maximum. PIL/path and uint8 inputs always mean [0,255].
        color_order: ``"bgr"`` for OpenCV arrays (not PIL/path); else ``"rgb"``.
        ultrasam_stage: ``"encoder"`` outputs RGB image normalized and padded
            as UltraSam's backbone expects. ``"detector"`` outputs *unnormalized*
            BGR 0–255 and no padding, for MMDetection's DetDataPreprocessor.
            The latter still needs a DetDataSample with segmentation prompts.
        return_info: Return :class:`ProcessedImage` including spatial metadata;
            otherwise return only its ``.tensor`` (shape [1,3,H,W]).

    Returns:
        Model-specific float32 tensor or spatially annotated ProcessedImage.

    Note:
        For segmentation, prompt creation and task-specific model invocation
        are separate from image preprocessing. Do not treat raw encoder features
        as calibrated task predictions.
    """
    spec = get_preprocessing_spec(model_name)
    name = model_name.lower().strip()
    if input_range not in ("auto", "0_1", "0_255"):
        raise ValueError("input_range must be 'auto', '0_1', or '0_255'")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be 'rgb' or 'bgr'")
    if ultrasam_stage not in ("encoder", "detector"):
        raise ValueError("ultrasam_stage must be 'encoder' or 'detector'")
    if name != "ultrasam" and ultrasam_stage != "encoder":
        raise ValueError("ultrasam_stage='detector' is only applicable to UltraSam")

    rgb = _as_rgb(image, color_order=color_order, input_range=input_range)
    original_width, original_height = rgb.size
    if spec.geometry == "square":
        resized_width = resized_height = spec.size
        # SAMUS's author loader uses square interpolation, with no padding.
        changed = rgb.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    else:
        # UltraSam uses keep_ratio=True; pad bottom/right after normalization.
        ratio = spec.size / max(original_width, original_height)
        resized_width = max(1, min(spec.size, int(round(original_width * ratio))))
        resized_height = max(1, min(spec.size, int(round(original_height * ratio))))
        changed = rgb.resize((resized_width, resized_height), Image.Resampling.BILINEAR)

    pixel_array = np.array(changed, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(pixel_array).permute(2, 0, 1).float()  # CHW, RGB, [0,255]
    if name == "ultrasam" and ultrasam_stage == "detector":
        # MMDetection's DetDataPreprocessor applies bgr_to_rgb and ImageNet
        # normalization itself. Returning normalized RGB here would do it twice.
        tensor = tensor.flip(0)  # raw BGR, [0,255], unpadded
        input_size = (resized_height, resized_width)
        padding = (0, 0, 0, 0)
    else:
        tensor = tensor / 255.0
        if spec.normalization == "imagenet":
            mean = tensor.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
            std = tensor.new_tensor(IMAGENET_STD).view(3, 1, 1)
            tensor = (tensor - mean) / std
        if spec.geometry == "fit_pad":
            # Pad with zero in *normalized* RGB space, as MMDet does after
            # normalization; do not pad raw RGB black then normalize that.
            right, bottom = spec.size - resized_width, spec.size - resized_height
            tensor = F.pad(tensor, (0, right, 0, bottom))
            padding = (0, 0, right, bottom)
        else:
            padding = (0, 0, 0, 0)
        input_size = (tensor.shape[-2], tensor.shape[-1])

    tensor = tensor.unsqueeze(0).to(_device(device))
    result = ProcessedImage(
        tensor=tensor,
        model_name=name,
        original_size=(original_height, original_width),
        resized_size=(resized_height, resized_width),
        input_size=input_size,
        scale_xy=(resized_width / original_width, resized_height / original_height),
        pad_ltrb=padding,
        stage=ultrasam_stage,
    )
    return result if return_info else result.tensor


def get_image_preprocessor(model_name: str, **default_kwargs: Any):
    """Create a reusable callable bound to a model name and optional settings.

    Example::

        preprocess = get_image_preprocessor("openus", device="auto")
        x1 = preprocess("image_a.png")
        x2 = preprocess("image_b.png")
    """
    get_preprocessing_spec(model_name)  # Validate the name immediately.
    return partial(preprocess_image, model_name, **default_kwargs)


# Short alias for notebooks. Both functions are identical.
preprocess = preprocess_image
