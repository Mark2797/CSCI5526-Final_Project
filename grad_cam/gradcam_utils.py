"""Grad-CAM utilities for the BrEaST malignancy classifiers.

Each supported configuration is rebuilt from the checkpoint that produced its
saved test predictions (encoder + trained head), so Grad-CAM explains the same
classifier that was evaluated in the project, not a re-trained surrogate.
Grad-CAM follows Selvaraju et al. (ICCV 2017), arXiv:1610.02391.
"""
from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT: Path | None = None

# (family, variant, model). Encoders whose last stages are spatial feature maps;
# USFM (ViT) and OpenUS (V-Mamba, CLS-token head) are handled by the
# transformer-explainability experiment instead.
CONFIGS = (
    ('foundation', 'pretrained', 'radimagenet'),
    ('foundation', 'fine_tuned', 'radimagenet'),
    ('foundation', 'pretrained', 'echocare'),
    ('foundation', 'fine_tuned', 'echocare'),
    ('baseline', 'frozen', 'resnet50_imagenet'),
    ('baseline', 'fine_tuned', 'resnet50_imagenet'),
    ('baseline', 'fine_tuned', 'resnet50_random'),
)
STAGES = ('stage_3', 'stage_4')   # stage_4 = last spatial map before global pooling

BASELINE_MEAN = (0.485, 0.456, 0.406)
BASELINE_STD = (0.229, 0.224, 0.225)


def configure(root: Path):
    global ROOT
    ROOT = Path(root)


@dataclass
class Classifier:
    """A rebuilt malignancy classifier and the hooks Grad-CAM needs."""
    variant: str
    model: str
    net: nn.Module                                   # forward(x) -> malignancy logit, shape (B,)
    stages: dict[str, nn.Module]                     # stage name -> module whose output is a B,C,H,W map
    preprocess: Callable[[dict], torch.Tensor]       # BrEaST record -> 1,3,H,W input
    checkpoint: Path
    predictions: Path                                # saved test predictions of this classifier
    probability_column: str
    prediction_column: str
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------

class StandardizedLinearHead(nn.Module):
    """sklearn StandardScaler + LogisticRegression, as saved by foundation_frozen."""

    def __init__(self, ck):
        super().__init__()
        self.register_buffer('mean', ck['feature_mean'].float())
        self.register_buffer('scale', ck['feature_scale'].float())
        self.register_buffer('weight', ck['head_weight'].float().reshape(-1))
        self.register_buffer('bias', ck['head_bias'].float().reshape(()))

    def forward(self, f):
        return ((f - self.mean) / self.scale) @ self.weight + self.bias


class LinearHead(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.linear = nn.Linear(state['weight'].shape[1], 1)
        self.linear.load_state_dict(state, strict=True)

    def forward(self, f):
        return self.linear(f).squeeze(1)


class EncoderClassifier(nn.Module):
    """Pooled encoder features followed by a malignancy head."""

    def __init__(self, encoder, pool, head):
        super().__init__()
        self.encoder, self.pool, self.head = encoder, pool, head

    def forward(self, x):
        return self.head(self.pool(self.encoder(x)))


def _echocare_pool(outputs):
    # foundation_frozen._feature_tensor / BinaryFineTuner.features: last stage, spatial mean.
    return outputs[-1].mean(dim=(2, 3))


def _flat(features):
    return features


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _load(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'Missing checkpoint {path.relative_to(ROOT)}; download it from the '
                                'shared folder in model_checkpoints.txt (same relative path).')
    return torch.load(path, map_location='cpu', weights_only=True)


def _check_split(ck, path, fingerprint):
    if ck.get('split_fingerprint') != fingerprint:
        raise ValueError(f'{path}: checkpoint was trained on another split')


def _echocare_encoder():
    # Same constructor arguments as model_factory.build_echocare.
    from monai.networks.nets.swin_unetr import SwinTransformer
    return SwinTransformer(in_chans=3, embed_dim=128, window_size=[8, 8], patch_size=[2, 2],
                           depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32], mlp_ratio=4.0,
                           qkv_bias=True, use_checkpoint=False, spatial_dims=2, use_v2=True)


def _foundation_preprocess(name):
    from image_preprocessing import preprocess_image

    def run(record):
        return preprocess_image(name, record['image_path'], device='cpu')
    return run


def _baseline_preprocess(record):
    # Identical to eval_transform in baseline_frozen / baseline_fine_tuned.
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(BASELINE_MEAN, BASELINE_STD)])
    with Image.open(record['image_path']) as image:
        return transform(image.convert('RGB')).unsqueeze(0)


def build_classifier(variant: str, model: str, fingerprint: str, device='cpu') -> Classifier:
    if model in ('radimagenet', 'echocare'):
        if variant == 'pretrained':
            path = ROOT / 'foundation_frozen' / 'results' / 'classification' / model / 'frozen_model.pt'
            ck = _load(path)
            _check_split(ck, path, fingerprint)
            if ck.get('model_name') != model or ck.get('task') != 'frozen_encoder_linear_probe':
                raise ValueError(f'{path}: unexpected checkpoint identity')
            encoder_state, head = ck['encoder_state_dict'], StandardizedLinearHead(ck)
            predictions = path.parent / 'test_predictions.csv'
            columns = ('malignant_probability', 'predicted_label')
        else:
            path = ROOT / 'foundation_fine_tuned' / 'results' / 'classification' / model / 'best.pt'
            ck = _load(path)
            _check_split(ck, path, fingerprint)
            if ck.get('model_name') != model:
                raise ValueError(f'{path}: unexpected checkpoint identity')
            encoder_state, head = ck['backbone_state_dict'], LinearHead(ck['head_state_dict'])
            predictions = path.parent / 'test_predictions.csv'
            columns = ('probability', 'prediction')
        if model == 'radimagenet':
            from model_factory import RadImageNetBackbone
            encoder = RadImageNetBackbone()
            encoder.load_state_dict(encoder_state, strict=True)
            net = EncoderClassifier(encoder, _flat, head)
            stages = {'stage_3': encoder.backbone[6], 'stage_4': encoder.backbone[7]}
        else:
            encoder = _echocare_encoder()
            encoder.load_state_dict(encoder_state, strict=True)
            net = EncoderClassifier(encoder, _echocare_pool, head)
            stages = {'stage_3': encoder.layers3[0], 'stage_4': encoder.layers4[0]}
        preprocess = _foundation_preprocess(model)
    elif model in ('resnet50_imagenet', 'resnet50_random'):
        from torchvision.models import resnet50
        init = 'imagenet' if model == 'resnet50_imagenet' else 'scratch'
        if variant == 'frozen':
            path = (ROOT / 'baseline_frozen' / 'results' / 'classification' / 'checkpoints'
                    / f'resnet50_frozen_{init}_best.pt')
            predictions = path.parent.parent / f'resnet50_frozen_{init}_test_predictions.csv'
            arch = 'resnet50_frozen'
        else:
            path = (ROOT / 'baseline_fine_tuned' / 'results' / 'classification' / 'checkpoints'
                    / f'resnet50_{init}_best.pt')
            predictions = path.parent.parent / f'resnet50_{init}_test_predictions.csv'
            arch = 'resnet50'
        ck = _load(path)
        _check_split(ck, path, fingerprint)
        if ck.get('architecture') != arch or ck.get('initialization') != init:
            raise ValueError(f'{path}: unexpected checkpoint identity')
        state = ck['model_state_dict']
        trunk = resnet50(weights=None)
        if variant == 'frozen':
            trunk.fc = nn.Identity()
            trunk.load_state_dict({k[len('encoder.'):]: v for k, v in state.items()
                                   if k.startswith('encoder.')}, strict=True)
            head = LinearHead({'weight': state['head.weight'], 'bias': state['head.bias']})
        else:
            trunk.fc = nn.Linear(trunk.fc.in_features, 1)
            trunk.load_state_dict(state, strict=True)
            fc, trunk.fc = trunk.fc, nn.Identity()
            head = LinearHead(fc.state_dict())
        net = EncoderClassifier(trunk, _flat, head)
        stages = {'stage_3': trunk.layer3, 'stage_4': trunk.layer4}
        preprocess = _baseline_preprocess
        columns = ('malignant_probability', 'predicted_label')
    else:
        raise ValueError(f'Grad-CAM is not configured for {variant}/{model}')
    net.eval().requires_grad_(False).to(device)
    return Classifier(variant, model, net, stages, preprocess, path, predictions, *columns)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

def grad_cam(clf: Classifier, x: torch.Tensor, stage_names=STAGES):
    """Return ({stage: H×W Grad-CAM for the malignant logit}, logit).

    Grad-CAM_k = ReLU(Σ_c α_c A_c),  α_c = mean over positions of ∂logit/∂A_c.
    A positive map marks regions whose activation increases the malignancy logit.
    """
    captured = {}

    def make_hook(name):
        def hook(_module, _inputs, output):
            if not torch.is_tensor(output) or output.ndim != 4:
                raise RuntimeError(f'{clf.model}: {name} output is not a B,C,H,W map')
            output.retain_grad()
            captured[name] = output
        return hook

    handles = [clf.stages[s].register_forward_hook(make_hook(s)) for s in stage_names]
    device = next(clf.net.parameters()).device
    try:
        x = x.to(device).clone().requires_grad_(True)   # builds the graph although weights are frozen
        with torch.enable_grad():
            logit = clf.net(x)
            if logit.shape != (1,):
                raise RuntimeError(f'Expected one malignancy logit, got {tuple(logit.shape)}')
            logit.sum().backward()
    finally:
        for h in handles:
            h.remove()
    maps = {}
    for s in stage_names:
        A, G = captured[s].detach()[0], captured[s].grad.detach()[0]
        if not torch.isfinite(G).all():
            raise ValueError(f'{clf.model}: non-finite gradients at {s}')
        alpha = G.mean(dim=(1, 2))
        maps[s] = F.relu((alpha[:, None, None] * A).sum(0)).float().cpu().numpy()
    return maps, float(logit.detach().cpu())


@contextmanager
def randomized(clf: Classifier, part: str, seed: int):
    """Temporarily re-initialize part of the classifier (model-randomization sanity check).

    part='head'    : the malignancy head gets random weights of the same norm.
    part='stage_4' : additionally, every layer of the last spatial stage is re-initialized
                     (cascading randomization, Adebayo et al., NeurIPS 2018).
    The original weights are restored on exit.
    """
    head = clf.net.head
    modules = [head] + ([clf.stages['stage_4']] if part == 'stage_4' else [])
    saved = [copy.deepcopy(m.state_dict()) for m in modules]
    generator = torch.Generator().manual_seed(seed)
    try:
        with torch.no_grad():
            weight = head.weight if isinstance(head, StandardizedLinearHead) else head.linear.weight
            noise = torch.randn(weight.shape, generator=generator).to(weight)
            weight.copy_(noise * weight.norm() / noise.norm())
            if part == 'stage_4':
                torch.manual_seed(seed)
                for module in clf.stages['stage_4'].modules():
                    if module is not clf.stages['stage_4'] and hasattr(module, 'reset_parameters'):
                        module.reset_parameters()
                    if hasattr(module, 'reset_running_stats'):
                        module.reset_running_stats()
            elif part != 'head':
                raise ValueError(part)
        yield
    finally:
        for module, state in zip(modules, saved):
            module.load_state_dict(state)


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(cam, dtype=np.float32))[None, None]
    return F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)[0, 0].numpy()


# ---------------------------------------------------------------------------
# Lesion-relative regions on the analysis grid
# ---------------------------------------------------------------------------

def lesion_regions(mask: np.ndarray, band: int) -> dict[str, np.ndarray]:
    """Mutually exclusive regions around a lesion mask (analysis-grid pixels).

    margin    : within `band` pixels of the lesion boundary, inside or outside
                (BI-RADS margin / halo appear here)
    core      : lesion interior beyond the margin band
    posterior : below the lesion, within its horizontal extent, outside the band
                (posterior acoustic features: shadowing / enhancement)
    other     : everything else
    """
    from scipy.ndimage import binary_dilation, binary_erosion
    mask = np.asarray(mask, bool)
    structure = np.ones((3, 3), bool)
    grown = binary_dilation(mask, structure, iterations=band)
    shrunk = binary_erosion(mask, structure, iterations=band, border_value=0)
    margin = grown & ~shrunk
    core = shrunk
    rows, cols = np.nonzero(mask)
    posterior = np.zeros_like(mask)
    posterior[rows.max() + 1:, cols.min():cols.max() + 1] = True
    posterior &= ~margin & ~core
    other = ~(margin | core | posterior)
    return {'core': core, 'margin': margin, 'posterior': posterior, 'other': other}


def saved_predictions(clf: Classifier, test_ids):
    frame = pd.read_csv(clf.predictions, dtype={'case_id': str}).set_index('case_id').loc[list(test_ids)]
    return (frame[clf.probability_column].to_numpy(float), frame[clf.prediction_column].to_numpy(int))
