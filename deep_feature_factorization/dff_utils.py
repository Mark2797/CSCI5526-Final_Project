"""Shared Deep Feature Factorization utilities for BrEaST.

Checkpoint adapters and layer discovery follow linear_probing/training.ipynb.
DFF factorization follows Collins et al. (ECCV 2018), arXiv:1806.10206.
Only the image encoder is invoked; segmentation prompts/heads are not inputs.
"""
from __future__ import annotations
import gc, hashlib, json, math, re, warnings
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import zoom
from sklearn.decomposition import NMF
from torch.nn import functional as F
from image_preprocessing import ProcessedImage, preprocess_image
from model_factory import get_foundation_model

ROOT = None
DEVICE = None
fingerprint = None
BASELINE_SET = {'resnet50_random','resnet50_imagenet',
                'unet_resnet34_random','unet_resnet34_imagenet'}
BASELINE_EXPERIMENTS = tuple((name, variant) for variant in ('frozen','fine_tuned')
    for name in ('resnet50_random','resnet50_imagenet',
                 'unet_resnet34_random','unet_resnet34_imagenet')
    if not (variant == 'frozen' and name.endswith('_random')))

def configure(root: Path, device: torch.device, split_fingerprint: str):
    global ROOT, DEVICE, fingerprint
    ROOT, DEVICE, fingerprint = Path(root), torch.device(device), str(split_fingerprint)



def load_ultrasam_finetuned_weights(model, path):
    """Load an MMEngine training checkpoint with a *scoped* reviewed allowlist.

    The fine-tuned best_*.pth contains MMEngine HistoryBuffer and NumPy pickle
    metadata besides the weights. Avoid MMEngine's version-dependent torch.load
    defaults: load explicitly with weights_only=True, then apply state_dict.
    This is intended only for the checkpoint produced by our own training run.
    """
    from mmengine.logging.history_buffer import HistoryBuffer

    np_core = np._core if hasattr(np, '_core') else np.core
    reconstruct = np_core.multiarray._reconstruct
    scalar = np_core.multiarray.scalar
    allowed = [
        HistoryBuffer, np.ndarray, np.dtype, slice, getattr,
        (reconstruct, 'numpy.core.multiarray._reconstruct'),
        (reconstruct, 'numpy._core.multiarray._reconstruct'),
        (scalar, 'numpy.core.multiarray.scalar'),
        (scalar, 'numpy._core.multiarray.scalar'),
    ]
    # NumPy 1.x and 2.x dynamically construct dtype classes.
    for dtype in (np.bool_, np.int8, np.int16, np.int32, np.int64,
                  np.uint8, np.uint16, np.uint32, np.uint64,
                  np.float16, np.float32, np.float64,
                  np.complex64, np.complex128):
        allowed.append(type(np.dtype(dtype)))
    allowed = list(dict.fromkeys(allowed))

    try:
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(str(path), map_location='cpu', weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            'UltraSam restricted checkpoint load failed. Only use a verified '
            'training checkpoint; inspect any unexpected global in the chained error. '
            'Do not switch to weights_only=False to bypass this check.'
        ) from exc

    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('state_dict'), dict):
        raise ValueError('UltraSam fine-tuned checkpoint must have a state_dict mapping')
    weights = {k.removeprefix('module.'): v for k, v in checkpoint['state_dict'].items()}
    if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in weights.items()):
        raise ValueError('UltraSam state_dict must contain only named tensors')
    reference = model.state_dict()
    matches = {k: v for k, v in weights.items()
               if k in reference and reference[k].shape == v.shape}
    if len(matches) < 0.9 * len(reference):
        raise RuntimeError(f'UltraSam fine-tuned checkpoint coverage too low: '
                           f'{len(matches)}/{len(reference)} tensors. '
                           'Refusing unverified encoder.')
    # No trainable model components are changed except tensors from the verified
    # fine-tuned state dict; the image encoder is subsequently frozen for probing.
    report = model.load_state_dict(matches, strict=False)
    print(f'[UltraSam] fine-tuned weights loaded safely: '
          f'{len(matches)}/{len(reference)} tensors '
          f'(missing={len(report.missing_keys)}, unexpected={len(report.unexpected_keys)})')
    del checkpoint, weights, matches, reference


def finetuned_checkpoint(name):
    base=ROOT/'foundation_fine_tuned'/'results'
    if name in ('usfm','echocare','openus','radimagenet'):
        path=base/'classification'/name/'best.pt'
    elif name=='samus':
        path=base/'segmentation'/'samus'/'best.pt'
    elif name=='ultrasam':
        result_dir=base/'segmentation'/'ultrasam'
        summary=result_dir/'test_metrics.json'
        preferred=None
        if summary.is_file():
            info=json.loads(summary.read_text(encoding='utf-8'))
            if info.get('split_fingerprint')!=fingerprint:
                raise ValueError('UltraSam test metrics use another dataset split')
            old=Path(str(info.get('Best checkpoint','')))
            if old.parent.name:
                choices=sorted((result_dir/'runs'/old.parent.name).glob('best_*.pth'))
                if len(choices)==1: preferred=choices[0]
        paths=sorted((result_dir/'runs').glob('*/best_*.pth'))
        if preferred is not None: return preferred
        if len(paths)!=1:
            raise FileNotFoundError(f'UltraSam requires ONE unambiguous best_*.pth; found {len(paths)} in {result_dir}.')
        path=paths[0]
    else: raise ValueError(name)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError('Missing fine-tuned checkpoint: '+str(path))
    return path


# Baseline encoders: load existing BEST checkpoints without retraining or
# downloading ImageNet weights. The stored diagnosis head / segmentation decoder
# is NOT used as an input to the probes.
BASELINE_SET = {'resnet50_random','resnet50_imagenet',
                'unet_resnet34_random','unet_resnet34_imagenet'}
BASELINE_IMAGE_MEAN = (0.485, 0.456, 0.406)
BASELINE_IMAGE_STD = (0.229, 0.224, 0.225)

class BaselineFeatureEncoder(torch.nn.Module):
    """Exact ResNet stem + stages, ending with global average pooling."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        m = self.encoder
        x = m.relu(m.bn1(m.conv1(x)))
        x = m.maxpool(x)
        for stage in (m.layer1, m.layer2, m.layer3, m.layer4):
            x = stage(x)
        return torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)


def baseline_checkpoint_path(name, variant):
    if (name, variant) not in BASELINE_EXPERIMENTS:
        raise ValueError(f'Unsupported baseline experiment: {variant}/{name}')
    task = 'classification' if name.startswith('resnet50') else 'segmentation'
    model_prefix = 'resnet50' if task == 'classification' else 'unet_resnet34'
    init = ('imagenet' if name.endswith('_imagenet') else
            'scratch')
    filename = f'{model_prefix}_{"frozen_" if variant == "frozen" else ""}{init}_best.pt'
    # Support the current baseline_frozen/ and the older baseline/ layout.
    basefolders = (('baseline_frozen', 'baseline') if variant == 'frozen'
                   else ('baseline_fine_tuned',))
    tried = []
    for folder in basefolders:
        root = ROOT / folder / 'results' / task
        candidates = [root/'checkpoints'/filename, root/filename]
        for candidate in candidates:
            tried.append(str(candidate))
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
    raise FileNotFoundError(
        f'Missing {variant}/{name} best checkpoint. Expected: ' + '; '.join(tried)
        + '. Download your original baseline best checkpoints; a new random initialization '
          'would invalidate the comparison.')


def load_baseline_encoder(name, variant):
    from torchvision.models import resnet34, resnet50
    path = baseline_checkpoint_path(name, variant)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    init = ('imagenet' if name.endswith('_imagenet') else
            'scratch')
    task = 'classification' if name.startswith('resnet50') else 'segmentation'
    expected_arch = ('resnet50' if task == 'classification' else 'unet_resnet34')
    if variant == 'frozen': expected_arch += '_frozen'
    if (checkpoint.get('split_fingerprint') != fingerprint or
        checkpoint.get('architecture') != expected_arch or
        checkpoint.get('initialization') != init):
        raise ValueError(f'Baseline checkpoint identity/split mismatch: {path}')
    full_state = checkpoint.get('model_state_dict')
    if not isinstance(full_state, dict) or not full_state:
        raise ValueError(f'Missing baseline model_state_dict: {path}')
    if task == 'classification' and variant == 'frozen':
        if 'head.weight' not in full_state:
            raise ValueError(f'Frozen ResNet-50 checkpoint lacks trained head: {path}')
        encoder_state = {k[len('encoder.'):]:v for k,v in full_state.items()
                         if k.startswith('encoder.')}
    elif task == 'classification':
        if 'fc.weight' not in full_state or full_state['fc.weight'].shape[0] != 1:
            raise ValueError(f'ResNet-50 trained classifier has unexpected output size: {path}')
        encoder_state = {k:v for k,v in full_state.items() if not k.startswith('fc.')}
    else:
        if not any(k.startswith('up4.') for k in full_state):
            raise ValueError(f'U-Net checkpoint lacks the trained decoder: {path}')
        encoder_state = {k[len('encoder.'):]:v for k,v in full_state.items()
                         if k.startswith('encoder.')}
    encoder = (resnet50(weights=None) if task == 'classification' else resnet34(weights=None))
    encoder.fc = torch.nn.Identity()
    if task == 'segmentation':encoder.avgpool = torch.nn.Identity()
    # Exact key/shape match; never silently probe a randomly initialized layer.
    encoder.load_state_dict(encoder_state, strict=True)
    model = BaselineFeatureEncoder(encoder).to(DEVICE)
    model.eval().requires_grad_(False)
    print(f'[BASELINE LOAD] {variant}/{name}: {path.relative_to(ROOT)}')
    return model, str(path.relative_to(ROOT))


def baseline_preprocess(name, image_path):
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    image_size = 224 if name.startswith('resnet50') else 256
    with Image.open(image_path) as image:
        image = TF.resize(image.convert('RGB'), [image_size, image_size],
                          interpolation=InterpolationMode.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(image), BASELINE_IMAGE_MEAN, BASELINE_IMAGE_STD)
    return tensor.unsqueeze(0).to(DEVICE)

def load_encoder(name, variant):
    if name in BASELINE_SET:
        return load_baseline_encoder(name, variant)
    model=get_foundation_model(name,device=DEVICE,strict=True)
    source='Official pretrained checkpoint (model_factory)'
    if variant=='fine_tuned':
        path=finetuned_checkpoint(name)
        if name=='ultrasam':
            load_ultrasam_finetuned_weights(model, path)
        else:
            ck=torch.load(path,map_location='cpu',weights_only=True)
            if ck.get('model_name')!=name or ck.get('split_fingerprint')!=fingerprint:
                raise ValueError(f'{name} fine-tuned checkpoint metadata mismatch')
            state=(ck.get('backbone_state_dict') if name!='samus' else ck.get('model_state_dict'))
            if not isinstance(state,dict) or not state:
                raise ValueError(f'{name}: missing trainable backbone weights')
            model.load_state_dict(state,strict=True)
            del ck
        source=str(path.relative_to(ROOT))
    model.eval().requires_grad_(False)
    return model, source

def choose_indices(n, count=4):
    if n<=0: return []
    return sorted(set(int(v) for v in np.linspace(0,n-1,min(n,count)).round()))

def choose_encoder_layers(model, name):
    """Return stable (layer_label, module_path) pairs. Fail explicitly if architecture changes."""
    modules=dict(model.named_modules())
    if name in BASELINE_SET:
        paths=[f'encoder.layer{i}' for i in range(1,5)]
        if not all(p in modules for p in paths):
            raise RuntimeError(f'Baseline missing encoder stages: {name}')
    elif name=='openus':
        # The OpenUS teacher calls stage.blocks() directly, not stage(), so hooks
        # on 'layers.0' ... 'layers.3' never fire. outnorm0..3 ARE executed and
        # provide the normalized intermediate image-encoder representations.
        paths=[f'outnorm{i}' for i in range(4)]
        missing=[path for path in paths if path not in modules]
        if missing:
            raise RuntimeError(f'OpenUS missing expected stage norms: {missing}')
    elif name=='radimagenet':
        paths=[f'backbone.{i}' for i in (4,5,6,7) if f'backbone.{i}' in modules]
    elif name=='echocare':
        paths=[]
        for i in range(1,5):
            path=next((k for k in (f'layers{i}.0',f'layers{i}') if k in modules),None)
            if path: paths.append(path)
    else:
        prefixes = ({'usfm':['blocks'],
                     'samus':['image_encoder.blocks'],
                     'ultrasam':['backbone.image_encoder.blocks','backbone.blocks',
                                 'backbone.layers','backbone.stages'],
                     'openus':['backbone.layers','layers','backbone.stages','stages']}
                    .get(name,[]))
        paths=[]
        for prefix in prefixes:
            items=[(int(k[len(prefix)+1:]),k) for k in modules
                   if re.fullmatch(re.escape(prefix)+r'\.\d+', k)]
            items.sort()
            if items:
                paths=[items[i][1] for i in choose_indices(len(items))]
                break
        if not paths:
            # Find the deepest sequential family; never silently substitute the mask decoder.
            family={}
            for key in modules:
                match=re.fullmatch(r'(.+\.(?:blocks|layers|stages))\.(\d+)',key)
                if match and ('encoder' in key or name=='openus' or 'backbone' in key):
                    family.setdefault(match.group(1),[]).append((int(match.group(2)),key))
            if family:
                prefix=max(family,key=lambda k:(len(family[k]), k.count('.')))
                items=sorted(family[prefix])
                paths=[items[i][1] for i in choose_indices(len(items))]
    if not paths:
        raise RuntimeError(f'No image-encoder stage hooks found for {name}; inspect model.named_modules() first.')
    if len(paths) < 2:
        warnings.warn(f'{name}: only {len(paths)} intermediate stage(s) discovered.')
    return [(f'layer_{i+1}',path) for i,path in enumerate(paths)]+[('final','<encoder_output>')]



# ---- DFF spatial activations (do NOT global-pool features) -----------------

def find_project_root() -> Path:
    for d in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        if all((d/f).exists() for f in ('prepare_breast.py','model_factory.py','image_preprocessing.py')):
            return d
    raise FileNotFoundError('Run from the repository root or deep_feature_factorization/.')


def load_verified_split(root, records):
    """Reuse the unchanged canonical 252-lesion split; verify its fingerprint."""
    path=Path(root)/'stratified_split.json'
    if not path.is_file(): raise FileNotFoundError(path)
    lesion=sorted((r for r in records if int(r['label']) in (0,1)),key=lambda r: str(r['case_id']))
    ids=[str(r['case_id']) for r in lesion]
    labels=[int(r['label']) for r in lesion]
    fp=hashlib.sha256('\n'.join(f'{a}:{b}' for a,b in zip(ids,labels)).encode()).hexdigest()
    saved=json.loads(path.read_text(encoding='utf-8'))
    if saved.get('fingerprint')!=fp:
        raise ValueError('Canonical split fingerprint mismatch; do not regenerate it.')
    parts={k:[str(x) for x in saved[k]] for k in ('train','val','test')}
    flat=sum(parts.values(),[])
    if len(flat)!=len(ids) or len(set(flat))!=len(ids) or set(flat)!=set(ids):
        raise ValueError('Canonical split must cover every lesion case exactly once.')
    if len(ids)!=252:
        warnings.warn(f'Found {len(ids)} lesion cases; expected original BrEaST 252.')
    return parts,fp


def read_lesion_mask(rec):
    paths=rec.get('tumor_mask_paths') or (
        [rec['tumor_mask_path']] if rec.get('tumor_mask_path') else [])
    if not paths:
        raise ValueError(f"Missing lesion mask for {rec['case_id']}")
    masks=[]
    for p in paths:
        with Image.open(p) as im:masks.append(np.asarray(im.convert('L'))>0)
    if any(x.shape!=masks[0].shape for x in masks):
        raise ValueError(f"Inconsistent masks for {rec['case_id']}")
    mask=np.logical_or.reduce(masks)
    if not mask.any():raise ValueError(f"Empty lesion mask for {rec['case_id']}")
    return mask


def preprocess_for_dff(name, image_path):
    """Reuse the precise 224/256 ImageNet baseline transform or project foundation transform."""
    if name not in BASELINE_SET:
        return preprocess_image(name,image_path,device=DEVICE,return_info=True)
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    size=224 if name.startswith('resnet50') else 256
    with Image.open(image_path) as opened:
        im=ImageOps.exif_transpose(opened).convert('RGB')
        w,h=im.size
        im=TF.resize(im,[size,size],interpolation=InterpolationMode.BILINEAR)
        tensor=TF.normalize(TF.to_tensor(im),BASELINE_IMAGE_MEAN,BASELINE_IMAGE_STD)
    return ProcessedImage(tensor=tensor.unsqueeze(0).to(DEVICE),model_name=name,
        original_size=(h,w),resized_size=(size,size),input_size=(size,size),
        scale_xy=(size/w,size/h),pad_ltrb=(0,0,0,0))


def unwrap_spatial_tensor(out):
    """Find a batch-aligned spatial tensor without using task heads or GT prompts."""
    if torch.is_tensor(out): return out if out.ndim>=3 and out.shape[0]==1 else None
    if isinstance(out,(tuple,list)):
        for value in reversed(out):
            x=unwrap_spatial_tensor(value)
            if x is not None:return x
    if isinstance(out,dict):
        for value in reversed(list(out.values())):
            x=unwrap_spatial_tensor(value)
            if x is not None:return x
    return None


def to_spatial_chw(out, model_name):
    """Convert encoder stage outputs to C,H,W; never invent spatial maps from pooled vectors."""
    t=unwrap_spatial_tensor(out)
    if t is None:raise RuntimeError(f'{model_name}: no batch-aligned spatial activation at requested hook')
    if t.ndim==5:
        # Rare 3-D intermediate features: collapse depth axis while preserving 2-D spatial axes.
        if t.shape[1]>=32 and t.shape[1]>t.shape[-1]:
            t=t.mean(dim=2)
        elif t.shape[-1]>=32:
            # Channel-last B,H,W,D,C: collapse the *smallest* spatial/depth axis.
            depth_axis=1+int(np.argmin(t.shape[1:4]))
            t=t.mean(dim=depth_axis)
        else:raise ValueError(f'{model_name}: ambiguous 5-D feature shape {tuple(t.shape)}')
    if t.ndim==4:
        if t.shape[-1]>=32 and t.shape[-1]>max(t.shape[1],t.shape[2])*1.2:
            t=t.permute(0,3,1,2) # BHWC
    elif t.ndim==3:
        _,a,b=t.shape
        def square(n):return n>=4 and math.isqrt(n)**2==n
        if square(a-1):
            t=t[:,1:,:]; side=math.isqrt(a-1);t=t.transpose(1,2).reshape(1,b,side,side)
        elif square(a):
            side=math.isqrt(a);t=t.transpose(1,2).reshape(1,b,side,side)
        elif square(b-1):
            t=t[:,:,1:]; side=math.isqrt(b-1);t=t.reshape(1,a,side,side)
        elif square(b):
            side=math.isqrt(b);t=t.reshape(1,a,side,side)
        else:
            raise ValueError(f'{model_name}: token shape {tuple(t.shape)} has no square spatial grid; '
                             'DFF needs spatial activations and cannot use global-pooled tokens.')
    else:raise ValueError(f'{model_name}: expected spatial 3-D/4-D or compatible 5-D tensor, got {tuple(t.shape)}')
    if t.ndim!=4 or t.shape[0]!=1 or t.shape[1]<8 or min(t.shape[-2:])<2:
        raise ValueError(f'{model_name}: invalid spatial map shape {tuple(t.shape)}')
    if not torch.isfinite(t).all():raise ValueError('Non-finite spatial activations')
    return t[0].detach().float().cpu().contiguous()


def crop_to_content(chw, sample):
    """Exclude UltraSam's right/bottom padded encoder area before factorization."""
    c,h,w=chw.shape
    ih,iw=sample.input_size
    rh,rw=sample.resized_size
    # Non-padded scans cover the full feature grid.
    valid_h=max(1,min(h,int(round(h*rh/ih))))
    valid_w=max(1,min(w,int(round(w*rw/iw))))
    if min(valid_h,valid_w)<2:raise ValueError('Feature resolution too low after cropping padding')
    return chw[:,:valid_h,:valid_w]


def extract_spatial_feature(name,model,module_path,sample):
    """Run only the image encoder and return a nonnegative CHW map for NMF."""
    modules=dict(model.named_modules())
    if module_path not in modules:
        raise KeyError(f'{name}: missing encoder hook {module_path}')
    state={}
    def hook(_module,_inputs,out):
        state['map']=to_spatial_chw(out,name)
    handle=modules[module_path].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            if name=='samus':_ = model.image_encoder(sample.tensor)
            elif name=='ultrasam':_ = model.backbone(sample.tensor)
            else:_ = model(sample.tensor)
    finally:handle.remove()
    if 'map' not in state:
        raise RuntimeError(f'{name}: {module_path} hook was not called. Check the architecture.')
    chw=crop_to_content(state['map'],sample)
    negative_ratio=float((chw<0).float().mean().item())
    return chw.clamp_min(0),negative_ratio


def matrix_from_spatial(chw):
    return chw.permute(1,2,0).reshape(-1,chw.shape[0]).numpy().astype(np.float32)


def sample_spatial_rows(chw, max_rows, rng):
    matrix=matrix_from_spatial(chw)
    if len(matrix)>max_rows:
        matrix=matrix[rng.choice(len(matrix),size=max_rows,replace=False)]
    return matrix


def project_factors(nmf, chw, out_size):
    """Transform spatial features with fitted NMF basis; interpolate maps after cropping padding."""
    raw=matrix_from_spatial(chw)
    if raw.shape[1]!=nmf.components_.shape[1]:
        raise ValueError('Encoder feature channel count changed between fit and projection')
    h,w=chw.shape[-2:]
    acts=nmf.transform(raw).T.reshape(1,nmf.n_components,h,w)
    # Maps and original GT masks are both resized to the same analysis grid.
    maps=F.interpolate(torch.from_numpy(acts.astype(np.float32)),size=(out_size,out_size),
                       mode='bilinear',align_corners=False)[0].numpy()
    if not np.isfinite(maps).all():raise ValueError('Invalid NMF projected activations')
    return np.maximum(maps,0)


def resize_binary_mask(mask, size):
    im=Image.fromarray(mask.astype(np.uint8)*255,mode='L')
    return np.asarray(im.resize((size,size),Image.Resampling.NEAREST))>0


def resized_ultrasound(rec,size):
    with Image.open(rec['image_path']) as im:
        return np.asarray(im.convert('L').resize((size,size),Image.Resampling.BILINEAR))


def auc_for_factor(gt, heatmap):
    from sklearn.metrics import roc_auc_score
    truth=np.asarray(gt,bool).ravel()
    if not truth.any() or truth.all():return float('nan')
    return float(roc_auc_score(truth,np.asarray(heatmap,dtype=np.float32).ravel()))


def localization_scores(gt,heatmap,top_frac=0.20):
    """Post-hoc heatmap localization (NOT segmentation Dice/IoU/HD95)."""
    gt=np.asarray(gt,bool)
    hm=np.asarray(heatmap,dtype=np.float32)
    if gt.shape!=hm.shape or not gt.any() or gt.all():
        raise ValueError('Expected aligned nonempty lesion/background masks')
    area=float(gt.mean())
    inside=float(hm[gt].mean());outside=float(hm[~gt].mean())
    energy=float(hm[gt].sum()/max(1e-9,hm.sum()))
    # Exactly the highest fraction of pixels; avoids selecting the entire image
    # when sparse NMF maps contain many zero-valued pixels tied at a quantile.
    hot=np.zeros(gt.size,dtype=bool)
    if float(hm.max())>float(hm.min()):
        count=max(1,int(np.ceil(top_frac*gt.size)))
        selected=np.argpartition(hm.ravel(),-count)[-count:]
        hot[selected]=True
    hot=hot.reshape(gt.shape)
    return {'pixel_auroc':auc_for_factor(gt,hm),
            'lesion_minus_background':inside-outside,
            'energy_enrichment':energy/max(area,1e-9),
            'top20_precision':float(gt[hot].mean()) if hot.any() else 0.0,
            'top20_recall':float(hot[gt].mean())}


def atomic_npz(path,**arrays):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    try:
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
        tmp.replace(p)
    finally:tmp.unlink(missing_ok=True)


def atomic_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    try:tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n',encoding='utf-8');tmp.replace(p)
    finally:tmp.unlink(missing_ok=True)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    if hasattr(torch.backends,'mps') and torch.backends.mps.is_available():
        try:torch.mps.empty_cache()
        except Exception:pass
