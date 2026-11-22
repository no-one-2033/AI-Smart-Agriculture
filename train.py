import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
DATA = ROOT / 'data'
os.environ.setdefault('TORCH_HOME', str(DATA / 'torch'))
os.environ.setdefault('HF_HOME', str(DATA / 'hf_cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', str(DATA / 'matplotlib'))
SEED = 42
SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SOURCE_SEG = 'nikolkoo/SatelliteSegmentation'
SOURCE_CLS = 'timm/eurosat-rgb'
ESA = {
    0: ('No data', '#747B89'),
    10: ('Trees', '#247B39'),
    20: ('Shrubland', '#D0AE6B'),
    30: ('Grassland', '#83CD60'),
    40: ('Cropland', '#F1D34D'),
    50: ('Built-up', '#D54E58'),
    60: ('Bare land', '#E9E3D8'),
    70: ('Snow and ice', '#AFDEF2'),
    80: ('Water', '#337FD3'),
    90: ('Wetland', '#5ED1BF'),
    95: ('Mangroves', '#26728D'),
    100: ('Moss and lichen', '#B2A0B9'),
    110: ('Roads', '#F28C28'),  # Application extension, not an ESA code.
    120: ('Developed space', '#9E6B8F'),  # OpenEarthMap extension.
    130: ('Other', '#B9AC97'),
}

HIERARCHY = {
    'Agriculture': ['AnnualCrop', 'PermanentCrop', 'Pasture', 'HerbaceousVegetation'],
    'Water': ['River', 'SeaLake'], 'Urban': ['Residential', 'Industrial'],
    'Roads': ['Highway'], 'Trees': ['Forest'],
}
SEGMENTATION_HIERARCHY = {**HIERARCHY, 'Bare ground': ['Desert', 'Exposed soil / sand / rock']}
OEM_NAMES = {60: 'Bare land', 30: 'Rangeland', 120: 'Developed space', 110: 'Roads',
             10: 'Trees', 80: 'Water', 40: 'Agriculture land', 50: 'Buildings'}


def grouped_probabilities(rows):
    lookup = {r['class']: r['probability'] for r in rows}
    return sorted([{'category': main, 'probability': sum(lookup.get(label, 0) for label in children)}
                   for main, children in HIERARCHY.items()], key=lambda r: -r['probability'])


def grouped_cover(rows):
    mapping = {'Agriculture': 'Agriculture', 'Urban': 'Urban', 'Cropland': 'Agriculture', 'Agriculture land': 'Agriculture', 'Buildings': 'Urban', 'Water': 'Water', 'Built-up': 'Urban',
               'Developed space': 'Urban', 'Roads': 'Roads', 'Trees': 'Trees', 'Uncertain': 'Uncertain',
               'Bare ground': 'Bare ground', 'Bare land': 'Bare ground'}
    groups = dict.fromkeys([*HIERARCHY, 'Uncertain'], 0)
    if any(row['land_type'] in ('Bare ground', 'Bare land') for row in rows):
        groups['Bare ground'] = 0
    for row in rows:
        groups[mapping.get(row['land_type'], 'Uncertain')] += row['pixels']
    total = sum(groups.values())
    return [{'category': key, 'pixels': value, 'percentage': round(100 * value / max(total, 1), 2),
             'available_subcategories': ', '.join(SEGMENTATION_HIERARCHY.get(key, []))}
            for key, value in groups.items() if key != 'Uncertain' or value > 0]


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pixel_fingerprint(image):
    image = image.convert('RGB')
    dimensions = image.width.to_bytes(4, 'little') + image.height.to_bytes(4, 'little')
    return hashlib.sha256(dimensions + image.tobytes()).hexdigest()


def device_name():
    d = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {d}' + (f' / {torch.cuda.get_device_name(0)}' if d.type == 'cuda' else ''))
    return d


def save_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)



def configure_tracking(kind):
    import mlflow
    mlflow.set_tracking_uri('sqlite:///' + (ROOT / 'mlflow.db').as_posix())
    name = f'smart-agriculture-{kind}'
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / 'mlartifacts' / kind).as_uri())
    mlflow.set_experiment(name)
    return mlflow


def record_checkpoint(kind, model, meta, score, deploy=True):
    MODELS.mkdir(exist_ok=True)
    name = f'{kind}_{stamp()}.pt'
    target = MODELS / name
    stored_model = model.base if isinstance(model, MultiScaleSegmenter) else model
    torch.save({'model': {k: v.detach().cpu() for k, v in stored_model.state_dict().items()}, 'meta': meta}, target)
    reg_path = MODELS / 'registry.json'
    registry = json.loads(reg_path.read_text(encoding='utf-8')) if reg_path.exists() else {}
    registry.setdefault(kind, []).append({
        'file': name, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'score': round(float(score), 5), 'metric': 'macro_f1' if kind == 'classification' else 'mean_iou',
        'dataset': meta.get('source')
    })
    if deploy:
        registry.setdefault('production', {}).setdefault(kind, name)
    tmp = reg_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(registry, indent=2), encoding='utf-8')
    os.replace(tmp, reg_path)
    print('Saved:', target)
    try:
        if not deploy:
            return target
        import mlflow
        mlflow = configure_tracking(kind)
        with mlflow.start_run(run_name=f'initial_{kind}_{stamp()}'):
            mlflow.log_param('source', str(meta.get('source', 'unknown')))
            mlflow.log_param('architecture', str(meta.get('arch', kind)))
            mlflow.log_param('checkpoint', name)
            mlflow.log_params(meta.get('training_config', {}))
            mlflow.log_metric('best_validation_score', float(score))
            mlflow.set_tag('role', 'baseline_training')
            mlflow.log_artifact(str(target), artifact_path='model')
    except ImportError:
        print('Install MLflow for experiment tracking')
    return target


class ResNet18Classifier(nn.Module):
    def __init__(self, count, dropout=0.3, pretrained=False):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        f = net.fc.in_features
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(f, count))
        self.net = net

    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(self, inc, outc):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inc, outc, 3, padding=1, bias=False), nn.BatchNorm2d(outc), nn.ReLU(inplace=True),
            nn.Conv2d(outc, outc, 3, padding=1, bias=False), nn.BatchNorm2d(outc), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_low, in_skip, out):
        super().__init__()
        self.block = ConvBlock(in_low + in_skip, out)

    def forward(self, low, skip):
        low = F.interpolate(low, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.block(torch.cat([low, skip], dim=1))


class ResNet18UNet(nn.Module):
    def __init__(self, nclasses, pretrained=False):
        super().__init__()
        encoder = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.up4 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up2 = Up(128, 64, 64)
        self.up1 = Up(64, 64, 48)
        self.head = nn.Sequential(ConvBlock(48, 32), nn.Conv2d(32, nclasses, 1))

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        y = self.up4(s4, s3)
        y = self.up3(y, s2)
        y = self.up2(y, s1)
        y = self.up1(y, s0)
        return self.head(F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False))


class MultiScaleSegmenter(nn.Module):
    """Average probabilities at validated scales; keep training and weights unchanged."""
    def __init__(self, base, scales=(1.0,.5), weights=None):
        super().__init__()
        if not 1 <= len(scales) <= 3 or scales[0] != 1 or any(not math.isfinite(s) or not 0 < s <= 1 for s in scales):
            raise ValueError('Require native scale first and up to three finite scales in (0,1]')
        self.base=base;self.scales=tuple(scales)
        weights=tuple(weights) if weights is not None else (1.,)*len(scales)
        if len(weights)!=len(scales) or any(not math.isfinite(w) or w<0 for w in weights) or sum(weights)<=0:
            raise ValueError('Require finite nonnegative scale weights with positive total')
        self.weights=tuple(w/sum(weights) for w in weights)
        self.inference_tile=getattr(base,'inference_tile',512)
        self.freeze_batch_norm=getattr(base,'freeze_batch_norm',False)
    @property
    def head(self):return self.base.head
    def forward(self,x):
        if self.training:return self.base(x)
        probabilities=[]
        for scale in self.scales:
            size=tuple(max(32,round(side*scale)) for side in x.shape[-2:])
            view=x if scale==1 else F.interpolate(x,size=size,mode='bilinear',align_corners=False,antialias=True)
            prob=self.base(view).float().softmax(1)
            if prob.shape[-2:]!=x.shape[-2:]:prob=F.interpolate(prob,size=x.shape[-2:],mode='bilinear',align_corners=False)
            probabilities.append(prob)
        return sum(p*w for p,w in zip(probabilities,self.weights)).clamp_min(1e-7).log()


class ClassificationData(Dataset):
    def __init__(self, ds, indices, train=False):
        self.ds = ds
        self.indices = list(map(int, indices))
        self.tf = transforms.Compose([
            transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR),
            *([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
               transforms.RandomApply([transforms.ColorJitter(0.12, 0.12, 0.10, 0.03)], p=0.35)] if train else []),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        row = self.ds[self.indices[idx]]
        return self.tf(row['image'].convert('RGB')), int(row['label'])


def split_indices(labels):
    ids = np.arange(len(labels))
    tr, rest = train_test_split(ids, test_size=0.30, stratify=labels, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=np.asarray(labels)[rest], random_state=SEED)
    return {'train': tr, 'val': va, 'test': te}


def dl(ds, batch, shuffle):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def new_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(device):
    return torch.autocast(device_type=device.type, enabled=device.type == 'cuda')


def train_epoch(model, loader, optimizer, device, scaler, criterion, seg=False):
    model.train()
    if getattr(model, 'freeze_batch_norm', False):
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
    loss_sum = 0.0
    steps = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if seg and not (y != 255).any():
            continue
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            output = model(x)
            loss = criterion(output, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item()
        steps += 1
        if os.environ.get('AGRI_PROGRESS') and steps % 100 == 0:
            print(f'Training progress: {steps}/{len(loader)} batches, mean loss={loss_sum / steps:.4f}', flush=True)
    return loss_sum / max(steps, 1)


@torch.no_grad()
def evaluate_classifier(model, loader, device):
    model.eval()
    truth, predicted = [], []
    for x, y in loader:
        with autocast(device):
            scores = model(x.to(device))
        truth.extend(y.tolist())
        predicted.extend(scores.argmax(1).cpu().tolist())
    return dict(accuracy=accuracy_score(truth, predicted), macro_f1=f1_score(truth, predicted, average='macro', zero_division=0)), truth, predicted


def get_classification_data():
    from datasets import load_dataset, concatenate_datasets
    print('Loading EuroSAT online:', SOURCE_CLS)
    local = {k: str(DATA / 'downloads' / f'cls_{k}.parquet') for k in ('train', 'validation', 'test')}
    if all(Path(v).is_file() and Path(v).stat().st_size > 0 for v in local.values()):
        d = load_dataset('parquet', data_files=local, cache_dir=str(DATA / 'huggingface'))
    else:
        d = load_dataset(SOURCE_CLS, cache_dir=str(DATA / 'huggingface'))
    combined = concatenate_datasets([d[k] for k in ('train', 'validation', 'test') if k in d])
    classes = list(combined.features['label'].names)
    labels = np.asarray(combined['label'])
    ids = split_indices(labels)
    print('EuroSAT:', len(combined), 'images;', [len(v) for v in ids.values()], 'classes:', classes)
    return combined, labels, ids, classes


def quick_eda(ds, ids, classes):
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for split, idxs in ids.items():
        counts = np.bincount(np.asarray(ds['label'])[idxs], minlength=len(classes))
        rows.extend({'split': split, 'class': name, 'count': int(counts[i])} for i, name in enumerate(classes))
    save_rows(RESULTS / 'eurosat_class_balance.csv', rows)
    import matplotlib.pyplot as plt
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(11, 4))
    for j, split in enumerate(('train', 'val', 'test')):
        y = [r['count'] for r in rows if r['split'] == split]
        ax.bar(x + (j - 1) * 0.25, y, width=0.25, label=split)
    ax.set_xticks(x, classes, rotation=45, ha='right')
    ax.legend()
    ax.set_ylabel('Images')
    fig.tight_layout()
    fig.savefig(RESULTS / 'class_balance.png', dpi=140)
    plt.close(fig)




def engineered_23(image):
    from skimage.feature import graycomatrix, graycoprops
    rgb = np.asarray(image.convert('RGB').resize((64, 64)), dtype=np.float32) / 255
    r, g, b = rgb.transpose(2, 0, 1)
    hsv = np.asarray(image.convert('HSV').resize((64, 64)), dtype=np.float32) / 255
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    eps = 1e-4
    exg = 2 * g - r - b
    vari = (g - r) / (g + r - b + eps)
    gli = exg / (2 * g + r + b + eps)
    quantized = np.clip((gray * 15).round(), 0, 15).astype('uint8')
    glcm = graycomatrix(quantized, distances=[1], angles=[0], levels=16, symmetric=True, normed=True)
    gx = np.diff(gray, axis=1, append=gray[:, -1:])
    gy = np.diff(gray, axis=0, append=gray[-1:, :])
    padded = np.pad(gray, 1, mode='reflect')
    lap = (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4 * gray)
    hist = np.bincount(quantized.flatten(), minlength=16).astype('float64')
    hist = hist / hist.sum()
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    names = ['r_mean', 'g_mean', 'b_mean', 'r_std', 'g_std', 'b_std',
             'saturation_mean', 'saturation_std', 'value_mean', 'contrast',
             'exg_mean', 'exg_std', 'vari_mean', 'gli_mean', 'green_cover', 'blue_ratio',
             'gray_entropy', 'edge_density', 'laplacian_variance', 'glcm_contrast',
             'glcm_homogeneity', 'glcm_energy', 'glcm_correlation']
    values = [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
              hsv[..., 1].mean(), hsv[..., 1].std(), hsv[..., 2].mean(), gray.std(),
              exg.mean(), exg.std(), np.clip(vari, -10, 10).mean(), np.clip(gli, -10, 10).mean(),
              (exg > 0.08).mean(), (b / (r + g + b + eps)).mean(), entropy,
              (np.sqrt(gx**2 + gy**2) > 0.09).mean(), lap.var(),
              *[graycoprops(glcm, key)[0, 0] for key in ('contrast', 'homogeneity', 'energy', 'correlation')]]
    return names, np.nan_to_num(np.asarray(values, dtype='float64'), nan=0, posinf=0, neginf=0)


def feature_analysis(ds, labels, splits, quick=False):
    from scipy.stats import f_oneway, kruskal
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import RFE
    from sklearn.linear_model import LogisticRegression
    amount = 90 if quick else 1500
    pool = splits['train']
    if len(pool) > amount:
        _, pool = train_test_split(pool, test_size=amount,
                                  random_state=SEED, stratify=np.asarray(labels)[pool])
    X = []
    for idx in pool:
        names, feature = engineered_23(ds[int(idx)]['image'])
        X.append(feature)
    X = np.asarray(X)
    y = np.asarray(labels)[pool]
    rows = []
    for j, name in enumerate(names):
        overall = X[:, j].mean()
        total = np.sum((X[:, j] - overall) ** 2)
        between = sum(np.sum(y == category) * (X[y == category, j].mean() - overall) ** 2
                      for category in np.unique(y))
        groups = [X[y == category, j] for category in np.unique(y)]
        with np.errstate(all='ignore'):
            try:
                f_stat, p = f_oneway(*groups)
                h_stat, k_p = kruskal(*groups)
            except ValueError:
                f_stat = p = h_stat = k_p = float('nan')
        rows.append({'feature': name, 'eta_squared': float(between / total) if total > 0 else 0,
                     'anova_p': float(p), 'kruskal_p': float(k_p)})
    save_rows(RESULTS / 'feature_analysis_23.csv', sorted(rows, key=lambda r: r['eta_squared'], reverse=True))
    correlation = np.corrcoef(X, rowvar=False)
    correlation = np.nan_to_num(correlation)
    keep = []
    for idx in sorted(range(len(names)), key=lambda i: rows[i]['eta_squared'], reverse=True):
        if not any(abs(correlation[idx, retained]) > 0.90 for retained in keep):
            keep.append(idx)
    scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=0.90).fit(scaled)
    rfe = RFE(LogisticRegression(max_iter=300), n_features_to_select=10).fit(scaled, y)
    info = {'samples': len(X), 'original_features': 23,
            'kept_after_correlation': [names[i] for i in keep],
            'rfe_top_10': [names[i] for i in range(len(names)) if rfe.support_[i]],
            'pca_components_for_90_percent_variance': int(pca.n_components_)}
    (RESULTS / 'feature_selection.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('Feature analysis:', info)
    return info

def baseline_cv(data, labels, split, device, batch, quick=False):
    from torchvision.models import ResNet18_Weights
    rng = np.random.default_rng(SEED)
    candidates = np.concatenate([split['train'], split['val']])
    if len(candidates) > (90 if quick else 6000):
        _, candidates = train_test_split(candidates, test_size=(90 if quick else 6000),
                                         random_state=SEED, stratify=np.asarray(labels)[candidates])
    loader = dl(ClassificationData(data, candidates), batch, False)
    extractor = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    extractor.fc = nn.Identity()
    extractor = extractor.to(device).eval()
    features = []
    with torch.inference_mode():
        for x, _ in loader:
            with autocast(device):
                features.append(extractor(x.to(device)).float().cpu().numpy())
    X = np.concatenate(features)
    y = np.asarray(labels)[candidates]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = []
    for i, (train_idx, val_idx) in enumerate(folds.split(X, y)):
        clf = LogisticRegression(max_iter=250, C=1.0)
        clf.fit(X[train_idx], y[train_idx])
        predicted = clf.predict(X[val_idx])
        scores.append({'fold': i + 1, 'macro_f1': float(f1_score(y[val_idx], predicted, average='macro')),
                       'samples': len(X), 'approach': 'frozen_resnet18_features + logistic_regression'})
    save_rows(RESULTS / 'classification_cross_validation.csv', scores)
    print('3-fold frozen-feature baseline F1:', np.mean([r['macro_f1'] for r in scores]))
    return scores


def plot_training(file, out, metric):
    import matplotlib.pyplot as plt
    with Path(file).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ep = [int(r['epoch']) for r in rows]
    ax1.plot(ep, [float(r['train_loss'] if 'train_loss' in r else r['training_loss']) for r in rows], label='Train loss')
    ax1.set_ylabel('Loss')
    ax1.set_xlabel('Epoch')
    ax2 = ax1.twinx()
    ax2.plot(ep, [float(r[metric]) for r in rows], linestyle='--', color='tab:orange', label=metric)
    ax2.set_ylabel(metric)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(matrix, names, output):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(7, len(names)*0.7), max(6, len(names)*0.65)))
    ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(range(len(names)), names, rotation=55, ha='right')
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)

def freeze_classifier(model, frozen=True):
    for name, p in model.named_parameters():
        p.requires_grad = (not frozen) or name.startswith('net.fc.')


def fit_classifier(model, train_loader, val_loader, device, epochs, lr, wd=0.0001, patience=5):
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = new_scaler(device.type == 'cuda')
    best, best_state, patience_left, history = -1.0, None, patience, []
    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, device, scaler, criterion)
        score, _, _ = evaluate_classifier(model, val_loader, device)
        history.append({'epoch': epoch + 1, 'train_loss': round(loss, 5), **score})
        print(f'classification {epoch+1}/{epochs} loss={loss:.4f} val_f1={score["macro_f1"]:.4f}')
        if score['macro_f1'] > best + 1e-4:
            best, patience_left = score['macro_f1'], patience
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_left -= 1
        scheduler.step()
        if patience_left <= 0:
            break
    if best_state:
        model.load_state_dict(best_state)
    return float(best), history


def train_classifier(args):
    seed_all()
    RESULTS.mkdir(exist_ok=True)
    device = device_name()
    data, labels, splits, classes = get_classification_data()
    quick_eda(data, splits, classes)
    feature_analysis(data, labels, splits, args.quick)
    baseline_cv(data, labels, splits, device, args.batch, args.quick)
    if args.quick:
        # Keep the original anchor validation/test partitions for future updates.
        pool = splits['train']
        _, small = train_test_split(pool, test_size=100, random_state=SEED, stratify=labels[pool])
        splits = {**splits, 'train': small}
    val_loader = dl(ClassificationData(data, splits['val']), args.batch, False)
    trials = [{'lr': 3e-4, 'wd': 1e-4, 'dropout': 0.3}]
    rng = np.random.default_rng(SEED)
    for _ in range(max(1, args.trials) - 1):
        trials.append({'lr': float(rng.choice([1e-3, 3e-4, 1e-4])),
                       'wd': float(rng.choice([1e-3, 1e-4, 1e-5])),
                       'dropout': float(rng.choice([0.2, 0.3, 0.5]))})
    trial_results = []
    for i, config in enumerate(trials):
        model = ResNet18Classifier(len(classes), dropout=config['dropout'], pretrained=True)
        freeze_classifier(model, True)
        score, _ = fit_classifier(model, dl(ClassificationData(data, splits['train'], True), args.batch, True),
                                  val_loader, device, 1 if args.quick else args.trial_epochs,
                                  config['lr'], config['wd'], patience=2)
        trial_results.append({'trial': i + 1, 'val_macro_f1': score, **config})
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    save_rows(RESULTS / 'classification_hyperparameters.csv', trial_results)
    winning = max(trial_results, key=lambda x: x['val_macro_f1'])
    print('Best trial:', winning)
    model = ResNet18Classifier(len(classes), dropout=winning['dropout'], pretrained=True)
    freeze_classifier(model, False)
    dev_loader = dl(ClassificationData(data, splits['train'], True), args.batch, True)
    best, history = fit_classifier(model, dev_loader, val_loader, device,
                                   2 if args.quick else args.class_epochs, winning['lr'] * 0.25, winning['wd'])
    save_rows(RESULTS / 'classification_training.csv', history)
    plot_training(RESULTS / 'classification_training.csv', RESULTS / 'classification_training.png', 'macro_f1')
    test_loader = dl(ClassificationData(data, splits['test']), args.batch, False)
    test_score, truth, pred = evaluate_classifier(model, test_loader, device)
    plot_confusion(confusion_matrix(truth, pred, labels=list(range(len(classes)))), classes,
                   RESULTS / 'classification_confusion.png')
    RESULTS.joinpath('classification_report.json').write_text(json.dumps({
        'test': test_score, 'val_best_macro_f1': best,
        'per_class': classification_report(truth, pred, labels=list(range(len(classes))),
                                           target_names=classes, output_dict=True, zero_division=0),
        'confusion': confusion_matrix(truth, pred, labels=list(range(len(classes)))).tolist()
    }, indent=2), encoding='utf-8')
    meta = {'task': 'classification', 'arch': 'resnet18', 'class_names': classes,
            'image_size': 128, 'mean': MEAN, 'std': STD, 'dropout': winning['dropout'],
            'source': SOURCE_CLS, 'dataset_fingerprint': data._fingerprint, 'quick_run': bool(args.quick), 'split_seed': SEED, 'test_accuracy': test_score['accuracy'],
            'test_macro_f1': test_score['macro_f1'], 'best_parameters': winning,
            'training_config': {'epochs_requested': 2 if args.quick else args.class_epochs, 'batch': args.batch, 'lr': winning['lr'] * 0.25, 'train_samples': len(splits['train']), 'quick': bool(args.quick)}}
    record_checkpoint('classification', model, meta, best)
    return test_score


def detect_mask_mapping(values, encoding='raw'):
    found = set(map(int, values))
    standard = set(ESA)
    if encoding == 'raw' and found <= standard:
        return {v: v for v in found}, 'ESA WorldCover raw codes'
    if encoding == 'indexed' and found <= set(range(12)):
        ordered = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
        return {v: ordered[v] for v in found}, 'index-encoded ESA order (check label semantics)'
    raise ValueError(f'Unrecognized mask pixel values {sorted(found)}. Check the dataset label encoding.')


class SegmentationData(Dataset):
    def __init__(self, ds, ids, source_to_code, class_codes, train=False, size=SIZE):
        self.ds = ds
        self.ids = list(map(int, ids))
        self.train = train
        self.size = size
        self.source_to_code = source_to_code
        self.class_codes = list(class_codes)
        self.code_to_idx = {v: j for j, v in enumerate(class_codes)}
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        row = self.ds[self.ids[idx]]
        image = row['image'].convert('RGB').resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = row['mask'].resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.train:
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            if random.random() < 0.5:
                image, mask = ImageOps.flip(image), ImageOps.flip(mask)
            turns = random.randint(0, 3)
            if turns:
                image = image.rotate(90 * turns)
                mask = mask.rotate(90 * turns)
        arr = np.asarray(mask)
        if arr.ndim != 2:
            raise ValueError('Segmentation masks must contain integer pixel labels, not RGB colors.')
        target = np.full(arr.shape, 255, dtype=np.int64)
        for source_value, code in self.source_to_code.items():
            if code in self.code_to_idx:
                target[arr == source_value] = self.code_to_idx[code]
        return self.tf(image), torch.from_numpy(target)


def get_segmentation_data(quick=False):
    from datasets import load_dataset
    print('Loading paired satellite images + masks online:', SOURCE_SEG)
    local = DATA / 'downloads' / 'seg_train.parquet'
    ds = load_dataset('parquet', data_files={'train': str(local)}, split='train', cache_dir=str(DATA / 'huggingface')) if local.is_file() and local.stat().st_size > 0 else load_dataset(SOURCE_SEG, split='train', cache_dir=str(DATA / 'huggingface'))
    if quick:
        pass  # Preserve stable splits and vocabulary; subset only training below.
    observed = set()
    for r in ds:
        observed.update(map(int, np.unique(np.asarray(r['mask']))))
    mapping, encoding = detect_mask_mapping(observed, 'raw')
    class_codes = sorted(set(mapping.values()) - {0})
    if len(class_codes) < 2:
        raise RuntimeError('Too few labeled classes in segmentation dataset.')
    print('Mask values:', sorted(observed), 'encoding:', encoding)
    print('Classes:', [(c, ESA[c][0]) for c in class_codes])
    ids = np.arange(len(ds))
    tr, remain = train_test_split(ids, test_size=0.30, random_state=SEED)
    va, te = train_test_split(remain, test_size=0.5, random_state=SEED)
    return ds, {'train': tr, 'val': va, 'test': te}, mapping, class_codes, encoding


def seg_confusion(model, loader, device, classes):
    model.eval()
    conf = np.zeros((classes, classes), dtype=np.int64)
    with torch.inference_mode():
        for x, y in loader:
            with autocast(device):
                pred = model(x.to(device)).argmax(1).cpu().numpy()
            actual = y.numpy()
            mask = (actual != 255) & (actual >= 0) & (actual < classes)
            if mask.any():
                conf += np.bincount((actual[mask] * classes + pred[mask]).astype('int64'),
                                    minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(conf).astype('float64')
    union = conf.sum(axis=1) + conf.sum(axis=0) - tp
    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    f1den = conf.sum(axis=1) + conf.sum(axis=0)
    f1 = np.divide(2 * tp, f1den, out=np.full_like(tp, np.nan), where=f1den > 0)
    return {'mean_iou': float(np.nanmean(iou)), 'macro_f1': float(np.nanmean(f1)),
            'pixel_accuracy': float(tp.sum() / max(conf.sum(), 1)),
            'per_class_iou': [None if np.isnan(v) else float(v) for v in iou],
            'confusion': conf.tolist()}


def fit_segmenter(model, train_loader, val_loader, device, nclasses, epochs, lr, patience=6):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = new_scaler(device.type == 'cuda')
    best, weights, stale, history = -1, None, 0, []
    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, device, scaler, criterion, seg=True)
        val = seg_confusion(model, val_loader, device, nclasses)
        history.append({'epoch': epoch + 1, 'training_loss': loss,
                        'val_mean_iou': val['mean_iou'], 'val_macro_f1': val['macro_f1'],
                        'val_pixel_accuracy': val['pixel_accuracy']})
        print(f'segmentation {epoch+1}/{epochs} loss={loss:.4f} val_mIoU={val["mean_iou"]:.4f}')
        if val['mean_iou'] > best + 1e-4:
            best, stale = val['mean_iou'], 0
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        sched.step()
        if stale >= patience:
            break
    if weights:
        model.load_state_dict(weights)
    return best, history


def train_segmenter(args):
    seed_all()
    RESULTS.mkdir(exist_ok=True)
    device = device_name()
    ds, split, mapping, codes, encoding = get_segmentation_data(args.quick)
    if args.quick:
        split = {**split, 'train': split['train'][:24]}
    loaders = {k: dl(SegmentationData(ds, v, mapping, codes, train=k == 'train'),
                     2 if args.quick else args.seg_batch, k == 'train') for k, v in split.items()}
    model = ResNet18UNet(len(codes), pretrained=True)
    best, history = fit_segmenter(model, loaders['train'], loaders['val'], device, len(codes),
                                   1 if args.quick else args.seg_epochs, args.seg_lr)
    save_rows(RESULTS / 'segmentation_training.csv', history)
    plot_training(RESULTS / 'segmentation_training.csv', RESULTS / 'segmentation_training.png', 'val_mean_iou')
    score = seg_confusion(model, loaders['test'], device, len(codes))
    plot_confusion(np.asarray(score['confusion']), [ESA[c][0] for c in codes],
                   RESULTS / 'segmentation_confusion.png')
    score['classes'] = [ESA[c][0] for c in codes]
    score['best_validation_miou'] = best
    (RESULTS / 'segmentation_report.json').write_text(json.dumps(score, indent=2), encoding='utf-8')
    meta = {'task': 'segmentation', 'arch': 'resnet18_unet', 'class_codes': codes,
            'class_names': [ESA[c][0] for c in codes], 'encoding': encoding,
            'image_size': SIZE, 'mean': MEAN, 'std': STD, 'source': SOURCE_SEG,
            'dataset_fingerprint': ds._fingerprint, 'quick_run': bool(args.quick), 'split_seed': SEED, 'test_miou': score['mean_iou'], 'test_macro_f1': score['macro_f1'],
            'training_config': {'epochs_requested': 1 if args.quick else args.seg_epochs, 'batch': 2 if args.quick else args.seg_batch, 'lr': args.seg_lr, 'train_samples': len(split['train']), 'quick': bool(args.quick)}}
    record_checkpoint('segmentation', model, meta, best)
    return score


def build_from_checkpoint(path, device='cpu'):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location='cpu')
    meta = checkpoint['meta']
    if meta['task'] == 'classification':
        model = ResNet18Classifier(len(meta['class_names']), meta.get('dropout', 0.3))
    elif meta['task'] == 'segmentation':
        model = ResNet18UNet(len(meta['class_codes']))
    else:
        raise ValueError('Unknown checkpoint task')
    model.load_state_dict(checkpoint['model'], strict=True)
    if meta['task'] == 'segmentation':
        evaluated_size = 512 if meta.get('taxonomy') in ('openearthmap-v1', 'hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1') else SIZE
        model.inference_tile = int(meta.get('inference_tile', evaluated_size))
        model.freeze_batch_norm = bool(meta.get('freeze_batch_norm', False))
        if len(meta.get('inference_scales',[1.0])) > 1:
            model=MultiScaleSegmenter(model,meta['inference_scales'],meta.get('inference_scale_weights'))
    model.to(device).eval()
    return model, meta


@torch.inference_mode()
def classify_single(model, image, device):
    tf = transforms.Compose([transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    x = tf(image.convert('RGB')).unsqueeze(0).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def tile_starts(length, tile, step):
    if length <= tile:
        return [0]
    result = list(range(0, length - tile + 1, step))
    if result[-1] != length - tile:
        result.append(length - tile)
    return result


@torch.inference_mode()
def segment_large(model, image, device='cpu', tile=None, overlap=64, batch_size=6):
    tile = int(getattr(model, 'inference_tile', SIZE)) if tile is None else tile
    if tile < 32 or not 0 <= overlap < tile or batch_size < 1:
        raise ValueError('Require tile >= 32, 0 <= overlap < tile, batch_size >= 1')
    if max(image.size) / min(image.size) > 16:
        raise ValueError('Image is too elongated; crop it into less narrow sections before analysis')
    model.eval()
    if min(image.size) < tile:
        # Preserve aspect ratio and real context instead of filling much of the tile with repeated edges.
        width, height = image.size
        scale = tile / min(width, height)
        enlarged = image.resize((max(tile, round(width * scale)), max(tile, round(height * scale))), Image.Resampling.BILINEAR)
        mask, confidence = segment_large(model, enlarged, device, tile, overlap, batch_size)
        mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)).copy()
        confidence = np.asarray(Image.fromarray(confidence).resize((width, height), Image.Resampling.BILINEAR)).copy()
        return mask, confidence
    original = np.asarray(image.convert('RGB'), dtype=np.uint8)
    h, w = original.shape[:2]
    ph, pw = max(0, tile - h), max(0, tile - w)
    padded = np.pad(original, ((0, ph), (0, pw), (0, 0)), mode='edge')
    H, W = padded.shape[:2]
    step = tile - overlap
    boxes = [(y, x) for y in tile_starts(H, tile, step) for x in tile_starts(W, tile, step)]
    classes = model.head[-1].out_channels
    totals = np.zeros((classes, H, W), dtype='float32')
    norms = np.zeros((H, W), dtype='float32')
    hanning = np.hanning(tile).astype('float32')
    window = (0.1 + 0.9 * np.outer(hanning, hanning)).astype('float32')
    mean = torch.tensor(MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(3, 1, 1)
    for j in range(0, len(boxes), batch_size):
        coords = boxes[j:j + batch_size]
        chunk = []
        for y, x in coords:
            pix = np.ascontiguousarray(padded[y:y + tile, x:x + tile].transpose(2, 0, 1))
            tensor = (torch.from_numpy(pix).float() / 255 - mean) / std
            chunk.append(tensor)
        prob = torch.softmax(model(torch.stack(chunk).to(device)), dim=1).cpu().numpy()
        for (y, x), mat in zip(coords, prob):
            totals[:, y:y + tile, x:x + tile] += mat * window[None]
            norms[y:y + tile, x:x + tile] += window
    probs = totals[:, :h, :w] / np.maximum(norms[None, :h, :w], 1e-8)
    return probs.argmax(0).astype('uint8'), probs.max(0)


def reportable_pixels(mask, codes, valid=None):
    # Keep legacy checkpoint channels compatible while rejecting the unrequested residual label.
    result = np.ones(mask.shape, dtype='bool') if valid is None else np.asarray(valid, dtype='bool').copy()
    for index, code in enumerate(codes):
        if int(code) == 130:
            result &= mask != index
    return result


def render_overlay(image, mask, codes, confidence=None, threshold=0, alpha=0.60):
    base = np.asarray(image.convert('RGB'), dtype='float32')
    rgb_mask = np.zeros_like(base, dtype='float32')
    for index, code in enumerate(codes):
        color = ESA[int(code)][1].lstrip('#')
        rgb = np.asarray([int(color[i:i + 2], 16) for i in (0, 2, 4)], dtype='float32')
        rgb_mask[mask == index] = rgb
    use = reportable_pixels(mask, codes, None if confidence is None else confidence >= threshold)
    overlay = base.copy()
    overlay[use] = (1 - alpha) * base[use] + alpha * rgb_mask[use]
    result = Image.fromarray(np.uint8(np.clip(overlay, 0, 255)))
    rgb_mask[~use] = (116, 123, 137)
    color_only = Image.fromarray(np.uint8(rgb_mask))
    return result, color_only, use


def percentages(mask, codes, valid=None, taxonomy=None):
    valid = reportable_pixels(mask, codes, valid)
    size = mask.size
    items = []
    for idx, code in enumerate(codes):
        if int(code) == 130:
            continue
        count = int(((mask == idx) & valid).sum())
        if taxonomy in ('hierarchical-landuse-v1', 'five-land-groups-v1', 'six-land-groups-v1'):
            name = {40: 'Agriculture', 80: 'Water', 50: 'Urban', 110: 'Roads', 10: 'Trees', 60:'Bare ground'}[int(code)]
        else:
            name = OEM_NAMES[int(code)] if taxonomy == 'openearthmap-v1' else ESA[int(code)][0]
        items.append({'land_type': name, 'percentage': round(100 * count / size, 2),
                      'pixels': count, 'color': ESA[int(code)][1]})
    uncertain = int((~valid).sum())
    if uncertain:
        items.append({'land_type': 'Uncertain', 'percentage': round(100 * uncertain / size, 2),
                      'pixels': uncertain, 'color': '#747B89'})
    return sorted(items, key=lambda row: row['percentage'], reverse=True)


def smoke_test():
    seed_all()
    device = torch.device('cpu')
    c = ResNet18Classifier(10)
    s = ResNet18UNet(5)
    with torch.no_grad():
        logits = c(torch.rand(1, 3, 128, 128))
        seg = s(torch.rand(1, 3, 64, 64))
    assert logits.shape == (1, 10), logits.shape
    assert seg.shape == (1, 5, 64, 64), seg.shape
    image = Image.fromarray(np.uint8(np.random.default_rng(1).random((80, 140, 3)) * 255))
    mask, conf = segment_large(s.eval(), image, device, batch_size=2)
    assert mask.shape == (80, 140) and conf.shape == mask.shape
    overlay, colors, valid = render_overlay(image, mask, [10, 30, 40, 50, 80], conf, 0.1)
    stat = percentages(mask, [10, 30, 40, 50, 80], valid)
    assert overlay.size == image.size and colors.size == image.size
    assert sum(x['pixels'] for x in stat) == mask.size
    assert set(split_indices(np.tile(np.arange(3), 30))) == {'train', 'val', 'test'}
    from PIL import Image as PILImage
    names, values = engineered_23(PILImage.fromarray(np.random.default_rng(4).integers(0, 255, (64, 64, 3), dtype='uint8')))
    assert len(names) == len(values) == 23 and np.isfinite(values).all()
    print('SMOKE TEST PASSED: classification, segmentation, tiling, overlay, percentages')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['all', 'classification', 'segmentation', 'smoke'], default='all')
    parser.add_argument('--quick', action='store_true', help='Small real-data pipeline test, not a valid final evaluation')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seg-batch', type=int, default=6)
    parser.add_argument('--class-epochs', type=int, default=20)
    parser.add_argument('--seg-epochs', type=int, default=24)
    parser.add_argument('--seg-lr', type=float, default=2e-4)
    parser.add_argument('--trials', type=int, default=6)
    parser.add_argument('--trial-epochs', type=int, default=2)
    args = parser.parse_args()
    if args.task == 'smoke':
        smoke_test()
        return
    if args.task in ('all', 'classification'):
        train_classifier(args)
    if args.task in ('all', 'segmentation'):
        train_segmenter(args)


if __name__ == '__main__':
    main()
