"""Dataset shapes, deterministic seeding and evaluation."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Optional

import numpy as np

DATA_ROOT = Path('.')


@dataclass
class DatasetSpec:
    key: str
    name: str
    data_mat: Path
    P: int
    T: int
    L: int
    H: int
    W: int
    layout: str            # 'LHWT' | 'TLHW' | 'HWLT'
    has_truth: bool
    gt_kind: str = ''      # 'M_nt' | 'M' | ''

    @property
    def N(self) -> int:
        return self.H * self.W


@dataclass
class Dataset:
    spec: DatasetSpec
    y: np.ndarray                      # (T,L,H,W) observed, used for metrics
    y_fit: np.ndarray                  # (T,L,H,W) used for estimation (denoised)
    a_true: Optional[np.ndarray] = None    # (T,P,H,W)
    m_mean: Optional[np.ndarray] = None    # (L,P,T) reference for matching
    m_nt: Optional[np.ndarray] = None      # (L,P,H,W,T) pixel-wise GT endmembers
    m_ref: Optional[np.ndarray] = None


SPECS = {
    'syn1': DatasetSpec('syn1', 'syn1 (synth ex1)', DATA_ROOT / 'synth_dataset_ex1.mat',
                        P=3, T=6, L=224, H=50, W=50, layout='LHWT',
                        has_truth=True, gt_kind='M_nt'),
    'syn2': DatasetSpec('syn2', 'syn2 (synth ex2)', DATA_ROOT / 'synth_dataset_ex2.mat',
                        P=4, T=15, L=198, H=50, W=50, layout='LHWT',
                        has_truth=True, gt_kind='M_nt'),
    'tahoe': DatasetSpec('tahoe', 'Tahoe', DATA_ROOT / 'tahoe_Y_1.mat',
                         P=3, T=6, L=173, H=150, W=110, layout='LHWT', has_truth=False),
}


def _to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(payload: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(_to_python(payload), indent=2, ensure_ascii=False), encoding='utf-8')
    return path


def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def seed_everything(seed: int = 42) -> None:
    set_seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _hungarian(w: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match rows of ``w`` (P,L) to rows of ``reference`` (P,L); return order."""
    from scipy.optimize import linear_sum_assignment
    denom = np.outer(np.linalg.norm(w, axis=1), np.linalg.norm(reference, axis=1))
    cost = np.arccos(np.clip((w @ reference.T) / np.maximum(denom, 1e-15), -1, 1))
    rows, cols = linear_sum_assignment(cost)
    order = np.empty(len(reference), dtype=int)
    order[cols] = rows
    return order


def reference_endmembers(ds: Dataset):
    return ds.m_mean if ds.m_mean is not None else ds.m_ref


def align(m_pred: np.ndarray, a_pred: np.ndarray, ds: Dataset):
    ref = reference_endmembers(ds)
    if ref is None:
        return m_pred, a_pred, [list(range(ds.spec.P)) for _ in range(ds.spec.T)]
    perms = [_hungarian(m_pred[:, :, t].T, ref[:, :, t].T) for t in range(ds.spec.T)]
    m_al = np.stack([m_pred[:, perms[t], t] for t in range(ds.spec.T)], axis=2)
    a_al = np.stack([a_pred[t][perms[t]] for t in range(ds.spec.T)], axis=0)
    return m_al, a_al, [list(p) for p in perms]


def _ratio(num: float, den: float) -> float:
    return float(np.sqrt(num / max(den, 1e-30)))


def compute_metrics(ds: Dataset, y_pred: np.ndarray, m_pred: np.ndarray,
                    a_pred: np.ndarray) -> dict:
    spec = ds.spec
    m_al, a_al, perms = align(m_pred, a_pred, ds)

    err_y = [float(np.square(y_pred[t] - ds.y[t]).sum()) for t in range(spec.T)]
    base_y = [float(np.square(ds.y[t]).sum()) for t in range(spec.T)]
    metrics = {
        'nrmse_y_global': _ratio(sum(err_y), sum(base_y)),
        'sre_db': float(10 * np.log10(sum(base_y) / max(sum(err_y), 1e-30))),
        'asc_error': float(np.abs(a_al.sum(1) - 1.0).max()),
        'abundance_min': float(a_al.min()),
        'abundance_max': float(a_al.max()),
        'permutations': perms,
    }
    per_time = []
    for t in range(spec.T):
        rec = {'time_index': t + 1,
               'nrmse_y': _ratio(err_y[t], base_y[t]),
               'sre_db': float(10 * np.log10(base_y[t] / max(err_y[t], 1e-30)))}
        if ds.a_true is not None:
            rec['nrmse_a'] = _ratio(float(np.square(a_al[t] - ds.a_true[t]).sum()),
                                    float(np.square(ds.a_true[t]).sum()))
        if ds.m_nt is not None:
            gt = ds.m_nt[..., t]
            est = m_al[:, :, t][:, :, None, None]
            rec['nrmse_e'] = _ratio(float(np.square(est - gt).sum()), float(np.square(gt).sum()))
        ref = reference_endmembers(ds)
        if ref is not None:
            if ds.m_mean is not None:
                rec['nrmse_e_mean'] = _ratio(float(np.square(m_al[:, :, t] - ref[:, :, t]).sum()),
                                             float(np.square(ref[:, :, t]).sum()))
            num = np.sum(m_al[:, :, t] * ref[:, :, t], axis=0)
            den = np.linalg.norm(m_al[:, :, t], axis=0) * np.linalg.norm(ref[:, :, t], axis=0)
            rec['sam_deg'] = float(np.degrees(np.arccos(np.clip(num / (den + 1e-12), -1, 1))).mean())
        per_time.append(rec)
    metrics['per_time'] = per_time

    if ds.a_true is not None:
        num = sum(float(np.square(a_al[t] - ds.a_true[t]).sum()) for t in range(spec.T))
        den = sum(float(np.square(ds.a_true[t]).sum()) for t in range(spec.T))
        metrics['nrmse_a_global'] = _ratio(num, den)
        metrics['rmse_a_global'] = float(np.sqrt(num / (spec.T * spec.P * spec.N)))
    if ds.m_nt is not None:
        num = sum(float(np.square(m_al[:, :, t][:, :, None, None] - ds.m_nt[..., t]).sum())
                  for t in range(spec.T))
        den = sum(float(np.square(ds.m_nt[..., t]).sum()) for t in range(spec.T))
        metrics['nrmse_e_global'] = _ratio(num, den)
    ref = reference_endmembers(ds)
    if ref is not None:
        if ds.m_mean is not None:
            num = sum(float(np.square(m_al[:, :, t] - ref[:, :, t]).sum()) for t in range(spec.T))
            den = sum(float(np.square(ref[:, :, t]).sum()) for t in range(spec.T))
            metrics['nrmse_e_mean_global'] = _ratio(num, den)
        num_s = den_s = 0.0
        for t in range(spec.T):
            a, b = m_al[:, :, t], ref[:, :, t]
            num_s += float(np.sum(a * b, axis=0).sum())
            den_s += float((np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)).sum())
        metrics['sam_deg_global'] = float(np.degrees(np.arccos(np.clip(num_s / (den_s + 1e-12), -1, 1))))
        # mean over phases/endmembers of the per-phase SAM (what the papers usually quote)
        metrics['sam_deg_mean'] = float(np.mean([p['sam_deg'] for p in per_time if 'sam_deg' in p]))
    return metrics


HEADLINE = ['nrmse_a_global', 'nrmse_e_global', 'nrmse_e_mean_global', 'sam_deg_mean',
            'sam_deg_global', 'nrmse_y_global', 'sre_db', 'asc_error', 'rmse_a_global']


def headline(metrics: dict) -> dict:
    return {k: metrics[k] for k in HEADLINE if k in metrics}


def get_spec(key):
    return SPECS[key]
