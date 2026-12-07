"""Final Cog-TD ref_strong architecture and training."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mthu_core import Dataset, seed_everything




class EncoderResidual(nn.Module):
    def __init__(self, base: torch.Tensor, input_dim: int, latent_dim: int,
                 width: int = 128, residual_scale: float = 0.25):
        super().__init__()
        self.register_buffer('base', base)
        self.residual_scale = residual_scale
        self.net = nn.Sequential(
            nn.Conv2d(input_dim, width, 1), nn.ReLU(),
            nn.Conv2d(width, width // 2, 1), nn.ReLU(),
            nn.Conv2d(width // 2, latent_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.last_residual: torch.Tensor | None = None

    def forward(self, x):
        residual = self.residual_scale * torch.tanh(self.net(x))
        self.last_residual = residual
        abu = torch.clamp(self.base + residual, min=0.0)
        return abu / (abu.sum(dim=1, keepdim=True) + 1e-8)


def _build(ds, single, cfg, device):
    spec = ds.spec
    seed_everything(int(cfg['seed']))
    y = torch.from_numpy(np.ascontiguousarray(ds.y_fit)).float().to(device)
    m_vca = torch.from_numpy(single['M_vca']).float().to(device)
    base = torch.from_numpy(single['A_base']).float().to(device)
    encoder = EncoderResidual(base, spec.L, spec.P, cfg.get('encoder_width', 128),
                              cfg.get('residual_scale', 0.25)).to(device)
    decoder = nn.ModuleList([nn.Linear(spec.P, spec.L, bias=False) for _ in range(spec.T)]).to(device)
    with torch.no_grad():
        for t in range(spec.T):
            decoder[t].weight.copy_(m_vca[:, :, t])
    return y, m_vca, encoder, decoder


def _decode(decoder, abu_y, spec):
    out = []
    for t in range(spec.T):
        a = torch.transpose(abu_y[t].reshape(spec.P, -1), 1, 0)
        out.append(decoder[t](a).t().reshape(spec.L, spec.H, spec.W))
    return torch.stack(out)


def _clamp(decoder):
    with torch.no_grad():
        for layer in decoder:
            layer.weight.data.clamp_(1e-6, 1.0)


# ---------------------------------------------------------------------------


def rank_u(a: torch.Tensor) -> torch.Tensor:
    """a: (T,P,H,W) -> (P*N, T) empirical-CDF u values with straight-through gradient."""
    spec_t, P = a.shape[0], a.shape[1]
    flat = a.reshape(spec_t, P * a.shape[2] * a.shape[3])          # (T, P*N)
    order = torch.argsort(torch.argsort(flat, dim=1), dim=1).float()
    u = (order + 1.0) / (flat.shape[1] + 1.0)
    u = u + (flat - flat.detach())                                  # identity gradient
    return u.t().contiguous()                                       # (P*N, T)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        layers = [nn.utils.spectral_norm(nn.Linear(in_dim, hidden)), nn.LeakyReLU(0.2),
                  nn.utils.spectral_norm(nn.Linear(hidden, hidden)), nn.LeakyReLU(0.2)]
        self.body = nn.Sequential(*layers)
        self.head = nn.utils.spectral_norm(nn.Linear(hidden, 1))

    def forward(self, x):
        return self.head(self.body(x))


def train(ds: Dataset, single: dict, source, cfg: dict, mode: str,
          real_samples, verbose: bool = True) -> dict:
    spec = ds.spec
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    y, m_vca, encoder, decoder = _build(ds, single, cfg, device)
    gen_params = list(encoder.parameters()) + list(decoder.parameters())
    opt_ae = torch.optim.Adam(gen_params, lr=float(cfg['lr']))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, int(cfg['epochs']))

    critic = Critic(spec.T).to(device)
    opt_d = torch.optim.Adam(critic.parameters(), lr=float(cfg.get('disc_lr', 1e-4)))
    real_pool = torch.as_tensor(real_samples,dtype=torch.float32,device=device)
    if real_pool.ndim != 5 or tuple(real_pool.shape[1:]) != (spec.T,spec.P,spec.H,spec.W):
        raise ValueError('Expected a bank sample pool with shape [samples,T,P,H,W]')
    pool = torch.from_numpy(np.asarray(source, np.float32)).to(device)

    w_rec = float(cfg.get('recon_weight', 30.0))
    w_end = float(cfg.get('end_weight', 20.0))
    w_guide = float(cfg.get('w_guide', 1.0))
    rho = float(cfg.get('rho', 0.05))
    w_adv = float(cfg.get('adv_weight', 1e-2))
    k_pix = int(cfg.get('adv_pixels', 2048))
    constraint_weight = float(cfg['constraint_weight'])
    eps = 1e-6

    def normalized(a):
        a = a.clamp_min(0) + eps
        return a / a.sum(dim=1, keepdim=True)

    prior_prob = normalized(pool)
    hist = {k: [] for k in ('recon', 'guide', 'adv_d', 'adv_g', 'w_eff', 'constraint')}
    t0 = time.time()
    for epoch in range(int(cfg['epochs'])):
        real_u = rank_u(real_pool[epoch % real_pool.shape[0]])
        # --- critic step ---------------------------------------------------
        opt_d.zero_grad()
        with torch.no_grad():
            abu = encoder(y)
        fu = rank_u(abu)
        idx = torch.randperm(fu.shape[0], device=device)[:k_pix]
        ridx = torch.randperm(real_u.shape[0], device=device)[:k_pix]
        f_in, r_in = fu[idx], real_u[ridx]
        d_real = critic(r_in)
        d_fake = critic(f_in)
        loss_d = (torch.relu(1.0 - d_real).mean() + torch.relu(1.0 + d_fake).mean()) * 0.5
        loss_d.backward(); opt_d.step()

        # --- generator step ------------------------------------------------
        opt_ae.zero_grad()
        abu = encoder(y)
        rec = _decode(decoder, abu, spec)
        loss_rec = F.mse_loss(rec.reshape(spec.T, spec.L, -1), y.reshape(spec.T, spec.L, -1))
        loss_end = sum(F.mse_loss(decoder[t].weight.squeeze(), m_vca[:, :, t])
                       for t in range(spec.T)) / spec.T
        loss_guide = F.mse_loss(abu, pool)
        base_loss = w_rec * loss_rec + w_end * loss_end + w_guide * loss_guide
        predicted_prob = normalized(abu)
        extra = (prior_prob * (prior_prob.log() - predicted_prob.log())).sum(1).mean()
        base_loss = base_loss + constraint_weight * extra
        base_loss.backward(retain_graph=True)

        gu = rank_u(abu)
        g_idx = torch.randperm(gu.shape[0], device=device)[:k_pix]
        loss_g = -critic(gu[g_idx]).mean()
        if cfg.get('grad_balance', True):
            with torch.no_grad():
                w_eff = float(rho * base_loss.detach() / (loss_g.detach().abs() + 1e-8))
            w_eff = float(np.clip(w_eff, 1e-4, 1.0))
        else:
            w_eff = w_adv
        (w_eff * loss_g).backward()
        torch.nn.utils.clip_grad_norm_(gen_params, 5.0)
        opt_ae.step(); sched.step(); _clamp(decoder)

        for k, v in (('recon', loss_rec), ('guide', loss_guide), ('adv_d', loss_d),
                     ('adv_g', loss_g), ('w_eff', torch.tensor(w_eff)), ('constraint', extra)):
            hist[k].append(float(v.item()))
        if verbose and (epoch + 1) % int(cfg.get('log_every', 100)) == 0:
            print(f'[{mode}][{epoch + 1:04d}/{cfg["epochs"]}] rec={loss_rec.item():.6f} '
                  f'guide={loss_guide.item():.5f} d={loss_d.item():.4f} '
                  f'g={loss_g.item():.4f} w_eff={w_eff:.2e}', flush=True)
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        abu = encoder(y)
        rec = _decode(decoder, abu, spec)
    return {'weights': {'encoder': {k:v.detach().cpu() for k,v in encoder.state_dict().items() if k!='base'},
                        'decoder': {k:v.detach().cpu() for k,v in decoder.state_dict().items()},
                        'critic': {k:v.detach().cpu() for k,v in critic.state_dict().items()}},
            'A_hat': abu.cpu().numpy(),
            'M_hat': np.stack([d.weight.squeeze().detach().cpu().numpy().reshape(spec.L, spec.P)
                               for d in decoder], axis=2),
            'Y_hat': rec.cpu().numpy(), 'history': hist, 'elapsed': time.time() - t0}
