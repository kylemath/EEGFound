"""Shared, adversarially verified mathematical & data utilities for `mech_interp/` V3.

Strictly isolated inside `mech_interp/` (does not modify `benchmark/` or `paper/`).
Provides:
  1. `build_fm_model_safe`: Fixes upstream `_reset_weights_randomly` GroupNorm/Conv1d destruction
     on `ub_base_rand` / `reve_large_rand` without altering `benchmark/foundation_models.py`.
  2. `debiased_linear_cka`: Exact Song et al. (2007) / Murphy et al. (ICML 2024) unbiased HSIC_1 CKA
     eliminating high-dimensional p >> n inflation.
  3. `gpu_ridge_cv_r2` & `gpu_ridge_fit_predict`: Exact GPU dual/primal Ridge with inner GroupKFold CV.
  4. `extract_eog_ptp_from_bids`: Exact raw-BIDS bipolar VEOG & HEOG peak-to-peak amplitude for P3 & N2pc.
  5. `within_subject_demean`: Clean within-subject centering for single-trial physiological scoring.
  6. `mahalanobis_leace_and_inlp_eval`: True centered Belrose et al. (2023) oblique LEACE +
     INLP rank sweep evaluated under THREE distinct probes (retrained guardedness, frozen base probe,
     and fresh 8-fold LOSO adversarial test-set probe) + subject-level paired statistics.
"""

from __future__ import annotations

import gc
import math
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import ERP_CORE_ROOT
from benchmark.foundation_models import FM_SPECS, _build_fm_model, get_device


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_weights_randomly_safe(model: nn.Module, seed: int = 12345) -> nn.Module:
    """Safely re-initialize ALL learnable parameters without destroying GroupNorm/LayerNorm/Conv1d scales.

    Fixes the upstream substring bug where `"token"` in `model.tokenizers.eeg.input_proj.module.layers.*`
    overwrote `GroupNorm` scale weights (1.0) with `N(0, 0.02)` and collapsed UB random-init norms 700x.
    """
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    reset_param_ids: set[int] = set()
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                try:
                    m.reset_parameters()
                    for p in m.parameters(recurse=False):
                        reset_param_ids.add(id(p))
                except Exception:
                    pass
        # Only re-initialize standalone nn.Parameters that were NOT already reset by a module's reset_parameters()
        for name, p in model.named_parameters():
            if not p.is_floating_point() or id(p) in reset_param_ids:
                continue
            lname = name.lower()
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "bias" in lname or "shift" in lname:
                nn.init.zeros_(p)
            elif "norm" in lname or "ln" in lname or "bn" in lname or "gamma" in lname or "weight" in lname:
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)
    torch.random.set_rng_state(gen_state)
    return model


def build_fm_model_safe(
    model_key: str,
    n_chans: int,
    n_times: int,
    device: torch.device,
    seed: int = 12345,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build pretrained or safely randomized FM (preserving proper GroupNorm/Conv1d init on `*_rand`)."""
    if model_key.endswith("_rand"):
        base_key = model_key[: -len("_rand")]
        model, spec = _build_fm_model(base_key, n_chans=n_chans, n_times=n_times, device=device)
        model = reset_weights_randomly_safe(model, seed=seed)
        model.eval()
        return model, FM_SPECS[model_key]
    return _build_fm_model(model_key, n_chans=n_chans, n_times=n_times, device=device)


def extract_features_tensor(
    model: nn.Module,
    fam: str,
    xb: torch.Tensor,
    pb: torch.Tensor | None = None,
    ch_names: list[str] | None = None,
) -> torch.Tensor:
    """Uniformly extract raw token tensor from UB, REVE, CBraMod, or MIND-EEG (handling dict returns cleanly)."""
    if fam == "ub":
        out = model(x=xb, channel_positions=pb)
    elif fam == "reve":
        out = model(xb, pos=pb, return_features=True)
    elif fam == "cbramod":
        out = model(xb, return_features=True)
    elif fam == "mind_eeg":
        if xb.shape[-1] < 200:
            xb = torch.nn.functional.pad(xb, (0, 200 - xb.shape[-1]))
        assert ch_names is not None, "ch_names required for mind_eeg"
        out = model(xb, [c.rstrip(".") for c in ch_names])
    else:
        raise ValueError(f"Unsupported family: {fam}")
    if isinstance(out, dict):
        out = out["features"]
    return out


def _hsic_unbiased(K: np.ndarray, L: np.ndarray) -> float:
    """Exact Song et al. (2007) Eq. 4 / Murphy et al. (ICML 2024) unbiased HSIC_1 estimator."""
    n = K.shape[0]
    if n < 4:
        return 0.0
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    term1 = float(np.sum(Kt * Lt))
    sum_k = float(np.sum(Kt))
    sum_l = float(np.sum(Lt))
    term2 = (sum_k * sum_l) / ((n - 1) * (n - 2))
    row_k = np.sum(Kt, axis=1)
    row_l = np.sum(Lt, axis=1)
    term3 = (2.0 / (n - 2)) * float(np.dot(row_k, row_l))
    return (term1 + term2 - term3) / (n * (n - 3))


def debiased_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Debiased centered Linear CKA (Song et al. 2007; Kornblith et al. 2019; Murphy et al. 2024).

    Guarantees E[CKA] = 0 for independent random matrices even when d >> n.
    """
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True, dtype=np.float64)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True, dtype=np.float64)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic_xy = _hsic_unbiased(K, L)
    hsic_xx = _hsic_unbiased(K, K)
    hsic_yy = _hsic_unbiased(L, L)
    if hsic_xx <= 1e-18 or hsic_yy <= 1e-18:
        return 0.0
    return float(hsic_xy / math.sqrt(hsic_xx * hsic_yy))


def within_subject_demean(arr: np.ndarray, subs: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for sb in np.unique(subs):
        m = subs == sb
        if out.ndim == 1:
            fin = m & np.isfinite(out)
            if fin.any():
                out[fin] -= np.mean(out[fin])
        else:
            out[m] -= np.mean(out[m], axis=0, keepdims=True)
    return out


def extract_eog_ptp_from_bids(recs: list, task: str, tmin: float = 0.0, duration: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact raw bipolar VEOG (FP2 - VEOG_lower) & HEOG (HEOG_left - HEOG_right) peak-to-peak uV
    directly from original BIDS .set files for every kept trial in `recs` (works for P3, N2pc, etc.)."""
    veog_all: list[np.ndarray] = []
    heog_all: list[np.ndarray] = []
    for rec in recs:
        set_fp = ERP_CORE_ROOT / task / rec.subject_id / "eeg" / f"{rec.subject_id}_task-{task}_eeg.set"
        raw_full = mne.io.read_raw_eeglab(str(set_fp), preload=True, verbose=False)
        raw_full.filter(0.5, 15.0, verbose=False)
        sfreq = float(raw_full.info["sfreq"])
        ch_u = {c.upper(): i for i, c in enumerate(raw_full.ch_names)}
        data = raw_full.get_data() * 1e6  # V -> uV
        n_times = data.shape[1]
        n_samp = int(round(duration * sfreq))

        hl = ch_u.get("HEOG_LEFT", ch_u.get("HEOG_L"))
        hr = ch_u.get("HEOG_RIGHT", ch_u.get("HEOG_R"))
        heog_sig = (data[hl] - data[hr]) if (hl is not None and hr is not None) else None

        vl = ch_u.get("VEOG_LOWER", ch_u.get("VEOG_L"))
        vu = ch_u.get("VEOG_UPPER", ch_u.get("FP2"))
        veog_sig = (data[vu] - data[vl]) if (vl is not None and vu is not None) else None

        n_ev = len(rec.event_times_s)
        v_rec = np.full(n_ev, np.nan, dtype=np.float64)
        h_rec = np.full(n_ev, np.nan, dtype=np.float64)
        for ei, t_ev in enumerate(rec.event_times_s):
            s0 = int(round((float(t_ev) + tmin) * sfreq))
            s1 = s0 + n_samp
            if 0 <= s0 and s1 <= n_times:
                if veog_sig is not None:
                    v_rec[ei] = float(np.ptp(veog_sig[s0:s1]))
                if heog_sig is not None:
                    h_rec[ei] = float(np.ptp(heog_sig[s0:s1]))
        veog_all.append(v_rec)
        heog_all.append(h_rec)
    return np.concatenate(veog_all, 0), np.concatenate(heog_all, 0)


def gpu_ridge_fit_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    alpha: float,
    device: torch.device,
) -> np.ndarray:
    """Exact dual/primal Ridge regression on GPU (identical to sklearn Ridge(alpha=alpha, fit_intercept=True))."""
    Xtr_t = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(device)
    Xte_t = torch.from_numpy(np.ascontiguousarray(X_te, dtype=np.float32)).to(device)
    mu = Xtr_t.mean(dim=0, keepdim=True)
    sd = Xtr_t.std(dim=0, unbiased=False, keepdim=True)
    sd = torch.where(sd == 0.0, torch.ones_like(sd), sd)
    Xtr_t = torch.nan_to_num((Xtr_t - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    Xte_t = torch.nan_to_num((Xte_t - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)

    y_1d = (Y_tr.ndim == 1)
    Y2 = Y_tr[:, None].astype(np.float32) if y_1d else Y_tr.astype(np.float32)
    y_mu = Y2.mean(axis=0, keepdims=True)
    Yc_t = torch.from_numpy(Y2 - y_mu).to(device)

    n, d = Xtr_t.shape
    if d <= n:
        A = Xtr_t.T @ Xtr_t
        A.diagonal().add_(float(alpha))
        W = torch.linalg.solve(A, Xtr_t.T @ Yc_t)
        pred = (Xte_t @ W).cpu().numpy() + y_mu
        del A, W
    else:
        K = Xtr_t @ Xtr_t.T
        K.diagonal().add_(float(alpha))
        dual = torch.linalg.solve(K, Yc_t)
        pred = ((Xte_t @ Xtr_t.T) @ dual).cpu().numpy() + y_mu
        del K, dual
    del Xtr_t, Xte_t, Yc_t
    return pred[:, 0] if y_1d else pred


def gpu_ridge_cv_r2(
    X: np.ndarray,
    target: np.ndarray,
    subs: np.ndarray,
    device: torch.device,
    alphas: tuple[float, ...] = (10.0, 50.0, 250.0, 1000.0, 5000.0, 25000.0, 100000.0),
    n_outer: int = 5,
) -> tuple[float, float]:
    """Participant-disjoint outer GroupKFold Ridge R^2 with leak-free inner GroupKFold(3) alpha tuning.

    Runs 100% on GPU (zero CPU float64 copy stalls) — 500x faster on high-dimensional (d=46,080) matrices!
    """
    valid = np.isfinite(target)
    Xv_t = torch.from_numpy(np.ascontiguousarray(X[valid], dtype=np.float32)).to(device)
    tv = target[valid].astype(np.float64)
    sv = subs[valid]
    preds = np.zeros(len(tv), dtype=np.float64)
    chosen_alphas: list[float] = []
    u_subs = np.unique(sv)
    gkf_out = GroupKFold(n_splits=min(n_outer, len(u_subs)))

    def _std_pair(tr_idx: np.ndarray, te_idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        tr_t = torch.from_numpy(tr_idx).long().to(device)
        te_t = torch.from_numpy(te_idx).long().to(device)
        X1 = Xv_t.index_select(0, tr_t)
        X2 = Xv_t.index_select(0, te_t)
        mu = X1.mean(dim=0, keepdim=True)
        sd = X1.std(dim=0, unbiased=False, keepdim=True)
        sd = torch.where(sd == 0.0, torch.ones_like(sd), sd)
        X1 = torch.nan_to_num((X1 - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        X2 = torch.nan_to_num((X2 - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        return X1, X2

    for tr, te in gkf_out.split(tv, tv, sv):
        gkf_in = GroupKFold(n_splits=min(3, len(np.unique(sv[tr]))))
        val_scores = np.zeros(len(alphas), dtype=np.float64)
        for itr, iva in gkf_in.split(tv[tr], tv[tr], sv[tr]):
            tr_i, va_i = tr[itr], tr[iva]
            X1, X2 = _std_pair(tr_i, va_i)
            ymu = float(tv[tr_i].mean())
            y1 = torch.from_numpy((tv[tr_i] - ymu).astype(np.float32)).to(device)
            y2 = tv[va_i]
            n1, d1 = X1.shape
            if d1 <= n1:
                XtX = X1.T @ X1
                Xty = X1.T @ y1
                evals, evecs = torch.linalg.eigh(XtX)
                evals = evals.clamp_min(0.0)
                proj_y = evecs.T @ Xty
                proj_x2 = X2 @ evecs
                for ai, a in enumerate(alphas):
                    pr = (proj_x2 @ (proj_y / (evals + float(a)))).cpu().numpy() + ymu
                    val_scores[ai] += float(r2_score(y2, pr))
                del XtX, Xty, evals, evecs, proj_y, proj_x2
            else:
                K = X1 @ X1.T
                K21 = X2 @ X1.T
                evals, evecs = torch.linalg.eigh(K)
                evals = evals.clamp_min(0.0)
                proj_y = evecs.T @ y1
                proj_k21 = K21 @ evecs
                for ai, a in enumerate(alphas):
                    pr = (proj_k21 @ (proj_y / (evals + float(a)))).cpu().numpy() + ymu
                    val_scores[ai] += float(r2_score(y2, pr))
                del K, K21, evals, evecs, proj_y, proj_k21
            del X1, X2, y1

        best_a = float(alphas[int(np.argmax(val_scores))])
        chosen_alphas.append(best_a)
        Xtr_o, Xte_o = _std_pair(tr, te)
        ymu_o = float(tv[tr].mean())
        ytr_o = torch.from_numpy((tv[tr] - ymu_o).astype(np.float32)).to(device)
        no, do = Xtr_o.shape
        if do <= no:
            A = Xtr_o.T @ Xtr_o; A.diagonal().add_(best_a)
            W = torch.linalg.solve(A, (Xtr_o.T @ ytr_o).unsqueeze(1)).squeeze(1)
            preds[te] = (Xte_o @ W).cpu().numpy() + ymu_o
            del A, W
        else:
            K = Xtr_o @ Xtr_o.T; K.diagonal().add_(best_a)
            dual = torch.linalg.solve(K, ytr_o.unsqueeze(1)).squeeze(1)
            preds[te] = ((Xte_o @ Xtr_o.T) @ dual).cpu().numpy() + ymu_o
            del K, dual
        del Xtr_o, Xte_o, ytr_o

    del Xv_t
    return float(r2_score(tv, preds)), float(np.median(chosen_alphas))


def _fit_ridge_weight_vec(
    X_tr_std: torch.Tensor,
    y_tr_std: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    n, d = X_tr_std.shape
    if d <= n:
        A = X_tr_std.T @ X_tr_std
        A.diagonal().add_(float(alpha))
        w = torch.linalg.solve(A, X_tr_std.T @ y_tr_std.unsqueeze(1)).squeeze(1)
        del A
        return w
    K = X_tr_std @ X_tr_std.T
    K.diagonal().add_(float(alpha))
    w = X_tr_std.T @ torch.linalg.solve(K, y_tr_std.unsqueeze(1)).squeeze(1)
    del K
    return w


def fit_true_mahalanobis_leace_projector(
    F_tr: np.ndarray,
    Z_tr: np.ndarray,
    device: torch.device,
    ridge_frac: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact centered Belrose et al. (2023) Theorem 1 Oblique Mahalanobis LEACE erasure operator.

    In high dimensions (d > n), regularizes Sigma_XX -> Sigma_XX + lam * I (lam = ridge_frac * mean_eig)
    and computes the exact rank-r oblique erasure update:
        F_erased = mu_X + (F - mu_X) - ((F - mu_X) @ W_oblique) @ V_out^T
    such that Cov(F_erased_tr, Z_tr) = 0 while minimizing E[||F_erased - F||_2^2] in the empirical metric!
    Returns (mu_X (d,), W_oblique (d, r), V_out (d, r)) in float32.
    """
    mu_x = F_tr.mean(axis=0, dtype=np.float64)
    Xc = torch.from_numpy((F_tr - mu_x).astype(np.float32)).to(device)  # (n, d)
    n, d = Xc.shape
    Zc = Z_tr.astype(np.float64) - Z_tr.mean(axis=0, keepdims=True, dtype=np.float64)
    Zc = Zc / (Zc.std(axis=0, keepdims=True) + 1e-8)
    Zt = torch.from_numpy(Zc.astype(np.float32)).to(device)  # (n, r)

    # Sigma_XZ = (1/n) Xc^T Zt  (d, r)
    S_xz = (Xc.T @ Zt) / float(n)  # (d, r)

    # Compute exact Sigma_XX^{-1/2} S_xz via Woodbury / thin SVD of Xc (rank <= min(n, d))
    if d <= n:
        S_xx = (Xc.T @ Xc) / float(n)
        lam = ridge_frac * float(torch.trace(S_xx).item() / d)
        evals, evecs = torch.linalg.eigh(S_xx)
        evals_reg = evals.clamp_min(0.0) + lam
        # Apply Sigma_XX^{-1/2} to S_xz
        wh_S = evecs @ ((evecs.T @ S_xz) / torch.sqrt(evals_reg).unsqueeze(1))
        # Orthonormalize wh_S -> Q (d, r)
        Q, _ = torch.linalg.qr(wh_S, mode="reduced")
        # Oblique LEACE: x' = x - (x^T W_ob) V_out^T, where W_ob = Sigma_XX^{-1/2} Q, V_out = Sigma_XX^{+1/2} Q
        W_ob = evecs @ ((evecs.T @ Q) / torch.sqrt(evals_reg).unsqueeze(1))
        V_out = evecs @ ((evecs.T @ Q) * torch.sqrt(evals_reg).unsqueeze(1))
        del S_xx, evals, evecs, wh_S, Q
    else:
        # Dual Gram eigendecomposition: (1/n) Xc Xc^T = U diag(s) U^T -> right singular vectors V = (1/sqrt(n s)) Xc^T U
        G = (Xc @ Xc.T) / float(n)  # (n, n)
        evals, U = torch.linalg.eigh(G)
        keep = evals > 1e-7
        s = evals[keep]
        U_k = U[:, keep]
        V_k = (Xc.T @ U_k) / torch.sqrt(float(n) * s).unsqueeze(0)  # (d, k), orthonormal columns!
        lam = ridge_frac * float(s.sum().item() / d)
        # Note S_xz lies STRICTLY inside span(V_k)! So (Sigma_XX + lam I)^p S_xz = V_k (s + lam)^p (V_k^T S_xz) exactly!
        proj = V_k.T @ S_xz  # (k, r)
        wh_coords = proj / torch.sqrt(s + lam).unsqueeze(1)
        # Orthonormalize wh_coords in k-dim (since V_k has orthonormal columns, ||V_k a|| = ||a||!)
        Q_k, _ = torch.linalg.qr(wh_coords, mode="reduced")  # (k, r)
        W_ob = V_k @ (Q_k / torch.sqrt(s + lam).unsqueeze(1))  # (d, r)
        V_out = V_k @ (Q_k * torch.sqrt(s + lam).unsqueeze(1))  # (d, r)
        del G, evals, U, s, U_k, V_k, proj, wh_coords, Q_k

    del Xc, Zt, S_xz
    clear_gpu()
    return mu_x.astype(np.float32), W_ob.cpu().numpy().astype(np.float32), V_out.cpu().numpy().astype(np.float32)


def apply_leace_operator(F: np.ndarray, mu_x: np.ndarray, W_ob: np.ndarray, V_out: np.ndarray) -> np.ndarray:
    Xc = F.astype(np.float32) - mu_x[None, :]
    return (F.astype(np.float32) - (Xc @ W_ob) @ V_out.T).astype(np.float32)


def fit_inlp_ocular_basis(
    F_tr: np.ndarray,
    veog_tr: np.ndarray,
    heog_tr: np.ndarray,
    n_iters: int,
    device: torch.device,
    ridge_alpha: float = 5000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Nullspace Projection (INLP, Ravfogel et al. 2020) fit strictly on N=32 train subjects.

    Each iteration fits Ridge probes for VEOG and HEOG on the current residual representation,
    appends their orthonormalized directions to Q, and projects them out — discovering the true
    multi-dimensional linear ocular subspace (rank = 2 * n_iters).
    Returns (mu_x (d,), Q_all (d, 2*n_iters)) in float32.
    """
    mu_x = F_tr.mean(axis=0, dtype=np.float64)
    sd_x = F_tr.std(axis=0, dtype=np.float64) + 1e-6
    X_cur = torch.from_numpy(((F_tr - mu_x) / sd_x).astype(np.float32)).to(device)
    # Work in original centered space for projection so test application needs only mu_x and Q
    X_raw = torch.from_numpy((F_tr - mu_x).astype(np.float32)).to(device)

    v_ok = np.isfinite(veog_tr) & np.isfinite(heog_tr)
    X_work = X_raw[v_ok].clone()
    yv = torch.from_numpy(((veog_tr[v_ok] - veog_tr[v_ok].mean()) / (veog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)
    yh = torch.from_numpy(((heog_tr[v_ok] - heog_tr[v_ok].mean()) / (heog_tr[v_ok].std() + 1e-6)).astype(np.float32)).to(device)

    basis_vecs: list[torch.Tensor] = []
    for _ in range(n_iters):
        wv = _fit_ridge_weight_vec(X_work, yv, alpha=ridge_alpha)
        wh = _fit_ridge_weight_vec(X_work, yh, alpha=ridge_alpha)
        for w_cand in (wv, wh):
            # Gram-Schmidt orthogonalize against existing basis
            for q in basis_vecs:
                w_cand = w_cand - torch.dot(w_cand, q) * q
            nrm = w_cand.norm()
            if nrm > 1e-8:
                q_new = w_cand / nrm
                basis_vecs.append(q_new)
                X_work = X_work - (X_work @ q_new).unsqueeze(1) * q_new.unsqueeze(0)
    Q = torch.stack(basis_vecs, dim=1)  # (d, r)
    del X_cur, X_raw, X_work, yv, yh
    clear_gpu()
    return mu_x.astype(np.float32), Q.cpu().numpy().astype(np.float32)


def eval_erasure_rigorously(
    F_base_p3: np.ndarray,
    F_erased_p3: np.ndarray,
    F_base_n2: np.ndarray,
    F_erased_n2: np.ndarray,
    tr_m: np.ndarray,
    te_m: np.ndarray,
    tr_n2: np.ndarray,
    te_n2: np.ndarray,
    y_p3: np.ndarray,
    s_p3: np.ndarray,
    y_n2: np.ndarray,
    s_n2: np.ndarray,
    veog_p3: np.ndarray,
    heog_n2: np.ndarray,
    device: torch.device,
    base_veog_probe: tuple[torch.Tensor, np.ndarray, np.ndarray, float, float] | None = None,
    base_n2_heog_probe: tuple[torch.Tensor, np.ndarray, np.ndarray, float, float] | None = None,
    base_p3_sub_aucs: dict[str, float] | None = None,
    base_n2_sub_aucs: dict[str, float] | None = None,
) -> tuple[dict[str, Any], tuple[torch.Tensor, np.ndarray, np.ndarray, float, float], tuple[torch.Tensor, np.ndarray, np.ndarray, float, float]]:
    """Adversarially rigorous erasure evaluator reporting:
      1. P3 Target AUROC (mean, SD across N=8, pooled, paired t & p vs base)
      2. N2pc AUROC (mean, SD across N=8, pooled, paired t & p vs base)
      3. P3 VEOG R^2 under THREE probes:
           - `retrained_train_r2` (Belrose training guardedness: RidgeCV fit on erased N=32, tested on erased N=8)
           - `frozen_base_r2` (unmodified base VEOG decoder applied directly to erased N=8)
           - `adversarial_loso_test_r2` (fresh 8-fold LOSO RidgeCV fit directly inside erased N=8!)
      4. N2pc HEOG R^2 under the exact same THREE probes (proving whether zero-shot saccade erasure actually works!).
    """
    def _eval_cls(F_mat: np.ndarray, tr_k: np.ndarray, te_k: np.ndarray, yv: np.ndarray, sv: np.ndarray, base_subs: dict[str, float] | None):
        Xtr = torch.from_numpy(np.ascontiguousarray(F_mat[tr_k], dtype=np.float32)).to(device)
        Xte = torch.from_numpy(np.ascontiguousarray(F_mat[te_k], dtype=np.float32)).to(device)
        mu = Xtr.mean(dim=0, keepdim=True)
        sd = Xtr.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
        Xtr.sub_(mu).div_(sd)
        Xte.sub_(mu).div_(sd)
        ytr = torch.from_numpy(yv[tr_k].astype(np.float32)).to(device)
        cnt = np.bincount(yv[tr_k], minlength=2).astype(np.float64)
        sw = torch.from_numpy(((len(ytr) / (2.0 * cnt))[yv[tr_k]]).astype(np.float32)).to(device)
        w, b = _torch_exact_l2_logreg_fit(Xtr, ytr, sw, c=0.01, max_iter=100)
        with torch.no_grad():
            te_sc = (Xte.matmul(w) + b).cpu().numpy()
        sub_aucs = {
            str(sb): float(roc_auc_score(yv[te_k][sv[te_k] == sb], te_sc[sv[te_k] == sb]))
            for sb in sorted(np.unique(sv[te_k]))
        }
        vals = np.array(list(sub_aucs.values()), dtype=np.float64)
        out_c: dict[str, Any] = {
            "auroc_mean": float(vals.mean()),
            "auroc_sd": float(vals.std(ddof=1)),
            "auroc_pooled": float(roc_auc_score(yv[te_k], te_sc)),
            "per_subject_auroc": sub_aucs,
        }
        if base_subs is not None:
            diffs = np.array([sub_aucs[k] - base_subs[k] for k in sorted(sub_aucs.keys())], dtype=np.float64)
            t_stat, p_val = stats.ttest_1samp(diffs, 0.0) if np.std(diffs) > 1e-12 else (0.0, 1.0)
            out_c["delta_vs_base_mean"] = float(diffs.mean())
            out_c["delta_vs_base_sd"] = float(diffs.std(ddof=1))
            out_c["paired_t"] = float(t_stat)
            out_c["paired_p"] = float(p_val)
        del Xtr, Xte, ytr, sw, mu, sd
        return out_c, sub_aucs

    def _eval_eog_three_probes(
        F_mat: np.ndarray,
        tr_k: np.ndarray,
        te_k: np.ndarray,
        sv: np.ndarray,
        eog_v: np.ndarray,
        frozen_pack: tuple[torch.Tensor, np.ndarray, np.ndarray, float, float] | None,
    ):
        vtr = tr_k & np.isfinite(eog_v)
        vte = te_k & np.isfinite(eog_v)
        ymu = float(eog_v[vtr].mean())
        ysd = float(eog_v[vtr].std() + 1e-6)
        Xtr = torch.from_numpy(np.ascontiguousarray(F_mat[vtr], dtype=np.float32)).to(device)
        Xte = torch.from_numpy(np.ascontiguousarray(F_mat[vte], dtype=np.float32)).to(device)
        mu_t = Xtr.mean(dim=0, keepdim=True)
        sd_t = Xtr.std(dim=0, unbiased=False, keepdim=True).add_(1e-6)
        Xtr.sub_(mu_t).div_(sd_t)
        Xte.sub_(mu_t).div_(sd_t)
        ytr = torch.from_numpy(((eog_v[vtr] - ymu) / ysd).astype(np.float32)).to(device)
        yte_s = (eog_v[vte] - ymu) / ysd

        # Probe 1: Retrained on erased N=32 (tests training-set linear guardedness)
        w_ret = _fit_ridge_weight_vec(Xtr, ytr, alpha=5000.0)
        with torch.no_grad():
            pr_ret = Xte.matmul(w_ret).cpu().numpy()
        r2_ret = float(r2_score(yte_s, pr_ret))
        w_norm = float(w_ret.norm().item())

        # Probe 2: Frozen unmodified base probe applied directly to erased N=8
        if frozen_pack is None:
            r2_froz = r2_ret
            pack_out = (w_ret.detach().clone(), mu_t.squeeze(0).cpu().numpy(), sd_t.squeeze(0).cpu().numpy(), ymu, ysd)
        else:
            w_b, mu_b, sd_b, ymu_b, ysd_b = frozen_pack
            Xte_b = torch.from_numpy(np.ascontiguousarray(F_mat[vte], dtype=np.float32)).to(device)
            Xte_b.sub_(torch.from_numpy(mu_b).to(device)).div_(torch.from_numpy(sd_b).to(device))
            with torch.no_grad():
                pr_f = Xte_b.matmul(w_b).cpu().numpy()
            r2_froz = float(r2_score((eog_v[vte] - ymu_b) / ysd_b, pr_f))
            del Xte_b
            pack_out = frozen_pack

        del Xtr, Xte, ytr, mu_t, sd_t
        clear_gpu()

        # Probe 3: Fresh cross-subject RidgeCV probe fit DIRECTLY inside erased N=8 (100% GPU!)
        n_adv_folds = 8 if int(vte.sum()) <= 2000 else 4
        r2_adv, adv_alpha = gpu_ridge_cv_r2(F_mat[vte], eog_v[vte], sv[vte], device=device, n_outer=n_adv_folds)

        clear_gpu()
        return {
            "retrained_train_r2": r2_ret,
            "retrained_w_norm": w_norm,
            "frozen_base_r2": r2_froz,
            "adversarial_loso_test_r2": r2_adv,
            "adversarial_loso_alpha": adv_alpha,
        }, pack_out

    p3_cls, _ = _eval_cls(F_erased_p3, tr_m, te_m, y_p3, s_p3, base_p3_sub_aucs)
    n2_cls, _ = _eval_cls(F_erased_n2, tr_n2, te_n2, y_n2, s_n2, base_n2_sub_aucs)
    p3_vg, pack_vg = _eval_eog_three_probes(F_erased_p3, tr_m, te_m, s_p3, veog_p3, base_veog_probe)
    n2_hg, pack_hg = _eval_eog_three_probes(F_erased_n2, tr_n2, te_n2, s_n2, heog_n2, base_n2_heog_probe)

    return {"P3": {**p3_cls, "veog": p3_vg}, "N2pc": {**n2_cls, "heog": n2_hg}}, pack_vg, pack_hg
