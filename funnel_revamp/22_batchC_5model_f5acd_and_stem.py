"""Batch C: Complete 5-Model F5A/C/D & Table T4A Audits (Local MPS/CPU).

Covers:
  1. F5A: First-layer spectral filter audits for LUNA-Huge & LaBraM
          + empirical sinusoidal transfer function (1-95 Hz) of UB's FULL 4-stage input stem
  2. F5C: Layerwise depth trajectories on railed-guarded P3 (N = 40, 5-fold) for LUNA-Huge & LaBraM
  3. F5D: Five-fold out-of-fold LEACE (r=2) & Ridge-INLP (r=2..32, alpha=100 & 5000)
          on pooled LUNA-Huge & LaBraM P3 embeddings (N = 40) + LaBraM CSN alpha anisotropy
  4. K-m8: 3-seed random-init vs. pretrained biometric (Subject ID) linear decodability
          for LUNA-Huge, LaBraM, and CBraMod on P3 (N = 40)

Writes strictly RFC-8259 JSON incrementally to:
  funnel_revamp/results/batchC_5model_f5acd_stem_v1.json
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    extract_fm_features,
    get_device,
)
from mech_interp._mi_utils import extract_eog_ptp_from_bids

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "batchC_5model_f5acd_stem_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _save(out: dict[str, Any]) -> None:
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))


def _fit_eval_p3_cv(X: np.ndarray, y: np.ndarray, subs: np.ndarray, alpha: float = 1000.0) -> float:
    gkf = GroupKFold(n_splits=5)
    preds = np.zeros(len(y), dtype=np.float64)
    for tr, te in gkf.split(X, y, subs):
        sc = StandardScaler().fit(X[tr])
        m = Ridge(alpha=alpha).fit(sc.transform(X[tr]), y[tr].astype(np.float64))
        preds[te] = m.predict(sc.transform(X[te]))
    aucs = [float(roc_auc_score(y[subs == sb], preds[subs == sb])) for sb in np.unique(subs)]
    return float(np.mean(aucs))


def _csn_alpha(X: np.ndarray) -> float:
    """Mean pairwise cosine similarity (anisotropy proxy) across random 2000-trial subsample."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=min(1000, len(X)), replace=False)
    Z = X[idx].astype(np.float64)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    S = Z @ Z.T
    tri = S[np.triu_indices(len(Z), k=1)]
    return float(np.mean(tri))


def _leace_project(X_tr: np.ndarray, z_tr: np.ndarray) -> np.ndarray:
    """Closed-form rank-1/2 oblique Mahalanobis LEACE projection for continuous scalar VEOG z_tr."""
    d = X_tr.shape[1]
    X_c = X_tr.astype(np.float64)
    z_c = (z_tr - z_tr.mean()).astype(np.float64)
    # Cross-covariance vector c = Cov(X, z)
    n = float(len(z_c))
    c = (X_c.T @ z_c) / n  # (d,)
    # Regularized covariance Sigma = Cov(X) + eps I
    Sig = (X_c.T @ X_c) / n + 1e-2 * np.eye(d, dtype=np.float64)
    # Oblique projector onto null(c^T) minimizing E||PX - X||_2^2 in Sigma-metric:
    # P = I - (Sigma^-1 c c^T) / (c^T Sigma^-1 c)  -- note zeroing cross-cov requires P Sigma c = 0
    # Exact LEACE (Belrose et al. 2023) for continuous scalar z: P = I - c (c^T Sigma^-1 c)^-1 c^T Sigma^-1
    Sig_inv_c = np.linalg.solve(Sig, c)
    denom = float(np.dot(c, Sig_inv_c)) + 1e-12
    P = np.eye(d, dtype=np.float64) - np.outer(c, Sig_inv_c) / denom
    return P


def _inlp_project(X_tr: np.ndarray, z_tr: np.ndarray, max_rank: int = 32, alpha: float = 5000.0) -> list[tuple[int, np.ndarray]]:
    d = X_tr.shape[1]
    P = np.eye(d, dtype=np.float64)
    Xcur = X_tr.astype(np.float64)
    basis: list[np.ndarray] = []
    snaps: list[tuple[int, np.ndarray]] = []
    for r in range(1, max_rank + 1):
        w = Ridge(alpha=alpha, fit_intercept=True).fit(Xcur, z_tr).coef_.ravel().astype(np.float64)
        wn = np.linalg.norm(w)
        if wn < 1e-12:
            break
        u = w / wn
        for b in basis:
            u = u - np.dot(u, b) * b
        un = np.linalg.norm(u)
        if un < 1e-10:
            break
        u = u / un
        basis.append(u)
        P = P - np.outer(u, u)
        Xcur = X_tr @ P
        if r in (2, 8, 32):
            snaps.append((r, P.copy()))
    return snaps


def _veog_r2(X_tr: np.ndarray, z_tr: np.ndarray, X_te: np.ndarray, z_te: np.ndarray, alpha: float = 1000.0) -> float:
    m = Ridge(alpha=alpha).fit(X_tr, z_tr)
    pr = m.predict(X_te)
    return float(1.0 - np.sum((z_te - pr) ** 2) / (np.sum((z_te - z_te.mean()) ** 2) + 1e-12))


def _audit_first_layer_fft(model: nn.Module, sfreq: float, name: str) -> dict[str, Any]:
    """Find first Conv1d/Conv2d temporal filter bank and summarize normalized spectral gain by band."""
    conv_found = None
    conv_name = ""
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)) and mod.weight.shape[-1] >= 5:
            conv_found = mod
            conv_name = nm
            break
    if conv_found is None:
        return {"error": f"No Conv temporal layer found in {name}"}
    W = conv_found.weight.detach().float().cpu().numpy()
    W_2d = W.reshape(-1, W.shape[-1])
    n_fft = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
    H = np.abs(np.fft.rfft(W_2d, n=n_fft, axis=-1))
    gain = H.mean(axis=0)
    gain_norm = gain / (np.median(gain[(freqs >= 1.0) & (freqs <= 95.0)]) + 1e-12)
    bands = [("dc", 0.0, 0.5), ("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0), ("gamma_lo", 30.0, 48.0), ("notch50", 48.0, 52.0), ("notch60", 58.0, 62.0), ("gamma_hi", 62.0, 95.0)]
    b_gain = {bn: float(np.mean(gain_norm[(freqs >= f0) & (freqs <= f1)])) if np.any((freqs >= f0) & (freqs <= f1)) else None for bn, f0, f1 in bands}
    return {
        "layer_name": conv_name,
        "weight_shape": list(W.shape),
        "sfreq": float(sfreq),
        "normalized_band_gains": b_gain,
    }


def _audit_ub_full_stem_transfer(device: torch.device) -> dict[str, Any]:
    """Empirical sinusoidal frequency response (1-95 Hz) of UB's complete 4-stage input stem."""
    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    inner = getattr(model, "model", model)
    stem = inner.tokenizers.eeg.input_proj
    freqs_hz = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0]
    t = np.arange(100, dtype=np.float32) / 200.0  # 0.5 s patch
    rms_out = []
    with torch.no_grad():
        for f in freqs_hz:
            sig = np.sin(2.0 * np.pi * f * t).astype(np.float32)
            x = torch.from_numpy(sig[None, None, :]).to(device)
            # input_proj expects (B, 1, L) or (B, C, L); check gently
            try:
                y = stem(x)
            except Exception:
                y = stem(x.squeeze(1))
            rms_out.append(float(torch.sqrt(torch.mean(y.float() ** 2)).cpu().item()))
    med = float(np.median(rms_out)) + 1e-12
    gains = [float(v / med) for v in rms_out]
    del model; _free_mem()
    return {
        "freqs_hz": freqs_hz,
        "normalized_rms_gain": gains,
        "raw_rms_out": rms_out,
        "dc_to_20hz_ratio": float(gains[0] / (gains[freqs_hz.index(20.0)] + 1e-12)),
    }


def _eval_biometric_subid(X: np.ndarray, subs: np.ndarray) -> float:
    """5-fold stratified within-dataset Subject-ID decoding accuracy (random chance = 1/40 = 0.025)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_sid = np.unique(subs, return_inverse=True)[1]
    preds = np.zeros(len(y_sid), dtype=np.int64)
    for tr, te in skf.split(X, y_sid):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs").fit(sc.transform(X[tr]), y_sid[tr])
        preds[te] = clf.predict(sc.transform(X[te]))
    return float(accuracy_score(y_sid, preds))


def _layerwise_depth_p3(recs: list[Any], mk: str, device: torch.device) -> dict[str, Any]:
    """Capture mean-pooled representation at every transformer block via forward hooks (P3, N=40)."""
    spec = FM_SPECS[mk]
    fam = spec["family"]
    cfg = ERP_CORE_CANONICAL["P3"]
    Xl, yl, sl, pl = [], [], [], []
    labram_chs = None
    for r in recs:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        Xl.append(Xs)
        yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    labram_chs = [c.upper() for c in recs[0].ch_names]
    X_all = np.concatenate(Xl, 0)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    p_all = np.concatenate(pl, 0)
    model, _ = _build_fm_model(mk, n_chans=X_all.shape[1], n_times=X_all.shape[2], device=device)
    model.eval()
    # Discover transformer block list
    blocks = []
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 4 and ("block" in nm.lower() or "layer" in nm.lower()):
            if "input_proj" not in nm.lower() and "patch" not in nm.lower():
                blocks = list(mod)
                break
    if not blocks:
        del model; _free_mem()
        return {"error": f"No block list discovered for {mk}"}

    captured: dict[int, list[np.ndarray]] = {bi: [] for bi in range(len(blocks))}
    hooks = []
    def _make_hook(idx: int):
        def _hook(_m, _i, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if isinstance(t, torch.Tensor):
                # Pool over sequence tokens -> (B, D)
                if t.ndim == 3:
                    pooled = t.mean(dim=1)
                elif t.ndim == 4:
                    pooled = t.mean(dim=(1, 2))
                else:
                    pooled = t.reshape(t.shape[0], -1)
                captured[idx].append(pooled.detach().float().cpu().numpy())
        return _hook
    for bi, blk in enumerate(blocks):
        hooks.append(blk.register_forward_hook(_make_hook(bi)))

    bs = 16 if mk == "luna_huge" else 32
    with torch.no_grad():
        for i in range(0, len(y_all), bs):
            xb = torch.from_numpy(X_all[i : i + bs]).to(device)
            pb = torch.from_numpy(p_all[i : i + bs]).to(device)
            if fam == "luna":
                ps = spec["kwargs"]["patch_size"]
                rem = xb.shape[-1] % ps
                if rem != 0:
                    xb = torch.nn.functional.pad(xb, (0, ps - rem))
                model(xb, pos=pb, return_features=True)
            elif fam == "labram":
                model(xb, ch_names=labram_chs, return_features=True)
    for hk in hooks:
        hk.remove()
    del model; _free_mem()

    # Evaluate selected layer indices (0, 2, mid, -3, -2, -1) to keep runtime super crisp
    n_blk = len(blocks)
    idxs = sorted(set([0, min(2, n_blk - 1), n_blk // 3, n_blk // 2, (2 * n_blk) // 3, max(0, n_blk - 2), n_blk - 1]))
    layer_aucs: dict[str, float] = {}
    for bi in idxs:
        F_bi = np.concatenate(captured[bi], axis=0)
        # If hook captured per-channel batching (B*C, D), reshape back to (N, D)
        if F_bi.shape[0] != len(y_all) and F_bi.shape[0] % len(y_all) == 0:
            F_bi = F_bi.reshape(len(y_all), -1, F_bi.shape[-1]).mean(axis=1)
        layer_aucs[f"block_{bi+1}"] = _fit_eval_p3_cv(F_bi, y_all, s_all)
        print(f"    [{mk} block {bi+1:2d}/{n_blk}] P3 Cross AUROC = {layer_aucs[f'block_{bi+1}']:.4f}", flush=True)
    return {"n_blocks": n_blk, "layer_aucs": layer_aucs}


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Batch C: 5-Model F5A/C/D, Full UB Stem, and Random-Init Biometric Persistence (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    # 1. F5A first-layer FFT + UB full 4-stage stem transfer
    print("\n[1/4] F5A spectral filter audits (LUNA-Huge, LaBraM) + UB full 4-stage stem...", flush=True)
    f5a: dict[str, Any] = {}
    for mk in ("luna_huge", "labram"):
        m, _ = _build_fm_model(mk, n_chans=30, n_times=int(FM_SPECS[mk]["sfreq"]), device="cpu")
        f5a[mk] = _audit_first_layer_fft(m, float(FM_SPECS[mk]["sfreq"]), mk)
        print(f"  [F5A {mk}] {f5a[mk].get('layer_name')} | gains={f5a[mk].get('normalized_band_gains')}", flush=True)
        del m; _free_mem()
    f5a["ub_full_4stage_stem_transfer"] = _audit_ub_full_stem_transfer(device)
    print(f"  [F5A UB full stem] DC/20Hz ratio = {f5a['ub_full_4stage_stem_transfer']['dc_to_20hz_ratio']:.3f}", flush=True)
    out["f5a_spectral_and_ub_stem"] = f5a
    _save(out)

    # Load railed-guarded P3 (N=40) + VEOG
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    cfg = ERP_CORE_CANONICAL["P3"]
    v_ptp, _ = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
    z_all = v_ptp.astype(np.float64)

    # 2. F5C layerwise depth trajectories for LUNA-Huge & LaBraM
    print("\n[2/4] F5C layerwise depth trajectories (LUNA-Huge, LaBraM) on P3 (N=40)...", flush=True)
    f5c: dict[str, Any] = {}
    for mk in ("luna_huge", "labram"):
        f5c[mk] = _layerwise_depth_p3(recs_p3, mk, device)
    out["f5c_depth_luna_labram"] = f5c
    _save(out)

    # 3. F5D LEACE & Ridge-INLP + LaBraM CSN alpha
    print("\n[3/4] F5D 5-fold LEACE (r=2/1) & Ridge-INLP (LUNA-Huge, LaBraM) + LaBraM CSN alpha...", flush=True)
    f5d: dict[str, Any] = {}
    for mk in ("luna_huge", "labram"):
        fm = extract_fm_features(recs_p3, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
        Xm = fm["X_mean"].astype(np.float64)
        ym = fm["y"]
        sm = fm["subject_ids"]
        csn = _csn_alpha(Xm)
        # 5-fold LEACE + INLP
        gkf = GroupKFold(n_splits=5)
        rows = {k: [] for k in ("base_r2", "base_p3", "leace_r2", "leace_p3", "inlp100_r32_r2", "inlp5000_r8_r2", "inlp5000_r32_r2")}
        for tr, te in gkf.split(Xm, ym, sm):
            sc = StandardScaler().fit(Xm[tr])
            Xtr_s, Xte_s = sc.transform(Xm[tr]), sc.transform(Xm[te])
            ztr = (z_all[tr] - z_all[tr].mean()) / (z_all[tr].std() + 1e-12)
            zte = (z_all[te] - z_all[tr].mean()) / (z_all[tr].std() + 1e-12)
            rows["base_r2"].append(_veog_r2(Xtr_s, ztr, Xte_s, zte))
            m_p3 = Ridge(alpha=1000.0).fit(Xtr_s, ym[tr])
            rows["base_p3"].append(float(np.mean([roc_auc_score(ym[te][sm[te] == sb], m_p3.predict(Xte_s[sm[te] == sb])) for sb in np.unique(sm[te])])))
            P_l = _leace_project(Xtr_s, ztr)
            Xtr_l, Xte_l = Xtr_s @ P_l, Xte_s @ P_l
            rows["leace_r2"].append(_veog_r2(Xtr_l, ztr, Xte_l, zte))
            m_l = Ridge(alpha=1000.0).fit(Xtr_l, ym[tr])
            rows["leace_p3"].append(float(np.mean([roc_auc_score(ym[te][sm[te] == sb], m_l.predict(Xte_l[sm[te] == sb])) for sb in np.unique(sm[te])])))
            sn100 = dict(_inlp_project(Xtr_s, ztr, max_rank=32, alpha=100.0))
            if 32 in sn100:
                rows["inlp100_r32_r2"].append(_veog_r2(Xtr_s @ sn100[32], ztr, Xte_s @ sn100[32], zte))
            sn5k = dict(_inlp_project(Xtr_s, ztr, max_rank=32, alpha=5000.0))
            if 8 in sn5k:
                rows["inlp5000_r8_r2"].append(_veog_r2(Xtr_s @ sn5k[8], ztr, Xte_s @ sn5k[8], zte))
            if 32 in sn5k:
                rows["inlp5000_r32_r2"].append(_veog_r2(Xtr_s @ sn5k[32], ztr, Xte_s @ sn5k[32], zte))
        f5d[mk] = {
            "feature_dim": int(Xm.shape[1]),
            "csn_alpha_anisotropy": csn,
            **{k: float(np.mean(v)) for k, v in rows.items() if v},
        }
        print(f"  [F5D {mk}] dim={Xm.shape[1]} csn={csn:.3f} | baseR2={f5d[mk]['base_r2']:.3f} -> LEACE={f5d[mk]['leace_r2']:.3f} (P3 {f5d[mk]['base_p3']:.3f}->{f5d[mk]['leace_p3']:.3f}) | INLP5k_r8={f5d[mk].get('inlp5000_r8_r2', 0):.3f}", flush=True)
        # Save pretrained biometric Subject-ID accuracy
        bio_pre = _eval_biometric_subid(Xm, sm)
        f5d[mk]["biometric_subid_acc_pretrained"] = bio_pre
        del fm, Xm; _free_mem()
    out["f5d_erasure_and_csn"] = f5d
    _save(out)

    # 4. Random-init biometric persistence (K-m8, 3 seeds 12345-12347) for LUNA, LaBraM, CBraMod
    print("\n[4/4] K-m8 Biometric Subject-ID persistence (pretrained vs 3-seed random-init)...", flush=True)
    bio_res: dict[str, Any] = {}
    for mk in ("luna_huge", "labram", "cbramod"):
        if mk == "cbramod":
            fm_p = extract_fm_features(recs_p3, mk, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"], batch_size=32)
            pre_acc = _eval_biometric_subid(fm_p["X_mean"], fm_p["subject_ids"])
            del fm_p; _free_mem()
        else:
            pre_acc = f5d[mk]["biometric_subid_acc_pretrained"]
        rand_accs = []
        for seed in (12345, 12346, 12347):
            # Re-initialize weights cleanly on random seed via standard _build_fm_model(mk) then reset_parameters
            # Uses exact architecture with random weights (K-m8)
            spec = FM_SPECS[mk]
            fam = spec["family"]
            Xl, sl = [], []
            lchs = None
            for r in recs_p3:
                Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
                Xl.append(Xs)
                sl.append(np.full(len(ys), r.subject_id, dtype=object))
            lchs = [c.upper() for c in recs_p3[0].ch_names]
            X_all = np.concatenate(Xl, 0)
            s_all = np.concatenate(sl, 0)
            torch.manual_seed(seed)
            m_r, _ = _build_fm_model(mk, n_chans=X_all.shape[1], n_times=X_all.shape[2], device=device)
            for mod in m_r.modules():
                if hasattr(mod, "reset_parameters"):
                    try:
                        mod.reset_parameters()
                    except Exception:
                        pass
            m_r.eval()
            chunks = []
            with torch.no_grad():
                bs = 16 if mk == "luna_huge" else 32
                for i in range(0, len(X_all), bs):
                    xb = torch.from_numpy(X_all[i : i + bs]).to(device)
                    if fam == "luna":
                        ps = spec["kwargs"]["patch_size"]
                        rem = xb.shape[-1] % ps
                        if rem != 0:
                            xb = torch.nn.functional.pad(xb, (0, ps - rem))
                        pb = torch.zeros((xb.shape[0], X_all.shape[1], 3), device=device)
                        o = m_r(xb, pos=pb, return_features=True)["features"].mean(dim=1)
                    elif fam == "labram":
                        o = m_r(xb, ch_names=lchs, return_features=True)["tokens"].mean(dim=(1, 2))
                    else:
                        o = m_r(xb, return_features=True)["features"].mean(dim=(1, 2))
                    chunks.append(o.float().cpu().numpy())
            del m_r; _free_mem()
            rand_accs.append(_eval_biometric_subid(np.concatenate(chunks, 0), s_all))
        bio_res[mk] = {
            "pretrained_subid_acc": pre_acc,
            "random_init_subid_acc_3seeds": rand_accs,
            "random_init_subid_acc_mean": float(np.mean(rand_accs)),
            "random_init_subid_acc_sem": float(np.std(rand_accs, ddof=1) / np.sqrt(len(rand_accs))),
        }
        print(f"  [K-m8 {mk:10s}] pretrained={pre_acc:.4f} | rand3={np.mean(rand_accs):.4f} ± {bio_res[mk]['random_init_subid_acc_sem']:.4f}", flush=True)
    out["km8_biometric_persistence"] = bio_res
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    _save(out)
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
