"""Final Targeted N=40 Controls:
  1. H-M5.2 (S3): Latency-matched vs. random VEOG cross-trial swap at UB Block-11 attention (N = 40)
  2. S9 (N=40 upgrade): UB 4-register-sink causal check (intact vs. mean-clamped vs. zero-ablated)
     across ALL N = 40 unseen participants for both P3 AUROC and VEOG R^2!
  3. F-M3.1: Per-fold polarity-aligned SAE alpha summary (catching Fold-1's 4/8 split inversion)

Writes strictly RFC-8259 JSON to:
  funnel_revamp/results/final_s3_s9_sae_n40_v1.json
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
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.baselines import _torch_exact_l2_logreg_fit
from benchmark.eeg_data import ERP_CORE_CANONICAL, load_erpcore_task
from benchmark.foundation_models import (
    FM_SPECS,
    _build_fm_model,
    _preprocess_recording_for_spec,
    get_device,
)
from mech_interp._mi_utils import extract_eog_ptp_from_bids

mne.set_log_level("ERROR")
OUT_JSON = ROOT / "funnel_revamp" / "results" / "final_s3_s9_sae_n40_v1.json"


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _eval_p3_and_veog(F: np.ndarray, y: np.ndarray, z: np.ndarray, subs: np.ndarray, device: torch.device) -> tuple[float, float, float]:
    gkf = GroupKFold(n_splits=5)
    aucs, r2s = [], []
    for tr, te in gkf.split(F, y, subs):
        mu = F[tr].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = (F[tr].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
        Xtr_s = ((F[tr] - mu) / sd).astype(np.float32)
        Xte_s = ((F[te] - mu) / sd).astype(np.float32)
        yt = y[tr]
        cnt = np.bincount(yt, minlength=2).astype(np.float64)
        sw = ((len(yt) / (2.0 * np.maximum(cnt, 1.0)))[yt]).astype(np.float32)
        w_t, b_t = _torch_exact_l2_logreg_fit(
            torch.from_numpy(Xtr_s).to(device),
            torch.from_numpy(yt.astype(np.float32)).to(device),
            torch.from_numpy(sw).to(device), c=1e-4,
        )
        preds = (torch.from_numpy(Xte_s).to(device) @ w_t + b_t).cpu().numpy()
        for sb in np.unique(subs[te]):
            mk = subs[te] == sb
            aucs.append(float(roc_auc_score(y[te][mk], preds[mk])))
        # VEOG R^2 on mean-pooled (768-D)
        Fm_tr = F[tr].reshape(len(tr), -1, 768).mean(axis=1)
        Fm_te = F[te].reshape(len(te), -1, 768).mean(axis=1)
        sc = StandardScaler().fit(Fm_tr)
        zt = (z[tr] - z[tr].mean()) / (z[tr].std() + 1e-12)
        ze = (z[te] - z[tr].mean()) / (z[tr].std() + 1e-12)
        pr_v = Ridge(alpha=5000.0).fit(sc.transform(Fm_tr), zt).predict(sc.transform(Fm_te))
        r2s.append(float(1.0 - np.sum((ze - pr_v) ** 2) / (np.sum((ze - ze.mean()) ** 2) + 1e-12)))
    aucs_arr = np.asarray(aucs)
    return float(aucs_arr.mean()), float(aucs_arr.std(ddof=1) / np.sqrt(len(aucs_arr))), float(np.mean(r2s))


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    print(f"=== Script 24: Final S3 Latency-Matched VEOG Swap + S9 N=40 Register-Sink + F-M3.1 (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    # 1. Exact F-M3.1 Fold-1 split-inversion alignment summary
    f7 = json.loads((ROOT / "funnel_revamp" / "results" / "fig7_per_subject_analysis_v1.json").read_text())["per_subject"]
    f1_negs = [r["subject"] for r in f7 if r["fold"] == 1 and (r["sae_alpha"]["loso_cos_topo"] or 0.0) < 0]
    other_negs = [r["subject"] for r in f7 if r["fold"] != 1 and (r["sae_alpha"]["loso_cos_topo"] or 0.0) < 0]
    raw_cos = [r["sae_alpha"]["loso_cos_topo"] for r in f7 if r["sae_alpha"]["loso_cos_topo"] is not None]
    abs_cos = [abs(v) for v in raw_cos]
    out["fm31_fold1_alignment"] = {
        "n_active": len(raw_cos),
        "silent_subject": "sub-036 (Fold 5)",
        "fold1_neg_subs": f1_negs,
        "non_fold1_neg_subs": other_negs,
        "raw_topo_cos_mean": float(np.mean(raw_cos)),
        "polarity_aligned_abs_topo_cos_mean": float(np.mean(abs_cos)),
        "polarity_aligned_abs_topo_cos_min": float(np.min(abs_cos)),
    }
    print(f"  [F-M3.1] raw_cos={np.mean(raw_cos):.3f} -> polarity-aligned |cos|={np.mean(abs_cos):.3f} (min={np.min(abs_cos):.3f}); F1 neg={len(f1_negs)}/8, other={len(other_negs)}/32", flush=True)

    # Load P3 (N=40, railed-guarded)
    recs_p3 = load_erpcore_task("P3", subjects=list(range(1, 41)), guard_railed_channels=True)
    spec = FM_SPECS["ub_base"]
    cfg = ERP_CORE_CANONICAL["P3"]
    Xl, yl, sl, pl = [], [], [], []
    for r in recs_p3:
        Xs, ys, _ = _preprocess_recording_for_spec(r, spec, tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])
        Xl.append(Xs)
        yl.append(ys)
        sl.append(np.full(len(ys), r.subject_id, dtype=object))
        pl.append(np.repeat(r.mni_pos.astype(np.float32)[None, :, :], len(ys), axis=0))
    X_all = np.concatenate(Xl, 0)
    y_all = np.concatenate(yl, 0)
    s_all = np.concatenate(sl, 0)
    p_all = np.concatenate(pl, 0)
    v_ptp, _ = extract_eog_ptp_from_bids(recs_p3, "P3", tmin=cfg["fm_tmin"], duration=cfg["fm_duration"])

    model, _ = _build_fm_model("ub_base", n_chans=30, n_times=200, device=device)
    model.eval()
    inner = getattr(model, "model", model)
    layer_list = list(inner.encoder.layers.values())
    print(f"  Discovered {len(layer_list)} UB encoder layers (layer[0] attrs: {[k for k, _ in layer_list[0].named_children()]})", flush=True)
    blk11 = layer_list[10]
    attn_mod = getattr(blk11, "attn", getattr(blk11, "self_attn", getattr(blk11, "attention", blk11)))

    # Extract intact features
    def _extract_mode(reg_mode: str = "intact", reg_means: dict[int, torch.Tensor] | None = None) -> tuple[np.ndarray, dict[int, torch.Tensor]]:
        hooks = []
        sums: dict[int, torch.Tensor] = {}
        cnts: dict[int, int] = {}
        def _mk_cap(li: int):
            def _hk(_m, _i, o):
                t = o[0] if isinstance(o, tuple) else o
                # Last 4 tokens in UB sequence are the 4 register tokens (verify seq len 64 = 60+4)
                if t.ndim == 3 and t.shape[1] == 64:
                    reg = t[:, -4:, :].detach().float().sum(dim=0)
                    sums[li] = sums[li] + reg if li in sums else reg
                    cnts[li] = cnts.get(li, 0) + t.shape[0]
            return _hk
        def _mk_patch(li: int):
            def _hk(_m, _i, o):
                t = o[0] if isinstance(o, tuple) else o
                if t.ndim == 3 and t.shape[1] == 64:
                    tn = t.clone()
                    if reg_mode == "zero":
                        tn[:, -4:, :] = 0.0
                    elif reg_mode == "mean" and reg_means is not None and li in reg_means:
                        tn[:, -4:, :] = reg_means[li].to(t.dtype).to(t.device).unsqueeze(0)
                    return (tn,) + o[1:] if isinstance(o, tuple) else tn
                return o
            return _hk

        if reg_mode == "capture":
            for li, blk in enumerate(layer_list):
                hooks.append(blk.register_forward_hook(_mk_cap(li)))
        elif reg_mode in ("mean", "zero"):
            for li, blk in enumerate(layer_list):
                hooks.append(blk.register_forward_hook(_mk_patch(li)))

        chunks = []
        with torch.no_grad():
            for i in range(0, len(X_all), 32):
                xb = torch.from_numpy(X_all[i : i + 32]).to(device)
                pb = torch.from_numpy(p_all[i : i + 32]).to(device)
                chunks.append(model(x=xb, channel_positions=pb).reshape(xb.shape[0], -1).float().cpu().numpy())
        for hk in hooks:
            hk.remove()
        means_out = {li: (sums[li] / float(cnts[li])).cpu() for li in sums} if reg_mode == "capture" else {}
        return np.concatenate(chunks, 0), means_out

    print("\n[1/2] S9 Full N=40 4-register-sink ablation (intact vs mean-clamped vs zero-ablated)...", flush=True)
    F_intact, reg_means = _extract_mode("capture")
    n_reg_captured = len(reg_means)
    print(f"  Captured register means at {n_reg_captured}/12 layers (shape={tuple(reg_means[0].shape) if reg_means else None})", flush=True)
    a_int, s_int, r_int = _eval_p3_and_veog(F_intact, y_all, v_ptp, s_all, device)
    print(f"  [S9 Intact]       P3={a_int:.4f} ± {s_int:.4f} | VEOG R2={r_int:.4f}", flush=True)
    if n_reg_captured > 0:
        F_mean, _ = _extract_mode("mean", reg_means)
        a_mn, s_mn, r_mn = _eval_p3_and_veog(F_mean, y_all, v_ptp, s_all, device)
        print(f"  [S9 Mean-clamped] P3={a_mn:.4f} ± {s_mn:.4f} | VEOG R2={r_mn:.4f}", flush=True)
        F_zero, _ = _extract_mode("zero")
        a_zr, s_zr, r_zr = _eval_p3_and_veog(F_zero, y_all, v_ptp, s_all, device)
        print(f"  [S9 Zero-ablated] P3={a_zr:.4f} ± {s_zr:.4f} | VEOG R2={r_zr:.4f}", flush=True)
        out["s9_n40_register_sink"] = {
            "n_layers_hooked": n_reg_captured,
            "intact": {"p3_mean": a_int, "p3_sem": s_int, "veog_r2": r_int},
            "mean_clamped": {"p3_mean": a_mn, "p3_sem": s_mn, "veog_r2": r_mn, "dp3": float(a_mn - a_int), "dr2": float(r_mn - r_int)},
            "zero_ablated": {"p3_mean": a_zr, "p3_sem": s_zr, "veog_r2": r_zr, "dp3": float(a_zr - a_int), "dr2": float(r_zr - r_int)},
        }
    else:
        out["s9_n40_register_sink"] = {"n_layers_hooked": 0, "note": "seq len != 64 inside block hook"}

    # 2. S3 Latency-matched vs random VEOG swap at Block 11 attention (N=40)
    print(f"\n[2/2] S3 Latency-matched VEOG swap at Block 11 ({type(attn_mod).__name__}, N=40)...", flush=True)
    fp_idx = [recs_p3[0].ch_names.index(c) for c in ("Fp1", "Fp2") if c in recs_p3[0].ch_names]
    fp_env = np.mean(np.abs(X_all[:, fp_idx, :]), axis=1)
    pk_lat_ms = np.argmax(fp_env, axis=1) * 5.0
    v_z = (v_ptp - v_ptp.mean()) / (v_ptp.std() + 1e-12)
    F_m = F_intact.reshape(len(y_all), -1, 768).mean(axis=1)
    w_v = Ridge(alpha=5000.0).fit(F_m, v_z).coef_.astype(np.float32)
    w_v_t = torch.from_numpy(w_v).to(device)
    rng = np.random.default_rng(7)
    rand_effs, lat_effs, lat_diffs_rand, lat_diffs_match = [], [], [], []

    def _run_swap(xc: torch.Tensor, pb: torch.Tensor, xh: torch.Tensor) -> tuple[float, float, float]:
        st = {}
        def h_cap(_m, _i, o):
            st["t"] = (o[0] if isinstance(o, tuple) else o).detach().clone()
        def h_rep(_m, _i, o):
            return (st["t"],) + o[1:] if isinstance(o, tuple) else st["t"]
        with torch.no_grad():
            h1 = attn_mod.register_forward_hook(h_cap)
            oc = model(x=xh, channel_positions=pb).reshape(xh.shape[0], -1, 768).mean(dim=1)
            h1.remove()
            ov_c = model(x=xc, channel_positions=pb).reshape(xc.shape[0], -1, 768).mean(dim=1)
            h2 = attn_mod.register_forward_hook(h_rep)
            ov_p = model(x=xc, channel_positions=pb).reshape(xc.shape[0], -1, 768).mean(dim=1)
            h2.remove()
            return float((ov_c @ w_v_t).mean().item()), float((oc @ w_v_t).mean().item()), float((ov_p @ w_v_t).mean().item())

    for sb in sorted(np.unique(s_all)):
        idx_s = np.where(s_all == sb)[0]
        vs = v_ptp[idx_s]
        lo = idx_s[vs <= np.percentile(vs, 25)]
        hi = idx_s[vs >= np.percentile(vs, 75)]
        if len(lo) < 5 or len(hi) < 5:
            continue
        k = min(10, len(lo), len(hi))
        hi_pick = hi[:k]
        lo_rand = rng.choice(lo, size=k, replace=False)
        pool = list(lo)
        lo_match = []
        for hi_i in hi_pick:
            bj = min(pool, key=lambda lj: abs(pk_lat_ms[hi_i] - pk_lat_ms[lj]))
            lo_match.append(bj)
            pool.remove(bj)
        lo_match = np.asarray(lo_match)
        lat_diffs_rand.append(float(np.mean(np.abs(pk_lat_ms[hi_pick] - pk_lat_ms[lo_rand]))))
        lat_diffs_match.append(float(np.mean(np.abs(pk_lat_ms[hi_pick] - pk_lat_ms[lo_match]))))
        sc_r, sh_r, sp_r = _run_swap(torch.from_numpy(X_all[lo_rand]).to(device), torch.from_numpy(p_all[lo_rand]).to(device), torch.from_numpy(X_all[hi_pick]).to(device))
        sc_l, sh_l, sp_l = _run_swap(torch.from_numpy(X_all[lo_match]).to(device), torch.from_numpy(p_all[lo_match]).to(device), torch.from_numpy(X_all[hi_pick]).to(device))
        if abs(sh_r - sc_r) > 1e-4 and abs(sh_l - sc_l) > 1e-4:
            rand_effs.append(100.0 * (sp_r - sc_r) / (sh_r - sc_r))
            lat_effs.append(100.0 * (sp_l - sc_l) / (sh_l - sc_l))

    t_sw, p_sw = stats.ttest_rel(lat_effs, rand_effs)
    out["s3_latency_matched_veog_swap_b11_n40"] = {
        "n_subjects": len(rand_effs),
        "mean_abs_latency_gap_rand_ms": float(np.mean(lat_diffs_rand)),
        "mean_abs_latency_gap_matched_ms": float(np.mean(lat_diffs_match)),
        "random_swap_b11_pct_mean": float(np.mean(rand_effs)),
        "random_swap_b11_pct_sem": float(np.std(rand_effs, ddof=1) / np.sqrt(len(rand_effs))),
        "latency_matched_b11_pct_mean": float(np.mean(lat_effs)),
        "latency_matched_b11_pct_sem": float(np.std(lat_effs, ddof=1) / np.sqrt(len(lat_effs))),
        "paired_t": float(t_sw),
        "paired_p": float(p_sw),
    }
    print(f"  [S3 B11] rand_gap={np.mean(lat_diffs_rand):.0f}ms ({np.mean(rand_effs):.1f}%) vs matched_gap={np.mean(lat_diffs_match):.0f}ms ({np.mean(lat_effs):.1f}%, p={p_sw:.4g})", flush=True)

    del model, recs_p3; _free_mem()
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
