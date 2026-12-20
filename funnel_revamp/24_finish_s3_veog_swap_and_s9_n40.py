"""Final Verified N=40 Controls (Reproducible On-Disk Script):
  1. H-M5.2 (S3): Strictly OUT-OF-FOLD latency-matched vs. random VEOG swap with same-class
     swap control (C1) across UB Blocks 3, 4, 9, 11, and 12 (N = 40)
  2. S9 (N=40 upgrade): UB 4-register-sink causal ablation on exact packed (1, B*64, 768) tensor
     (reg_slice = [60:64], verified cos = 1.000 to inner.register_tokens) across all 12 layers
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
    print(f"=== Script 24 (Fixed & OOF): S3 Multi-Block Latency-Matched VEOG Swap + S9 Packed Registers (device={device}) ===", flush=True)
    out: dict[str, Any] = {"device": str(device)}

    # 1. F-M3.1 Fold-1 split-inversion summary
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

    # Load railed-guarded P3 (N=40)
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

    # Verify packed (1, B*64, 768) register token slice directly against inner.register_tokens
    reg_ref = inner.register_tokens.detach().float().cpu()
    inp_buf: list[torch.Tensor] = []
    hk0 = layer_list[0].register_forward_pre_hook(lambda _m, inp: inp_buf.append(inp[0].detach().float().cpu()))
    with torch.no_grad():
        model(x=torch.from_numpy(X_all[:2]).to(device), channel_positions=torch.from_numpy(p_all[:2]).to(device))
    hk0.remove()
    x0 = inp_buf[0].reshape(2, 64, 768)[0]
    c_head = float(torch.nn.functional.cosine_similarity(x0[:4], reg_ref).mean())
    c_tail = float(torch.nn.functional.cosine_similarity(x0[-4:], reg_ref).mean())
    reg_slice = slice(0, 4) if c_head > c_tail else slice(60, 64)
    print(f"  Verified packed (1, B*64, 768): c_head={c_head:.3f}, c_tail={c_tail:.3f} -> reg_slice={reg_slice}", flush=True)

    # 1. S9 N=40 4-register-sink ablation (exact packed shape)
    def _extract_mode(reg_mode: str = "capture", reg_means: dict[int, torch.Tensor] | None = None) -> tuple[np.ndarray, dict[int, torch.Tensor]]:
        hooks, sums, cnts = [], {}, {}
        if reg_mode == "capture":
            for li, blk in enumerate(layer_list):
                def _mk(li: int = li):
                    def _hk(_m, _i, o):
                        t = o[0] if isinstance(o, tuple) else o
                        b = t.shape[1] // 64
                        r = t.reshape(b, 64, 768)[:, reg_slice, :].detach().float().sum(dim=0)
                        sums[li] = sums[li] + r if li in sums else r
                        cnts[li] = cnts.get(li, 0) + b
                    return _hk
                hooks.append(blk.register_forward_hook(_mk()))
        elif reg_mode in ("mean", "zero"):
            for li, blk in enumerate(layer_list):
                def _mk(li: int = li):
                    def _hk(_m, _i, o):
                        t = o[0] if isinstance(o, tuple) else o
                        b = t.shape[1] // 64
                        tn = t.reshape(b, 64, 768).clone()
                        tn[:, reg_slice, :] = 0.0 if reg_mode == "zero" else reg_means[li].to(t.dtype).to(t.device).unsqueeze(0)
                        tn = tn.reshape(t.shape)
                        return (tn,) + o[1:] if isinstance(o, tuple) else tn
                    return _hk
                hooks.append(blk.register_forward_hook(_mk()))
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
    a_int, s_int, r_int = _eval_p3_and_veog(F_intact, y_all, v_ptp, s_all, device)
    F_mean, _ = _extract_mode("mean", reg_means)
    a_mn, s_mn, r_mn = _eval_p3_and_veog(F_mean, y_all, v_ptp, s_all, device)
    F_zero, _ = _extract_mode("zero")
    a_zr, s_zr, r_zr = _eval_p3_and_veog(F_zero, y_all, v_ptp, s_all, device)
    out["s9_n40_register_sink"] = {
        "packed_shape": "(1, B*64, 768)", "n_reg": 4, "reg_slice": str(reg_slice),
        "c_head": c_head, "c_tail": c_tail,
        "intact": {"p3_mean": a_int, "p3_sem": s_int, "veog_r2": r_int},
        "mean_clamped": {"p3_mean": a_mn, "p3_sem": s_mn, "veog_r2": r_mn, "dp3": float(a_mn - a_int), "dr2": float(r_mn - r_int)},
        "zero_ablated": {"p3_mean": a_zr, "p3_sem": s_zr, "veog_r2": r_zr, "dp3": float(a_zr - a_int), "dr2": float(r_zr - r_int)},
    }
    print(f"  [S9] Intact={a_int:.4f}/{r_int:.4f} | Mean={a_mn:.4f}/{r_mn:.4f} | Zero={a_zr:.4f}/{r_zr:.4f}", flush=True)

    # 2. S3 STRICTLY OUT-OF-FOLD latency-matched vs random VEOG swap WITH same-class swap control (C1)
    # Tested across Blocks 3, 4, 9, 11, 12 (0-indexed: 2, 3, 8, 10, 11)
    print("\n[2/2] S3 Strictly OOF latency-matched VEOG swap + C1 same-class control (Blocks 3,4,9,11,12, N=40)...", flush=True)
    fp_idx = [recs_p3[0].ch_names.index(c) for c in ("Fp1", "Fp2") if c in recs_p3[0].ch_names]
    fp_env = np.mean(np.abs(X_all[:, fp_idx, :]), axis=1)
    pk_lat_ms = np.argmax(fp_env, axis=1) * 5.0
    F_m = F_intact.reshape(len(y_all), -1, 768).mean(axis=1)

    # Fit strictly OUT-OF-FOLD VEOG probe weights per subject's fold!
    gkf = GroupKFold(n_splits=5)
    sub_to_probe: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for tr, te in gkf.split(F_m, y_all, s_all):
        sc = StandardScaler().fit(F_m[tr])
        zt = (v_ptp[tr] - v_ptp[tr].mean()) / (v_ptp[tr].std() + 1e-12)
        wv = Ridge(alpha=5000.0).fit(sc.transform(F_m[tr]), zt).coef_.astype(np.float32)
        w_t = torch.from_numpy(wv).to(device)
        mu_t = torch.from_numpy(sc.mean_.astype(np.float32)).to(device)
        sd_t = torch.from_numpy(sc.scale_.astype(np.float32)).to(device)
        for sb in np.unique(s_all[te]):
            sub_to_probe[str(sb)] = (w_t, mu_t, sd_t)

    def _run_swap_oof(attn_mod, x_dst: torch.Tensor, pb: torch.Tensor, x_src: torch.Tensor, w_t, mu_t, sd_t) -> tuple[float, float, float]:
        st: dict[str, torch.Tensor] = {}
        def h_cap(_m, _i, o):
            st["t"] = (o[0] if isinstance(o, tuple) else o).detach().clone()
        def h_rep(_m, _i, o):
            return (st["t"],) + o[1:] if isinstance(o, tuple) else st["t"]
        with torch.no_grad():
            h1 = attn_mod.register_forward_hook(h_cap)
            osrc = model(x=x_src, channel_positions=pb).reshape(x_src.shape[0], -1, 768).mean(dim=1)
            h1.remove()
            odst = model(x=x_dst, channel_positions=pb).reshape(x_dst.shape[0], -1, 768).mean(dim=1)
            h2 = attn_mod.register_forward_hook(h_rep)
            opat = model(x=x_dst, channel_positions=pb).reshape(x_dst.shape[0], -1, 768).mean(dim=1)
            h2.remove()
            sc_s = float((((osrc - mu_t) / sd_t) @ w_t).mean().item())
            sc_d = float((((odst - mu_t) / sd_t) @ w_t).mean().item())
            sc_p = float((((opat - mu_t) / sd_t) @ w_t).mean().item())
            return sc_d, sc_s, sc_p

    s3_blocks: dict[str, Any] = {}
    for blk_num in (3, 4, 9, 11, 12):
        attn_mod = layer_list[blk_num - 1].attention
        rng = np.random.default_rng(7)
        # Denoising (hi->lo) AND Noising (lo->hi), each net of C1 same-class swap control (lo->lo / hi->hi)
        dn_rand, dn_match, ns_rand, ns_match = [], [], [], []
        gap_r, gap_m = [], []
        for sb in sorted(np.unique(s_all)):
            idx_s = np.where(s_all == sb)[0]
            vs = v_ptp[idx_s]
            lo = idx_s[vs <= np.percentile(vs, 25)]
            hi = idx_s[vs >= np.percentile(vs, 75)]
            if len(lo) < 8 or len(hi) < 8:
                continue
            k = min(8, len(lo) // 2, len(hi) // 2)
            hi_pick = hi[:k]
            hi_ctrl = hi[k : 2 * k]
            lo_rand = rng.choice(lo, size=k, replace=False)
            lo_ctrl = np.roll(lo_rand, 1)
            pool = list(lo)
            lo_match = []
            for hi_i in hi_pick:
                bj = min(pool, key=lambda lj: abs(pk_lat_ms[hi_i] - pk_lat_ms[lj]))
                lo_match.append(bj)
                pool.remove(bj)
            lo_match = np.asarray(lo_match)
            gap_r.append(float(np.mean(np.abs(pk_lat_ms[hi_pick] - pk_lat_ms[lo_rand]))))
            gap_m.append(float(np.mean(np.abs(pk_lat_ms[hi_pick] - pk_lat_ms[lo_match]))))
            w_t, mu_t, sd_t = sub_to_probe[str(sb)]
            pb = torch.from_numpy(p_all[hi_pick]).to(device)
            x_hi = torch.from_numpy(X_all[hi_pick]).to(device)
            x_hc = torch.from_numpy(X_all[hi_ctrl]).to(device)
            x_lr = torch.from_numpy(X_all[lo_rand]).to(device)
            x_lc = torch.from_numpy(X_all[lo_ctrl]).to(device)
            x_lm = torch.from_numpy(X_all[lo_match]).to(device)

            # Denoise: patch hi -> lo (net of same-class lo_ctrl -> lo_rand)
            sd_r, ss_r, sp_r = _run_swap_oof(attn_mod, x_lr, pb, x_hi, w_t, mu_t, sd_t)
            _, _, sp_rc = _run_swap_oof(attn_mod, x_lr, pb, x_lc, w_t, mu_t, sd_t)
            sd_m, ss_m, sp_m = _run_swap_oof(attn_mod, x_lm, pb, x_hi, w_t, mu_t, sd_t)
            _, _, sp_mc = _run_swap_oof(attn_mod, x_lm, pb, torch.from_numpy(X_all[np.roll(lo_match, 1)]).to(device), w_t, mu_t, sd_t)
            # Noise: patch lo -> hi (net of same-class hi_ctrl -> hi)
            ns_d_r, ns_s_r, ns_p_r = _run_swap_oof(attn_mod, x_hi, pb, x_lr, w_t, mu_t, sd_t)
            _, _, ns_p_c = _run_swap_oof(attn_mod, x_hi, pb, x_hc, w_t, mu_t, sd_t)
            ns_d_m, ns_s_m, ns_p_m = _run_swap_oof(attn_mod, x_hi, pb, x_lm, w_t, mu_t, sd_t)
            if abs(ss_r - sd_r) > 1e-3 and abs(ss_m - sd_m) > 1e-3:
                dn_rand.append(100.0 * ((sp_r - sd_r) - (sp_rc - sd_r)) / (ss_r - sd_r))
                dn_match.append(100.0 * ((sp_m - sd_m) - (sp_mc - sd_m)) / (ss_m - sd_m))
                ns_rand.append(100.0 * ((ns_p_r - ns_d_r) - (ns_p_c - ns_d_r)) / (ns_s_r - ns_d_r))
                ns_match.append(100.0 * ((ns_p_m - ns_d_m) - (ns_p_c - ns_d_m)) / (ns_s_m - ns_d_m))
        td, pd = stats.ttest_rel(dn_match, dn_rand)
        tn, pn = stats.ttest_rel(ns_match, ns_rand)
        s3_blocks[f"block_{blk_num}"] = {
            "n_subjects": len(dn_rand),
            "mean_gap_rand_ms": float(np.mean(gap_r)),
            "mean_gap_match_ms": float(np.mean(gap_m)),
            "denoise_net_rand_pct": float(np.mean(dn_rand)),
            "denoise_net_match_pct": float(np.mean(dn_match)),
            "denoise_match_vs_rand_p": float(pd),
            "noise_net_rand_pct": float(np.mean(ns_rand)),
            "noise_net_match_pct": float(np.mean(ns_match)),
            "noise_match_vs_rand_p": float(pn),
        }
        print(f"  [S3 OOF+C1 B{blk_num:2d}] Denoise rand={np.mean(dn_rand):+.1f}% vs match={np.mean(dn_match):+.1f}% (p={pd:.3g}) | "
              f"Noise rand={np.mean(ns_rand):+.1f}% vs match={np.mean(ns_match):+.1f}% (p={pn:.3g})", flush=True)
    out["s3_oof_c1_latency_matched_veog_swap_n40"] = s3_blocks

    del model, recs_p3; _free_mem()
    out["total_elapsed_s"] = float(time.perf_counter() - t0)
    OUT_JSON.write_text(json.dumps(out, indent=2, allow_nan=False))
    print(f"\nSaved {OUT_JSON} in {out['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
