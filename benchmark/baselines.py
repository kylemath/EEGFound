"""Human ERP analysis baselines, classical BCI decoders, EEGNet, and zero-leakage linear probes."""

from __future__ import annotations

import time
import warnings
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from braindecode.models import EEGNet
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.eeg_data import ERP_CORE_CANONICAL, SubjectRecording

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _torch_exact_l2_logreg_fit(
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    sw_t: torch.Tensor,
    c: float,
    w_init: torch.Tensor | None = None,
    b_init: torch.Tensor | None = None,
    max_iter: int = 80,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve exact convex primal L2-regularized logistic regression via L-BFGS.

    Matches scikit-learn's objective:
        (1 / N) * sum_i sw_i * BCEWithLogits(X_i @ w + b, y_i) + (1 / (2 * N * C)) * ||w||_2^2
    where sum_i sw_i == N for class_weight='balanced'.
    """
    n_tr, d = X_tr_t.shape
    device = X_tr_t.device
    dtype = X_tr_t.dtype
    w = (w_init.detach().clone() if w_init is not None else torch.zeros(d, device=device, dtype=dtype)).requires_grad_(True)
    b = (b_init.detach().clone() if b_init is not None else torch.zeros(1, device=device, dtype=dtype)).requires_grad_(True)
    inv_2nc = 1.0 / (2.0 * float(n_tr) * float(c))

    opt = torch.optim.LBFGS(
        [w, b],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = X_tr_t.matmul(w) + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_tr_t, reduction="none")
        loss = (sw_t * bce).mean() + inv_2nc * torch.dot(w, w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def _exact_l2_logreg_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    cs: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    inner_cv: int = 3,
    seed: int = 42,
    groups: np.ndarray | None = None,
    return_scores: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact L2-regularized Logistic Regression with fold-internal C tuning.

    Uses exact orthonormal basis projection (Representer Theorem) when D > N_tr <= 4000,
    and warm-started exact primal L-BFGS (PyTorch GPU/CPU) when D > N_tr > 4000—zero
    PCA truncation. Uses subject-grouped GroupKFold for inner CV when groups are provided.
    """
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
    X_te_s = np.nan_to_num(scaler.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)

    n_tr, d = X_tr_s.shape
    use_torch_primal = (d > n_tr and n_tr > 4000) or (torch.cuda.is_available() and n_tr > 1200 and d >= 1024)

    # Build inner CV splits (strictly subject-grouped when groups are supplied)
    min_class = int(np.bincount(y_tr).min())
    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    if groups is not None and len(np.unique(groups)) >= 2:
        n_splits = min(inner_cv, len(np.unique(groups)))
        if n_splits >= 2:
            gkf = GroupKFold(n_splits=n_splits)
            inner_splits = list(gkf.split(X_tr_s, y_tr, groups=groups))
    else:
        n_splits = min(inner_cv, min_class)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            inner_splits = list(skf.split(X_tr_s, y_tr))

    if use_torch_primal:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32 if device.type == "cuda" else torch.float64

        def _make_sw(yv: np.ndarray) -> torch.Tensor:
            cnt = np.bincount(yv, minlength=2).astype(np.float64)
            w_cls = len(yv) / (2.0 * np.maximum(cnt, 1.0))
            return torch.tensor(w_cls[yv], device=device, dtype=dtype)

        Xtr_all_t = torch.as_tensor(X_tr_s, device=device, dtype=dtype)
        ytr_all_t = torch.as_tensor(y_tr, device=device, dtype=dtype)
        Xte_all_t = torch.as_tensor(X_te_s, device=device, dtype=dtype)

        best_c = cs[0]
        if inner_splits:
            best_auc = -1.0
            # Keep per-split warm starts across the regularization path (smallest C -> largest C)
            warm_states: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [(None, None) for _ in inner_splits]
            for c in sorted(cs):
                val_scores = np.zeros(len(y_tr), dtype=np.float64)
                for s_idx, (itr, iva) in enumerate(inner_splits):
                    w_prev, b_prev = warm_states[s_idx]
                    w_s, b_s = _torch_exact_l2_logreg_fit(
                        Xtr_all_t[itr], ytr_all_t[itr], _make_sw(y_tr[itr]), c=c, w_init=w_prev, b_init=b_prev
                    )
                    warm_states[s_idx] = (w_s, b_s)
                    with torch.no_grad():
                        val_scores[iva] = (Xtr_all_t[iva].matmul(w_s) + b_s).detach().cpu().numpy()
                auc = roc_auc_score(y_tr, val_scores)
                if auc > best_auc:
                    best_auc = auc
                    best_c = c
        else:
            best_c = 0.1

        w_fin, b_fin = _torch_exact_l2_logreg_fit(
            Xtr_all_t, ytr_all_t, _make_sw(y_tr), c=best_c, max_iter=120
        )
        with torch.no_grad():
            scores = (Xte_all_t.matmul(w_fin) + b_fin).detach().cpu().numpy().astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))
        preds = (scores >= 0.0).astype(int)
        del Xtr_all_t, ytr_all_t, Xte_all_t, w_fin, b_fin
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if return_scores:
            return probs, preds, scores
        return probs, preds

    if d > n_tr:
        # Exact thin SVD basis of training fold (zero loss for L2 penalty)
        # X_tr_s = U S Vt => Z_tr = U S, Z_te = X_te_s @ Vt.T
        U, S, Vt = np.linalg.svd(X_tr_s, full_matrices=False)
        keep = S > 1e-8 * (S[0] if len(S) > 0 else 1.0)
        Z_tr = U[:, keep] * S[keep]
        Z_te = X_te_s @ Vt[keep].T
    else:
        Z_tr, Z_te = X_tr_s, X_te_s

    if not inner_splits:
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(Z_tr, y_tr)
        scores = clf.decision_function(Z_te).astype(np.float64)
        probs = clf.predict_proba(Z_te)[:, 1]
        preds = (probs >= 0.5).astype(int)
        if return_scores:
            return probs, preds, scores
        return probs, preds

    best_c = cs[0]
    best_auc = -1.0
    for c in cs:
        val_scores = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in inner_splits:
            m = LogisticRegression(C=c, class_weight="balanced", max_iter=500, random_state=seed)
            m.fit(Z_tr[itr], y_tr[itr])
            val_scores[iva] = m.decision_function(Z_tr[iva])
        auc = roc_auc_score(y_tr, val_scores)
        if auc > best_auc:
            best_auc = auc
            best_c = c

    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(Z_tr, y_tr)
    scores = clf.decision_function(Z_te).astype(np.float64)
    probs = clf.predict_proba(Z_te)[:, 1]
    preds = (probs >= 0.5).astype(int)
    if return_scores:
        return probs, preds, scores
    return probs, preds


def _shrinkage_lda_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    return_scores: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shrinkage LDA (Ledoit-Wolf shrinkage='auto') — gold-standard ERP MVPA decoder."""
    scaler = StandardScaler()
    X_tr_s = np.nan_to_num(scaler.fit_transform(X_tr), nan=0.0, posinf=0.0, neginf=0.0)
    X_te_s = np.nan_to_num(scaler.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
    # Equal class priors handle class imbalance (e.g., 20/80 P3 oddball) cleanly
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5])
    lda.fit(X_tr_s, y_tr)
    scores = lda.decision_function(X_te_s).astype(np.float64)
    probs = lda.predict_proba(X_te_s)[:, 1]
    preds = (probs >= 0.5).astype(int)
    if return_scores:
        return probs, preds, scores
    return probs, preds


def evaluate_feature_matrix(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    classifier: str = "logreg",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage cross-subject (GroupKFold) or within-subject (StratifiedKFold) evaluation."""
    t0 = time.perf_counter()
    unique_subs = np.unique(subject_ids)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_scores = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)

    def fit_pred(
        X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, tr_groups: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if classifier == "lda":
            return _shrinkage_lda_fit_predict(X_tr, y_tr, X_te, return_scores=True)
        return _exact_l2_logreg_fit_predict(X_tr, y_tr, X_te, seed=seed, groups=tr_groups, return_scores=True)

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for tr_idx, te_idx in gkf.split(X, y, groups=subject_ids):
            probs, preds, scores = fit_pred(X[tr_idx], y[tr_idx], X[te_idx], tr_groups=subject_ids[tr_idx])
            all_probs[te_idx] = probs
            all_scores[te_idx] = scores
            all_preds[te_idx] = preds
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_scores[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    elif mode == "within_subject":
        for sub in unique_subs:
            m = subject_ids == sub
            Xs, ys = X[m], y[m]
            min_c = int(np.bincount(ys).min())
            k = min(n_splits, min_c)
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            probs_s = np.zeros(len(ys), dtype=np.float64)
            scores_s = np.zeros(len(ys), dtype=np.float64)
            preds_s = np.zeros(len(ys), dtype=np.int64)
            for tr_i, te_i in skf.split(Xs, ys):
                p, pr, sc = fit_pred(Xs[tr_i], ys[tr_i], Xs[te_i], tr_groups=None)
                probs_s[te_i] = p
                scores_s[te_i] = sc
                preds_s[te_i] = pr
            all_probs[m] = probs_s
            all_scores[m] = scores_s
            all_preds[m] = preds_s
            per_sub_auc[str(sub)] = float(roc_auc_score(ys, scores_s))
            per_sub_bacc[str(sub)] = float(balanced_accuracy_score(ys, preds_s))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    aucs = list(per_sub_auc.values())
    baccs = list(per_sub_bacc.values())
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auroc_pooled": float(roc_auc_score(y, all_scores)),
        "bacc_mean": float(np.mean(baccs)),
        "bacc_std": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "all_probs": all_probs,
        "all_scores": all_scores,
        "elapsed_s": time.perf_counter() - t0,
        "feature_dim": int(X.shape[1]),
    }


def extract_erpcore_human_epochs(
    recordings: list[SubjectRecording],
    task: str,
    target_sfreq: float = 200.0,
) -> dict[str, Any]:
    """Canonical Kappenman et al. (2021) human ERP preprocessing & feature extraction."""
    cfg = ERP_CORE_CANONICAL[task]
    t0 = time.perf_counter()

    all_epochs_200 = []
    all_epochs_50 = []
    all_scalar = []
    all_roi = []
    all_y = []
    all_subs = []
    all_blinks = []
    all_nb_test = []
    all_ub_seen = []
    times_200 = None
    times_50 = None
    ch_names = recordings[0].ch_names

    for rec in recordings:
        raw = rec.raw_eeg.copy()
        # 1. Canonical re-referencing (Kappenman et al., 2021)
        if cfg["ref"] == "average":
            raw.set_eeg_reference("average", projection=False, verbose=False)
        else:
            ref_chs = [c for c in cfg["ref"] if c in raw.ch_names]
            raw.set_eeg_reference(ref_chs, projection=False, verbose=False)

        # 2. Canonical ERP bandpass (0.1 - 30 Hz zero-phase FIR)
        raw.filter(0.1, 30.0, fir_design="firwin", verbose=False)
        raw.resample(target_sfreq, verbose=False)

        sfreq = raw.info["sfreq"]
        data = raw.get_data() * 1e6  # microvolts
        n_ch, n_samp = data.shape

        n_pre = int(round(-cfg["tmin"] * sfreq))
        n_post = int(round(cfg["tmax"] * sfreq))
        n_win = n_pre + n_post
        t_vec = (np.arange(n_win) - n_pre) / sfreq
        times_200 = t_vec

        # Baseline slice indices
        b0, b1 = cfg["baseline"]
        b_mask = (t_vec >= b0) & (t_vec <= b1)

        ep_list = []
        valid_mask = []
        for t_ev in rec.event_times_s:
            center = int(round(t_ev * sfreq))
            s0 = center - n_pre
            s1 = center + n_post
            if s0 >= 0 and s1 <= n_samp:
                seg = data[:, s0:s1].copy()
                seg -= seg[:, b_mask].mean(axis=1, keepdims=True)
                ep_list.append(seg)
                valid_mask.append(True)
            else:
                valid_mask.append(False)

        ep = np.stack(ep_list, axis=0).astype(np.float32)  # (N, C, T)
        vm = np.asarray(valid_mask, dtype=bool)
        y_sub = rec.labels[vm]
        blinks_sub = rec.blink_flags[vm] if rec.blink_flags is not None else np.zeros(len(y_sub), dtype=bool)

        # Downsample 200 -> 50 Hz (factor 4) via 4-sample block averaging for clean MVPA
        n_blocks = ep.shape[-1] // 4
        ep50 = ep[:, :, : n_blocks * 4].reshape(ep.shape[0], ep.shape[1], n_blocks, 4).mean(axis=-1)
        times_50 = t_vec[: n_blocks * 4].reshape(n_blocks, 4).mean(axis=-1)

        # H1: Canonical single-component 1-number human ERP summary!
        sw0, sw1 = cfg["scalar_win"]
        sw_mask = (t_vec >= sw0) & (t_vec <= sw1)
        sc_ch = cfg["scalar_ch"]
        if "-" in sc_ch:
            ch_a, ch_b = sc_ch.split("-", 1)
            i_a = rec.ch_names.index(ch_a)
            i_b = rec.ch_names.index(ch_b)
            scalar_feat = (ep[:, i_a, :][:, sw_mask] - ep[:, i_b, :][:, sw_mask]).mean(axis=1, keepdims=True)
        else:
            i_ch = rec.ch_names.index(sc_ch)
            scalar_feat = ep[:, i_ch, :][:, sw_mask].mean(axis=1, keepdims=True)

        # H2: Canonical Human ERP ROI features (canonical electrodes x canonical latency bins)
        roi_idx = [rec.ch_names.index(c) for c in cfg["roi_chs"] if c in rec.ch_names]
        roi_feats = []
        for w0, w1 in cfg["roi_wins"]:
            wm = (t_vec >= w0) & (t_vec <= w1)
            roi_feats.append(ep[:, roi_idx, :][:, :, wm].mean(axis=-1))
        roi_mat = np.concatenate(roi_feats, axis=1)

        all_epochs_200.append(ep)
        all_epochs_50.append(ep50)
        all_scalar.append(scalar_feat)
        all_roi.append(roi_mat)
        all_y.append(y_sub)
        all_subs.append(np.full(len(y_sub), rec.subject_id, dtype=object))
        all_blinks.append(blinks_sub)
        all_nb_test.append(np.full(len(y_sub), bool(rec.meta.get("is_neuralbench_test", False))))
        all_ub_seen.append(np.full(len(y_sub), bool(rec.meta.get("seen_in_ub_pretrain", False))))

    return {
        "epochs_200": np.concatenate(all_epochs_200, axis=0),
        "epochs_50": np.concatenate(all_epochs_50, axis=0),
        "scalar": np.concatenate(all_scalar, axis=0),
        "roi": np.concatenate(all_roi, axis=0),
        "y": np.concatenate(all_y, axis=0),
        "subject_ids": np.concatenate(all_subs, axis=0),
        "blink_flags": np.concatenate(all_blinks, axis=0),
        "is_nb_test": np.concatenate(all_nb_test, axis=0),
        "is_ub_seen": np.concatenate(all_ub_seen, axis=0),
        "times_200": times_200,
        "times_50": times_50,
        "ch_names": ch_names,
        "preprocess_s": time.perf_counter() - t0,
    }


def evaluate_xdawn_riemannian(
    epochs: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    nfilter: int = 4,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Gold-standard classical ERP BCI pipeline: xDAWN + Riemannian Tangent Space + LogReg."""
    t0 = time.perf_counter()
    unique_subs = np.unique(subject_ids)
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}

    X64 = epochs.astype(np.float64)

    def fit_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xd = XdawnCovariances(nfilter=nfilter, estimator="oas", xdawn_estimator="oas")
        ts = TangentSpace(metric="riemann")
        Z_tr = ts.fit_transform(xd.fit_transform(X_tr, y_tr))
        Z_te = ts.transform(xd.transform(X_te))
        return _exact_l2_logreg_fit_predict(Z_tr, y_tr, Z_te, seed=seed)

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for tr_i, te_i in gkf.split(X64, y, groups=subject_ids):
            p, pr = fit_pred(X64[tr_i], y[tr_i], X64[te_i])
            all_probs[te_i] = p
            all_preds[te_i] = pr
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_probs[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    else:
        for sub in unique_subs:
            m = subject_ids == sub
            Xs, ys = X64[m], y[m]
            k = min(n_splits, int(np.bincount(ys).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ps = np.zeros(len(ys), dtype=np.float64)
            prs = np.zeros(len(ys), dtype=np.int64)
            for tr_i, te_i in skf.split(Xs, ys):
                p, pr = fit_pred(Xs[tr_i], ys[tr_i], Xs[te_i])
                ps[te_i] = p
                prs[te_i] = pr
            all_probs[m] = ps
            all_preds[m] = prs
            per_sub_auc[str(sub)] = float(roc_auc_score(ys, ps))
            per_sub_bacc[str(sub)] = float(balanced_accuracy_score(ys, prs))

    aucs = list(per_sub_auc.values())
    baccs = list(per_sub_bacc.values())
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auroc_pooled": float(roc_auc_score(y, all_probs)),
        "bacc_mean": float(np.mean(baccs)),
        "bacc_std": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "all_probs": all_probs,
        "elapsed_s": time.perf_counter() - t0,
    }


def evaluate_cov_riemannian(
    epochs: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Gold-standard oscillatory BCI pipeline: OAS Covariance + Riemannian Tangent Space + LogReg."""
    t0 = time.perf_counter()
    unique_subs = np.unique(subject_ids)
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}

    # Precompute trial covariances (depends only on each single trial — zero leakage!)
    covs = Covariances(estimator="oas").transform(epochs.astype(np.float64))

    def fit_pred(C_tr: np.ndarray, y_tr: np.ndarray, C_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ts = TangentSpace(metric="riemann")
        Z_tr = ts.fit_transform(C_tr)
        Z_te = ts.transform(C_te)
        return _exact_l2_logreg_fit_predict(Z_tr, y_tr, Z_te, seed=seed)

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for tr_i, te_i in gkf.split(covs, y, groups=subject_ids):
            p, pr = fit_pred(covs[tr_i], y[tr_i], covs[te_i])
            all_probs[te_i] = p
            all_preds[te_i] = pr
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_probs[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    else:
        for sub in unique_subs:
            m = subject_ids == sub
            Cs, ys = covs[m], y[m]
            k = min(n_splits, int(np.bincount(ys).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ps = np.zeros(len(ys), dtype=np.float64)
            prs = np.zeros(len(ys), dtype=np.int64)
            for tr_i, te_i in skf.split(Cs, ys):
                p, pr = fit_pred(Cs[tr_i], ys[tr_i], Cs[te_i])
                ps[te_i] = p
                prs[te_i] = pr
            all_probs[m] = ps
            all_preds[m] = prs
            per_sub_auc[str(sub)] = float(roc_auc_score(ys, ps))
            per_sub_bacc[str(sub)] = float(balanced_accuracy_score(ys, prs))

    aucs = list(per_sub_auc.values())
    baccs = list(per_sub_bacc.values())
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auroc_pooled": float(roc_auc_score(y, all_probs)),
        "bacc_mean": float(np.mean(baccs)),
        "bacc_std": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "all_probs": all_probs,
        "elapsed_s": time.perf_counter() - t0,
    }


def evaluate_csp_lda(
    epochs: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_components: int = 6,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Classical Motor Imagery baseline: MNE Common Spatial Patterns + Shrinkage LDA."""
    t0 = time.perf_counter()
    unique_subs = np.unique(subject_ids)
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}

    X64 = epochs.astype(np.float64)

    def fit_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        csp = mne.decoding.CSP(n_components=n_components, reg="oas", log=True, norm_trace=False)
        Z_tr = csp.fit_transform(X_tr, y_tr)
        Z_te = csp.transform(X_te)
        return _shrinkage_lda_fit_predict(Z_tr, y_tr, Z_te)

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for tr_i, te_i in gkf.split(X64, y, groups=subject_ids):
            p, pr = fit_pred(X64[tr_i], y[tr_i], X64[te_i])
            all_probs[te_i] = p
            all_preds[te_i] = pr
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_probs[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    else:
        for sub in unique_subs:
            m = subject_ids == sub
            Xs, ys = X64[m], y[m]
            k = min(n_splits, int(np.bincount(ys).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ps = np.zeros(len(ys), dtype=np.float64)
            prs = np.zeros(len(ys), dtype=np.int64)
            for tr_i, te_i in skf.split(Xs, ys):
                p, pr = fit_pred(Xs[tr_i], ys[tr_i], Xs[te_i])
                ps[te_i] = p
                prs[te_i] = pr
            all_probs[m] = ps
            all_preds[m] = prs
            per_sub_auc[str(sub)] = float(roc_auc_score(ys, ps))
            per_sub_bacc[str(sub)] = float(balanced_accuracy_score(ys, prs))

    aucs = list(per_sub_auc.values())
    baccs = list(per_sub_bacc.values())
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auroc_pooled": float(roc_auc_score(y, all_probs)),
        "bacc_mean": float(np.mean(baccs)),
        "bacc_std": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "all_probs": all_probs,
        "elapsed_s": time.perf_counter() - t0,
    }


def _train_eegnet_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    max_epochs: int = 25,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Train a compact EEGNet (~2.5k params) from scratch with internal val early stopping.

    Uses subject-grouped validation split when `groups` are provided (cross-subject mode).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    # Channel-wise z-score fit strictly on training fold
    mu = X_tr.mean(axis=(0, 2), keepdims=True)
    sd = X_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr_n = ((X_tr - mu) / sd).astype(np.float32)
    X_te_n = ((X_te - mu) / sd).astype(np.float32)

    # Internal validation split for early stopping (subject-grouped in cross-subject mode)
    if groups is not None and len(np.unique(groups)) >= 3:
        tr_subs = np.unique(groups)
        n_val = max(2, len(tr_subs) // 6)
        start = (seed * n_val) % len(tr_subs)
        val_subs = [tr_subs[(start + k) % len(tr_subs)] for k in range(n_val)]
        vm = np.isin(groups, val_subs)
        itr = np.where(~vm)[0]
        iva = np.where(vm)[0]
    else:
        skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=seed)
        itr, iva = next(skf.split(X_tr_n, y_tr))

    n_ch, n_t = X_tr_n.shape[1], X_tr_n.shape[2]
    model = EEGNet(
        n_chans=n_ch,
        n_outputs=2,
        n_times=n_t,
        F1=8,
        D=2,
        F2=16,
        kernel_length=min(64, n_t // 2),
        drop_prob=0.35,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    counts = np.bincount(y_tr[itr], minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    Xtr_t = torch.from_numpy(X_tr_n[itr]).to(device)
    ytr_t = torch.from_numpy(y_tr[itr]).long().to(device)
    Xva_t = torch.from_numpy(X_tr_n[iva]).to(device)
    yva_np = y_tr[iva]

    best_auc = -1.0
    best_state = None
    n_train = len(itr)

    for ep_i in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits = model(Xtr_t[idx])
            loss = criterion(logits, ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        if (ep_i + 1) % 2 == 0 or ep_i == max_epochs - 1:
            model.eval()
            with torch.no_grad():
                va_probs = torch.softmax(model(Xva_t), dim=-1)[:, 1].cpu().numpy()
            auc = roc_auc_score(yva_np, va_probs) if len(np.unique(yva_np)) == 2 else 0.5
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    Xte_t = torch.from_numpy(X_te_n).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(Xte_t), dim=-1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    return probs, preds, n_params


def evaluate_eegnet(
    epochs: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_splits: int = 5,
    max_epochs: int = 35,
    seed: int = 42,
) -> dict[str, Any]:
    """Compact supervised CNN baseline (EEGNet, ~2.5k params) trained from scratch."""
    t0 = time.perf_counter()
    unique_subs = np.unique(subject_ids)
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}
    n_params = 0

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for fold, (tr_i, te_i) in enumerate(gkf.split(epochs, y, groups=subject_ids)):
            p, pr, n_params = _train_eegnet_fold(
                epochs[tr_i],
                y[tr_i],
                epochs[te_i],
                max_epochs=max_epochs,
                seed=seed + fold,
                groups=subject_ids[tr_i],
            )
            all_probs[te_i] = p
            all_preds[te_i] = pr
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_probs[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    else:
        for sub in unique_subs:
            m = subject_ids == sub
            Xs, ys = epochs[m], y[m]
            k = min(n_splits, int(np.bincount(ys).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ps = np.zeros(len(ys), dtype=np.float64)
            prs = np.zeros(len(ys), dtype=np.int64)
            for fold, (tr_i, te_i) in enumerate(skf.split(Xs, ys)):
                p, pr, n_params = _train_eegnet_fold(
                    Xs[tr_i], ys[tr_i], Xs[te_i], max_epochs=max_epochs, seed=seed + fold
                )
                ps[te_i] = p
                prs[te_i] = pr
            all_probs[m] = ps
            all_preds[m] = prs
            per_sub_auc[str(sub)] = float(roc_auc_score(ys, ps))
            per_sub_bacc[str(sub)] = float(balanced_accuracy_score(ys, prs))

    aucs = list(per_sub_auc.values())
    baccs = list(per_sub_bacc.values())
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "auroc_pooled": float(roc_auc_score(y, all_probs)),
        "bacc_mean": float(np.mean(baccs)),
        "bacc_std": float(np.std(baccs, ddof=1)) if len(baccs) > 1 else 0.0,
        "per_subject_auroc": per_sub_auc,
        "per_subject_bacc": per_sub_bacc,
        "all_probs": all_probs,
        "n_params": n_params,
        "elapsed_s": time.perf_counter() - t0,
    }


def extract_bandpower_features(
    epochs: np.ndarray,
    sfreq: float,
    bands: tuple[tuple[float, float], ...] = ((1, 4), (4, 8), (8, 12), (12, 20), (20, 30), (30, 45)),
) -> np.ndarray:
    """Log Welch band-power per channel x canonical frequency band."""
    n_t = epochs.shape[-1]
    freqs, psd = welch(epochs, fs=sfreq, nperseg=min(n_t, int(sfreq * 2)), axis=-1)
    feats = []
    for f0, f1 in bands:
        mask = (freqs >= f0) & (freqs <= f1)
        bp = np.log10(psd[:, :, mask].mean(axis=-1) + 1e-12)
        feats.append(bp)
    return np.concatenate(feats, axis=1).astype(np.float32)


def compute_time_resolved_erp_mvpa(
    epochs_50: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Time-resolved Shrinkage LDA AUROC at every 20 ms timepoint (Bae & Luck / Grootswagers)."""
    n_times = epochs_50.shape[-1]
    aucs = np.zeros(n_times, dtype=np.float64)
    for t in range(n_times):
        res = evaluate_feature_matrix(
            epochs_50[:, :, t], y, subject_ids, mode=mode, classifier="lda", n_splits=n_splits, seed=seed
        )
        aucs[t] = res["auroc_mean"]
    return aucs
