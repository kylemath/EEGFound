"""Unified feature extraction, random-init controls, and attentive probing for EEG foundation models."""

from __future__ import annotations

import gc
import time
import warnings
from typing import Any

import mne
import numpy as np
import torch
import torch.nn as nn
from braindecode.models import CBraMod, LUNA, Labram, REVE
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from braindecode.models.reve import RevePositionBank
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from universal_brain import load_encoder

from benchmark.eeg_data import SubjectRecording

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Official per-model preprocessing recipes (from NeuralBench model YAMLs)
FM_SPECS: dict[str, dict[str, Any]] = {
    "ub_xtiny": {"family": "ub", "size": "xtiny", "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "robust", "clamp": 20.0},
    "ub_tiny": {"family": "ub", "size": "tiny", "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "robust", "clamp": 20.0},
    "ub_small": {"family": "ub", "size": "small", "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "robust", "clamp": 20.0},
    "ub_base": {"family": "ub", "size": "base", "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "robust", "clamp": 20.0},
    "ub_base_rand": {"family": "ub", "size": "base", "random_init": True, "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "robust", "clamp": 20.0},
    "reve_base": {"family": "reve", "repo": "brain-bzh/reve-base", "sfreq": 200.0, "l_freq": 0.5, "h_freq": 95.0, "notch": [50.0, 60.0], "scaler": "standard", "clamp": 15.0},
    "reve_large": {"family": "reve", "repo": "brain-bzh/reve-large", "sfreq": 200.0, "l_freq": 0.5, "h_freq": 95.0, "notch": [50.0, 60.0], "scaler": "standard", "clamp": 15.0},
    "reve_large_rand": {"family": "reve", "repo": "brain-bzh/reve-large", "random_init": True, "sfreq": 200.0, "l_freq": 0.5, "h_freq": 95.0, "notch": [50.0, 60.0], "scaler": "standard", "clamp": 15.0},
    "luna_base": {"family": "luna", "filename": "LUNA_base.safetensors", "kwargs": {"patch_size": 40, "embed_dim": 64, "num_heads": 2, "depth": 8, "num_queries": 4}, "sfreq": 256.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "window_zscore", "clamp": None},
    "luna_huge": {"family": "luna", "filename": "LUNA_huge.safetensors", "kwargs": {"patch_size": 40, "embed_dim": 128, "num_heads": 2, "depth": 24, "num_queries": 8}, "sfreq": 256.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "window_zscore", "clamp": None},
    "luna_huge_rand": {"family": "luna", "filename": "LUNA_huge.safetensors", "random_init": True, "kwargs": {"patch_size": 40, "embed_dim": 128, "num_heads": 2, "depth": 24, "num_queries": 8}, "sfreq": 256.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "window_zscore", "clamp": None},
    "cbramod": {"family": "cbramod", "sfreq": 200.0, "l_freq": 0.3, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "scale_100uv", "clamp": None},
    "labram": {"family": "labram", "sfreq": 200.0, "l_freq": 0.1, "h_freq": 75.0, "notch": [50.0, 60.0], "scaler": "scale_100uv", "clamp": None},
    "mind_eeg_large": {"family": "mind_eeg", "repo": "OrangeJuicy/mind-eeg", "filename": "mind-large.safetensors", "variant": "large", "sfreq": 200.0, "l_freq": 0.5, "h_freq": 99.5, "notch": [50.0, 60.0], "scaler": "standard", "clamp": 15.0},
    "mind_eeg_large_rand": {"family": "mind_eeg", "repo": "OrangeJuicy/mind-eeg", "filename": "mind-large.safetensors", "variant": "large", "random_init": True, "sfreq": 200.0, "l_freq": 0.5, "h_freq": 99.5, "notch": [50.0, 60.0], "scaler": "standard", "clamp": 15.0},
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _reset_weights_randomly(model: nn.Module, seed: int = 12345) -> nn.Module:
    """Re-initialize all model weights & standalone parameters cleanly for the Random-Init control.

    Preserves 1D normalization scales (GroupNorm, LayerNorm, BatchNorm, RMSNorm = 1.0) and fan-in
    Kaiming/Xavier Conv/Linear initializations from `m.reset_parameters()`, only applying N(0, 0.02)
    to standalone learned token/embedding/query `nn.Parameter` tensors not owned by standard layers.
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
        # Re-randomize every remaining standalone nn.Parameter not already reset by m.reset_parameters()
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


def _resolve_reve_positions(ch_names: list[str], fallback_pos: np.ndarray) -> np.ndarray:
    """Resolve MNI positions from REVE's official position bank when channel names match."""
    bank = RevePositionBank()
    lower_map = {k.lower(): k for k in bank.mapping}
    resolved = []
    for i, ch in enumerate(ch_names):
        if ch.lower() in lower_map:
            key = lower_map[ch.lower()]
            resolved.append(bank.embedding[bank.mapping[key]].detach().cpu().numpy())
        else:
            resolved.append(fallback_pos[i])
    return np.asarray(resolved, dtype=np.float32)


def _context_patch_geometry(
    spec: dict[str, Any], duration: float, context_sec: float | None
) -> tuple[float, tuple[int, int] | None]:
    """Return exact (ctx_offset_s, (p0, p1)) aligned to integer multiples of each encoder's patch duration.

    Guarantees 0-ms misalignment between the target [tmin, tmin + duration] event window and the sliced
    output patches across ALL five model families (0.5 s UB, 1.0 s REVE/CBraMod/LaBraM, 0.15625 s LUNA).
    """
    if context_sec is None or context_sec <= duration + 1e-6:
        return 0.0, None
    family = spec["family"]
    if family == "ub":
        patch_dur_s = 0.5
    elif family == "luna":
        patch_dur_s = float(spec["kwargs"]["patch_size"]) / float(spec["sfreq"])
    elif family == "mind_eeg":
        patch_dur_s = 0.9  # 1.0 s patch (200 samples), 0.1 s overlap -> 0.9 s stride (180 samples)
    else:  # reve, cbramod, labram (all 1.0 s patches)
        patch_dur_s = 1.0
    p0 = int(np.floor(((context_sec - duration) / 2.0 + 1e-9) / patch_dur_s))
    n_tgt = max(1, int(np.ceil((duration - 1e-9) / patch_dur_s)))
    ctx_offset_s = float(p0 * patch_dur_s)
    return ctx_offset_s, (p0, p0 + n_tgt)


def _preprocess_recording_for_spec(
    rec: SubjectRecording,
    spec: dict[str, Any],
    tmin: float,
    duration: float,
    context_sec: float | None = None,
    time_reverse: bool = False,
    car: bool = False,
    baseline_window: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact model-specific filtering, resampling, scaling, and epoch extraction."""
    raw = rec.raw_eeg.copy()
    if car:
        raw.set_eeg_reference("average", projection=False, verbose=False)
    sfreq = float(spec["sfreq"])
    orig_sfreq = float(raw.info["sfreq"])

    # Notch filter (mains & harmonics below Nyquist)
    nyq = min(orig_sfreq, sfreq) / 2.0
    notch_freqs = []
    for base_f in spec.get("notch", []):
        k = 1
        while base_f * k < nyq - 1.0:
            notch_freqs.append(base_f * k)
            k += 1
    if notch_freqs:
        raw.notch_filter(sorted(set(notch_freqs)), verbose=False)

    h_freq = min(float(spec["h_freq"]), orig_sfreq / 2.0 - 0.5, sfreq / 2.0 - 0.5)
    raw.filter(float(spec["l_freq"]), h_freq, fir_design="firwin", verbose=False)
    if abs(raw.info["sfreq"] - sfreq) > 1e-3:
        raw.resample(sfreq, verbose=False)

    data = raw.get_data()  # (C, T_total) in Volts

    # Recording-level scaling (identical to neuralset / NeuralBench)
    scaler = spec["scaler"]
    if scaler == "robust":
        med = np.median(data, axis=1, keepdims=True)
        q75 = np.percentile(data, 75, axis=1, keepdims=True)
        q25 = np.percentile(data, 25, axis=1, keepdims=True)
        iqr = np.maximum(q75 - q25, 1e-8)
        data = (data - med) / iqr
    elif scaler == "standard":
        mu = data.mean(axis=1, keepdims=True)
        sd = np.maximum(data.std(axis=1, keepdims=True), 1e-8)
        data = (data - mu) / sd
    elif scaler == "scale_100uv":
        data = data * 10000.0  # Volts -> 100 uV units

    if spec.get("clamp") is not None:
        cval = float(spec["clamp"])
        data = np.clip(data, -cval, cval)

    n_ch, n_total = data.shape
    win_sec = float(context_sec) if context_sec is not None else float(duration)
    n_win = int(round(win_sec * sfreq))

    # Exact integer-patch-aligned context offset across all 5 FM families
    ctx_offset_s, _ = _context_patch_geometry(spec, duration, context_sec)

    epochs = []
    valid_idx = []
    for i, t_ev in enumerate(rec.event_times_s):
        start_s = t_ev + tmin - ctx_offset_s
        s0 = int(round(start_s * sfreq))
        s1 = s0 + n_win
        if s0 < 0 or s1 > n_total:
            # Pad edge trials cleanly if context window crosses recording start/end
            seg = np.zeros((n_ch, n_win), dtype=np.float32)
            src0 = max(0, s0)
            src1 = min(n_total, s1)
            dst0 = src0 - s0
            dst1 = dst0 + (src1 - src0)
            if src1 > src0:
                seg[:, dst0:dst1] = data[:, src0:src1]
        else:
            seg = data[:, s0:s1].astype(np.float32)

        if baseline_window is not None:
            b0_idx = int(round((t_ev + baseline_window[0]) * sfreq))
            b1_idx = int(round((t_ev + baseline_window[1]) * sfreq))
            b0_c = max(0, b0_idx)
            b1_c = min(n_total, b1_idx)
            if b1_c > b0_c:
                seg = seg - data[:, b0_c:b1_c].mean(axis=1, keepdims=True).astype(np.float32)

        if scaler == "window_zscore":
            mu_w = seg.mean(axis=1, keepdims=True)
            sd_w = np.maximum(seg.std(axis=1, keepdims=True), 1e-6)
            seg = (seg - mu_w) / sd_w

        if time_reverse:
            seg = seg[:, ::-1].copy()

        epochs.append(seg)
        valid_idx.append(i)

    X = np.stack(epochs, axis=0).astype(np.float32)
    valid_idx_arr = np.asarray(valid_idx, dtype=np.int64)
    return X, rec.labels[valid_idx_arr], valid_idx_arr


def _build_fm_model(
    model_key: str,
    n_chans: int,
    n_times: int,
    device: torch.device,
    random_seed: int = 12345,
) -> tuple[nn.Module, int]:
    spec = FM_SPECS[model_key]
    family = spec["family"]

    if family == "ub":
        model = load_encoder(spec["size"], device="eeg", progress=False)
    elif family == "reve":
        model = REVE.from_pretrained(spec["repo"], n_outputs=2, n_chans=n_chans, n_times=n_times)
    elif family == "luna":
        # Pad n_times to multiple of patch_size=40
        ps = spec["kwargs"]["patch_size"]
        n_t_pad = ((n_times + ps - 1) // ps) * ps
        model = LUNA.from_pretrained(
            "PulpBio/LUNA",
            filename=spec["filename"],
            n_outputs=2,
            n_chans=n_chans,
            n_times=n_t_pad,
            **spec["kwargs"],
        )
    elif family == "cbramod":
        model = CBraMod.from_pretrained(
            "braindecode/cbramod-pretrained", n_outputs=2, n_chans=n_chans, n_times=n_times
        )
    elif family == "labram":
        model = Labram.from_pretrained(
            "braindecode/labram-pretrained",
            n_outputs=0,
            n_chans=n_chans,
            n_times=n_times,
            use_mean_pooling=False,
        )
    elif family == "mind_eeg":
        from huggingface_hub import hf_hub_download
        from benchmark.mind_eeg import MIND

        ckpt_path = hf_hub_download(repo_id=spec["repo"], filename=spec["filename"])
        model = MIND.from_pretrained(ckpt_path, variant=spec["variant"])
    else:
        raise ValueError(f"Unknown family: {family}")

    if spec.get("random_init", False):
        _reset_weights_randomly(model, seed=random_seed)

    n_params = sum(p.numel() for p in model.parameters())
    model = model.eval().to(device)
    return model, n_params


def extract_fm_features(
    recordings: list[SubjectRecording],
    model_key: str,
    tmin: float,
    duration: float,
    context_sec: float | None = None,
    time_reverse: bool = False,
    batch_size: int = 32,
    return_tokens_for_attn: bool = False,
    random_seed: int = 12345,
    car: bool = False,
    baseline_window: tuple[float, float] | None = None,
    zero_channel_idx: int | None = None,
) -> dict[str, Any]:
    """Extract faithful mean-pooled AND structured spatiotemporal embeddings for a foundation model."""
    spec = FM_SPECS[model_key]
    family = spec["family"]
    device = get_device()

    t_pre0 = time.perf_counter()
    X_list, y_list, sub_list, pos_list = [], [], [], []
    ch_names = recordings[0].ch_names

    # Check LaBraM channel compatibility
    labram_keep_idx: list[int] | None = None
    labram_ch_names: list[str] | None = None
    if family == "labram":
        vocab = set(LABRAM_CHANNEL_ORDER)
        labram_keep_idx = [i for i, c in enumerate(ch_names) if c.upper() in vocab]
        labram_ch_names = [ch_names[i].upper() for i in labram_keep_idx]
        if len(labram_keep_idx) == 0:
            raise ValueError(f"LaBraM cannot run on montage without standard 10-20 channel names: {ch_names[:5]}")

    for rec in recordings:
        X_sub, y_sub, _ = _preprocess_recording_for_spec(
            rec,
            spec,
            tmin=tmin,
            duration=duration,
            context_sec=context_sec,
            time_reverse=time_reverse,
            car=car,
            baseline_window=baseline_window,
        )
        if zero_channel_idx is not None and 0 <= zero_channel_idx < X_sub.shape[1]:
            X_sub = X_sub.copy()
            X_sub[:, zero_channel_idx, :] = 0.0
        pos_sub = (
            _resolve_reve_positions(rec.ch_names, rec.mni_pos)
            if family == "reve"
            else rec.mni_pos.astype(np.float32)
        )
        if labram_keep_idx is not None:
            X_sub = X_sub[:, labram_keep_idx, :]
            pos_sub = pos_sub[labram_keep_idx]

        X_list.append(X_sub)
        y_list.append(y_sub)
        sub_list.append(np.full(len(y_sub), rec.subject_id, dtype=object))
        pos_list.append(np.repeat(pos_sub[None, :, :], len(y_sub), axis=0))

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    subs_all = np.concatenate(sub_list, axis=0)
    pos_all = np.concatenate(pos_list, axis=0)
    del X_list, y_list, sub_list, pos_list
    gc.collect()
    preprocess_s = time.perf_counter() - t_pre0

    n_trials, n_chans, n_times = X_all.shape

    # Adaptive batch size for giant models / long sequences on MPS
    if context_sec is not None and context_sec >= 8.0:
        eff_bs = min(batch_size, 8 if family in ("ub", "cbramod", "labram") else 4)
    elif model_key in ("reve_large", "reve_large_rand") and n_chans * (n_times // 200) > 64:
        eff_bs = min(batch_size, 12)
    elif model_key in ("mind_eeg_large", "mind_eeg_large_rand"):
        eff_bs = min(batch_size, 12)
    elif model_key in ("luna_huge", "luna_huge_rand"):
        eff_bs = min(batch_size, 16)
    else:
        eff_bs = batch_size

    t_load0 = time.perf_counter()
    model, n_params = _build_fm_model(
        model_key, n_chans=n_chans, n_times=n_times, device=device, random_seed=random_seed
    )
    load_s = time.perf_counter() - t_load0

    # Uniform exact integer-patch slice indices across ALL 5 FM families
    _, ctx_patch_slice = _context_patch_geometry(spec, duration, context_sec)

    t_inf0 = time.perf_counter()
    mean_chunks = []
    struct_chunks = []
    cls_chunks = []
    token_chunks = []

    with torch.no_grad():
        for i in range(0, n_trials, eff_bs):
            xb = torch.from_numpy(X_all[i : i + eff_bs]).to(device)
            pb = torch.from_numpy(pos_all[i : i + eff_bs]).to(device)
            bs = xb.shape[0]

            if family == "ub":
                toks = model(x=xb, channel_positions=pb)  # (B, C * n_patches, D)
                n_patches = int(np.ceil(n_times / 100.0))
                toks_4d = toks.reshape(bs, n_chans, n_patches, -1)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    toks_4d = toks_4d[:, :, p0:p1, :]
                feat_mean = toks_4d.mean(dim=(1, 2))
                # Structured: channel-mean over time + time-mean over channels (preserves full space + time!)
                # Or full flatten if <= 2 patches and <= 32 channels (exact spatiotemporal!)
                n_tp = toks_4d.shape[2]
                if n_chans <= 32 and n_tp <= 2:
                    feat_struct = toks_4d.reshape(bs, -1)
                else:
                    feat_struct = torch.cat(
                        [toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)],
                        dim=1,
                    )
                if return_tokens_for_attn:
                    token_chunks.append(toks_4d.reshape(bs, -1, toks_4d.shape[-1]).float().cpu().numpy())

            elif family == "reve":
                out = model(xb, pos=pb, return_features=True)
                toks_4d = out["features"]  # (B, C, n_patches, D)
                if toks_4d.ndim == 3:
                    toks_4d = toks_4d.unsqueeze(2)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    p0 = max(0, min(p0, toks_4d.shape[2] - 1))
                    p1 = max(p0 + 1, min(p1, toks_4d.shape[2]))
                    toks_4d = toks_4d[:, :, p0:p1, :]
                feat_mean = toks_4d.mean(dim=(1, 2))
                n_tp = toks_4d.shape[2]
                if n_chans <= 32 and n_tp <= 2:
                    feat_struct = toks_4d.reshape(bs, -1)
                else:
                    feat_struct = torch.cat(
                        [toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)],
                        dim=1,
                    )
                if return_tokens_for_attn:
                    token_chunks.append(toks_4d.reshape(bs, -1, toks_4d.shape[-1]).float().cpu().numpy())

            elif family == "luna":
                ps = spec["kwargs"]["patch_size"]
                rem = xb.shape[-1] % ps
                if rem != 0:
                    xb = torch.nn.functional.pad(xb, (0, ps - rem))
                out = model(xb, pos=pb, return_features=True)
                toks_3d = out["features"]  # (B, n_patches, Q*D)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    p0 = max(0, min(p0, toks_3d.shape[1] - 1))
                    p1 = max(p0 + 1, min(p1, toks_3d.shape[1]))
                    toks_3d = toks_3d[:, p0:p1, :]
                feat_mean = toks_3d.mean(dim=1)
                feat_struct = toks_3d.reshape(bs, -1)  # preserves every 156 ms patch!
                if return_tokens_for_attn:
                    token_chunks.append(toks_3d.float().cpu().numpy())

            elif family == "cbramod":
                out = model(xb, return_features=True)
                toks_4d = out["features"]  # (B, C, n_patches, 200)
                if toks_4d.ndim == 3:
                    toks_4d = toks_4d.unsqueeze(2)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    p0 = max(0, min(p0, toks_4d.shape[2] - 1))
                    p1 = max(p0 + 1, min(p1, toks_4d.shape[2]))
                    toks_4d = toks_4d[:, :, p0:p1, :]
                feat_mean = toks_4d.mean(dim=(1, 2))
                n_tp = toks_4d.shape[2]
                if n_chans <= 32 and n_tp <= 2:
                    feat_struct = toks_4d.reshape(bs, -1)
                else:
                    feat_struct = torch.cat(
                        [toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)],
                        dim=1,
                    )

            elif family == "labram":
                out = model(xb, ch_names=labram_ch_names, return_features=True)
                toks_4d = out["tokens"]  # (B, C, n_patches, 200)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    p0 = max(0, min(p0, toks_4d.shape[2] - 1))
                    p1 = max(p0 + 1, min(p1, toks_4d.shape[2]))
                    toks_4d = toks_4d[:, :, p0:p1, :]
                feat_mean = toks_4d.mean(dim=(1, 2))
                n_tp = toks_4d.shape[2]
                if n_chans <= 32 and n_tp <= 2:
                    feat_struct = toks_4d.reshape(bs, -1)
                else:
                    feat_struct = torch.cat(
                        [toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)],
                        dim=1,
                    )

            elif family == "mind_eeg":
                if xb.shape[-1] < 200:
                    xb = torch.nn.functional.pad(xb, (0, 200 - xb.shape[-1]))
                mind_ch_names = [c.rstrip(".") for c in ch_names]
                toks = model(xb, mind_ch_names)  # (B, C * n_patches, D)
                n_patches = (xb.shape[-1] - 200) // 180 + 1
                toks_4d = toks.reshape(bs, n_chans, n_patches, -1)
                if ctx_patch_slice is not None:
                    p0, p1 = ctx_patch_slice
                    p0 = max(0, min(p0, toks_4d.shape[2] - 1))
                    p1 = max(p0 + 1, min(p1, toks_4d.shape[2]))
                    toks_4d = toks_4d[:, :, p0:p1, :]
                feat_mean = toks_4d.mean(dim=(1, 2))
                n_tp = toks_4d.shape[2]
                if n_chans <= 32 and n_tp <= 2:
                    feat_struct = toks_4d.reshape(bs, -1)
                else:
                    feat_struct = torch.cat(
                        [toks_4d.mean(dim=2).reshape(bs, -1), toks_4d.mean(dim=1).reshape(bs, -1)],
                        dim=1,
                    )
                if return_tokens_for_attn:
                    token_chunks.append(toks_4d.reshape(bs, -1, toks_4d.shape[-1]).float().cpu().numpy())
                # Also compute native pretrained cls_query_token attention-pooled vector
                flat_toks = toks_4d.reshape(bs, -1, toks_4d.shape[-1])
                q = model.cls_query_token.expand(bs, -1, -1)
                scores = torch.matmul(q, flat_toks.transpose(-1, -2)) / (model.embed_dim ** 0.5)
                feat_cls = torch.matmul(torch.softmax(scores, dim=-1), flat_toks).squeeze(1)
                cls_chunks.append(feat_cls.float().cpu().numpy())

            mean_chunks.append(feat_mean.float().cpu().numpy())
            struct_chunks.append(feat_struct.float().cpu().numpy())
            if device.type == "mps" and ((i // eff_bs) % 40 == 39):
                torch.mps.empty_cache()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    inference_s = time.perf_counter() - t_inf0

    del model, X_all, pos_all
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()

    res = {
        "X_mean": np.concatenate(mean_chunks, axis=0).astype(np.float32),
        "X_struct": np.concatenate(struct_chunks, axis=0).astype(np.float32),
        "y": y_all,
        "subject_ids": subs_all,
        "n_params": n_params,
        "preprocess_s": preprocess_s,
        "load_s": load_s,
        "inference_s": inference_s,
        "ms_per_trial": 1000.0 * inference_s / max(1, n_trials),
    }
    if cls_chunks:
        res["X_cls"] = np.concatenate(cls_chunks, axis=0).astype(np.float32)
    if return_tokens_for_attn and token_chunks:
        res["tokens"] = np.concatenate(token_chunks, axis=0).astype(np.float16)
    return res


class AttentivePoolProbe(nn.Module):
    """NeuralBench-style attentive pooling probe over frozen token sequence (B, L, D)."""

    def __init__(self, embed_dim: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 2),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm(tokens)
        q = self.query.expand(x.shape[0], -1, -1)
        pooled, _ = self.attn(q, x, x, need_weights=False)
        return self.head(pooled.squeeze(1))


def evaluate_attentive_probe(
    tokens: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    mode: str = "cross_subject",
    n_splits: int = 5,
    max_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Steelman NeuralBench-style Attentive Pooling Probe over full token sequences (B, L, D)."""
    t0 = time.perf_counter()
    device = get_device()
    unique_subs = np.unique(subject_ids)
    all_probs = np.zeros(len(y), dtype=np.float64)
    all_preds = np.zeros(len(y), dtype=np.int64)
    per_sub_auc: dict[str, float] = {}
    per_sub_bacc: dict[str, float] = {}

    def train_fold(tr_idx: np.ndarray, te_idx: np.ndarray, fseed: int) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(fseed)
        np.random.seed(fseed)
        fold_device = device
        X_tr = tokens[tr_idx].astype(np.float32)
        y_tr = y[tr_idx]
        X_te = tokens[te_idx].astype(np.float32)

        # Standardize per feature dim strictly on training fold
        mu = X_tr.mean(axis=(0, 1), keepdims=True)
        sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-5
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        if mode == "cross_subject":
            tr_subs_arr = subject_ids[tr_idx]
            u_tr = np.unique(tr_subs_arr)
            if len(u_tr) >= 3:
                n_val = max(2, len(u_tr) // 6)
                start = (fseed * n_val) % len(u_tr)
                val_subs = [u_tr[(start + k) % len(u_tr)] for k in range(n_val)]
                vm = np.isin(tr_subs_arr, val_subs)
                itr = np.where(~vm)[0]
                iva = np.where(vm)[0]
            else:
                skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=fseed)
                itr, iva = next(skf.split(X_tr, y_tr))
        else:
            skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=fseed)
            itr, iva = next(skf.split(X_tr, y_tr))

        embed_dim = X_tr.shape[-1]
        n_heads = 4 if embed_dim % 4 == 0 else 1
        model = AttentivePoolProbe(embed_dim, n_heads=n_heads, dropout=0.25).to(fold_device)
        counts = np.bincount(y_tr[itr], minlength=2).astype(np.float32)
        weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), device=fold_device)
        crit = nn.CrossEntropyLoss(weight=weights)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

        Xtr_t = torch.from_numpy(X_tr[itr]).to(fold_device)
        ytr_t = torch.from_numpy(y_tr[itr]).long().to(fold_device)
        Xva_t = torch.from_numpy(X_tr[iva]).to(fold_device)
        yva_np = y_tr[iva]

        best_auc = -1.0
        best_state = None
        for _ in range(max_epochs):
            model.train()
            perm = torch.randperm(len(itr), device=fold_device)
            for i in range(0, len(itr), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                loss = crit(model(Xtr_t[idx]), ytr_t[idx])
                loss.backward()
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                va_p = torch.softmax(model(Xva_t), dim=-1)[:, 1].cpu().numpy()
            auc = roc_auc_score(yva_np, va_p) if len(np.unique(yva_np)) == 2 else 0.5
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        te_probs = []
        with torch.no_grad():
            for i in range(0, len(X_te), batch_size):
                xb = torch.from_numpy(X_te[i : i + batch_size]).to(fold_device)
                te_probs.append(torch.softmax(model(xb), dim=-1)[:, 1].cpu().numpy())
        probs = np.concatenate(te_probs, axis=0)
        return probs, (probs >= 0.5).astype(int)

    if mode == "cross_subject":
        k = min(n_splits, len(unique_subs))
        gkf = GroupKFold(n_splits=k)
        for fold, (tr_i, te_i) in enumerate(gkf.split(tokens, y, groups=subject_ids)):
            p, pr = train_fold(tr_i, te_i, seed + fold)
            all_probs[te_i] = p
            all_preds[te_i] = pr
        for sub in unique_subs:
            m = subject_ids == sub
            if len(np.unique(y[m])) == 2:
                per_sub_auc[str(sub)] = float(roc_auc_score(y[m], all_probs[m]))
                per_sub_bacc[str(sub)] = float(balanced_accuracy_score(y[m], all_preds[m]))
    else:
        for sub in unique_subs:
            m = np.where(subject_ids == sub)[0]
            ys = y[m]
            k = min(n_splits, int(np.bincount(ys).min()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            ps = np.zeros(len(ys), dtype=np.float64)
            prs = np.zeros(len(ys), dtype=np.int64)
            for fold, (tr_l, te_l) in enumerate(skf.split(m, ys)):
                p, pr = train_fold(m[tr_l], m[te_l], seed + fold)
                ps[te_l] = p
                prs[te_l] = pr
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
