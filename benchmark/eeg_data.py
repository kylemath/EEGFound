"""Dataset loaders for ERP CORE (P3, N170, ERN, LRP) and local MNE/EEGBCI/SSVEP benchmarks."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

mne.set_log_level("WARNING")

ERP_CORE_ROOT = Path(os.environ.get("EEGF_DATA_ROOT", "/Users/fulkanjou/EEGFound/data/erp_core"))
MNE_DATA_ROOT = Path(os.environ.get("EEGF_MNE_DATA_ROOT", os.path.expanduser("~/mne_data")))
BNCI2014_009_ROOT = Path(os.environ.get("EEGF_BNCI_ROOT", "/Users/fulkanjou/EEGFound/data/bnci2014_009"))

# Standard MOABB corrupted-annotation subjects in PhysioNet EEGBCI (109 - 6 = 103 valid subjects)
EEGBCI_CORRUPTED_SUBJECTS = {38, 88, 89, 92, 100, 104}


def get_eegbci_ub_holdout_subjects() -> set[int]:
    """Return exact NeuralBench SklearnSplit(seed=33, valid=0.2, test=0.2) held-out test subjects on Schalk2004Bci2000."""
    from sklearn.model_selection import train_test_split

    # Per neuralbench/tasks/eeg/motor_imagery/datasets/_schalk2004bci2000.yaml:
    # Schalk2004Bci2000 removes S088, S092, S100 prior to SklearnSplit(seed=33, test=0.2) over lexicographic subject IDs
    nb_subs = sorted([f"Schalk2004Bci2000/S{i:03d}" for i in range(1, 110) if i not in {88, 92, 100}])
    _, test_ids = train_test_split(nb_subs, test_size=0.2, random_state=33, shuffle=True)
    return {int(s.split("/S")[1]) for s in test_ids if int(s.split("/S")[1]) not in EEGBCI_CORRUPTED_SUBJECTS}

# Exact 8 NeuralBench held-out test subjects for ERP CORE (SklearnSplit seed=33 over 40 subjects)
NEURALBENCH_TEST_SUBJECTS = {1, 6, 14, 23, 25, 29, 32, 33}

# Canonical Kappenman et al. (2021, NeuroImage) ERP CORE analysis definitions
ERP_CORE_CANONICAL = {
    "P3": {
        "ref": ["P9", "P10"],
        "baseline": (-0.2, 0.0),
        "tmin": -0.2,
        "tmax": 0.8,
        "fm_tmin": 0.0,
        "fm_duration": 1.0,
        "scalar_ch": "Pz",
        "scalar_win": (0.30, 0.60),
        "roi_chs": ["Pz", "CPz", "Cz", "P3", "P4", "Oz"],
        "roi_wins": [(0.10, 0.20), (0.20, 0.30), (0.30, 0.45), (0.45, 0.65), (0.65, 0.80)],
        "seen_in_ub_pretrain": False,
        "class_names": ("NonTarget", "Target"),
    },
    "N170": {
        "ref": "average",
        "baseline": (-0.2, 0.0),
        "tmin": -0.2,
        "tmax": 0.8,
        "fm_tmin": 0.0,
        "fm_duration": 1.0,
        "scalar_ch": "PO8",
        "scalar_win": (0.11, 0.15),
        "roi_chs": ["PO8", "PO7", "P8", "P7", "O2", "O1", "Pz"],
        "roi_wins": [(0.08, 0.12), (0.11, 0.15), (0.15, 0.22), (0.22, 0.35), (0.35, 0.60)],
        "seen_in_ub_pretrain": True,
        "class_names": ("Car", "Face"),
    },
    "ERN": {
        "ref": ["P9", "P10"],
        "baseline": (-0.4, -0.2),
        "tmin": -0.4,
        "tmax": 0.6,
        "fm_tmin": -0.4,
        "fm_duration": 1.0,
        "scalar_ch": "FCz",
        "scalar_win": (0.00, 0.10),
        "roi_chs": ["FCz", "Cz", "Fz", "CPz", "Pz", "FC3", "FC4"],
        "roi_wins": [(-0.20, 0.00), (0.00, 0.10), (0.10, 0.20), (0.20, 0.40), (0.40, 0.60)],
        "seen_in_ub_pretrain": True,
        "class_names": ("Correct", "Error"),
    },
    "LRP": {
        "ref": ["P9", "P10"],
        "baseline": (-0.4, -0.2),
        "tmin": -0.4,
        "tmax": 0.6,
        "fm_tmin": -0.4,
        "fm_duration": 1.0,
        "scalar_ch": "C3-C4",
        "scalar_win": (-0.10, 0.00),
        "roi_chs": ["C3", "C4", "C5", "C6", "FC3", "FC4", "Cz"],
        "roi_wins": [(-0.20, -0.10), (-0.10, 0.00), (0.00, 0.10), (0.10, 0.25), (0.25, 0.50)],
        "seen_in_ub_pretrain": True,
        "class_names": ("Left", "Right"),
    },
    "N2pc": {
        "ref": ["P9", "P10"],
        "baseline": (-0.2, 0.0),
        "tmin": -0.2,
        "tmax": 0.8,
        "fm_tmin": 0.0,
        "fm_duration": 1.0,
        "scalar_ch": "PO7-PO8",
        "scalar_win": (0.20, 0.275),
        "roi_chs": ["PO7", "PO8", "P7", "P8", "O1", "O2", "P3", "P4"],
        "roi_wins": [(0.10, 0.18), (0.18, 0.25), (0.20, 0.275), (0.275, 0.40), (0.40, 0.65)],
        "seen_in_ub_pretrain": False,
        "class_names": ("TargetLeft", "TargetRight"),
    },
    "MMN": {
        "ref": ["P9", "P10"],
        "baseline": (-0.2, 0.0),
        "tmin": -0.2,
        "tmax": 0.8,
        "fm_tmin": 0.0,
        "fm_duration": 1.0,
        "scalar_ch": "FCz",
        "scalar_win": (0.125, 0.225),
        "roi_chs": ["FCz", "Fz", "Cz", "FC3", "FC4", "CPz"],
        "roi_wins": [(0.05, 0.125), (0.125, 0.225), (0.225, 0.35), (0.35, 0.55), (0.55, 0.80)],
        "seen_in_ub_pretrain": True,
        "class_names": ("Standard", "Deviant"),
    },
    "N400": {
        "ref": ["P9", "P10"],
        "baseline": (-0.2, 0.0),
        "tmin": -0.2,
        "tmax": 0.8,
        "fm_tmin": 0.0,
        "fm_duration": 1.0,
        "scalar_ch": "CPz",
        "scalar_win": (0.30, 0.50),
        "roi_chs": ["CPz", "Pz", "Cz", "P3", "P4", "C3", "C4"],
        "roi_wins": [(0.10, 0.25), (0.25, 0.35), (0.30, 0.50), (0.50, 0.65), (0.65, 0.80)],
        "seen_in_ub_pretrain": True,
        "class_names": ("Related", "Unrelated"),
    },
}


@dataclass
class SubjectRecording:
    subject_id: str
    subject_num: int
    raw_eeg: mne.io.BaseRaw  # scalp EEG only, standard_1005 montage attached
    event_times_s: np.ndarray  # trigger onset times in seconds
    labels: np.ndarray  # binary int labels (0 or 1)
    ch_names: list[str]
    mni_pos: np.ndarray  # (n_chans, 3) MNI coordinates in meters
    blink_flags: np.ndarray | None = None  # bool array per trial (True = VEOG blink in epoch)
    meta: dict[str, Any] = field(default_factory=dict)


def _get_standard_montage() -> mne.channels.DigMontage:
    return mne.channels.make_standard_montage("standard_1005")


def _standardize_eeg_montage(raw: mne.io.BaseRaw) -> tuple[mne.io.BaseRaw, np.ndarray]:
    """Rename channel casing to match standard_1005 and return (raw, mni_pos in meters)."""
    montage = _get_standard_montage()
    ch_pos_dict = montage.get_positions()["ch_pos"]
    lower_map = {k.lower(): k for k in ch_pos_dict}

    # Handle EEGBCI trailing dots and common naming quirks
    rename_map = {}
    keep_chs = []
    for ch in raw.ch_names:
        clean = ch.strip().rstrip(".")
        low = clean.lower()
        if low in lower_map:
            target = lower_map[low]
            if ch != target:
                rename_map[ch] = target
            keep_chs.append(target)
        elif ch in ch_pos_dict:
            keep_chs.append(ch)

    raw_out = raw.copy()
    if rename_map:
        raw_out.rename_channels(rename_map)
    raw_out.pick([c for c in raw_out.ch_names if c in keep_chs])
    raw_out.set_montage(montage, on_missing="ignore")

    # Extract 3D positions in meters (from standard_1005 / MNI head frame)
    pos = np.array([ch_pos_dict[c] for c in raw_out.ch_names], dtype=np.float32)
    return raw_out, pos


def _compute_erpcore_blink_flags(
    raw_full: mne.io.BaseRaw,
    event_times_s: np.ndarray,
    tmin: float,
    tmax: float,
    veog_thresh_uv: float = 100.0,
) -> np.ndarray:
    """Flag trials with >veog_thresh_uv peak-to-peak blink on 0.5-15 Hz bipolar VEOG (VEOG_lower - FP2)."""
    if "VEOG_lower" not in raw_full.ch_names or "FP2" not in raw_full.ch_names:
        return np.zeros(len(event_times_s), dtype=bool)
    sfreq = raw_full.info["sfreq"]
    veog = raw_full.get_data(picks=["VEOG_lower"])[0] - raw_full.get_data(picks=["FP2"])[0]
    # Bandpass 0.5-15 Hz to isolate true blinks and reject slow DC electrode drift
    veog_filt = mne.filter.filter_data(
        veog.astype(np.float64), sfreq=sfreq, l_freq=0.5, h_freq=15.0, verbose=False
    )
    veog_uv = veog_filt * 1e6
    flags = np.zeros(len(event_times_s), dtype=bool)
    n_samples = len(veog_uv)
    for i, t in enumerate(event_times_s):
        s0 = max(0, int(round((t + tmin) * sfreq)))
        s1 = min(n_samples, int(round((t + tmax) * sfreq)))
        if s1 > s0:
            seg = veog_uv[s0:s1]
            if (seg.max() - seg.min()) > veog_thresh_uv:
                flags[i] = True
    return flags


def load_erpcore_task(
    task: str,
    subjects: list[int] | None = None,
    data_root: Path = ERP_CORE_ROOT,
    guard_railed_channels: bool = True,
    railed_std_uv: float = 500.0,
) -> list[SubjectRecording]:
    """Load multi-subject ERP CORE task (P3, N170, ERN, or LRP)."""
    assert task in ERP_CORE_CANONICAL, f"Unknown ERP CORE task: {task}"
    folder_task = "ERN" if task == "LRP" else task
    task_dir = data_root / folder_task
    if subjects is None:
        sub_dirs = sorted(task_dir.glob("sub-*"))
        subjects = [int(d.name.split("-")[1]) for d in sub_dirs]

    cfg = ERP_CORE_CANONICAL[task]
    recordings: list[SubjectRecording] = []

    for sub_num in subjects:
        sub_name = f"sub-{sub_num:03d}"
        eeg_dir = task_dir / sub_name / "eeg"
        set_path = eeg_dir / f"{sub_name}_task-{folder_task}_eeg.set"
        ev_path = eeg_dir / f"{sub_name}_task-{folder_task}_events.tsv"
        if not set_path.exists() or not ev_path.exists():
            continue

        raw_full = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
        ev_df = pd.read_csv(ev_path, sep="\t")
        vals = pd.to_numeric(ev_df["value"], errors="coerce")
        onsets = pd.to_numeric(ev_df["onset"], errors="coerce")

        event_times: list[float] = []
        labels: list[int] = []

        if task == "P3":
            target_codes = {11, 22, 33, 44, 55}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if 11 <= vi <= 55 and (vi % 10) in {1, 2, 3, 4, 5} and (vi // 10) in {1, 2, 3, 4, 5}:
                    event_times.append(float(onset))
                    labels.append(1 if vi in target_codes else 0)
        elif task == "N170":
            # Intact faces (1-40) vs intact cars (41-80), per Kappenman et al. (2021)
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if 1 <= vi <= 40:
                    event_times.append(float(onset))
                    labels.append(1)
                elif 41 <= vi <= 80:
                    event_times.append(float(onset))
                    labels.append(0)
        elif task == "ERN":
            # Error (112, 122, 211, 221) vs Correct (111, 121, 212, 222) responses
            correct_codes = {111, 121, 212, 222}
            error_codes = {112, 122, 211, 221}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if vi in correct_codes:
                    event_times.append(float(onset))
                    labels.append(0)
                elif vi in error_codes:
                    event_times.append(float(onset))
                    labels.append(1)
        elif task == "LRP":
            # Left hand response (111,112,121,122) vs Right hand response (211,212,221,222)
            left_codes = {111, 112, 121, 122}
            right_codes = {211, 212, 221, 222}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if vi in left_codes:
                    event_times.append(float(onset))
                    labels.append(0)
                elif vi in right_codes:
                    event_times.append(float(onset))
                    labels.append(1)
        elif task == "N2pc":
            # Target left (111, 112, 211, 212) vs Target right (121, 122, 221, 222)
            left_codes = {111, 112, 211, 212}
            right_codes = {121, 122, 221, 222}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if vi in left_codes:
                    event_times.append(float(onset))
                    labels.append(0)
                elif vi in right_codes:
                    event_times.append(float(onset))
                    labels.append(1)
        elif task == "MMN":
            # Standard (80) vs Deviant (70); excludes initial standard train (180)
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if vi == 80:
                    event_times.append(float(onset))
                    labels.append(0)
                elif vi == 70:
                    event_times.append(float(onset))
                    labels.append(1)
        elif task == "N400":
            # Related target word (211, 212) vs Unrelated target word (221, 222)
            rel_codes = {211, 212}
            unrel_codes = {221, 222}
            for onset, v in zip(onsets, vals):
                if np.isnan(v) or np.isnan(onset):
                    continue
                vi = int(v)
                if vi in rel_codes:
                    event_times.append(float(onset))
                    labels.append(0)
                elif vi in unrel_codes:
                    event_times.append(float(onset))
                    labels.append(1)

        event_times_arr = np.asarray(event_times, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)

        # Keep only events that fit safely inside the recording with margin for 1s epoch
        dur_rec = raw_full.times[-1]
        valid = (event_times_arr + cfg["tmin"] >= 0.5) & (
            event_times_arr + max(cfg["tmax"], cfg["fm_tmin"] + cfg["fm_duration"]) <= dur_rec - 0.5
        )
        event_times_arr = event_times_arr[valid]
        labels_arr = labels_arr[valid]

        # Skip subjects with too few minority-class trials (e.g. <8 errors in ERN)
        if len(np.unique(labels_arr)) < 2 or min(np.bincount(labels_arr)) < 8:
            print(f"[SKIP] {task} {sub_name}: class counts {np.bincount(labels_arr).tolist()}")
            continue

        blink_flags = _compute_erpcore_blink_flags(
            raw_full, event_times_arr, cfg["tmin"], cfg["tmax"]
        )

        # Drop EOG channels from EEG input so models only see scalp EEG!
        scalp_chs = [c for c in raw_full.ch_names if "EOG" not in c.upper()]
        raw_scalp = raw_full.copy().pick(scalp_chs)
        raw_scalp, mni_pos = _standardize_eeg_montage(raw_scalp)

        railed_repaired: list[str] = []
        if guard_railed_channels:
            raw_hp = raw_scalp.copy().filter(0.1, None, verbose=False)
            ch_stds_uv = np.std(raw_hp.get_data(), axis=1) * 1e6
            bads = [
                ch for ch, s_uv in zip(raw_scalp.ch_names, ch_stds_uv)
                if s_uv > railed_std_uv and ch not in ("P9", "P10")
            ]
            if len(bads) > 6 and "P9" in raw_scalp.ch_names and "P10" in raw_scalp.ch_names:
                raw_m = (
                    raw_scalp.copy()
                    .set_eeg_reference(["P9", "P10"], projection=False, verbose=False)
                    .filter(0.1, None, verbose=False)
                )
                stds_m = np.std(raw_m.get_data(), axis=1) * 1e6
                bads_m = [
                    ch for ch, s_uv in zip(raw_scalp.ch_names, stds_m)
                    if s_uv > railed_std_uv and ch not in ("P9", "P10")
                ]
                bads = bads_m if len(bads_m) <= 6 else []
            if bads:
                raw_scalp = raw_scalp.copy()
                raw_scalp.info["bads"] = list(bads)
                raw_scalp.interpolate_bads(reset_bads=True, verbose=False)
                railed_repaired = list(bads)

        recordings.append(
            SubjectRecording(
                subject_id=sub_name,
                subject_num=sub_num,
                raw_eeg=raw_scalp,
                event_times_s=event_times_arr,
                labels=labels_arr,
                ch_names=list(raw_scalp.ch_names),
                mni_pos=mni_pos,
                blink_flags=blink_flags,
                meta={
                    "task": task,
                    "is_neuralbench_test": sub_num in NEURALBENCH_TEST_SUBJECTS,
                    "seen_in_ub_pretrain": cfg["seen_in_ub_pretrain"]
                    and (sub_num not in NEURALBENCH_TEST_SUBJECTS),
                    "railed_channels_repaired": railed_repaired,
                },
            )
        )
    return recordings


def load_eegbci_motor_imagery(
    max_subjects: int | None = 20,
    runs: tuple[str, ...] = ("R04", "R08"),
    exclude_corrupted: bool = True,
) -> list[SubjectRecording]:
    """Load EEGBCI imagined left vs right fist (64-ch EEG) from MNE_DATA_ROOT."""
    base = MNE_DATA_ROOT / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
    all_dirs = sorted(base.glob("S*"))
    if exclude_corrupted:
        all_dirs = [d for d in all_dirs if int(d.name[1:]) not in EEGBCI_CORRUPTED_SUBJECTS]
    sub_dirs = all_dirs[:max_subjects] if max_subjects is not None else all_dirs
    ub_holdout = get_eegbci_ub_holdout_subjects()
    recordings: list[SubjectRecording] = []

    for sd in sub_dirs:
        sub_name = sd.name
        sub_num = int(sub_name[1:])
        raws = []
        for r in runs:
            fp = sd / f"{sub_name}{r}.edf"
            if fp.exists():
                raws.append(mne.io.read_raw_edf(str(fp), preload=True, verbose=False))
        if not raws:
            continue
        raw = mne.concatenate_raws(raws, verbose=False)
        # Extract T1 (left fist) and T2 (right fist) events
        ev_times = []
        labels = []
        dur_rec = raw.times[-1]
        for ann in raw.annotations:
            desc = ann["description"]
            onset = float(ann["onset"])
            if desc in ("T1", "T2") and onset >= 0.5 and onset + 4.0 <= dur_rec - 0.5:
                ev_times.append(onset)
                labels.append(0 if desc == "T1" else 1)

        if len(ev_times) < 10 or len(set(labels)) < 2:
            continue
        raw_std, mni_pos = _standardize_eeg_montage(raw)
        recordings.append(
            SubjectRecording(
                subject_id=sub_name,
                subject_num=sub_num,
                raw_eeg=raw_std,
                event_times_s=np.asarray(ev_times, dtype=np.float64),
                labels=np.asarray(labels, dtype=np.int64),
                ch_names=list(raw_std.ch_names),
                mni_pos=mni_pos,
                meta={
                    "task": "EEGBCI_MI",
                    "duration": 4.0,
                    "is_ub_holdout_test": sub_num in ub_holdout,
                },
            )
        )
    return recordings


def load_bnci2014_009_p300(data_dir: Path | None = None) -> list[SubjectRecording]:
    """Load independent 10-subject 16-ch g.USBamp visual P300 speller (Arico et al., 2014 / BNCI2014_009)."""
    import scipy.io as sio

    root = data_dir if data_dir is not None else BNCI2014_009_ROOT
    recordings: list[SubjectRecording] = []
    for sub_num in range(1, 11):
        mat_fp = root / f"A{sub_num:02d}S.mat"
        if not mat_fp.exists():
            continue
        mat = sio.loadmat(str(mat_fp), simplify_cells=True)
        runs_data = mat["data"]
        raws = []
        ev_times_all: list[float] = []
        labels_all: list[int] = []
        t_offset = 0.0
        for run_d in runs_data:
            sfreq = float(run_d["fs"])
            chs = [str(c) for c in run_d["channels"]]
            X_volts = (np.asarray(run_d["X"], dtype=np.float64).T) * 1e-6  # uV -> Volts, shape (16, T)
            info = mne.create_info(ch_names=chs, sfreq=sfreq, ch_types="eeg")
            raw_run = mne.io.RawArray(X_volts, info, verbose=False)
            y_vec = np.asarray(run_d["y"], dtype=np.int64)
            onsets = np.where((y_vec > 0) & (np.concatenate([[0], y_vec[:-1]]) == 0))[0]
            dur_run = X_volts.shape[1] / sfreq
            for idx_on in onsets:
                t_rel = float(idx_on) / sfreq
                if t_rel >= 0.5 and t_rel + 1.0 <= dur_run - 0.5:
                    ev_times_all.append(t_offset + t_rel)
                    labels_all.append(1 if int(y_vec[idx_on]) == 2 else 0)  # 2=Target, 1=NonTarget
            raws.append(raw_run)
            t_offset += dur_run
        if not raws:
            continue
        raw_cat = mne.concatenate_raws(raws, verbose=False)
        raw_std, mni_pos = _standardize_eeg_montage(raw_cat)
        recordings.append(
            SubjectRecording(
                subject_id=f"BNCI_A{sub_num:02d}",
                subject_num=sub_num,
                raw_eeg=raw_std,
                event_times_s=np.asarray(ev_times_all, dtype=np.float64),
                labels=np.asarray(labels_all, dtype=np.int64),
                ch_names=list(raw_std.ch_names),
                mni_pos=mni_pos,
                meta={"task": "BNCI2014_009_P300", "amplifier": "g.USBamp", "site": "Rome_Italy", "duration": 1.0},
            )
        )
    return recordings


def load_eegbci_eyes_open_closed(max_subjects: int = 20) -> list[SubjectRecording]:
    """Load EEGBCI Eyes Open (R01) vs Eyes Closed (R02) 2-second resting windows."""
    base = MNE_DATA_ROOT / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0"
    sub_dirs = sorted(base.glob("S*"))[:max_subjects]
    recordings: list[SubjectRecording] = []

    for sd in sub_dirs:
        sub_name = sd.name
        sub_num = int(sub_name[1:])
        fp1 = sd / f"{sub_name}R01.edf"
        fp2 = sd / f"{sub_name}R02.edf"
        if not (fp1.exists() and fp2.exists()):
            continue
        r1 = mne.io.read_raw_edf(str(fp1), preload=True, verbose=False)
        r2 = mne.io.read_raw_edf(str(fp2), preload=True, verbose=False)
        t1_end = r1.times[-1]
        raw = mne.concatenate_raws([r1, r2], verbose=False)
        t_total = raw.times[-1]
        # 25 non-overlapping 2-s windows from each state (skip first/last 2s)
        ev_times = []
        labels = []
        for t in np.arange(2.0, t1_end - 3.0, 2.0):
            ev_times.append(float(t))
            labels.append(0)  # Eyes Open
        for t in np.arange(t1_end + 3.0, t_total - 3.0, 2.0):
            ev_times.append(float(t))
            labels.append(1)  # Eyes Closed

        raw_std, mni_pos = _standardize_eeg_montage(raw)
        recordings.append(
            SubjectRecording(
                subject_id=sub_name,
                subject_num=sub_num,
                raw_eeg=raw_std,
                event_times_s=np.asarray(ev_times, dtype=np.float64),
                labels=np.asarray(labels, dtype=np.int64),
                ch_names=list(raw_std.ch_names),
                mni_pos=mni_pos,
                meta={"task": "EEGBCI_EO_EC", "duration": 2.0},
            )
        )
    return recordings


def load_mne_sample_audvis() -> list[SubjectRecording]:
    """Load MNE sample Auditory (1,2) vs Visual (3,4) 59-ch EEG (Meta's demo dataset!)."""
    fif = MNE_DATA_ROOT / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    sfreq = raw.info["sfreq"]
    first_samp = raw.first_samp

    # Pick good EEG channels only (exclude bad EEG 053)
    raw.pick("eeg", exclude="bads")
    # MNE sample has custom EEG 001..060 channel names with real digitized 3D coordinates!
    pos = np.array([ch["loc"][:3] for ch in raw.info["chs"]], dtype=np.float32)

    ev_times = []
    labels = []
    dur_rec = raw.times[-1]
    for samp, _, code in events:
        t = (samp - first_samp) / sfreq
        if code in (1, 2, 3, 4) and t >= 0.5 and t + 1.0 <= dur_rec - 0.5:
            ev_times.append(float(t))
            labels.append(0 if code in (1, 2) else 1)  # 0=Auditory, 1=Visual

    return [
        SubjectRecording(
            subject_id="mne_sample_01",
            subject_num=1,
            raw_eeg=raw,
            event_times_s=np.asarray(ev_times, dtype=np.float64),
            labels=np.asarray(labels, dtype=np.int64),
            ch_names=list(raw.ch_names),
            mni_pos=pos,
            meta={"task": "MNE_Sample_AudVis", "duration": 1.0},
        )
    ]


def load_ssvep_dataset() -> list[SubjectRecording]:
    """Load local SSVEP 12 Hz vs 15 Hz visual frequency-tagging dataset (2 subjects)."""
    base = MNE_DATA_ROOT / "ssvep-example-data"
    recordings: list[SubjectRecording] = []
    for sub_num, sub_name in [(1, "sub-01"), (2, "sub-02")]:
        vhdr = base / sub_name / "ses-01" / "eeg" / f"{sub_name}_ses-01_task-ssvep_eeg.vhdr"
        ev_tsv = base / sub_name / "ses-01" / "eeg" / f"{sub_name}_ses-01_task-ssvep_events.tsv"
        if not (vhdr.exists() and ev_tsv.exists()):
            continue
        raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)
        ev_df = pd.read_csv(ev_tsv, sep="\t")
        ev_times = []
        labels = []
        dur_rec = raw.times[-1]
        for _, row in ev_df.iterrows():
            tt = str(row["trial_type"])
            onset = float(row["onset"])
            if ("12hz" in tt or "15hz" in tt) and onset >= 0.5 and onset + 4.0 <= dur_rec - 0.5:
                ev_times.append(onset)
                labels.append(0 if "12hz" in tt else 1)
        raw_std, mni_pos = _standardize_eeg_montage(raw)
        recordings.append(
            SubjectRecording(
                subject_id=sub_name,
                subject_num=sub_num,
                raw_eeg=raw_std,
                event_times_s=np.asarray(ev_times, dtype=np.float64),
                labels=np.asarray(labels, dtype=np.int64),
                ch_names=list(raw_std.ch_names),
                mni_pos=mni_pos,
                meta={"task": "SSVEP_12_15Hz", "duration": 4.0},
            )
        )
    return recordings
