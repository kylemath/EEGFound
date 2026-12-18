"""Local N=40 P3 scaling curve (C05) for smaller checkpoints absent from Vulcan's offline hf_cache,
plus exact HuggingFace checkpoint revision hash logger (C23)."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.baselines import evaluate_feature_matrix
from benchmark.eeg_data import load_erpcore_task
from benchmark.foundation_models import extract_fm_features

RESULTS_DIR = Path("/Users/fulkanjou/EEGFound/results")
OUT_PATH = RESULTS_DIR / "p3_scaling_40sub_local.json"


def _clear_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _log_hf_revisions() -> dict[str, str]:
    """Read local HF cache commit hashes for all benchmarked FM repositories (C23)."""
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    repos = [
        "facebook/universal-brain-base",
        "facebook/universal-brain-small",
        "facebook/universal-brain-tiny",
        "facebook/universal-brain-xtiny",
        "brain-bzh/reve-large",
        "brain-bzh/reve-base",
        "PulpBio/LUNA",
        "braindecode/cbramod-pretrained",
        "braindecode/labram-pretrained",
    ]
    hashes: dict[str, str] = {}
    for repo in repos:
        ref_fp = hf_hub / f"models--{repo.replace('/', '--')}" / "refs" / "main"
        if ref_fp.exists():
            hashes[repo] = ref_fp.read_text().strip()
    return hashes


def main() -> None:
    out: dict[str, Any] = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"n_subjects": 40, "models": {}}
    recs = load_erpcore_task("P3", subjects=list(range(1, 41)))

    for mkey in ["ub_xtiny", "ub_tiny", "ub_small", "reve_base", "luna_base"]:
        if mkey in out["models"]:
            print(f"Skipping {mkey} (already saved).")
            continue
        print(f"\n--- Running N=40 P3 Scaling: {mkey} ---")
        fres = extract_fm_features(recs, model_key=mkey, tmin=0.0, duration=1.0, batch_size=24)
        rc = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="cross_subject")
        rw = evaluate_feature_matrix(fres["X_struct"], fres["y"], fres["subject_ids"], mode="within_subject")
        out["models"][mkey] = {
            "n_params": fres["n_params"],
            "cross_auroc": rc["auroc_mean"],
            "cross_std": rc["auroc_std"],
            "cross_per_sub": rc["per_subject_auroc"],
            "within_auroc": rw["auroc_mean"],
            "within_std": rw["auroc_std"],
            "within_per_sub": rw["per_subject_auroc"],
            "ms_per_trial": fres["ms_per_trial"],
        }
        print(f"  [{mkey:10s}] params={fres['n_params']:,} | Cross={rc['auroc_mean']:.4f} | Within={rw['auroc_mean']:.4f}")
        OUT_PATH.write_text(json.dumps(out, indent=2))
        _clear_mps()

    out["hf_checkpoint_revisions"] = _log_hf_revisions()
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print("DONE ->", OUT_PATH)


if __name__ == "__main__":
    main()
