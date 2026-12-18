"""Verify largest EEG foundation models load cleanly and run on Apple MPS / CPU."""

from __future__ import annotations

import time
import torch
from braindecode.models import CBraMod, LUNA, Labram, REVE
from universal_brain import load_encoder


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Testing on device: {device}")

    # 1. Universal Brain Base
    t0 = time.perf_counter()
    ub = load_encoder("base", device="eeg").eval().to(device)
    x = torch.randn(2, 30, 200, device=device)
    pos = torch.randn(2, 30, 3, device=device) * 0.08
    with torch.no_grad():
        out = ub(x=x, channel_positions=pos)
    print(f"[OK] Universal-Brain-Base: {count_params(ub)/1e6:.2f}M params | out={tuple(out.shape)} | {time.perf_counter()-t0:.1f}s")
    del ub

    # 2. REVE-Large (~400M)
    t0 = time.perf_counter()
    reve = REVE.from_pretrained("brain-bzh/reve-large", n_outputs=2, n_chans=30, n_times=200)
    reve = reve.eval().to(device)
    with torch.no_grad():
        out = reve(x, pos=pos, return_features=True)
    f = out["features"] if isinstance(out, dict) else out
    print(f"[OK] REVE-Large: {count_params(reve)/1e6:.2f}M params | out={tuple(f.shape)} | keys={list(out.keys()) if isinstance(out, dict) else None} | {time.perf_counter()-t0:.1f}s")
    del reve

    # 3. LUNA-Huge (~311M)
    t0 = time.perf_counter()
    luna = LUNA.from_pretrained(
        "PulpBio/LUNA",
        filename="LUNA_huge.safetensors",
        n_outputs=2,
        n_chans=30,
        n_times=280,
        patch_size=40,
        embed_dim=128,
        num_heads=2,
        depth=24,
        num_queries=8,
    )
    luna = luna.eval().to(device)
    x256 = torch.randn(2, 30, 280, device=device)
    with torch.no_grad():
        out = luna(x256, pos=pos, return_features=True)
    f = out["features"]
    print(f"[OK] LUNA-Huge: {count_params(luna)/1e6:.2f}M params | out={tuple(f.shape)} | {time.perf_counter()-t0:.1f}s")
    del luna

    # 4. CBraMod (~5M)
    t0 = time.perf_counter()
    cbramod = CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=2, n_chans=30, n_times=200)
    cbramod = cbramod.eval().to(device)
    with torch.no_grad():
        out = cbramod(x, return_features=True)
    f = out["features"]
    print(f"[OK] CBraMod: {count_params(cbramod)/1e6:.2f}M params | out={tuple(f.shape)} | {time.perf_counter()-t0:.1f}s")
    del cbramod

    # 5. LaBraM (~5.8M)
    t0 = time.perf_counter()
    labram = Labram.from_pretrained(
        "braindecode/labram-pretrained",
        n_outputs=0,
        n_chans=30,
        n_times=200,
        use_mean_pooling=False,
    )
    labram = labram.eval().to(device)
    ch_names = ["FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7",
                "PO3", "O1", "OZ", "PZ", "CPZ", "FP2", "FZ", "F4", "F8", "FC4",
                "FCZ", "CZ", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2"]
    with torch.no_grad():
        out = labram(x, ch_names=ch_names, return_features=True)
    f = out["features"]
    print(f"[OK] LaBraM: {count_params(labram)/1e6:.2f}M params | out={tuple(f.shape)} | tokens={tuple(out['tokens'].shape) if 'tokens' in out else None} | {time.perf_counter()-t0:.1f}s")
    del labram

    if device.type == "mps":
        torch.mps.empty_cache()
    print("ALL 5 FOUNDATION MODELS VERIFIED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
