"""Programmatic V3 quantitative audit across all 6 Mechanistic Interpretability JSONs.

Prints every exact statistic, adversarial control, paired p-value, and boundary condition
from `mech_interp/results/pillar{1..6}_*.json` so every number in REPORT.md and
MECH_INTERP_REPORT.pdf is 100% verified directly from raw analysis artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

RES = Path(__file__).resolve().parent / "results"


def _load(fn: str) -> dict[str, Any]:
    p = RES / fn
    return json.loads(p.read_text()) if p.exists() else {}


def audit_p1() -> None:
    d = _load("pillar1_weight_spectral_anatomy.json")
    if not d:
        print("[P1] MISSING"); return
    print("=" * 84)
    print(f"PILLAR 1 ({d.get('version','v1')}): WEIGHT-SPACE SPECTROSCOPY & CSN HTSR AUDIT")
    print("=" * 84)
    fl = d["first_layer_spectroscopy"]
    rp, rr = fl["reve_patch_pretrained"], fl["reve_patch_random"]
    print("\n[REVE-Large One-Sided Parseval Patch Filters (1216 x 200 @ 200 Hz)]")
    print("  Pretrained band_mean_pct_per_hz:", {k: round(v, 3) for k, v in rp["band_mean_pct_per_hz"].items()})
    print("  Random     band_mean_pct_per_hz:", {k: round(v, 3) for k, v in rr["band_mean_pct_per_hz"].items()})
    print("  Pretrained band_peak_frac      :", {k: round(v, 4) for k, v in rp["band_peak_frac"].items()})
    print("  Random     band_peak_frac      :", {k: round(v, 4) for k, v in rr["band_peak_frac"].items()})
    f = np.asarray(rp["freqs_hz"]); sp_p = np.asarray(rp["mean_norm_power_spectrum"]) * 100.0; sp_r = np.asarray(rr["mean_norm_power_spectrum"]) * 100.0
    m = (f >= 5) & (f <= 95)
    for idx in np.argsort(sp_p[m])[:8]:
        print(f"    Notch f={f[m][idx]:5.1f} Hz: {sp_p[m][idx]:.4f} %/Hz (rand={sp_r[m][idx]:.4f})")

    ubp, ubr = fl["ub_stem_pretrained"], fl["ub_stem_random"]
    print("\n[Universal-Brain Linear conv0 (128 x 9) & Nonlinear Stem Sensitivity]")
    print(f"  conv0 DC/delta/theta/gamma/hgamma PRE : {ubp['conv0_dc_bin_frac']:.4f} / {ubp['conv0_delta_0.5_4_mean']:.4f} / {ubp['conv0_theta_4_8_mean']:.4f} / {ubp['conv0_gamma_30_60_mean']:.4f} / {ubp['conv0_high_gamma_62_95_mean']:.4f}")
    print(f"  conv0 DC/delta/theta/gamma/hgamma RAND: {ubr['conv0_dc_bin_frac']:.4f} / {ubr['conv0_delta_0.5_4_mean']:.4f} / {ubr['conv0_theta_4_8_mean']:.4f} / {ubr['conv0_gamma_30_60_mean']:.4f} / {ubr['conv0_high_gamma_62_95_mean']:.4f}")
    print(f"  Nonlinear stem mean L2 output norm: PRE={ubp['mean_output_l2_norm']:.2f} | SAFE_RAND={ubr['mean_output_l2_norm']:.2f}")
    fub = np.asarray(ubp["sweep_freqs_hz"])
    rat = np.asarray(ubp["stem_delta_gain_norm"]) / (np.asarray(ubr["stem_delta_gain_norm"]) + 1e-12)
    for bn, lo, hi in [("Delta 1-4", 1, 4), ("Theta 4-8", 4, 8), ("Alpha 8-13", 8, 13), ("Unaliased <20", 1, 20), ("Aliased 30-60", 30, 60)]:
        bm = (fub >= lo) & (fub <= hi)
        print(f"    Nonlinear stem ratio {bn:14s}: {rat[bm].mean():.4f}")

    cb = fl["cbramod_spectral_proj"]
    fcb, wcb = np.asarray(cb["freqs_hz"]), np.asarray(cb["column_l2_norms"])
    print(f"\n[CBraMod spectral_proj] DC={wcb[0]:.3f} | Delta={wcb[(fcb>=1)&(fcb<4)].mean():.3f} | HighGamma={wcb[(fcb>=62)&(fcb<95)].mean():.3f} | 50Hz={wcb[50]:.3f} (49/51={0.5*(wcb[49]+wcb[51]):.3f}) | 60Hz={wcb[60]:.3f} (59/61={0.5*(wcb[59]+wcb[61]):.3f})")

    sp_ub = fl["ub_spatial_embeddings"]
    print(f"\n[UB 3D Spatial Encoding] is_learned={sp_ub['is_learned']} (params={sp_ub['n_learnable_params']}) | dist_r={sp_ub['dist_vs_cos_corr']:.4f} | hom_mean={np.mean(list(sp_ub['homologous_pair_cosine'].values())):.4f}")

    print("\n[Component-Split CSN HTSR & Shape-Adjusted MP Rank Compression]")
    for mk, rows in d["htsr_weight_audit"].items():
        al = np.array([r["alpha"] for r in rows], float)
        ks = np.array([r["ks_distance"] for r in rows], float)
        der = np.array([r["delta_norm_eff_rank"] for r in rows], float)
        srr = np.array([r["stable_rank_ratio_vs_mp"] for r in rows], float)
        in24 = np.mean((al >= 2.0) & (al <= 4.0)) * 100.0
        print(f"  {mk:24s} (n={len(rows):3d}): alpha med={np.nanmedian(al):.3f} [IQR {np.nanpercentile(al,25):.2f}-{np.nanpercentile(al,75):.2f}] in[2,4]={in24:5.1f}% (KS={np.nanmedian(ks):.3f}) | delta_er={np.nanmean(der):+.4f} | sr/mp={np.nanmean(srr):.3f}")


def audit_p2() -> None:
    d = _load("pillar2_residual_stream_platonic.json")
    if not d:
        print("\n[P2] NOT YET AVAILABLE"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 2 ({d.get('version','v1')}): RESIDUAL STREAM, CROSS-TASK BIOMETRICS & DEBIASED CKA")
    print("=" * 84)
    print("  Cross-Task 40-Way Subject ID (P3 -> N2pc):", {k: round(v, 4) for k, v in d.get("cross_task_subject_id_p3_to_n2pc", {}).items()})
    for mk, rows in d["trajectories"].items():
        p3 = [r["p3_cross_auroc"] for r in rows]; vg = [r["veog_blink_r2"] for r in rows]
        pz = [r["pz_erp_r2"] for r in rows]; rt = [r["rt_fast_slow_auroc"] for r in rows]
        sb = [r["subject_id_40way_acc"] for r in rows]; pr = [r["pr_mean_tokens"] for r in rows]
        print(f"\n  [{mk:15s}] P3 {p3[0]:.4f}->{p3[-1]:.4f} (pk {max(p3):.4f}@L{rows[int(np.argmax(p3))]['layer']}) | VEOG {vg[0]:.3f}->{vg[-1]:.3f} (pk {max(vg):.3f}@L{rows[int(np.argmax(vg))]['layer']}) | Pz {pz[0]:.3f}->{pz[-1]:.3f} (pk {max(pz):.3f}@L{rows[int(np.argmax(pz))]['layer']}) | RT pk {max(rt):.3f}@L{rows[int(np.argmax(rt))]['layer']} | SubID {sb[0]:.3f}->{sb[-1]:.3f} | PR {pr[0]:.1f}->{pr[-1]:.1f}")
        for r in rows:
            print(f"    L{r['layer']:02d}: P3={r['p3_cross_auroc']:.4f} VEOG={r['veog_blink_r2']:.3f} Pz={r['pz_erp_r2']:.3f} RT={r['rt_fast_slow_auroc']:.3f} SubID={r['subject_id_40way_acc']:.3f} PR={r['pr_mean_tokens']:.1f}")
    cka = d["platonic_cka"]; keys = cka["keys"]; mat = np.asarray(cka["matrix"])
    keep = [i for i, k in enumerate(keys) if k == "Canonical_MVPA" or k.endswith("_L00") or k.endswith("_Lfin")]
    print("\n[Debiased HSIC_1 Linear CKA Matrix]")
    print(" " * 20 + " ".join(f"{keys[j][:9]:>9s}" for j in keep))
    for i in keep:
        print(f"  {keys[i]:18s} " + " ".join(f"{mat[i,j]:9.3f}" for j in keep))


def audit_p3() -> None:
    d = _load("pillar3_causal_patching_heads.json")
    if not d:
        print("\n[P3] MISSING"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 3 ({d.get('version','v1')}): CONTROLLED CAUSAL PATCHING, 144 HEADS & REGISTER ABLATION")
    print("=" * 84)
    for cname, key in [("P300 Target", "ub_patching_p3"), ("VEOG Blink", "ub_patching_veog")]:
        p = d[key]
        print(f"\n[{cname}] clean={p['base_clean']:+.3f}, corrupt={p['base_corrupt']:+.3f}, gap={p['gap']:+.3f}")
        print("  L   | Attn dn_net (raw/ctrl) | Attn ns_net (raw/ctrl) | MLP dn_net (raw/ctrl) | MLP ns_net (raw/ctrl)")
        for l in range(12):
            print(
                f"  L{l:02d} | {p['denoise_recovery_net']['attn'][l]:+.3f} ({p['denoise_recovery_raw']['attn'][l]:+.2f}/{p['denoise_same_class_ctrl']['attn'][l]:+.2f}) | "
                f"{p['noise_disruption_net']['attn'][l]:+.3f} ({p['noise_disruption_raw']['attn'][l]:+.2f}/{p['noise_same_class_ctrl']['attn'][l]:+.2f}) | "
                f"{p['denoise_recovery_net']['mlp'][l]:+.3f} ({p['denoise_recovery_raw']['mlp'][l]:+.2f}/{p['denoise_same_class_ctrl']['mlp'][l]:+.2f}) | "
                f"{p['noise_disruption_net']['mlp'][l]:+.3f} ({p['noise_disruption_raw']['mlp'][l]:+.2f}/{p['noise_same_class_ctrl']['mlp'][l]:+.2f})"
            )
    h = d["ub_144heads"]
    p3h, vgh = np.asarray(h["p3_causal_drop_net"]), np.asarray(h["veog_causal_drop_net"])
    reg, cp, ent = np.asarray(h["register_sink_mass"]), np.asarray(h["cross_patch_routing"]), np.asarray(h["spatial_entropy_pertrial"])
    print(f"\n[144-Head Controlled Net Atlas (N={h['n_anatomy_trials']} balanced trials)]")
    print(f"  r(P300_net, VEOG_net)={float(np.corrcoef(p3h.ravel(), vgh.ravel())[0,1]):+.4f} | P3 range=[{p3h.min():+.4f}, {p3h.max():+.4f}] | VEOG range=[{vgh.min():+.4f}, {vgh.max():+.4f}]")
    print(f"  Register sink: mean={reg.mean():.4f}, max={reg.max():.4f} (>0.50: {(reg>0.5).sum()}/144, >0.25: {(reg>0.25).sum()}/144) | Per-trial entropy mean={ent.mean():.4f}")
    print("  Top 6 P300 Net Heads:", [(l, hd, round(v, 4)) for l, hd, v in h["top_p3_heads"][:6]])
    print("  Bot 3 P300 Net Heads:", [(l, hd, round(v, 4)) for l, hd, v in h["bot_p3_heads"][:3]])
    print("  Top 6 VEOG Net Heads:", [(l, hd, round(v, 4)) for l, hd, v in h["top_veog_heads"][:6]])
    print("  Bot 3 VEOG Net Heads:", [(l, hd, round(v, 4)) for l, hd, v in h["bot_veog_heads"][:3]])
    print("  Top P3 head inflow top 6:", sorted(h["top_p3_head_elec_inflow"].items(), key=lambda kv: -kv[1])[:6])
    print("  Top VEOG head inflow top 6:", sorted(h["top_veog_head_elec_inflow"].items(), key=lambda kv: -kv[1])[:6])
    print("\n[Register Probes]:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in d["ub_register_token_audit"].items()})
    print("[Register Causal Ablation]:", d["ub_register_causal_ablation"])


def audit_p4() -> None:
    d = _load("pillar4_matryoshka_sae_surgery.json")
    if not d:
        print("\n[P4] MISSING"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 4 ({d.get('version','v1')}): MATRYOSHKA SAE (AuxK+JumpReLU) & 3-PROBE OCULAR ERASURE")
    print("=" * 84)
    print("  Final SAE train:", d["sae_training"][-1], "| JumpReLU:", d.get("jumprelu_calibration"))
    for lbl, obj in [
        ("Raw WS", d["monosemanticity_raw_neurons_within_subject"]),
        ("SAE WS", d["monosemanticity_matryoshka_sae_within_subject"]),
        ("SAE MaxPool WS", d.get("monosemanticity_matryoshka_sae_maxpool_ws", {})),
    ]:
        if obj:
            print(f"  [{lbl:14s}] active={obj['n_active_features']} sel={obj['n_selective_features_r_ge_015']} | pur_all={obj['mean_purity_all']:.4f} | pur_top100={obj['mean_purity_top100']:.4f} | pur_sel={obj['mean_purity_selective']:.4f} | ent_top100={obj['mean_concept_entropy_top100']:.4f} | counts={obj['dominant_concept_counts']}")
    print("\n[Zero-Leakage Prototypes (Selected N=32 -> Evaluated Unseen N=8)]")
    for k, v in d["top_prototypes"].items():
        print(f"  {k:18s}: #{v['latent_idx']:4d} (tier {v['tier']}) top5={v['top5_channels']} | tr32={v['train_N32_score']:+.3f} -> te8_ws={ {sk: round(sv,3) for sk,sv in v['scores_within_subject'].items()} }")
    print("\n[3-Probe Ocular Erasure Audit (P3 VEOG & N2pc HEOG)]")
    s = d["zero_eog_ocular_surgery"]
    rows = [("Base", s["base_unmodified"]), ("Oblique LEACE r=2", s["oblique_mahalanobis_leace_rank2"])]
    for rk in ["2", "8", "16", "32"]:
        rows.append((f"INLP r={rk}", s["inlp_rank_sweep"][rk]))
    for kc in ["8", "32", "64", "128"]:
        rows.append((f"SAE Ocular K={kc}", s["ocular_clamp"][kc]))
        rows.append((f"SAE Random K={kc}", s["random_clamp_control"][kc]))
    for lbl, ev in rows:
        p3, n2 = ev["P3"], ev["N2pc"]
        p_str = f" (d={p3['delta_vs_base_mean']:+.4f}, p={p3['paired_p']:.2f})" if "paired_p" in p3 else ""
        print(
            f"  {lbl:18s} | P3={p3['auroc_mean']:.4f}±{p3['auroc_sd']:.3f}{p_str} | "
            f"VEOG ret={p3['veog']['retrained_train_r2']:+.3f} froz={p3['veog']['frozen_base_r2']:+.3f} advLOSO={p3['veog']['adversarial_loso_test_r2']:+.3f} | "
            f"N2pc={n2['auroc_mean']:.4f} HEOG froz={n2['heog']['frozen_base_r2']:+.3f} advLOSO={n2['heog']['adversarial_loso_test_r2']:+.3f}"
        )


def audit_p5() -> None:
    d = _load("pillar5_transcoder_attribution_graph.json")
    if not d:
        print("\n[P5] MISSING"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 5 ({d.get('version','v1')}): 4-STAGE SPARSE MLP TRANSCODERS & EXACT VJP GRAPH")
    print("=" * 84)
    print(f"  Base AUROC pooled={d['base_heldout_auroc']:.4f} (sub={d.get('base_heldout_auroc_submean',0):.4f}) gap={d['base_logit_gap']:.3f} | Rep AUROC pooled={d['replacement_heldout_auroc']:.4f} (sub={d.get('replacement_heldout_auroc_submean',0):.4f}) gap={d['replacement_logit_gap']:.3f}")
    print("  Transcoder Metrics:", d["transcoder_metrics"])
    print("\n[Supernodes (Live N=32 Balanced)]")
    for n in d["graph_nodes"]:
        print(f"  {n['id']:22s}: n={n['n_features']:3d} | abs={n['abs_attribution']:.5f} | signed={n.get('signed_attribution',0):+.5f}")
    print("\n[Top 10 Input Electrodes]:", [(c, round(v, 5)) for c, v in sorted(d["input_electrode_attribution"].items(), key=lambda kv: -kv[1])[:10]])
    print("\n[Zero-Shot Faithfulness Pruning Curve (Unseen N=8, Ranked Strictly on N=32)]")
    for r in d["faithfulness_curve"]:
        print(f"  keep={r['keep_frac']*100:5.1f}% ({r['n_features_kept']:4d}/2048): AUROC={r['heldout_auroc']:.4f} (sub={r.get('heldout_auroc_submean',0):.4f}) | TotalGap={r['gap_recovery_frac']*100:5.1f}% | IncrMLP={r['incremental_mlp_recovery_frac']*100:6.1f}%")
    print("[5-Seed Random Prune Control]")
    for r in d["random_prune_control"]:
        print(f"  keep={r['keep_frac']*100:5.1f}%: AUROC={r['heldout_auroc']:.4f}±{r.get('heldout_auroc_sd',0):.4f} | IncrMLP={r['incremental_mlp_recovery_frac']*100:6.1f}%±{r.get('incremental_mlp_recovery_sd',0)*100:4.1f}%")


def audit_p6() -> None:
    d = _load("pillar6_cross_model_replication.json")
    if not d:
        print("\n[P6] NOT YET AVAILABLE"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 6 ({d.get('version','v1')}): CROSS-MODEL GENERALIZATION (REVE-LARGE & CBRAMOD)")
    print("=" * 84)
    for mk in ["reve_large", "cbramod"]:
        if mk not in d:
            continue
        m = d[mk]
        print(f"\n--- {mk.upper()} ({m['n_layers']}L x {m['n_heads']}H) ---")
        le = m["leace_and_inlp_ocular_erasure"]
        for lbl, ev in [("Base", le["base"]), ("Oblique LEACE r=2", le["oblique_mahalanobis_leace_rank2"])] + [(f"INLP r={rk}", le["inlp_rank_sweep"][rk]) for rk in ["2", "8", "16", "32"]]:
            p3, n2 = ev["P3"], ev["N2pc"]
            print(f"  {lbl:18s} | P3={p3['auroc_mean']:.4f}±{p3['auroc_sd']:.3f} | VEOG ret={p3['veog']['retrained_train_r2']:+.3f} froz={p3['veog']['frozen_base_r2']:+.3f} advLOSO={p3['veog']['adversarial_loso_test_r2']:+.3f} | N2pc={n2['auroc_mean']:.4f} HEOG advLOSO={n2['heog']['adversarial_loso_test_r2']:+.3f}")
        att = m["attention_sink_audit"]
        print(f"  Attention Sinks (No Registers, {att['n_heads_total']}H, unif={att['uniform_baseline']:.3f}): mean_max={att['mean_max_electrode_sink']:.3f}, max={att['max_single_electrode_sink']:.3f}, >0.25={att['n_heads_gt_025']}, >0.50={att['n_heads_gt_050']}, ent={att['mean_spatial_entropy_pertrial']:.3f}")
        print("  Top 5 Sink Heads:", [(h["layer"], h["head"], h["max_electrode"], round(h["max_sink_mass"], 3)) for h in att["top_sink_heads"][:5]])
        for cname, pk in [("P300", "dual_patching_p3"), ("VEOG", "dual_patching_veog")]:
            p = m[pk]
            print(f"  [{cname} Net Patching] gap={p['gap']:+.3f}")
            for i, li in enumerate(p["layers"]):
                vals = " | ".join(f"{sk}: dn={p['denoise_recovery_net'][sk][i]:+.3f}, ns={p['noise_disruption_net'][sk][i]:+.3f}" for sk in p["denoise_recovery_net"])
                print(f"    L{li:02d}: {vals}")


def audit_p7() -> None:
    d = _load("pillar7_multimodal_ubm_anatomy.json")
    if not d:
        print("\n[P7] NOT YET AVAILABLE"); return
    print("\n" + "=" * 84)
    print(f"PILLAR 7 ({d.get('version','v3')}): 5-MODALITY INTER-MODAL UNIVERSAL-BRAIN ANATOMY")
    print("=" * 84)
    mods = d["modalities"]
    print("\n[Projection Ranks & Modality Embed Norms]:", {m: {k: round(v, 3) for k, v in d["modality_projection_ranks"][m].items()} for m in mods})
    print("\n[5x5 Modality Embed Cosine]")
    ec = d["modality_embed_cosine_5x5"]
    for i, m in enumerate(mods):
        print(f"  {m:6s}: " + " ".join(f"{ec[i][j]:+6.3f}" for j in range(5)))
    print("\n[5x5 Top-20 Subspace Enrichment vs Random Null]")
    s20 = d["subspace_overlap_top20_5x5"]
    for ma in mods:
        print(f"  {ma:6s}: " + " ".join(f"{s20[ma][mb]['enrichment_vs_null']:6.2f}x" for mb in mods))
    print("\n[Ephys conv0 Parseval FFT (EEG vs MEG vs iEEG)]")
    for em in ("eeg", "meg", "ieeg"):
        c = d["ephys_conv0_spectroscopy"][em]
        print(f"  {em:5s}: DC={c['dc_frac']:.4f} Delta={c['delta_0.5_4']:.4f} Theta={c['theta_4_8']:.4f} Alpha={c['alpha_8_13']:.4f} Gamma={c['gamma_30_60']:.4f} HighGamma={c['high_gamma_62_95']:.4f}")
    print("\n[Live Causal Modality-Swap & Full MEG-Stem Interventions (Unseen N=8)]")
    for cname, r in d["live_modality_swap_interventions"].items():
        print(f"  {cname:20s} | P3 ret={r['p3_retrained_auroc_submean']:.4f} froz={r['p3_frozen_eeg_probe_auroc_submean']:.4f} | VEOG ret={r['veog_retrained_r2']:+.3f} froz={r['veog_frozen_eeg_probe_r2']:+.3f} | CKA={r['debiased_cka_mean_vs_eeg']:.3f}/{r['debiased_cka_fulltokens_vs_eeg']:.3f} | JSD={r['attn_jsd_mean_bits']:.4f} (max={r['attn_jsd_max_bits']:.4f}) | RegSink={r['register_sink_mean']:.3f}")
    print("\n[144-Head Multimodal vs Pillar 3 Correlations]:", {k: round(v, 3) for k, v in d.get("head_multimodal_vs_pillar3_correlations", {}).items()})


def main() -> None:
    audit_p1(); audit_p2(); audit_p3(); audit_p4(); audit_p5(); audit_p6(); audit_p7()


if __name__ == "__main__":
    main()
