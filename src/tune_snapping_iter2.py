"""
tune_snapping_iter2.py — Iteración 2: Optimización de Guided-NP en 2 etapas
===========================================================================
Etapa 1 (rápida): Precomputa (np_pred, ns_in) 1 vez por chart de validación y barre
  18 combinaciones de onset_threshold x {sub4, sub4+triplets, sub8}.
Etapa 2 (ablación completa con decode_guided_np cacheado):
  - I1_baseline (referencia de Iteración 1)
  - I2_thresh_grid (ganador de Etapa 1)
  - I2_antijack (+ min_same_lane_gap_ms=120.0 y recolección de gaps tap vs hold2)
  - I2_antijack_holds (+ hold_start_bias autocalibrado en P15, hold_end_bias=0.5)

Guarda resultados y gráficas en <run_dir>/snapping_eval_iter2/.
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import split_indices_by_song
from eval_snapping import (
    aggregate_variant_metrics,
    compute_chart_metrics,
    match_onset_timestamps,
)
from models import OsuModel
from snapping import (
    SnappingConfig,
    build_beat_grid,
    decode_guided_np,
    estimate_timing_from_tensors,
    measure_raw_structural_defects,
    pick_onset_peaks,
    prepare_ns_inputs,
    raw_events_to_notes_unmodified,
    snap_peaks_to_grid,
)

warnings.filterwarnings("ignore", message=".*tight_layout.*")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def save_fig(fig, out_dir: Path, name: str):
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p.name}")


def run_stage1_sweep(
    cached_charts: List[dict],
    thresholds: List[float],
    grids: List[Tuple[str, int, bool]],
    hamming_window: int = 3,
) -> Tuple[List[dict], dict]:
    """Barrido rápido sobre np_pred cacheado para (onset_threshold, subdivision, allow_triplets)."""
    rows: List[dict] = []

    for grid_name, sub, allow_tri in grids:
        for thresh in thresholds:
            cfg = SnappingConfig(
                enabled=True,
                mode="guided_np",
                snap_grid_subdivision=sub,
                allow_triplets=allow_tri,
                hamming_window=hamming_window,
                onset_threshold=float(thresh),
            )
            tp20 = fp20 = fn20 = 0
            tp45 = fp45 = fn45 = 0
            f1_20_list: List[float] = []
            chart_easy_f1 = 0.0
            chart_easy_heads = 0

            for ch in cached_charts:
                np_pred = ch["np_pred_np"]
                bl_ms = ch["beat_length_ms"]
                off_ms = ch["offset_ms"]
                dur_ms = ch["duration_ms"]
                num_frames = ch["num_frames"]
                gt_times = ch["gt_unique_times"]

                grid_times, _ = build_beat_grid(
                    duration_ms=dur_ms,
                    offset_ms=off_ms,
                    beat_length_ms=bl_ms,
                    subdivision=sub,
                    note_shift_ms=0.0,
                    allow_triplets=allow_tri,
                )
                peak_frames, peak_scores, _ = pick_onset_peaks(np_pred, bl_ms, cfg)
                snapped = snap_peaks_to_grid(
                    peak_frames=peak_frames,
                    peak_scores=peak_scores,
                    grid_times_ms=grid_times,
                    num_frames=num_frames,
                    beat_length_ms=bl_ms,
                    cfg=cfg,
                )
                pred_times = np.sort(np.asarray([v[0] for v in snapped.values()], dtype=np.float64))

                m20 = match_onset_timestamps(pred_times, gt_times, tol_ms=20.0)
                m45 = match_onset_timestamps(pred_times, gt_times, tol_ms=45.0)
                tp20 += m20["tp"]
                fp20 += m20["fp"]
                fn20 += m20["fn"]
                tp45 += m45["tp"]
                fp45 += m45["fp"]
                fn45 += m45["fn"]
                f1_20_list.append(m20["f1"])

                if ch["chart"] == "2215538-143-4":
                    chart_easy_f1 = m20["f1"]
                    chart_easy_heads = len(pred_times)

            p20 = tp20 / (tp20 + fp20) if (tp20 + fp20) > 0 else 0.0
            r20 = tp20 / (tp20 + fn20) if (tp20 + fn20) > 0 else 0.0
            f1_20 = (2.0 * p20 * r20 / (p20 + r20)) if (p20 + r20) > 0 else 0.0

            p45 = tp45 / (tp45 + fp45) if (tp45 + fp45) > 0 else 0.0
            r45 = tp45 / (tp45 + fn45) if (tp45 + fn45) > 0 else 0.0
            f1_45 = (2.0 * p45 * r45 / (p45 + r45)) if (p45 + r45) > 0 else 0.0

            rows.append(
                {
                    "grid_name": grid_name,
                    "subdivision": int(sub),
                    "allow_triplets": bool(allow_tri),
                    "onset_threshold": float(thresh),
                    "micro_precision_20ms": round(float(p20), 6),
                    "micro_recall_20ms": round(float(r20), 6),
                    "micro_f1_20ms": round(float(f1_20), 6),
                    "macro_f1_20ms": round(float(np.mean(f1_20_list)), 6),
                    "micro_precision_45ms": round(float(p45), 6),
                    "micro_recall_45ms": round(float(r45), 6),
                    "micro_f1_45ms": round(float(f1_45), 6),
                    "pred_unique_ticks": int(tp20 + fp20),
                    "gt_unique_ticks": int(tp20 + fn20),
                    "easy_2215538_143_4_f1_20ms": round(float(chart_easy_f1), 4),
                    "easy_2215538_143_4_ticks": int(chart_easy_heads),
                }
            )

    eligible = [r for r in rows if r["micro_precision_20ms"] >= 0.90]
    pool = eligible if eligible else rows
    best = max(pool, key=lambda r: (r["micro_f1_20ms"], r["micro_f1_45ms"]))
    return rows, best


def run_guided_pass(
    model: torch.nn.Module,
    cached_charts: List[dict],
    cfg: SnappingConfig,
    collect_hold_gaps: bool = False,
) -> Tuple[dict, List[dict], List[float]]:
    chart_metrics: List[dict] = []
    per_chart: List[dict] = []
    all_gaps: List[float] = []

    for ch in cached_charts:
        res = decode_guided_np(
            model=model,
            specs=None,
            beat_phases=None,
            beat_nums=None,
            difficulties=None,
            offset_ms=ch["offset_ms"],
            beat_length_ms=ch["beat_length_ms"],
            cfg=cfg,
            precomputed=ch["precomputed"],
            collect_hold_gaps=collect_hold_gaps,
        )
        if collect_hold_gaps and res.get("tap_vs_hold_gaps"):
            all_gaps.extend(res["tap_vs_hold_gaps"])

        m = compute_chart_metrics(
            notes=res["notes"],
            gt_notes=ch["gt_notes"],
            duration_s=ch["duration_s"],
            beat_length_ms=ch["beat_length_ms"],
        )
        chart_metrics.append(m)
        per_chart.append(
            {
                "chart": ch["chart"],
                "bpm": round(ch["bpm"], 2),
                "gt_heads": len(ch["gt_notes"]),
                "heads": m["total_heads"],
                "f1_20ms": round(m["m20"]["f1"], 4),
                "f1_45ms": round(m["m45"]["f1"], 4),
                "precision_20ms": round(m["m20"]["precision"], 4),
                "recall_20ms": round(m["m20"]["recall"], 4),
                "on_grid_pct": round(m["pct_on_grid"], 1),
                "minijack_rate_pct": m["minijack_rate_pct"],
                "hold_ratio_pct": round(m["hold_ratio_pct"], 2),
                "defects": sum(m["defects"].values()),
                "reassigned_minijacks": res["repairs"].get("reassigned_minijacks", 0),
                "unresolved_minijacks": res["repairs"].get("unresolved_minijacks", 0),
            }
        )

    agg = aggregate_variant_metrics(chart_metrics)
    return agg, per_chart, all_gaps


def plot_stage1_curves(rows: List[dict], best: dict, out_dir: Path):
    grids = [("sub4", "1/4 (stepCrochet)", "#1E88E5"), ("sub4_tri", "1/4 + Tresillos", "#8E24AA"), ("sub8", "1/8 (fusas)", "#FB8C00")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle("Iteración 2 Etapa 1 — Barrido de Umbral NP y Rejilla (11 charts de validación)", fontsize=13, fontweight="bold")

    metrics = [
        ("micro_f1_20ms", "Onset F1 (±20 ms)"),
        ("micro_precision_20ms", "Onset Precision (±20 ms)"),
        ("micro_recall_20ms", "Onset Recall (±20 ms)"),
    ]

    for ax, (m_key, title) in zip(axes, metrics):
        for g_name, label, col in grids:
            sub_rows = sorted([r for r in rows if r["grid_name"] == g_name], key=lambda r: r["onset_threshold"])
            xs = [r["onset_threshold"] for r in sub_rows]
            ys = [r[m_key] for r in sub_rows]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=label, color=col)

        bx = best["onset_threshold"]
        by = best[m_key]
        ax.scatter([bx], [by], s=110, color="#2E7D32", zorder=5, edgecolors="black", label=f"Ganador ({best['grid_name']}@{bx:.2f})")
        if m_key == "micro_precision_20ms":
            ax.axhline(0.90, color="red", linestyle="--", linewidth=1.0, alpha=0.7, label="Piso P>=0.90")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("onset_threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0.75, 1.01)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, "I2_01_threshold_grid_heatmap.png")


def plot_stage2_ablation(summary_map: Dict[str, dict], out_dir: Path):
    keys = ["GT", "I1_baseline", "I2_thresh_grid", "I2_antijack", "I2_antijack_holds"]
    labels = ["GT", "I1\nBase", "I2\nThresh+Grid", "I2\n+AntiJack", "I2\n+Holds"]
    colors = ["#EC407A", "#90A4AE", "#42A5F5", "#26A69A", "#FFA726"]

    fig, axes = plt.subplots(1, 4, figsize=(19, 5.0))
    fig.suptitle("Iteración 2 Etapa 2 — Ablación de Guided-NP vs Ground Truth", fontsize=13, fontweight="bold")

    # Panel 1: F1@20ms y F1@45ms
    x = np.arange(len(keys))
    f1_20 = [summary_map[k]["onset_tol_20ms"]["micro_f1"] for k in keys]
    f1_45 = [summary_map[k]["onset_tol_45ms"]["micro_f1"] for k in keys]
    b1 = axes[0].bar(x - 0.18, f1_20, 0.35, label="F1 @20ms", color="#1E88E5")
    b2 = axes[0].bar(x + 0.18, f1_45, 0.35, label="F1 @45ms", color="#43A047")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.75, 1.08)
    axes[0].set_title("Onset F1 (±20ms / ±45ms)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel 2: Minijack Rate %
    mj_vals = []
    mj_missing = []
    for k in keys:
        gp = summary_map[k]["gameplay_profile"]
        if "minijack_rate_pct" in gp and gp["minijack_rate_pct"] is not None:
            mj_vals.append(float(gp["minijack_rate_pct"]))
            mj_missing.append(False)
        else:
            mj_vals.append(0.0)
            mj_missing.append(True)
    y_mj_top = max(max(mj_vals) * 1.25, 5.0)
    bars_mj = axes[1].bar(labels, mj_vals, color=colors, width=0.58)
    for bar, val, miss in zip(bars_mj, mj_vals, mj_missing):
        txt = "N/A" if miss else f"{val:.1f}%"
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + y_mj_top * 0.025, txt, ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_ylim(0, y_mj_top)
    axes[1].set_title("Tasa Minijacks (<120 ms)", fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Hold Ratio %
    hold_vals = [float(summary_map[k]["gameplay_profile"]["hold_ratio_pct"]) for k in keys]
    y_h_top = max(max(hold_vals) * 1.25, 5.0)
    bars_h = axes[2].bar(labels, hold_vals, color=colors, width=0.58)
    for bar, val in zip(bars_h, hold_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + y_h_top * 0.025, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[2].set_ylim(0, y_h_top)
    axes[2].set_title("Hold Ratio (% notas sustain)", fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=8.5)
    axes[2].grid(axis="y", alpha=0.25)

    # Panel 4: Singles vs Jumps %
    singles = [float(summary_map[k]["gameplay_profile"]["chord_pct"]["1"]) for k in keys]
    jumps = [float(summary_map[k]["gameplay_profile"]["chord_pct"]["2"]) for k in keys]
    bs = axes[3].bar(x - 0.18, singles, 0.35, label="Singles (1K)", color="#29B6F6")
    bj = axes[3].bar(x + 0.18, jumps, 0.35, label="Jumps (2K)", color="#AB47BC")
    for bars in (bs, bj):
        for bar in bars:
            h = bar.get_height()
            axes[3].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, fontsize=8.5)
    axes[3].set_ylim(0, 105)
    axes[3].set_title("Singles vs Jumps (% ticks)", fontweight="bold")
    axes[3].grid(axis="y", alpha=0.25)
    axes[3].legend(fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, "I2_02_ablation_comparison.png")


def main():
    parser = argparse.ArgumentParser(description="Tuning Iteración 2 del algoritmo de snapping")
    parser.add_argument("--run-dir", type=str, default="runs/v2_l4_ft_full124")
    parser.add_argument("--cache-dir", type=str, default="converted_cache")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--minijack-gap-ms", type=float, default=120.0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "snapping_eval_iter2")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "run_config.json", "r", encoding="utf-8") as f:
        run_cfg = json.load(f)

    ckpt_path = run_dir / "bridge_export" / "best_finetuned.pt"
    bm_dir = cache_dir / "beatmap" / "4keys"
    au_dir = cache_dir / "audio"

    all_bm_fns = sorted(list(bm_dir.glob("*.pt")))
    _, val_idx, _, val_songs = split_indices_by_song(
        all_bm_fns,
        train_ratio=float(run_cfg["data"]["train_ratio"]),
        seed=int(run_cfg["experiment"]["seed"]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OsuModel(run_cfg["model"]).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    print(f"[ITER2] Precomputando (np_pred, ns_in) para {len(val_idx)} charts en {device}...")
    t_start = time.time()
    audio_cache: Dict[str, dict] = {}
    cached_charts: List[dict] = []
    gt_chart_metrics: List[dict] = []

    for idx in val_idx:
        bm_fn = all_bm_fns[idx]
        song_stem = bm_fn.stem.split("-")[0]
        bm_data = torch.load(bm_fn, map_location="cpu", weights_only=False)

        if song_stem not in audio_cache:
            au_data = torch.load(au_dir / f"{song_stem}.pt", map_location="cpu", weights_only=False)
            off_ms, bl_ms, bpm = estimate_timing_from_tensors(
                au_data["beat_phase"].numpy(), au_data["beat_num"].numpy()
            )
            audio_cache[song_stem] = {
                "au": au_data,
                "offset_ms": off_ms,
                "beat_length_ms": bl_ms,
                "bpm": bpm,
            }

        entry = audio_cache[song_stem]
        au = entry["au"]
        off_ms = entry["offset_ms"]
        bl_ms = entry["beat_length_ms"]
        bpm = entry["bpm"]

        specs = au["specs"]
        beat_phase = au["beat_phase"]
        beat_num = au["beat_num"]
        num_frames = int(specs.shape[1])
        duration_ms = num_frames * 10.0
        duration_s = duration_ms / 1000.0
        difficulty = float(bm_data["difficulty"])

        specs_in = specs.unsqueeze(0).to(device=device, dtype=torch.float32)
        bp_in = beat_phase.unsqueeze(0).to(device=device, dtype=torch.long)
        bn_in = beat_num.unsqueeze(0).to(device=device, dtype=torch.long)
        diff_in = torch.full((1, num_frames, 1), difficulty * 0.2, dtype=torch.float32, device=device)

        with torch.inference_mode():
            np_pred_t, ns_in = prepare_ns_inputs(model, specs_in, bp_in, bn_in, diff_in)

        grid_times_4, _ = build_beat_grid(duration_ms, off_ms, bl_ms, subdivision=4)
        gt_tensor = bm_data["beatmap"].numpy()
        gt_raw_events = [
            {"time_ms": float(row[0]), "lane": int(row[1]), "type": int(row[2]), "score": 1.0}
            for row in gt_tensor
            if 0.0 <= float(row[0]) <= duration_ms
        ]
        gt_notes = raw_events_to_notes_unmodified(gt_raw_events, grid_times_ms=grid_times_4)
        gt_defects = measure_raw_structural_defects(gt_raw_events, beat_length_ms=bl_ms)
        gt_m = compute_chart_metrics(gt_notes, gt_notes, duration_s, bl_ms, defects_override=gt_defects)
        gt_chart_metrics.append(gt_m)

        gt_unique_times = np.asarray(sorted({round(float(n.time_ms), 3) for n in gt_notes}), dtype=np.float64)
        cached_charts.append(
            {
                "chart": bm_fn.stem,
                "song_id": song_stem,
                "offset_ms": off_ms,
                "beat_length_ms": bl_ms,
                "bpm": bpm,
                "num_frames": num_frames,
                "duration_ms": duration_ms,
                "duration_s": duration_s,
                "precomputed": (np_pred_t, ns_in),
                "np_pred_np": np_pred_t[0].detach().cpu().numpy().astype(np.float64),
                "gt_notes": gt_notes,
                "gt_unique_times": gt_unique_times,
            }
        )

    gt_summary = aggregate_variant_metrics(gt_chart_metrics)
    print(f"[ITER2] Precomputación lista en {time.time() - t_start:.1f}s | GT Minijack={gt_summary['gameplay_profile']['minijack_rate_pct']:.2f}%")

    # ==================== ETAPA 1 ====================
    thresholds = [0.34, 0.38, 0.40, 0.42, 0.44, 0.4755]
    grids = [("sub4", 4, False), ("sub4_tri", 4, True), ("sub8", 8, False)]
    t_s1 = time.time()
    stage1_rows, best_s1 = run_stage1_sweep(cached_charts, thresholds, grids, hamming_window=3)
    print(f"\n[ETAPA 1] Barrido de 18 combinaciones completado en {time.time() - t_s1:.2f}s:")
    for r in stage1_rows:
        mark = " <-- BEST" if (r["grid_name"] == best_s1["grid_name"] and r["onset_threshold"] == best_s1["onset_threshold"]) else ""
        print(
            f"  {r['grid_name']:8s} @ t={r['onset_threshold']:.4f} | "
            f"F1@20={r['micro_f1_20ms']:.4f} (P={r['micro_precision_20ms']:.3f}, R={r['micro_recall_20ms']:.3f}) | "
            f"F1@45={r['micro_f1_45ms']:.4f} | Easy(143-4) F1={r['easy_2215538_143_4_f1_20ms']:.3f} ({r['easy_2215538_143_4_ticks']} ticks){mark}"
        )

    best_sub = int(best_s1["subdivision"])
    best_tri = bool(best_s1["allow_triplets"])
    best_thresh = float(best_s1["onset_threshold"])

    # ==================== ETAPA 2 ====================
    iter1_json_path = run_dir / "snapping_eval_iter1" / "snapping_comparison.json"
    if iter1_json_path.is_file():
        with open(iter1_json_path, "r", encoding="utf-8") as f:
            iter1_data = json.load(f)
        i1_baseline = iter1_data["summary"]["C_guided_np"]
        print("\n[ETAPA 2] I1_baseline cargado desde snapping_eval_iter1/snapping_comparison.json.")
    else:
        print("\n[ETAPA 2] Ejecutando I1_baseline...")
        cfg_i1 = SnappingConfig(
            snap_grid_subdivision=4,
            allow_triplets=False,
            hamming_window=3,
            onset_threshold=0.4755,
            chord_thinning=True,
            max_chord_size=2,
        )
        i1_baseline, _, _ = run_guided_pass(model, cached_charts, cfg_i1)

    print("[ETAPA 2] 1/3 Ejecutando I2_thresh_grid...")
    cfg_s2_1 = SnappingConfig(
        snap_grid_subdivision=best_sub,
        allow_triplets=best_tri,
        hamming_window=3,
        onset_threshold=best_thresh,
        chord_thinning=True,
        max_chord_size=2,
        min_same_lane_gap_ms=0.0,
        hold_start_bias=0.0,
    )
    i2_thresh_grid, pc_thresh_grid, _ = run_guided_pass(model, cached_charts, cfg_s2_1)

    print("[ETAPA 2] 2/3 Ejecutando I2_antijack (recolectando gaps tap vs hold2)...")
    cfg_s2_2 = SnappingConfig(
        snap_grid_subdivision=best_sub,
        allow_triplets=best_tri,
        hamming_window=3,
        onset_threshold=best_thresh,
        chord_thinning=True,
        max_chord_size=2,
        min_same_lane_gap_ms=float(args.minijack_gap_ms),
        hold_start_bias=0.0,
    )
    i2_antijack, pc_antijack, hold_gaps = run_guided_pass(
        model, cached_charts, cfg_s2_2, collect_hold_gaps=True
    )

    if hold_gaps:
        gaps_arr = np.asarray(hold_gaps, dtype=np.float64)
        gap_stats = {
            "count": int(len(gaps_arr)),
            "p10": round(float(np.percentile(gaps_arr, 10)), 4),
            "p15": round(float(np.percentile(gaps_arr, 15)), 4),
            "p20": round(float(np.percentile(gaps_arr, 20)), 4),
            "p50": round(float(np.percentile(gaps_arr, 50)), 4),
        }
        auto_hold_bias = float(np.clip(np.percentile(gaps_arr, 15), 0.5, 4.0))
    else:
        gap_stats = {"count": 0, "p10": 0.0, "p15": 1.5, "p20": 0.0, "p50": 0.0}
        auto_hold_bias = 1.5

    print(
        f"[ETAPA 2] Gaps tap-hold2 ({gap_stats['count']} onsets): "
        f"P10={gap_stats['p10']} P15={gap_stats['p15']} P20={gap_stats['p20']} P50={gap_stats['p50']} "
        f"-> auto_hold_bias={auto_hold_bias:.4f}"
    )

    print("[ETAPA 2] 3/3 Ejecutando I2_antijack_holds...")
    cfg_s2_3 = SnappingConfig(
        snap_grid_subdivision=best_sub,
        allow_triplets=best_tri,
        hamming_window=3,
        onset_threshold=best_thresh,
        chord_thinning=True,
        max_chord_size=2,
        min_same_lane_gap_ms=float(args.minijack_gap_ms),
        hold_start_bias=auto_hold_bias,
        hold_end_bias=0.5,
        max_hold_beats=4.0,
    )
    i2_antijack_holds, pc_antijack_holds, _ = run_guided_pass(model, cached_charts, cfg_s2_3)

    summary_map = {
        "GT": gt_summary,
        "I1_baseline": i1_baseline,
        "I2_thresh_grid": i2_thresh_grid,
        "I2_antijack": i2_antijack,
        "I2_antijack_holds": i2_antijack_holds,
    }

    print("\n==================== RESUMEN ABLACIÓN ITERACIÓN 2 ====================")
    for name in ("GT", "I1_baseline", "I2_thresh_grid", "I2_antijack", "I2_antijack_holds"):
        s = summary_map[name]
        gp = s["gameplay_profile"]
        ga = s["grid_alignment"]
        si = s["structural_integrity"]
        mj_str = f"{gp['minijack_rate_pct']:4.1f}%" if "minijack_rate_pct" in gp else "  N/A"
        print(
            f"{name:18s} | F1@20={s['onset_tol_20ms']['micro_f1']:.4f} "
            f"(P={s['onset_tol_20ms']['micro_precision']:.3f}, R={s['onset_tol_20ms']['micro_recall']:.3f}) | "
            f"F1@45={s['onset_tol_45ms']['micro_f1']:.4f} | "
            f"OnGrid={ga['pct_on_grid_lt_1ms']:5.1f}% | Def={si['total_defects']:2d} | "
            f"Heads={gp['total_heads']:5d} ({gp['heads_ratio_vs_gt']:.2f}x) | "
            f"MJ={mj_str} | Hold={gp['hold_ratio_pct']:5.1f}% | "
            f"1K/2K={gp['chord_pct']['1']}/{gp['chord_pct']['2']}%"
        )

    # Decidir ganador recomendado según criterios de calidad:
    # Mantener holds si F1@20ms no cae > 0.015 respecto a antijack y hold_ratio_pct está en [3%, 35%]
    f1_aj = i2_antijack["onset_tol_20ms"]["micro_f1"]
    f1_ajh = i2_antijack_holds["onset_tol_20ms"]["micro_f1"]
    h_pct = i2_antijack_holds["gameplay_profile"]["hold_ratio_pct"]
    use_holds = (f1_ajh >= f1_aj - 0.015) and (3.0 <= h_pct <= 35.0)
    winner_name = "I2_antijack_holds" if use_holds else "I2_antijack"

    recommended_hooks = {
        "snapping_enabled": True,
        "snapping_mode": "guided_np",
        "snap_grid_subdivision": best_sub,
        "allow_triplets": best_tri,
        "hamming_window": 3,
        "onset_threshold": best_thresh,
        "max_chord_size": 2,
        "chord_thinning": True,
        "min_same_lane_gap_ms": float(args.minijack_gap_ms),
        "hold_start_bias": round(auto_hold_bias, 4) if use_holds else 0.0,
        "hold_end_bias": 0.5 if use_holds else 0.0,
        "max_hold_beats": 4.0,
        "min_sustain_steps": 1.0,
        "min_release_gap_steps": 0.5,
        "jump_logit_penalty": 0.0,
        "max_heads_per_sec": None,
        "note_shift_ms": 0.0,
    }

    report = {
        "run_name": run_cfg["experiment"]["run_name"],
        "elapsed_s": round(time.time() - t_start, 2),
        "val_songs": val_songs,
        "val_charts_evaluated": len(val_idx),
        "stage1_sweep": stage1_rows,
        "stage1_best": best_s1,
        "tap_vs_hold_gap_stats": gap_stats,
        "stage2_summary": summary_map,
        "stage2_per_chart": {
            "I2_thresh_grid": pc_thresh_grid,
            "I2_antijack": pc_antijack,
            "I2_antijack_holds": pc_antijack_holds,
        },
        "winner_variant": winner_name,
        "recommended_future_hooks": recommended_hooks,
    }

    with open(out_dir / "iter2_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n[PLOTS] Generando figuras de Iteración 2...")
    plot_stage1_curves(stage1_rows, best_s1, out_dir)
    plot_stage2_ablation(summary_map, out_dir)
    print(f"\n[DONE] Resultados de Iteración 2 en {out_dir} | Ganador: {winner_name}")


if __name__ == "__main__":
    main()
