"""
eval_snapping.py — Evaluacion comparativa A (Raw) vs B (Post-Hoc) vs C (Guided-NP)
===================================================================================
Evalua el algoritmo de snapping sobre el mismo split determinista por cancion de
`v2_l4_ft_full124` (11 charts / 6 canciones de validacion), comparando contra
el Ground Truth exacto (.osu -> beatmap tensor en ms).

Genera en <run_dir>/snapping_eval_iter1/:
  - snapping_comparison.json
  - S01_abc_metrics_comparison.png
  - S02_chord_and_lane_profile.png
  - S03_structural_integrity_and_nps.png
"""

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import split_indices_by_song
from models import OsuModel
from snapping import (
    NoteEvent,
    SnappingConfig,
    build_beat_grid,
    compute_minijack_stats,
    decode_guided_np,
    decode_raw_and_posthoc,
    estimate_timing_from_tensors,
    measure_raw_structural_defects,
    raw_events_to_notes_unmodified,
)

warnings.filterwarnings("ignore", message=".*tight_layout.*")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def match_onset_timestamps(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    tol_ms: float,
) -> Dict[str, float]:
    """Emparejamiento 1-a-1 exacto en 1D sobre timestamps unicos ordenados."""
    p = np.sort(np.asarray(pred_times, dtype=np.float64))
    g = np.sort(np.asarray(gt_times, dtype=np.float64))
    i = 0
    j = 0
    tp = 0
    while i < len(p) and j < len(g):
        diff = p[i] - g[j]
        if abs(diff) <= tol_ms + 1e-9:
            tp += 1
            i += 1
            j += 1
        elif diff < -tol_ms:
            i += 1
        else:
            j += 1

    fp = len(p) - tp
    fn = len(g) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }


def _unique_head_times(notes: List[NoteEvent]) -> np.ndarray:
    if not notes:
        return np.zeros(0, dtype=np.float64)
    uniq = sorted({round(float(n.time_ms), 3) for n in notes})
    return np.asarray(uniq, dtype=np.float64)


def _peak_nps_1s(notes: List[NoteEvent]) -> float:
    if not notes:
        return 0.0
    times = sorted(float(n.time_ms) for n in notes)
    left = 0
    best = 0
    for right, t in enumerate(times):
        while times[left] < t - 1000.0 + 1e-6:
            left += 1
        best = max(best, right - left + 1)
    return float(best)


def _notes_to_events(notes: List[NoteEvent]) -> List[dict]:
    evs: List[dict] = []
    for n in notes:
        if n.sustain_ms > 0.0:
            evs.append({"time_ms": float(n.time_ms), "lane": int(n.lane), "type": 2})
            evs.append({"time_ms": float(n.time_ms + n.sustain_ms), "lane": int(n.lane), "type": 3})
        else:
            evs.append({"time_ms": float(n.time_ms), "lane": int(n.lane), "type": 1})
    return evs


def compute_chart_metrics(
    notes: List[NoteEvent],
    gt_notes: List[NoteEvent],
    duration_s: float,
    beat_length_ms: float,
    defects_override: Optional[Dict[str, int]] = None,
) -> dict:
    pred_times = _unique_head_times(notes)
    gt_times = _unique_head_times(gt_notes)

    m20 = match_onset_timestamps(pred_times, gt_times, tol_ms=20.0)
    m45 = match_onset_timestamps(pred_times, gt_times, tol_ms=45.0)

    errs = np.asarray([float(n.grid_error_ms) for n in notes], dtype=np.float64)
    if len(errs) > 0:
        grid_med = float(np.median(errs))
        grid_p95 = float(np.percentile(errs, 95))
        pct_on_grid = float(np.mean(errs < 1.0) * 100.0)
    else:
        grid_med = 0.0
        grid_p95 = 0.0
        pct_on_grid = 0.0

    if defects_override is not None:
        defects = {k: int(v) for k, v in defects_override.items()}
    else:
        defects = measure_raw_structural_defects(_notes_to_events(notes), beat_length_ms=beat_length_ms)

    lane_counts = Counter(int(n.lane) for n in notes)
    total_heads = len(notes)
    lane_pct = [
        (lane_counts.get(l, 0) / total_heads * 100.0) if total_heads > 0 else 0.0
        for l in range(4)
    ]
    lane_max_dev = max(abs(p - 25.0) for p in lane_pct) if total_heads > 0 else 25.0

    chord_groups = Counter(round(float(n.time_ms), 3) for n in notes)
    size_counts = Counter(min(4, sz) for sz in chord_groups.values())
    num_chords = len(chord_groups)
    chord_pct = {
        sz: ((size_counts.get(sz, 0) / num_chords * 100.0) if num_chords > 0 else 0.0)
        for sz in (1, 2, 3, 4)
    }

    hold_count = sum(1 for n in notes if n.sustain_ms > 0.0)
    hold_ratio = (hold_count / total_heads * 100.0) if total_heads > 0 else 0.0
    mean_nps = total_heads / max(duration_s, 1e-6)
    peak_nps = _peak_nps_1s(notes)
    mj_stats = compute_minijack_stats(notes, gap_ms=120.0)

    return {
        "m20": m20,
        "m45": m45,
        "grid_errors_ms": errs,
        "grid_med_ms": grid_med,
        "grid_p95_ms": grid_p95,
        "pct_on_grid": pct_on_grid,
        "defects": defects,
        "lane_counts": [lane_counts.get(l, 0) for l in range(4)],
        "lane_pct": lane_pct,
        "lane_max_dev": float(lane_max_dev),
        "chord_counts": {sz: size_counts.get(sz, 0) for sz in (1, 2, 3, 4)},
        "chord_pct": chord_pct,
        "total_heads": int(total_heads),
        "gt_total_heads": int(len(gt_notes)),
        "hold_count": int(hold_count),
        "hold_ratio_pct": float(hold_ratio),
        "minijack_count": int(mj_stats["minijack_count"]),
        "minijack_rate_pct": float(mj_stats["minijack_rate_pct"]),
        "mean_nps": float(mean_nps),
        "peak_nps_1s": float(peak_nps),
        "duration_s": float(duration_s),
    }


def aggregate_variant_metrics(chart_metrics: List[dict]) -> dict:
    if not chart_metrics:
        return {}

    def _agg_match(key: str) -> dict:
        tp = sum(m[key]["tp"] for m in chart_metrics)
        fp = sum(m[key]["fp"] for m in chart_metrics)
        fn = sum(m[key]["fn"] for m in chart_metrics)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        macro_f1 = float(np.mean([m[key]["f1"] for m in chart_metrics]))
        macro_p = float(np.mean([m[key]["precision"] for m in chart_metrics]))
        macro_r = float(np.mean([m[key]["recall"] for m in chart_metrics]))
        return {
            "micro_tp": int(tp),
            "micro_fp": int(fp),
            "micro_fn": int(fn),
            "micro_precision": round(float(prec), 6),
            "micro_recall": round(float(rec), 6),
            "micro_f1": round(float(f1), 6),
            "macro_precision": round(macro_p, 6),
            "macro_recall": round(macro_r, 6),
            "macro_f1": round(macro_f1, 6),
        }

    all_errs = np.concatenate([m["grid_errors_ms"] for m in chart_metrics if len(m["grid_errors_ms"]) > 0])
    if len(all_errs) > 0:
        grid_med = float(np.median(all_errs))
        grid_p95 = float(np.percentile(all_errs, 95))
        pct_on_grid = float(np.mean(all_errs < 1.0) * 100.0)
    else:
        grid_med = grid_p95 = pct_on_grid = 0.0

    defect_keys = ("orphan_hold_starts", "orphan_hold_ends", "micro_holds", "same_lane_overlaps")
    defects_sum = {k: int(sum(m["defects"][k] for m in chart_metrics)) for k in defect_keys}
    defects_sum["total_defects"] = int(sum(defects_sum.values()))

    lane_totals = [sum(m["lane_counts"][l] for m in chart_metrics) for l in range(4)]
    total_heads = sum(m["total_heads"] for m in chart_metrics)
    gt_total_heads = sum(m["gt_total_heads"] for m in chart_metrics)
    lane_pct = [round((c / total_heads * 100.0) if total_heads > 0 else 0.0, 2) for c in lane_totals]
    lane_max_dev = round(max(abs(p - 25.0) for p in lane_pct) if total_heads > 0 else 25.0, 2)

    chord_totals = {sz: sum(m["chord_counts"][sz] for m in chart_metrics) for sz in (1, 2, 3, 4)}
    num_chords = sum(chord_totals.values())
    chord_pct = {
        str(sz): round((chord_totals[sz] / num_chords * 100.0) if num_chords > 0 else 0.0, 2)
        for sz in (1, 2, 3, 4)
    }

    hold_total = sum(m["hold_count"] for m in chart_metrics)
    mj_total = sum(m.get("minijack_count", 0) for m in chart_metrics)
    total_dur = sum(m["duration_s"] for m in chart_metrics)

    return {
        "onset_tol_20ms": _agg_match("m20"),
        "onset_tol_45ms": _agg_match("m45"),
        "grid_alignment": {
            "median_error_ms": round(grid_med, 4),
            "p95_error_ms": round(grid_p95, 4),
            "pct_on_grid_lt_1ms": round(pct_on_grid, 2),
        },
        "structural_integrity": defects_sum,
        "gameplay_profile": {
            "total_heads": int(total_heads),
            "gt_total_heads": int(gt_total_heads),
            "heads_ratio_vs_gt": round(total_heads / max(gt_total_heads, 1), 4),
            "hold_ratio_pct": round((hold_total / max(total_heads, 1)) * 100.0, 2),
            "minijack_count": int(mj_total),
            "minijack_rate_pct": round((mj_total / max(total_heads, 1)) * 100.0, 2),
            "mean_nps_weighted": round(total_heads / max(total_dur, 1e-6), 3),
            "mean_nps_macro": round(float(np.mean([m["mean_nps"] for m in chart_metrics])), 3),
            "peak_nps_1s_mean": round(float(np.mean([m["peak_nps_1s"] for m in chart_metrics])), 2),
            "peak_nps_1s_max": round(float(np.max([m["peak_nps_1s"] for m in chart_metrics])), 2),
            "lane_pct": lane_pct,
            "lane_max_dev_from_25_pct": lane_max_dev,
            "chord_pct": chord_pct,
        },
    }


def save_fig(fig, out_dir: Path, name: str):
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p.name}")


def plot_s01_metrics(summary: dict, out_dir: Path):
    variants = ["A_raw", "B_posthoc", "C_guided_np"]
    labels = ["A: Raw\n(Control)", "B: Post-Hoc\n(+Sanit LN)", "C: Guided-NP\n(+Hamming+Mask)"]
    colors = ["#90A4AE", "#42A5F5", "#4CAF50"]

    f1_20 = [summary[v]["onset_tol_20ms"]["micro_f1"] for v in variants]
    f1_45 = [summary[v]["onset_tol_45ms"]["micro_f1"] for v in variants]
    on_grid = [summary[v]["grid_alignment"]["pct_on_grid_lt_1ms"] for v in variants]
    p95_err = [summary[v]["grid_alignment"]["p95_error_ms"] for v in variants]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    fig.suptitle("Iteración 1 Snapping — Comparativa A vs B vs C (11 charts de validación)", fontsize=13, fontweight="bold")

    panels = [
        (axes[0], f1_20, "Onset F1 (±20 ms DDC)", (0, 1.05), "{:.3f}"),
        (axes[1], f1_45, "Onset F1 (±45 ms Sick FNF)", (0, 1.05), "{:.3f}"),
        (axes[2], on_grid, "% Notas On-Grid (< 1 ms)", (0, 112), "{:.1f}%"),
        (axes[3], p95_err, "Error Rejilla P95 (ms, menor=mejor)", (0, max(p95_err + [10.0]) * 1.22), "{:.2f}"),
    ]

    for ax, vals, title, ylim, fmt in panels:
        bars = ax.bar(labels, vals, color=colors, width=0.58)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", labelsize=8.5)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (ylim[1] - ylim[0]) * 0.02,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    save_fig(fig, out_dir, "S01_abc_metrics_comparison.png")


def plot_s02_profile(summary: dict, out_dir: Path):
    order = ["GT", "A_raw", "B_posthoc", "C_guided_np"]
    names = ["Ground Truth", "A: Raw", "B: Post-Hoc", "C: Guided-NP"]
    colors = ["#EC407A", "#90A4AE", "#42A5F5", "#4CAF50"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    fig.suptitle("Perfil de Jugabilidad FNF — Acordes y Balance de Carriles 4K", fontsize=13, fontweight="bold")

    # Panel 1: Singles / Jumps / Hands / Quads
    chord_keys = ["1", "2", "3", "4"]
    chord_labels = ["Singles (1K)", "Jumps (2K)", "Hands (3K)", "Quads (4K)"]
    x = np.arange(len(chord_keys))
    w = 0.19
    for idx, (vk, name, col) in enumerate(zip(order, names, colors)):
        vals = [summary[vk]["gameplay_profile"]["chord_pct"][ck] for ck in chord_keys]
        offset = (idx - 1.5) * w
        bars = axes[0].bar(x + offset, vals, w, label=name, color=col)
        for bar, v in zip(bars, vals):
            if v >= 1.0:
                axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(chord_labels)
    axes[0].set_ylabel("% de ticks con notas")
    axes[0].set_title("Distribución de Acordes")
    axes[0].set_ylim(0, 108)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Balance de carriles L0-L3
    xl = np.arange(4)
    lane_labels = ["L0 (Left)", "L1 (Down)", "L2 (Up)", "L3 (Right)"]
    for idx, (vk, name, col) in enumerate(zip(order, names, colors)):
        vals = summary[vk]["gameplay_profile"]["lane_pct"]
        offset = (idx - 1.5) * w
        axes[1].bar(xl + offset, vals, w, label=name, color=col)
    axes[1].axhline(25.0, color="black", linestyle="--", linewidth=1.1, alpha=0.65, label="Ideal 25%")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(lane_labels)
    axes[1].set_ylabel("% de notas por carril")
    axes[1].set_title("Balance de Carriles 4K")
    axes[1].set_ylim(0, 42)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    save_fig(fig, out_dir, "S02_chord_and_lane_profile.png")


def plot_s03_integrity_and_nps(summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    fig.suptitle("Integridad Estructural (Holds/Overlaps) y Densidad NPS", fontsize=13, fontweight="bold")

    # Panel 1: Defectos estructurales
    v_keys = ["A_raw", "B_posthoc", "C_guided_np"]
    v_names = ["A: Raw", "B: Post-Hoc", "C: Guided-NP"]
    defect_keys = ["orphan_hold_starts", "orphan_hold_ends", "micro_holds", "same_lane_overlaps"]
    defect_labels = ["Holds sin cierre", "Cierres huérfanos", "Micro-holds", "Solapamientos"]
    x = np.arange(len(defect_keys))
    w = 0.25
    max_def = max(
        (summary[vk]["structural_integrity"][dk] for vk in v_keys for dk in defect_keys),
        default=0,
    )
    y_top = max(float(max_def) * 1.25, 1.0)
    for idx, (vk, vn, col) in enumerate(zip(v_keys, v_names, ["#90A4AE", "#42A5F5", "#4CAF50"])):
        vals = [summary[vk]["structural_integrity"][dk] for dk in defect_keys]
        bars = axes[0].bar(x + (idx - 1) * w, vals, w, label=vn, color=col)
        for bar, val in zip(bars, vals):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + y_top * 0.025,
                str(val),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(defect_labels, fontsize=8.5)
    axes[0].set_ylabel("Cantidad total en validación")
    axes[0].set_title("Defectos Estructurales Detectados (objetivo = 0)")
    axes[0].set_ylim(0, y_top)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    # Panel 2: NPS medio y pico
    order = ["GT", "A_raw", "B_posthoc", "C_guided_np"]
    names = ["Ground Truth", "A: Raw", "B: Post-Hoc", "C: Guided-NP"]
    mean_nps = [summary[k]["gameplay_profile"]["mean_nps_weighted"] for k in order]
    peak_nps = [summary[k]["gameplay_profile"]["peak_nps_1s_mean"] for k in order]
    x2 = np.arange(len(order))
    b1 = axes[1].bar(x2 - 0.18, mean_nps, 0.35, label="NPS Medio (ponderado)", color="#26A69A")
    b2 = axes[1].bar(x2 + 0.18, peak_nps, 0.35, label="NPS Pico 1s (promedio charts)", color="#FF7043")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Notas por segundo (NPS)")
    axes[1].set_title("Densidad Rítmica vs Ground Truth")
    axes[1].set_ylim(0, max(peak_nps + [10.0]) * 1.2)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()

    plt.tight_layout()
    save_fig(fig, out_dir, "S03_structural_integrity_and_nps.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluación comparativa A/B/C del algoritmo de snapping")
    parser.add_argument("--run-dir", type=str, default="runs/v2_l4_ft_full124")
    parser.add_argument("--cache-dir", type=str, default="converted_cache")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--subdivision", type=int, default=4)
    parser.add_argument("--hamming-window", type=int, default=3)
    parser.add_argument("--onset-threshold", type=float, default=0.4755)
    parser.add_argument("--max-chord-size", type=int, default=2)
    parser.add_argument("--note-shift-ms", type=float, default=0.0)
    parser.add_argument("--allow-triplets", action="store_true")
    parser.add_argument("--min-same-lane-gap-ms", type=float, default=0.0)
    parser.add_argument("--hold-start-bias", type=float, default=0.0)
    parser.add_argument("--hold-end-bias", type=float, default=0.0)
    parser.add_argument("--jump-logit-penalty", type=float, default=0.0)
    parser.add_argument("--max-charts", type=int, default=0, help="0 = evaluar todos los charts de validacion")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "snapping_eval_iter1")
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
    if args.max_charts > 0:
        val_idx = val_idx[: args.max_charts]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OsuModel(run_cfg["model"]).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    cfg_posthoc = SnappingConfig(
        enabled=True,
        mode="posthoc",
        snap_grid_subdivision=args.subdivision,
        allow_triplets=args.allow_triplets,
        hamming_window=args.hamming_window,
        onset_threshold=args.onset_threshold,
        chord_thinning=True,
        max_chord_size=args.max_chord_size,
        min_sustain_steps=1.0,
        min_release_gap_steps=0.5,
        max_heads_per_sec=None,
        note_shift_ms=args.note_shift_ms,
    )
    cfg_guided = SnappingConfig(
        enabled=True,
        mode="guided_np",
        snap_grid_subdivision=args.subdivision,
        allow_triplets=args.allow_triplets,
        hamming_window=args.hamming_window,
        onset_threshold=args.onset_threshold,
        chord_thinning=True,
        max_chord_size=args.max_chord_size,
        min_sustain_steps=1.0,
        min_release_gap_steps=0.5,
        max_heads_per_sec=None,
        note_shift_ms=args.note_shift_ms,
        min_same_lane_gap_ms=args.min_same_lane_gap_ms,
        hold_start_bias=args.hold_start_bias,
        hold_end_bias=args.hold_end_bias,
        jump_logit_penalty=args.jump_logit_penalty,
    )

    print(f"[SNAPPING EVAL] Device={device} | Val charts={len(val_idx)} ({len(val_songs)} canciones)")
    print(
        f"[CFG] sub={args.subdivision} | hamming={args.hamming_window} | "
        f"thresh={args.onset_threshold:.4f} | max_chord={args.max_chord_size} | triplets={args.allow_triplets}"
    )

    audio_cache: Dict[str, dict] = {}
    variant_lists: Dict[str, List[dict]] = {"GT": [], "A_raw": [], "B_posthoc": [], "C_guided_np": []}
    per_chart_rows: List[dict] = []

    t0 = time.time()
    for pos_i, idx in enumerate(val_idx, start=1):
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
        offset_ms = entry["offset_ms"]
        beat_length_ms = entry["beat_length_ms"]
        bpm = entry["bpm"]

        specs = au["specs"]
        beat_phase = au["beat_phase"]
        beat_num = au["beat_num"]
        num_frames = int(specs.shape[1])
        duration_s = (num_frames * 10.0) / 1000.0
        duration_ms = num_frames * 10.0
        difficulty = float(bm_data["difficulty"])

        specs_in = specs.unsqueeze(0).to(device=device, dtype=torch.float32)
        bp_in = beat_phase.unsqueeze(0).to(device=device, dtype=torch.long)
        bn_in = beat_num.unsqueeze(0).to(device=device, dtype=torch.long)
        diff_in = torch.full((1, num_frames, 1), difficulty * 0.2, dtype=torch.float32, device=device)

        grid_times, _ = build_beat_grid(
            duration_ms=duration_ms,
            offset_ms=offset_ms,
            beat_length_ms=beat_length_ms,
            subdivision=args.subdivision,
            note_shift_ms=args.note_shift_ms,
            allow_triplets=args.allow_triplets,
        )

        gt_tensor = bm_data["beatmap"].numpy()
        gt_raw_events = [
            {"time_ms": float(row[0]), "lane": int(row[1]), "type": int(row[2]), "score": 1.0}
            for row in gt_tensor
            if 0.0 <= float(row[0]) <= duration_ms
        ]
        gt_notes = raw_events_to_notes_unmodified(gt_raw_events, grid_times_ms=grid_times)
        gt_defects = measure_raw_structural_defects(gt_raw_events, beat_length_ms=beat_length_ms)

        res_ab = decode_raw_and_posthoc(
            model, specs_in, bp_in, bn_in, diff_in, offset_ms, beat_length_ms, cfg_posthoc
        )
        res_c = decode_guided_np(
            model, specs_in, bp_in, bn_in, diff_in, offset_ms, beat_length_ms, cfg_guided
        )

        m_gt = compute_chart_metrics(gt_notes, gt_notes, duration_s, beat_length_ms, defects_override=gt_defects)
        m_a = compute_chart_metrics(
            res_ab["raw_notes"], gt_notes, duration_s, beat_length_ms, defects_override=res_ab["raw_defects"]
        )
        m_b = compute_chart_metrics(res_ab["posthoc_notes"], gt_notes, duration_s, beat_length_ms)
        m_c = compute_chart_metrics(res_c["notes"], gt_notes, duration_s, beat_length_ms)

        variant_lists["GT"].append(m_gt)
        variant_lists["A_raw"].append(m_a)
        variant_lists["B_posthoc"].append(m_b)
        variant_lists["C_guided_np"].append(m_c)

        per_chart_rows.append(
            {
                "chart": bm_fn.stem,
                "song_id": song_stem,
                "bpm": round(bpm, 2),
                "offset_ms": round(offset_ms, 2),
                "duration_s": round(duration_s, 2),
                "gt_heads": len(gt_notes),
                "A_raw": {
                    "heads": len(res_ab["raw_notes"]),
                    "f1_20ms": round(m_a["m20"]["f1"], 4),
                    "f1_45ms": round(m_a["m45"]["f1"], 4),
                    "on_grid_pct": round(m_a["pct_on_grid"], 1),
                    "defects": sum(res_ab["raw_defects"].values()),
                },
                "B_posthoc": {
                    "heads": len(res_ab["posthoc_notes"]),
                    "f1_20ms": round(m_b["m20"]["f1"], 4),
                    "f1_45ms": round(m_b["m45"]["f1"], 4),
                    "on_grid_pct": round(m_b["pct_on_grid"], 1),
                    "defects": sum(m_b["defects"].values()),
                },
                "C_guided_np": {
                    "heads": len(res_c["notes"]),
                    "f1_20ms": round(m_c["m20"]["f1"], 4),
                    "f1_45ms": round(m_c["m45"]["f1"], 4),
                    "on_grid_pct": round(m_c["pct_on_grid"], 1),
                    "defects": sum(m_c["defects"].values()),
                    "peaks_raw": res_c["num_peaks_raw"],
                    "peaks_snapped": res_c["num_peaks_snapped"],
                },
            }
        )
        print(
            f"  [{pos_i:02d}/{len(val_idx)}] {bm_fn.stem} ({bpm:.1f} BPM) | "
            f"F1@20: A={m_a['m20']['f1']:.3f} B={m_b['m20']['f1']:.3f} C={m_c['m20']['f1']:.3f} | "
            f"F1@45: A={m_a['m45']['f1']:.3f} B={m_b['m45']['f1']:.3f} C={m_c['m45']['f1']:.3f} | "
            f"Heads GT={len(gt_notes)} A={len(res_ab['raw_notes'])} B={len(res_ab['posthoc_notes'])} C={len(res_c['notes'])}"
        )

    elapsed = time.time() - t0
    summary = {k: aggregate_variant_metrics(v) for k, v in variant_lists.items()}

    report = {
        "run_name": run_cfg["experiment"]["run_name"],
        "elapsed_s": round(elapsed, 2),
        "val_songs": val_songs,
        "val_charts_evaluated": len(val_idx),
        "config": {
            "subdivision": args.subdivision,
            "hamming_window": args.hamming_window,
            "onset_threshold": args.onset_threshold,
            "max_chord_size": args.max_chord_size,
            "note_shift_ms": args.note_shift_ms,
            "allow_triplets": args.allow_triplets,
            "min_same_lane_gap_ms": args.min_same_lane_gap_ms,
            "hold_start_bias": args.hold_start_bias,
            "hold_end_bias": args.hold_end_bias,
            "jump_logit_penalty": args.jump_logit_penalty,
        },
        "summary": summary,
        "per_chart": per_chart_rows,
    }

    with open(out_dir / "snapping_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n[PLOTS] Generando figuras S01..S03...")
    plot_s01_metrics(summary, out_dir)
    plot_s02_profile(summary, out_dir)
    plot_s03_integrity_and_nps(summary, out_dir)

    print("\n==================== RESUMEN COMPARATIVA A/B/C ====================")
    for vk in ("GT", "A_raw", "B_posthoc", "C_guided_np"):
        s = summary[vk]
        gp = s["gameplay_profile"]
        ga = s["grid_alignment"]
        si = s["structural_integrity"]
        print(
            f"{vk:12s} | F1@20={s['onset_tol_20ms']['micro_f1']:.4f} "
            f"(P={s['onset_tol_20ms']['micro_precision']:.3f}, R={s['onset_tol_20ms']['micro_recall']:.3f}) | "
            f"F1@45={s['onset_tol_45ms']['micro_f1']:.4f} | "
            f"OnGrid={ga['pct_on_grid_lt_1ms']:5.1f}% (P95={ga['p95_error_ms']:5.2f}ms) | "
            f"Defects={si['total_defects']:4d} | "
            f"Heads={gp['total_heads']:5d} ({gp['heads_ratio_vs_gt']:.2f}x) | "
            f"MJ={gp['minijack_rate_pct']:4.1f}% | Holds={gp['hold_ratio_pct']:4.1f}% | "
            f"1K/2K/3K/4K={gp['chord_pct']['1']}/{gp['chord_pct']['2']}/{gp['chord_pct']['3']}/{gp['chord_pct']['4']}%"
        )
    print(f"\n[DONE] Reporte guardado en {out_dir} en {elapsed:.1f}s")


if __name__ == "__main__":
    main()
