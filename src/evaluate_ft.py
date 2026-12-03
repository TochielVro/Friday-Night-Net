"""
evaluate_ft.py — Evaluacion comparativa Zero-Shot vs Fine-Tuned para AutoOsu
============================================================================
Carga el mejor checkpoint exportado (bridge_export/best_finetuned.pt),
reconstruye exactamente el mismo split de validacion por cancion y genera:
  - eval_results/E01_loss_curve.png
  - eval_results/E02_onset_metrics.png
  - eval_results/E03_confusion_top_tokens.png
  - eval_results/E04_token_distribution.png
  - eval_results/E05_zeroshot_vs_finetuned.png
  - eval_results/eval_summary.json
Actualiza ademas bridge_export/bridge_manifest.json con el resumen evaluado.
"""

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.utils.data

from dataset import OsuDataset, collate, split_indices_by_song
from finetune import ensure_converted_data
from loss import binary_focal_loss, multi_focal_loss
from models import OsuModel

warnings.filterwarnings("ignore", message=".*tight_layout.*")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def save_fig(fig, out_dir: Path, name: str):
    p = out_dir / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {p.name}")


@torch.inference_mode()
def run_validation_inference(model, valid_loader, device, loss_cfg):
    model.eval()
    all_np_pred = []
    all_np_label = []
    all_ns_pred = []
    all_ns_label = []
    total_np_loss = 0.0
    total_ns_loss = 0.0
    n_batches = 0

    for batch in valid_loader:
        specs, beat_phases, beat_nums, difficulties, onsets, actions = batch
        specs = specs.to(device)
        beat_phases = beat_phases.to(device)
        beat_nums = beat_nums.to(device)
        difficulties = difficulties.to(device)
        onsets = onsets.to(device)
        actions_gt = actions[:, 1:].to(device)
        actions_in = actions[:, :-1].to(device)

        np_pred, ns_logit = model(specs, beat_phases, beat_nums, difficulties, actions_in)

        np_pred_flat = torch.reshape(np_pred, [-1])
        np_label_flat = torch.reshape(onsets, [-1]).float()
        ns_pred_flat = torch.reshape(ns_logit, [-1, ns_logit.shape[-1]]).softmax(dim=-1)
        ns_label_flat = torch.reshape(actions_gt, [-1]).long()

        np_loss = binary_focal_loss(
            np_label_flat, np_pred_flat, loss_cfg["np_fl_gamma"], loss_cfg["np_fl_weight"]
        )
        ns_loss = multi_focal_loss(
            ns_label_flat, ns_pred_flat, loss_cfg["ns_fl_gamma"], loss_cfg["ns_fl_weight"]
        )

        total_np_loss += np_loss.item()
        total_ns_loss += ns_loss.item()
        n_batches += 1

        all_np_pred.append(np_pred_flat.cpu().numpy())
        all_np_label.append(np_label_flat.cpu().numpy())
        all_ns_pred.append(ns_pred_flat.argmax(dim=-1).cpu().numpy())
        all_ns_label.append(ns_label_flat.cpu().numpy())

    avg_np = total_np_loss / max(n_batches, 1)
    avg_ns = total_ns_loss / max(n_batches, 1)
    return {
        "np_pred": np.concatenate(all_np_pred),
        "np_label": np.concatenate(all_np_label).astype(int),
        "ns_pred": np.concatenate(all_ns_pred).astype(int),
        "ns_label": np.concatenate(all_ns_label).astype(int),
        "avg_np_loss": avg_np,
        "avg_ns_loss": avg_ns,
        "avg_total_loss": avg_np * loss_cfg["np_loss_multiplier"] + avg_ns,
    }


def plot_loss_curve(log_path: Path, out_dir: Path, run_name: str, freeze_cnn_epochs: int):
    if not log_path.exists():
        print(f"[WARN] No se encontro {log_path}. Omitiendo E01.")
        return

    df = pd.read_csv(log_path)
    if df.empty:
        return

    best_row = df.loc[df["valid_total_loss"].idxmin()]
    best_ep = int(best_row["epoch"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Curva de Aprendizaje — {run_name} (Best Epoch = {best_ep})", fontsize=13, fontweight="bold")

    panels = [
        ("train_total_loss", "valid_total_loss", "Loss Total"),
        ("train_np_loss", "valid_np_loss", "NP Loss (Onset)"),
        ("train_ns_loss", "valid_ns_loss", "NS Loss (Accion)"),
    ]
    for ax, (tr_col, va_col, title) in zip(axes, panels):
        ax.plot(df["epoch"], df[tr_col], marker="o", linewidth=1.8, label="Train", color="#2196F3")
        ax.plot(df["epoch"], df[va_col], marker="s", linewidth=1.8, label="Valid", color="#FF5722")
        ax.axvline(best_ep, color="#4CAF50", linestyle="--", alpha=0.8, label=f"Best ({best_ep})")
        if freeze_cnn_epochs > 0 and df["epoch"].max() > freeze_cnn_epochs:
            ax.axvline(freeze_cnn_epochs + 0.5, color="gray", linestyle=":", alpha=0.8, label="CNN Unfreeze")
        ax.set_title(title)
        ax.set_xlabel("Epoca")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_fig(fig, out_dir, "E01_loss_curve.png")


def plot_onset_metrics(results: dict, out_dir: Path):
    np_pred = results["np_pred"]
    np_label = results["np_label"]

    thresholds = np.linspace(0.1, 0.9, 50)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        pred_bin = (np_pred >= t).astype(int)
        tp = int(((pred_bin == 1) & (np_label == 1)).sum())
        fp = int(((pred_bin == 1) & (np_label == 0)).sum())
        fn = int(((pred_bin == 0) & (np_label == 1)).sum())
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    best_idx = int(np.argmax(f1s))
    best_t = float(thresholds[best_idx])
    best_f1 = float(f1s[best_idx])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Evaluacion — Deteccion de Onsets (NP Head, Fine-Tuned)", fontsize=13, fontweight="bold")

    axes[0].plot(thresholds, precisions, label="Precision", color="#4CAF50")
    axes[0].plot(thresholds, recalls, label="Recall", color="#FF69B4")
    axes[0].plot(thresholds, f1s, label="F1", color="#FFB300", linewidth=2.2)
    axes[0].axvline(best_t, color="gray", linestyle="--", label=f"Mejor t={best_t:.2f}")
    axes[0].set_title(f"P/R/F1 vs Umbral (F1={best_f1:.3f} @ t={best_t:.2f})")
    axes[0].set_xlabel("Umbral")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].hist(np_pred[np_label == 0], bins=50, alpha=0.6, label="No-onset (gt=0)", color="#00BFFF", density=True)
    axes[1].hist(np_pred[np_label == 1], bins=50, alpha=0.6, label="Onset (gt=1)", color="#FF69B4", density=True)
    axes[1].axvline(best_t, color="gray", linestyle="--")
    axes[1].set_title("Distribucion de Probabilidades NP")
    axes[1].set_xlabel("Probabilidad predicha")
    axes[1].set_ylabel("Densidad")
    axes[1].legend()

    plt.tight_layout()
    save_fig(fig, out_dir, "E02_onset_metrics.png")

    return {
        "best_threshold": round(best_t, 4),
        "onset_f1": round(best_f1, 6),
        "onset_precision": round(float(precisions[best_idx]), 6),
        "onset_recall": round(float(recalls[best_idx]), 6),
    }


def plot_confusion_top_tokens(results: dict, out_dir: Path, top_n: int = 16):
    ns_pred = results["ns_pred"]
    ns_label = results["ns_label"]

    label_counts = Counter(ns_label.tolist())
    top_tokens_sorted = sorted([tok for tok, _ in label_counts.most_common(top_n)])

    mask = np.isin(ns_label, top_tokens_sorted)
    pred_filt = ns_pred[mask]
    label_filt = ns_label[mask]
    pred_clipped = np.where(np.isin(pred_filt, top_tokens_sorted), pred_filt, top_tokens_sorted[-1])

    n = len(top_tokens_sorted)
    tok2idx = {t: i for i, t in enumerate(top_tokens_sorted)}
    conf_mat = np.zeros((n, n), dtype=int)
    for gt, pr in zip(label_filt, pred_clipped):
        conf_mat[tok2idx[int(gt)], tok2idx[int(pr)]] += 1

    conf_mat_norm = conf_mat / np.maximum(conf_mat.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.suptitle(f"Evaluacion — Matriz de Confusion (Top-{n} tokens de accion)", fontsize=13, fontweight="bold")
    tick_labels = [f"T{t}" for t in top_tokens_sorted]
    sns.heatmap(
        conf_mat_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ax=ax,
        cbar_kws={"label": "Proporcion por fila GT"},
    )
    ax.set_ylabel("Ground Truth")
    ax.set_xlabel("Prediccion")
    plt.tight_layout()
    save_fig(fig, out_dir, "E03_confusion_top_tokens.png")

    acc_all = float((ns_pred == ns_label).mean())
    onset_mask = ns_label != 0
    acc_notes = float((ns_pred[onset_mask] == ns_label[onset_mask]).mean()) if onset_mask.any() else 0.0
    return acc_all, acc_notes


def plot_token_distribution(results: dict, out_dir: Path, top_n: int = 20):
    ns_pred = results["ns_pred"]
    ns_label = results["ns_label"]

    pred_nonzero = ns_pred[ns_pred != 0]
    label_nonzero = ns_label[ns_label != 0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Evaluacion — Distribucion de Tokens de Accion (sin silencio)", fontsize=13, fontweight="bold")

    for ax, data, title, color in [
        (axes[0], label_nonzero, "Ground Truth", "#FF69B4"),
        (axes[1], pred_nonzero, "Prediccion Fine-Tuned", "#00BFFF"),
    ]:
        cnt = Counter(data.tolist())
        top = cnt.most_common(top_n)
        tokens = [f"T{t}" for t, _ in top]
        freqs = [f for _, f in top]
        ax.barh(range(len(tokens)), freqs, color=color, alpha=0.85)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens)
        ax.set_xlabel("Frecuencia")
        ax.set_title(title)
        ax.invert_yaxis()

    plt.tight_layout()
    save_fig(fig, out_dir, "E04_token_distribution.png")

    return {
        "unique_gt_tokens": int(len(set(label_nonzero.tolist()))),
        "unique_pred_tokens": int(len(set(pred_nonzero.tolist()))),
        "pred_note_frames": int(len(pred_nonzero)),
        "gt_note_frames": int(len(label_nonzero)),
    }


def plot_zeroshot_vs_finetuned(zero_shot: dict, finetuned: dict, out_dir: Path):
    keys = [
        ("valid_total_loss", "Total Loss\n(menor=mejor)"),
        ("valid_np_loss", "NP Loss\n(menor=mejor)"),
        ("valid_ns_loss", "NS Loss\n(menor=mejor)"),
        ("onset_f1", "Onset F1"),
        ("onset_precision", "Onset Precision"),
        ("onset_recall", "Onset Recall"),
        ("action_acc_notes", "Action Acc\n(solo notas)"),
    ]
    labels = [lbl for _, lbl in keys]
    zs_vals = [float(zero_shot.get(k, 0.0)) for k, _ in keys]
    ft_vals = [float(finetuned.get(k, 0.0)) for k, _ in keys]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(14, 5.5))
    b1 = ax.bar(x - width / 2, zs_vals, width, label="Zero-Shot (osu_model_v2.pt)", color="#90A4AE")
    b2 = ax.bar(x + width / 2, ft_vals, width, label="Fine-Tuned (best_finetuned.pt)", color="#4CAF50")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Valor")
    ax.set_ylim(0, max(zs_vals + ft_vals + [1.0]) * 1.18)
    ax.set_title(
        "Comparativa en Validacion: Zero-Shot vs Fine-Tuned "
        "(Ref. From-Scratch 3 ep: Onset F1=0.670, Action Acc notas=0.000)",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    save_fig(fig, out_dir, "E05_zeroshot_vs_finetuned.png")


def main():
    parser = argparse.ArgumentParser(description="Evaluacion cuantitativa post fine-tuning de AutoOsu")
    parser.add_argument("--run-dir", type=str, required=True, help="Directorio de la corrida (runs/<run_name>)")
    parser.add_argument("--data-dir", type=str, default="/content/work/data")
    parser.add_argument("--cache-dir", type=str, default="/content/drive/MyDrive/AutoOsu_Colab/converted_cache")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = run_dir / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_cfg_path = run_dir / "run_config.json"
    best_ckpt_path = run_dir / "bridge_export" / "best_finetuned.pt"
    if not run_cfg_path.is_file() or not best_ckpt_path.is_file():
        print(f"[ERROR] Faltan run_config.json o best_finetuned.pt dentro de {run_dir}")
        sys.exit(1)

    with open(run_cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    zero_shot_path = run_dir / "zero_shot_metrics.json"
    zero_shot = {}
    if zero_shot_path.is_file():
        with open(zero_shot_path, "r", encoding="utf-8") as f:
            zero_shot = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVAL] Evaluando corrida '{cfg['experiment']['run_name']}' en {device}...")

    bm_pt_dir, au_pt_dir = ensure_converted_data(Path(args.data_dir), Path(args.cache_dir))
    all_bm_fns = sorted(list(bm_pt_dir.glob("*.pt")))

    _, val_idx, _, val_songs = split_indices_by_song(
        all_bm_fns,
        train_ratio=float(cfg["data"]["train_ratio"]),
        seed=int(cfg["experiment"]["seed"]),
    )

    val_windows = int(cfg["data"].get("val_windows_per_chart", 1))
    valid_set = OsuDataset(
        bm_pt_dir, au_pt_dir,
        indices=val_idx,
        windows_per_epoch=val_windows,
        deterministic=bool(cfg["data"].get("val_deterministic", True)),
        lane_mirror=False,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_set,
        batch_size=max(1, min(8, len(valid_set))),
        shuffle=False,
        collate_fn=collate,
        drop_last=False,
    )

    model = OsuModel(cfg["model"]).to(device)
    payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    best_epoch = payload.get("epoch", "?")
    print(f"[EVAL] Checkpoint cargado: epoch={best_epoch}, valid_loss={payload.get('valid_loss', '?')}")

    results = run_validation_inference(model, valid_loader, device, cfg["loss"])

    plot_loss_curve(
        run_dir / "training_log.csv",
        out_dir,
        cfg["experiment"]["run_name"],
        int(cfg["training"].get("freeze_cnn_epochs", 0)),
    )
    onset_stats = plot_onset_metrics(results, out_dir)
    acc_all, acc_notes = plot_confusion_top_tokens(results, out_dir)
    token_stats = plot_token_distribution(results, out_dir)

    finetuned_summary = {
        "best_epoch": best_epoch,
        "val_songs_count": len(val_songs),
        "val_charts_count": len(valid_set),
        "valid_np_loss": round(float(results["avg_np_loss"]), 6),
        "valid_ns_loss": round(float(results["avg_ns_loss"]), 6),
        "valid_total_loss": round(float(results["avg_total_loss"]), 6),
        "onset_f1": onset_stats["onset_f1"],
        "onset_precision": onset_stats["onset_precision"],
        "onset_recall": onset_stats["onset_recall"],
        "onset_best_threshold": onset_stats["best_threshold"],
        "action_acc_all": round(acc_all, 6),
        "action_acc_notes": round(acc_notes, 6),
        **token_stats,
    }

    if zero_shot:
        plot_zeroshot_vs_finetuned(zero_shot, finetuned_summary, out_dir)

    eval_summary = {
        "run_name": cfg["experiment"]["run_name"],
        "version": cfg["version"],
        "zero_shot": zero_shot,
        "fine_tuned": finetuned_summary,
    }
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)

    manifest_path = run_dir / "bridge_export" / "bridge_manifest.json"
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest["evaluatedSummary"] = eval_summary
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n[EVAL] Resumen final (Fine-Tuned):")
    print(json.dumps(finetuned_summary, indent=2))
    print(f"[EVAL] Figuras y resumen guardados en: {out_dir}")


if __name__ == "__main__":
    main()
