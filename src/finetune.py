"""
finetune.py — Fine-tuning modular en CUDA para AutoOsu (pre-snapping)
=====================================================================
Flujo:
  1. Carga configuracion versionada JSON + overrides por CLI.
  2. Sincroniza o genera cache de tensores .pt (specs, beat_phase, beat_num, actions, onsets).
  3. Realiza split determinista por cancion (sin data leakage entre dificultades).
  4. Carga pesos pre-entrenados de osu_model_v2.pt (solo model_state_dict).
  5. Ejecuta evaluacion Zero-Shot (epoca 0) sobre el conjunto de validacion.
  6. Ejecuta fine-tuning en FP32 con AdamW (LR diferencial), gradient clipping,
     descongelamiento opcional de CNN, ReduceLROnPlateau y Early Stopping.
  7. Exporta best_finetuned.pt (compatible con bridge/adapter.py) y bridge_manifest.json.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data
from tqdm.auto import tqdm

from convert import BeatmapConverter
from dataset import OsuDataset, collate, split_indices_by_song
from loss import binary_focal_loss, multi_focal_loss
from models import OsuModel


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_info():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 ** 2))
        print(f"[GPU] {name} — VRAM: {vram_mb} MiB")
        return device, {"device": "cuda", "gpu_name": name, "vram_mb": vram_mb}
    print("[CPU] CUDA no disponible. Ejecutando en CPU.")
    return torch.device("cpu"), {"device": "cpu", "gpu_name": "CPU", "vram_mb": 0}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_converted_data(data_dir: Path, cache_dir: Path, force_reconvert: bool = False):
    """
    Reutiliza el cache de .pt en Drive si existe; de lo contrario convierte los datos
    locales (.osu + audio) a .pt y persiste una copia en cache_dir.
    """
    local_bm_dir = data_dir / "converted" / "beatmap" / "4keys"
    local_au_dir = data_dir / "converted" / "audio"
    cache_bm_dir = cache_dir / "beatmap" / "4keys"
    cache_au_dir = cache_dir / "audio"

    if force_reconvert:
        print("[CONV] --force-reconvert activo: limpiando tensores .pt locales y cache de Drive...")
        for d in (local_bm_dir, local_au_dir, cache_bm_dir, cache_au_dir):
            if d.exists():
                for pt in d.glob("*.pt"):
                    pt.unlink()

    local_bm_dir.mkdir(parents=True, exist_ok=True)
    local_au_dir.mkdir(parents=True, exist_ok=True)

    local_bm_pts = list(local_bm_dir.glob("*.pt"))
    local_au_pts = list(local_au_dir.glob("*.pt"))
    if local_bm_pts and local_au_pts:
        print(f"[DATA] Tensores .pt ya presentes en local ({len(local_bm_pts)} beatmaps, {len(local_au_pts)} audios).")
        return local_bm_dir, local_au_dir

    if cache_bm_dir.exists() and list(cache_bm_dir.glob("*.pt")) and cache_au_dir.exists() and list(cache_au_dir.glob("*.pt")):
        print(f"[CACHE] Copiando tensores .pt desde Drive cache ({cache_dir}) a disco local...")
        for src in cache_bm_dir.glob("*.pt"):
            shutil.copy2(src, local_bm_dir / src.name)
        for src in cache_au_dir.glob("*.pt"):
            shutil.copy2(src, local_au_dir / src.name)
        print(f"[CACHE] Copiados {len(list(local_bm_dir.glob('*.pt')))} beatmaps y {len(list(local_au_dir.glob('*.pt')))} audios.")
        return local_bm_dir, local_au_dir

    osu_raw = data_dir / "beatmap" / "4keys"
    audio_raw = data_dir / "audio"
    if not osu_raw.exists() or not list(osu_raw.glob("*.osu")):
        print(f"[ERROR] No se encontraron archivos .osu en {osu_raw} ni cache en {cache_dir}.")
        print("        Ejecuta primero download_data.py.")
        sys.exit(1)

    print("[CONV] Convirtiendo .osu + audio -> tensores .pt ...")
    converter = BeatmapConverter(
        osu_path=osu_raw,
        audio_path=audio_raw,
        beatmap_output_path=data_dir / "converted" / "beatmap",
        audio_output_path=local_au_dir,
    )
    converter.convert()

    converted_bm = list(local_bm_dir.glob("*.pt"))
    converted_au = list(local_au_dir.glob("*.pt"))
    if not converted_bm or not converted_au:
        print("[ERROR] La conversion no produjo tensores .pt validos.")
        sys.exit(1)

    if cache_dir is not None:
        cache_bm_dir.mkdir(parents=True, exist_ok=True)
        cache_au_dir.mkdir(parents=True, exist_ok=True)
        print(f"[CACHE] Guardando copia de tensores .pt en Drive ({cache_dir})...")
        for src in converted_bm:
            shutil.copy2(src, cache_bm_dir / src.name)
        for src in converted_au:
            shutil.copy2(src, cache_au_dir / src.name)

    return local_bm_dir, local_au_dir


def load_pretrained_weights(model: torch.nn.Module, ckpt_path: Path, device: torch.device):
    """Carga unicamente model_state_dict sin arrastrar optimizer_state_dict ni epoch."""
    if not ckpt_path.is_file():
        print(f"[ERROR] No se encontro el checkpoint pre-entrenado: {ckpt_path}")
        sys.exit(1)

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    elif isinstance(payload, dict):
        state_dict = payload
    else:
        raise RuntimeError(f"Formato de checkpoint no soportado en {ckpt_path}: {type(payload).__name__}")

    model.load_state_dict(state_dict, strict=True)
    print(f"[CKPT] Pesos pre-entrenados cargados (strict=True) desde: {ckpt_path.name}")


@torch.inference_mode()
def evaluate_validation(model, valid_loader, device, loss_cfg):
    model.eval()
    total_np_loss = 0.0
    total_ns_loss = 0.0
    n_batches = 0

    all_np_pred = []
    all_np_label = []
    all_ns_pred = []
    all_ns_label = []

    for batch in valid_loader:
        specs, beat_phases, beat_nums, difficulties, onsets, actions = batch
        specs = specs.to(device, non_blocking=True)
        beat_phases = beat_phases.to(device, non_blocking=True)
        beat_nums = beat_nums.to(device, non_blocking=True)
        difficulties = difficulties.to(device, non_blocking=True)
        onsets = onsets.to(device, non_blocking=True)
        actions_gt = actions[:, 1:].to(device, non_blocking=True)
        actions_in = actions[:, :-1].to(device, non_blocking=True)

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

    np_pred_arr = np.concatenate(all_np_pred)
    np_label_arr = np.concatenate(all_np_label).astype(int)
    ns_pred_arr = np.concatenate(all_ns_pred).astype(int)
    ns_label_arr = np.concatenate(all_ns_label).astype(int)

    thresholds = np.linspace(0.1, 0.9, 50)
    best_f1 = -1.0
    best_t = 0.5
    best_prec = 0.0
    best_rec = 0.0
    for t in thresholds:
        pred_bin = (np_pred_arr >= t).astype(int)
        tp = int(((pred_bin == 1) & (np_label_arr == 1)).sum())
        fp = int(((pred_bin == 1) & (np_label_arr == 0)).sum())
        fn = int(((pred_bin == 0) & (np_label_arr == 1)).sum())
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
            best_prec = float(prec)
            best_rec = float(rec)

    action_acc_all = float((ns_pred_arr == ns_label_arr).mean())
    onset_mask = ns_label_arr != 0
    action_acc_notes = float((ns_pred_arr[onset_mask] == ns_label_arr[onset_mask]).mean()) if onset_mask.any() else 0.0

    unique_pred_tokens = int(len(set(ns_pred_arr[ns_pred_arr != 0].tolist())))
    unique_gt_tokens = int(len(set(ns_label_arr[ns_label_arr != 0].tolist())))

    avg_np = total_np_loss / max(n_batches, 1)
    avg_ns = total_ns_loss / max(n_batches, 1)
    avg_total = avg_np * loss_cfg["np_loss_multiplier"] + avg_ns

    return {
        "valid_np_loss": round(avg_np, 6),
        "valid_ns_loss": round(avg_ns, 6),
        "valid_total_loss": round(avg_total, 6),
        "onset_f1": round(best_f1, 6),
        "onset_precision": round(best_prec, 6),
        "onset_recall": round(best_rec, 6),
        "onset_best_threshold": round(best_t, 4),
        "action_acc_all": round(action_acc_all, 6),
        "action_acc_notes": round(action_acc_notes, 6),
        "unique_pred_tokens": unique_pred_tokens,
        "unique_gt_tokens": unique_gt_tokens,
    }


def set_cnn_trainable(model: OsuModel, trainable: bool):
    for p in model.stack.parameters():
        p.requires_grad = trainable


def build_bridge_manifest(
    cfg: dict,
    run_dir: Path,
    best_ckpt_path: Path,
    zero_shot_metrics: dict,
    best_metrics: dict,
    best_epoch: int,
    split_info: dict,
    device_info: dict,
) -> dict:
    run_name = cfg["experiment"]["run_name"]
    ckpt_sha256 = sha256_file(best_ckpt_path) if best_ckpt_path.exists() else None
    mod_name = f"autoosu-{run_name.replace('_', '-')}"

    return {
        "schemaVersion": 1,
        "version": cfg["version"],
        "runName": run_name,
        "model": "default",
        "modelClass": "OsuModel",
        "pretrainedSource": Path(cfg["experiment"]["pretrained_checkpoint"]).name,
        "checkpointFile": best_ckpt_path.name,
        "checkpointSha256": ckpt_sha256,
        "bestEpoch": best_epoch,
        "hardware": device_info,
        "datasetSplit": split_info,
        "futureHooks": cfg["future_hooks"],
        "comparison": {
            "zeroShot": zero_shot_metrics,
            "bestFineTuned": best_metrics,
            "deltas": {
                "valid_total_loss": round(best_metrics["valid_total_loss"] - zero_shot_metrics["valid_total_loss"], 6),
                "onset_f1": round(best_metrics["onset_f1"] - zero_shot_metrics["onset_f1"], 6),
                "action_acc_notes": round(best_metrics["action_acc_notes"] - zero_shot_metrics["action_acc_notes"], 6),
                "unique_pred_tokens": best_metrics["unique_pred_tokens"] - zero_shot_metrics["unique_pred_tokens"],
            },
        },
        "bridgeCommands": {
            "copyCheckpointTarget": f"D:\\Secret\\Experimentacion\\AutoOsu\\checkpoints\\{run_name}_best.pt",
            "generateAndPackage": (
                "python -m autoosu_fnf all "
                "--audio \"D:\\Secret\\Experimentacion\\AutoOsu\\input_songs_for_generation\\Hiromitsu Kitayama - BACKLASH (Official Music Video)_TVアニメ『桃源暗鬼』第二期_日光・華厳の滝編_ オープニング主題歌(MP3_320K).mp3\" "
                f"--bpm 185 --offset-ms 0 --target-stars 4.0 --model default "
                f"--checkpoint \"checkpoints/{run_name}_best.pt\" "
                f"--song-name \"AutoOsu BACKLASH {run_name}\" --mod \"{mod_name}\""
            ),
            "driftCheck": (
                "python bridge/scripts/drift_check.py "
                "--audio \"D:\\Secret\\Experimentacion\\AutoOsu\\input_songs_for_generation\\Hiromitsu Kitayama - BACKLASH (Official Music Video)_TVアニメ『桃源暗鬼』第二期_日光・華厳の滝編_ オープニング主題歌(MP3_320K).mp3\" "
                f"--events \"bridge/out/autoosu-backlash-{run_name.replace('_', '-')}/autoosu-backlash-{run_name.replace('_', '-')}.events.json\""
            ),
        },
        "runDir": str(run_dir),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tuning modular de AutoOsu en CUDA")
    parser.add_argument("--config", type=str, required=True, help="Ruta al config JSON base")
    parser.add_argument("--data-dir", type=str, default="/content/work/data", help="Carpeta local de datos")
    parser.add_argument("--cache-dir", type=str, default="/content/drive/MyDrive/AutoOsu_Colab/converted_cache", help="Cache persistente de .pt en Drive")
    parser.add_argument("--runs-dir", type=str, default="/content/drive/MyDrive/AutoOsu_Colab/runs", help="Carpeta raiz de corridas en Drive")

    # Overrides opcionales para experimentar rapido desde el notebook
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--freeze-cnn-epochs", type=int, default=None)
    parser.add_argument("--windows-per-epoch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force-reconvert", action="store_true",
                        help="Ignorar cache de .pt y reconvertir todos los .osu + audios")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Aplicar overrides CLI
    if args.run_name is not None:
        cfg["experiment"]["run_name"] = args.run_name
    if args.pretrained is not None:
        cfg["experiment"]["pretrained_checkpoint"] = args.pretrained
    if args.epochs is not None:
        cfg["training"]["num_epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["lr"] = args.lr
    if args.lr_backbone is not None:
        cfg["training"]["lr_backbone"] = args.lr_backbone
    if args.freeze_cnn_epochs is not None:
        cfg["training"]["freeze_cnn_epochs"] = args.freeze_cnn_epochs
    if args.windows_per_epoch is not None:
        cfg["data"]["windows_per_epoch"] = args.windows_per_epoch
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed

    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device, device_info = get_device_info()

    run_name = cfg["experiment"]["run_name"]
    run_dir = Path(args.runs_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    export_dir = run_dir / "bridge_export"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    bm_pt_dir, au_pt_dir = ensure_converted_data(data_dir, cache_dir, force_reconvert=args.force_reconvert)

    all_bm_fns = sorted(list(bm_pt_dir.glob("*.pt")))
    if len(all_bm_fns) < 2:
        print(f"[ERROR] Se encontraron solo {len(all_bm_fns)} beatmaps .pt en {bm_pt_dir}.")
        sys.exit(1)

    train_idx, val_idx, train_songs, val_songs = split_indices_by_song(
        all_bm_fns,
        train_ratio=float(cfg["data"]["train_ratio"]),
        seed=seed,
    )

    val_windows = int(cfg["data"].get("val_windows_per_chart", 1))
    lane_mirror = bool(cfg["data"].get("lane_mirror_augment", False))

    train_set = OsuDataset(
        bm_pt_dir, au_pt_dir,
        indices=train_idx,
        windows_per_epoch=int(cfg["data"]["windows_per_epoch"]),
        deterministic=False,
        lane_mirror=lane_mirror,
    )
    valid_set = OsuDataset(
        bm_pt_dir, au_pt_dir,
        indices=val_idx,
        windows_per_epoch=val_windows,
        deterministic=bool(cfg["data"]["val_deterministic"]),
        lane_mirror=False,
    )

    split_info = {
        "strategy": cfg["data"]["split_strategy"],
        "total_charts": len(all_bm_fns),
        "train_charts": len(train_idx),
        "val_charts": len(val_idx),
        "train_songs_count": len(train_songs),
        "val_songs_count": len(val_songs),
        "train_windows_per_epoch": len(train_set),
        "val_windows_total": len(valid_set),
        "lane_mirror_augment": lane_mirror,
        "val_songs": val_songs,
    }
    print(
        f"[SPLIT] Por cancion | Train: {len(train_idx)} charts ({len(train_songs)} canciones, "
        f"{len(train_set)} ventanas/epoca, mirror={lane_mirror}) | "
        f"Val: {len(val_idx)} charts ({len(val_songs)} canciones, {len(valid_set)} ventanas)"
    )

    use_pin = bool(cfg["data"].get("pin_memory", True)) and device.type == "cuda"
    num_workers = int(cfg["data"].get("num_workers", 2))
    dl_gen = torch.Generator().manual_seed(seed)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        generator=dl_gen,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=use_pin,
        drop_last=False,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_set,
        batch_size=max(1, min(8, len(valid_set))),
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=use_pin,
        drop_last=False,
    )

    model = OsuModel(cfg["model"]).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] OsuModel inicializado ({total_params:,} parametros)")

    pretrained_path = Path(cfg["experiment"]["pretrained_checkpoint"])
    load_pretrained_weights(model, pretrained_path, device)

    # Guardar configuracion congelada de esta corrida
    run_meta = {
        **cfg,
        "hardware": device_info,
        "datasetSplit": split_info,
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]

    # 1. Evaluacion Zero-Shot antes de modificar pesos
    print("\n[EVAL] Ejecutando evaluacion Zero-Shot (epoca 0 — osu_model_v2.pt sin ajustar)...")
    zero_shot_metrics = evaluate_validation(model, valid_loader, device, loss_cfg)
    with open(run_dir / "zero_shot_metrics.json", "w", encoding="utf-8") as f:
        json.dump(zero_shot_metrics, f, indent=2)
    print(
        f"[ZERO-SHOT] valid_loss={zero_shot_metrics['valid_total_loss']:.4f} | "
        f"onset_F1={zero_shot_metrics['onset_f1']:.4f} | "
        f"action_acc_notes={zero_shot_metrics['action_acc_notes']:.4f} | "
        f"unique_tokens={zero_shot_metrics['unique_pred_tokens']}/{zero_shot_metrics['unique_gt_tokens']}"
    )

    # 2. Optimizador AdamW con LR diferencial (backbone CNN vs cabezas NP/NS)
    cnn_params = list(model.stack.parameters())
    cnn_ids = {id(p) for p in cnn_params}
    head_params = [p for p in model.parameters() if id(p) not in cnn_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": cnn_params, "lr": float(train_cfg["lr_backbone"])},
            {"params": head_params, "lr": float(train_cfg["lr"])},
        ],
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg["scheduler_factor"]),
        patience=int(train_cfg["scheduler_patience"]),
        min_lr=float(train_cfg["min_lr"]),
    )

    log_path = run_dir / "training_log.csv"
    csv_file = open(log_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "epoch", "train_np_loss", "train_ns_loss", "train_total_loss",
        "valid_np_loss", "valid_ns_loss", "valid_total_loss",
        "onset_f1", "onset_precision", "onset_recall", "onset_best_threshold",
        "action_acc_all", "action_acc_notes", "unique_pred_tokens",
        "lr_head", "lr_backbone", "cnn_frozen", "elapsed_sec",
    ])

    best_valid_loss = float("inf")
    best_metrics = dict(zero_shot_metrics)
    best_epoch = 0
    epochs_without_improvement = 0

    best_ckpt_path = export_dir / "best_finetuned.pt"
    last_ckpt_path = ckpt_dir / "last_finetuned.pt"

    freeze_epochs = int(train_cfg.get("freeze_cnn_epochs", 0))
    num_epochs = int(train_cfg["num_epochs"])
    grad_clip = float(train_cfg["grad_clip_norm"])
    patience_es = int(train_cfg["early_stopping_patience"])

    print(f"\n[TRAIN] Iniciando fine-tuning '{run_name}' por hasta {num_epochs} epocas (EarlyStopping={patience_es})...")
    t_start = time.time()

    for epoch_idx in range(num_epochs):
        epoch_num = epoch_idx + 1
        cnn_frozen = epoch_idx < freeze_epochs
        set_cnn_trainable(model, not cnn_frozen)

        model.train()
        sum_np = 0.0
        sum_ns = 0.0
        sum_total = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch_num}/{num_epochs} ({'CNN frozen' if cnn_frozen else 'Full FT'})", leave=False)
        for batch in pbar:
            specs, beat_phases, beat_nums, difficulties, onsets, actions = batch
            specs = specs.to(device, non_blocking=True)
            beat_phases = beat_phases.to(device, non_blocking=True)
            beat_nums = beat_nums.to(device, non_blocking=True)
            difficulties = difficulties.to(device, non_blocking=True)
            onsets = onsets.to(device, non_blocking=True)
            actions_gt = actions[:, 1:].to(device, non_blocking=True)
            actions_in = actions[:, :-1].to(device, non_blocking=True)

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
            total_loss = np_loss * loss_cfg["np_loss_multiplier"] + ns_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            sum_np += np_loss.item()
            sum_ns += ns_loss.item()
            sum_total += total_loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss.item():.4f}")

        train_np = sum_np / max(n_batches, 1)
        train_ns = sum_ns / max(n_batches, 1)
        train_total = sum_total / max(n_batches, 1)

        val_metrics = evaluate_validation(model, valid_loader, device, loss_cfg)
        scheduler.step(val_metrics["valid_total_loss"])

        lr_backbone_cur = optimizer.param_groups[0]["lr"]
        lr_head_cur = optimizer.param_groups[1]["lr"]
        elapsed = time.time() - t_start

        csv_writer.writerow([
            epoch_num,
            round(train_np, 6),
            round(train_ns, 6),
            round(train_total, 6),
            val_metrics["valid_np_loss"],
            val_metrics["valid_ns_loss"],
            val_metrics["valid_total_loss"],
            val_metrics["onset_f1"],
            val_metrics["onset_precision"],
            val_metrics["onset_recall"],
            val_metrics["onset_best_threshold"],
            val_metrics["action_acc_all"],
            val_metrics["action_acc_notes"],
            val_metrics["unique_pred_tokens"],
            lr_head_cur,
            lr_backbone_cur,
            int(cnn_frozen),
            round(elapsed, 2),
        ])
        csv_file.flush()

        # Formato estricto esperado por bridge/src/autoosu_fnf/adapter.py::extract_model_state
        ckpt_payload = {
            "epoch": epoch_num,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": round(train_total, 6),
            "valid_loss": val_metrics["valid_total_loss"],
            "config": cfg,
        }
        torch.save(ckpt_payload, last_ckpt_path)

        improved = val_metrics["valid_total_loss"] < best_valid_loss
        marker = ""
        if improved:
            best_valid_loss = val_metrics["valid_total_loss"]
            best_metrics = dict(val_metrics)
            best_epoch = epoch_num
            epochs_without_improvement = 0
            torch.save(ckpt_payload, best_ckpt_path)
            marker = "  <-- BEST"
        else:
            epochs_without_improvement += 1

        print(
            f"[Ep {epoch_num:02d}/{num_epochs:02d}] "
            f"train={train_total:.4f} | val={val_metrics['valid_total_loss']:.4f} "
            f"(NP={val_metrics['valid_np_loss']:.4f}, NS={val_metrics['valid_ns_loss']:.4f}) | "
            f"F1={val_metrics['onset_f1']:.4f} | AccNotes={val_metrics['action_acc_notes']:.4f} | "
            f"Tokens={val_metrics['unique_pred_tokens']} | lr={lr_head_cur:.1e}{marker}"
        )

        if epochs_without_improvement >= patience_es:
            print(f"\n[EARLY STOP] Sin mejora en valid_total_loss durante {patience_es} epocas consecutivas.")
            break

    csv_file.close()

    manifest = build_bridge_manifest(
        cfg=cfg,
        run_dir=run_dir,
        best_ckpt_path=best_ckpt_path,
        zero_shot_metrics=zero_shot_metrics,
        best_metrics=best_metrics,
        best_epoch=best_epoch,
        split_info=split_info,
        device_info=device_info,
    )
    with open(export_dir / "bridge_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 68)
    print(f"  Fine-Tuning completado en {time.time() - t_start:.1f}s")
    print(f"  Mejor epoca:           {best_epoch}")
    print(f"  Zero-Shot valid_loss:  {zero_shot_metrics['valid_total_loss']:.4f}  | Onset F1: {zero_shot_metrics['onset_f1']:.4f} | AccNotes: {zero_shot_metrics['action_acc_notes']:.4f}")
    print(f"  Fine-Tuned valid_loss: {best_metrics['valid_total_loss']:.4f}  | Onset F1: {best_metrics['onset_f1']:.4f} | AccNotes: {best_metrics['action_acc_notes']:.4f}")
    print(f"  Checkpoint exportado:  {best_ckpt_path}")
    print(f"  Manifest del puente:   {export_dir / 'bridge_manifest.json'}")
    print("=" * 68)


if __name__ == "__main__":
    main()
