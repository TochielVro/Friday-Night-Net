"""
snapping.py — Post-procesamiento y decodificación rítmica para AutoOsu → FNF Psych Engine 1.0.4
================================================================================================
Implementa:
  1. Recuperación exacta de timing (offset_ms, beat_length_ms, BPM) desde beat_phase / beat_num
     o construcción directa de la rejilla musical desde (bpm, offset_ms).
  2. Suavizado Hamming + Peak-Picking con supresión refractaria sobre np_pred (estilo DDC).
  3. Proyección y resolución de colisiones sobre la rejilla musical (1/4 = stepCrochet por defecto).
  4. Decodificadores comparables:
       - Variante A (raw): OsuModel.infer() sin snapping ni sanitización.
       - Variante B (posthoc): snapping post-hoc sobre tokens + chord thinning + sanitización LN.
       - Variante C (guided_np): decodificación autoregresiva guiada por np_pred con máscara
         de T0 en onsets, máquina de estados por carril y chord thinning marginal.
  5. Sanitización determinista de Hold Notes (2 -> 3) y filtros de jugabilidad FNF.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class SnappingConfig:
    enabled: bool = True
    mode: str = "guided_np"  # "raw" | "posthoc" | "guided_np"
    snap_grid_subdivision: int = 4  # 4 = semicorcheas (stepCrochet en Psych Engine)
    allow_triplets: bool = False  # Hook Iteración 2: añadir ticks 1/3 y 1/6
    hamming_window: int = 3  # Frames a 10ms (3 = 30ms)
    onset_threshold: float = 0.4755  # Umbral óptimo F1 observado en v2_l4_ft_full124
    snap_tolerance_ms: Optional[float] = None  # None -> min(35.0, 0.45 * step_ms)
    chord_thinning: bool = True
    max_chord_size: int = 2
    min_sustain_steps: float = 1.0
    min_release_gap_steps: float = 0.5
    max_hold_beats: float = 16.0
    max_heads_per_sec: Optional[float] = None  # Hook Iteración 2
    note_shift_ms: float = 0.0
    hop_ms: int = 10
    num_keys: int = 4
    min_same_lane_gap_ms: float = 0.0
    hold_start_bias: float = 0.0
    hold_end_bias: float = 0.0
    jump_logit_penalty: float = 0.0


@dataclass
class NoteEvent:
    time_ms: float
    lane: int
    sustain_ms: float = 0.0
    score: float = 1.0
    grid_error_ms: float = 0.0


@lru_cache(maxsize=4)
def get_token_tables(num_keys: int = 4) -> Dict[str, np.ndarray]:
    """Precalcula tablas de decodificación base-4 para los 4**num_keys tokens."""
    num_tokens = 4 ** num_keys
    powers = np.array([4 ** i for i in range(num_keys)], dtype=np.int64)
    tokens = np.arange(num_tokens, dtype=np.int64)[:, None]
    lanes = (tokens // powers[None, :]) % 4  # [256, 4]

    is_head = (lanes == 1) | (lanes == 2)
    is_tail = lanes == 3
    is_hold_start = lanes == 2
    has_hold_start = is_hold_start.any(axis=1)
    head_count = is_head.sum(axis=1)
    has_head = head_count > 0
    is_tap_only_head = has_head & (~has_hold_start)
    is_multi_head = head_count >= 2
    has_tail = is_tail.any(axis=1)
    only_tails_or_empty = ~has_head

    return {
        "powers": powers,
        "lanes": lanes,
        "is_head": is_head,
        "is_tail": is_tail,
        "is_hold_start": is_hold_start,
        "has_hold_start": has_hold_start,
        "head_count": head_count,
        "has_head": has_head,
        "is_tap_only_head": is_tap_only_head,
        "is_multi_head": is_multi_head,
        "has_tail": has_tail,
        "only_tails_or_empty": only_tails_or_empty,
    }


def _encode_lanes(lane_vals: np.ndarray, num_keys: int = 4) -> int:
    powers = get_token_tables(num_keys)["powers"]
    return int(np.dot(lane_vals.astype(np.int64), powers))


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exp_vals = np.exp(shifted)
    denom = float(np.sum(exp_vals))
    if denom <= 0.0 or not np.isfinite(denom):
        return np.full_like(shifted, 1.0 / len(shifted), dtype=np.float64)
    return exp_vals / denom


def estimate_timing_from_tensors(
    beat_phase: np.ndarray,
    beat_num: np.ndarray,
    hop_ms: int = 10,
    beat_division: int = 48,
) -> Tuple[float, float, float]:
    """
    Recupera (offset_ms, beat_length_ms, bpm) desde los tensores beat_phase (0..48)
    y beat_num (0..3) generados por BeatmapConverter en converted_cache/audio/*.pt.
    """
    bp = np.asarray(beat_phase, dtype=np.int64)
    bn = np.asarray(beat_num, dtype=np.int64)
    if bp.ndim != 1 or bn.ndim != 1 or len(bp) != len(bn):
        raise ValueError("beat_phase y beat_num deben ser vectores 1D de igual longitud.")
    if len(bp) < 10:
        raise ValueError("Secuencia demasiado corta para estimar timing.")

    step = (bn[1:] != bn[:-1]).astype(np.int64)
    beat_idx = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(step)])
    t_all = np.arange(len(bp), dtype=np.float64) * float(hop_ms)

    mask = (bp >= 3) & (bp <= beat_division - 3)
    if int(mask.sum()) < 4:
        mask = (bp >= 1) & (bp <= beat_division - 1)

    if int(mask.sum()) >= 2:
        cont_beat = beat_idx[mask] + bp[mask] / float(beat_division)
        slope, intercept = np.polyfit(cont_beat, t_all[mask], 1)
        beat_length_ms = float(slope)
        raw_offset = float(intercept)
    else:
        transitions = np.where(step > 0)[0] + 1
        if len(transitions) < 2:
            raise ValueError("No hay suficientes transiciones de beat para estimar BPM.")
        beat_length_ms = float(np.median(np.diff(transitions) * hop_ms))
        raw_offset = float(transitions[0] * hop_ms - 0.5 * hop_ms)

    if beat_length_ms <= 0.0 or not np.isfinite(beat_length_ms):
        raise ValueError(f"beat_length_ms inválido estimado: {beat_length_ms}")

    base_off = raw_offset % beat_length_ms
    best_k = 0
    best_acc = -1.0
    for k in range(4):
        cand_anchor = base_off + k * beat_length_ms
        pred_bn = np.floor(((t_all - cand_anchor) / beat_length_ms) % 4.0).astype(np.int64)
        acc = float(np.mean(pred_bn == bn))
        if acc > best_acc:
            best_acc = acc
            best_k = k

    offset_ms = float(base_off + best_k * beat_length_ms)
    bpm = float(60000.0 / beat_length_ms)
    return offset_ms, beat_length_ms, bpm


def build_beat_grid(
    duration_ms: float,
    offset_ms: float,
    beat_length_ms: float,
    subdivision: int = 4,
    note_shift_ms: float = 0.0,
    allow_triplets: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye la rejilla musical exacta en milisegundos [0, duration_ms] junto con
    el peso métrico de cada tick (downbeat=1.0, beat=0.75, octavo=0.5, cuarto=0.3, ...).
    """
    if subdivision < 1:
        raise ValueError("subdivision debe ser >= 1.")
    if beat_length_ms <= 0.0:
        raise ValueError("beat_length_ms debe ser > 0.")

    anchor = float(offset_ms) + float(note_shift_ms)
    tick_step = float(beat_length_ms) / float(subdivision)

    k_min = math.ceil((0.0 - anchor - 1e-9) / tick_step)
    k_max = math.floor((duration_ms - anchor + 1e-9) / tick_step)
    ks = np.arange(k_min, k_max + 1, dtype=np.int64)

    grid_times = anchor + ks.astype(np.float64) * tick_step
    valid = (grid_times >= -1e-6) & (grid_times <= duration_ms + 1e-6)
    ks = ks[valid]
    grid_times = np.clip(grid_times[valid], 0.0, float(duration_ms))

    weights = np.full(len(ks), 0.15, dtype=np.float64)
    if subdivision >= 4 and subdivision % 4 == 0:
        weights[ks % (subdivision // 4) == 0] = 0.30
    if subdivision >= 2 and subdivision % 2 == 0:
        weights[ks % (subdivision // 2) == 0] = 0.50
    weights[ks % subdivision == 0] = 0.75
    weights[ks % (4 * subdivision) == 0] = 1.00

    if allow_triplets:
        tri_sub = 6 if subdivision >= 4 else 3
        tri_step = float(beat_length_ms) / float(tri_sub)
        tk_min = math.ceil((0.0 - anchor - 1e-9) / tri_step)
        tk_max = math.floor((duration_ms - anchor + 1e-9) / tri_step)
        tks = np.arange(tk_min, tk_max + 1, dtype=np.int64)
        tri_times = anchor + tks.astype(np.float64) * tri_step
        tri_valid = (tri_times >= -1e-6) & (tri_times <= duration_ms + 1e-6)
        tri_times = np.clip(tri_times[tri_valid], 0.0, float(duration_ms))

        if len(grid_times) > 0 and len(tri_times) > 0:
            idx = np.searchsorted(grid_times, tri_times)
            left_d = np.where(idx > 0, np.abs(tri_times - grid_times[np.maximum(idx - 1, 0)]), np.inf)
            right_d = np.where(
                idx < len(grid_times),
                np.abs(grid_times[np.minimum(idx, len(grid_times) - 1)] - tri_times),
                np.inf,
            )
            keep_tri = np.minimum(left_d, right_d) >= 2.0
            tri_times = tri_times[keep_tri]

        if len(tri_times) > 0:
            tri_weights = np.full(len(tri_times), 0.20, dtype=np.float64)
            all_times = np.concatenate([grid_times, tri_times])
            all_weights = np.concatenate([weights, tri_weights])
            order = np.argsort(all_times, kind="mergesort")
            grid_times = all_times[order]
            weights = all_weights[order]

    return grid_times, weights


def smooth_hamming(probs: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Suaviza la curva de probabilidad NP mediante ventana de Hamming normalizada."""
    arr = np.asarray(probs, dtype=np.float64)
    if window_size <= 1 or len(arr) == 0:
        return arr.copy()
    w = np.hamming(int(window_size)).astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return arr.copy()
    w /= w_sum
    return np.convolve(arr, w, mode="same")


def pick_onset_peaks(
    np_pred: np.ndarray,
    beat_length_ms: float,
    cfg: SnappingConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Detecta máximos locales sobre np_pred suavizado con Hamming, filtra por umbral
    y aplica supresión refractaria greedy para evitar doble-picos.
    """
    smooth = smooth_hamming(np_pred, cfg.hamming_window)
    n = len(smooth)
    if n == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_f, smooth

    if n == 1:
        if smooth[0] >= cfg.onset_threshold:
            return np.array([0], dtype=np.int64), np.array([smooth[0]], dtype=np.float64), smooth
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), smooth

    is_peak = np.zeros(n, dtype=bool)
    is_peak[0] = smooth[0] > smooth[1]
    is_peak[-1] = smooth[-1] >= smooth[-2]
    if n > 2:
        is_peak[1:-1] = (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])

    candidates = np.where(is_peak & (smooth >= cfg.onset_threshold))[0]
    if len(candidates) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), smooth

    step_ms = float(beat_length_ms) / float(cfg.snap_grid_subdivision)
    min_dist_frames = max(1, int(round(0.5 * step_ms / float(cfg.hop_ms))))

    # Orden descendente por score; en empates, frame menor primero
    order = sorted(candidates.tolist(), key=lambda idx: (-float(smooth[idx]), int(idx)))
    selected: List[int] = []
    suppressed = np.zeros(n, dtype=bool)

    for idx in order:
        if suppressed[idx]:
            continue
        selected.append(idx)
        lo = max(0, idx - min_dist_frames + 1)
        hi = min(n, idx + min_dist_frames)
        suppressed[lo:hi] = True

    selected.sort()
    peak_frames = np.asarray(selected, dtype=np.int64)
    peak_scores = smooth[peak_frames]
    return peak_frames, peak_scores, smooth


def snap_peaks_to_grid(
    peak_frames: np.ndarray,
    peak_scores: np.ndarray,
    grid_times_ms: np.ndarray,
    num_frames: int,
    beat_length_ms: float,
    cfg: SnappingConfig,
) -> Dict[int, Tuple[float, float, float]]:
    """
    Proyecta picos detectados al tick más cercano dentro de tol_ms, resuelve colisiones
    y retorna un mapa: frame_idx -> (exact_grid_time_ms, score, abs_snap_delta_ms).
    """
    if len(peak_frames) == 0 or len(grid_times_ms) == 0 or num_frames <= 0:
        return {}

    step_ms = float(beat_length_ms) / float(cfg.snap_grid_subdivision)
    tol_ms = (
        float(cfg.snap_tolerance_ms)
        if cfg.snap_tolerance_ms is not None
        else min(35.0, 0.45 * step_ms)
    )

    tick_winners: Dict[int, Tuple[float, float, float]] = {}
    for frame, score in zip(peak_frames.tolist(), peak_scores.tolist()):
        t_peak = float(frame) * float(cfg.hop_ms)
        pos = int(np.searchsorted(grid_times_ms, t_peak))
        best_idx = -1
        best_err = float("inf")
        for cand_idx in (pos - 1, pos):
            if 0 <= cand_idx < len(grid_times_ms):
                err = abs(float(grid_times_ms[cand_idx]) - t_peak)
                if err < best_err:
                    best_err = err
                    best_idx = cand_idx

        if best_idx < 0 or best_err > tol_ms:
            continue

        prev = tick_winners.get(best_idx)
        if prev is None or float(score) > prev[1]:
            tick_winners[best_idx] = (float(grid_times_ms[best_idx]), float(score), float(best_err))

    frame_winners: Dict[int, Tuple[float, float, float]] = {}
    for t_grid, score, err_ms in tick_winners.values():
        frame_idx = int(np.clip(round(t_grid / float(cfg.hop_ms)), 0, num_frames - 1))
        prev = frame_winners.get(frame_idx)
        if prev is None or score > prev[1]:
            frame_winners[frame_idx] = (t_grid, score, err_ms)

    return frame_winners


def apply_chord_thinning(
    token: int,
    logits_256: Optional[np.ndarray],
    max_chord_size: int,
    num_keys: int = 4,
) -> int:
    """
    Reduce acordes con más de `max_chord_size` cabezas (1 o 2) usando la probabilidad
    marginal por carril derivada de softmax(logits_256). Conserva cierres (3) intactos.
    """
    tables = get_token_tables(num_keys)
    tok = int(token)
    if max_chord_size >= num_keys or int(tables["head_count"][tok]) <= max_chord_size:
        return tok

    lane_vals = tables["lanes"][tok].copy()
    head_lanes = [l for l in range(num_keys) if lane_vals[l] in (1, 2)]

    if logits_256 is not None:
        probs = _stable_softmax(np.asarray(logits_256, dtype=np.float64))
        is_head = tables["is_head"]
        lane_probs = [float(probs[is_head[:, l]].sum()) for l in range(num_keys)]
        head_lanes.sort(key=lambda l: (-lane_probs[l], l))
    else:
        head_lanes.sort()

    keep = set(head_lanes[: max(0, int(max_chord_size))])
    for l in head_lanes:
        if l not in keep:
            lane_vals[l] = 0

    return _encode_lanes(lane_vals, num_keys)


def apply_anti_minijack(
    token: int,
    t_ms: float,
    last_lane_ms: List[float],
    open_holds: List[bool],
    logits_256: Optional[np.ndarray],
    min_gap_ms: float,
    num_keys: int = 4,
) -> Tuple[int, int, int]:
    """
    Evita repeticiones rápidas consecutivas en el mismo carril (< min_gap_ms)
    reasignando cabezas en conflicto al carril libre con mayor probabilidad marginal.
    """
    tok = int(token)
    if min_gap_ms <= 0.0 or tok == 0:
        return tok, 0, 0

    tables = get_token_tables(num_keys)
    lane_vals = tables["lanes"][tok].copy()

    if logits_256 is not None:
        probs = _stable_softmax(np.asarray(logits_256, dtype=np.float64))
        is_head = tables["is_head"]
        lane_probs = [float(probs[is_head[:, l]].sum()) for l in range(num_keys)]
    else:
        lane_probs = [1.0] * num_keys

    conflicting = [
        l
        for l in range(num_keys)
        if lane_vals[l] in (1, 2) and (t_ms - float(last_lane_ms[l]) < min_gap_ms - 1e-6)
    ]
    if not conflicting:
        return tok, 0, 0

    conflicting.sort(key=lambda l: (lane_probs[l], l))
    reassigned = 0
    unresolved = 0

    for l in conflicting:
        candidates = [
            c
            for c in range(num_keys)
            if lane_vals[c] == 0
            and not open_holds[c]
            and (t_ms - float(last_lane_ms[c]) >= min_gap_ms - 1e-6)
        ]
        if candidates:
            best_c = max(candidates, key=lambda c: (lane_probs[c], -c))
            lane_vals[best_c] = lane_vals[l]
            lane_vals[l] = 0
            reassigned += 1
        else:
            unresolved += 1

    return _encode_lanes(lane_vals, num_keys), reassigned, unresolved


def compute_minijack_stats(notes: List[NoteEvent], gap_ms: float = 120.0) -> Dict[str, float]:
    """Mide repeticiones consecutivas en el mismo carril separadas por < gap_ms."""
    by_lane: Dict[int, List[float]] = {}
    for n in notes:
        by_lane.setdefault(int(n.lane), []).append(float(n.time_ms))

    cnt = 0
    for times in by_lane.values():
        times.sort()
        for prev_t, curr_t in zip(times, times[1:]):
            if curr_t - prev_t < float(gap_ms) - 1e-6:
                cnt += 1

    rate_pct = (float(cnt) / float(max(len(notes), 1))) * 100.0 if notes else 0.0
    return {
        "minijack_count": int(cnt),
        "minijack_rate_pct": round(rate_pct, 2),
    }


def extract_raw_events_from_tokens(
    tokens: np.ndarray,
    hop_ms: int = 10,
    np_scores: Optional[np.ndarray] = None,
    num_keys: int = 4,
) -> List[dict]:
    """Convierte tokens[T] en lista cronológica de eventos {time_ms, lane, type, score, frame_idx}."""
    tables = get_token_tables(num_keys)
    lanes_lut = tables["lanes"]
    toks = np.asarray(tokens, dtype=np.int64)
    nz_frames = np.where(toks != 0)[0]

    events: List[dict] = []
    for frame in nz_frames.tolist():
        tok = int(toks[frame])
        lane_vals = lanes_lut[tok]
        t_ms = float(frame) * float(hop_ms)
        score = float(np_scores[frame]) if np_scores is not None else 1.0
        for lane in range(num_keys):
            nt = int(lane_vals[lane])
            if nt != 0:
                events.append(
                    {
                        "time_ms": t_ms,
                        "lane": lane,
                        "type": nt,
                        "score": score,
                        "frame_idx": frame,
                    }
                )
    return events


def measure_raw_structural_defects(
    raw_events: List[dict],
    beat_length_ms: float,
    min_sustain_steps: float = 1.0,
    min_release_gap_steps: float = 0.5,
) -> Dict[str, int]:
    """
    Audita defectos estructurales de una secuencia cruda sin alterarla:
      - orphan_hold_starts: inicios '2' sin '3' correspondiente antes de otra nota o fin.
      - orphan_hold_ends: cierres '3' sin '2' abierto.
      - micro_holds: holds '2->3' más cortos que min_sustain_ms.
      - same_lane_overlaps: colisiones o violaciones de release gap en el mismo carril.
    """
    step_crochet = float(beat_length_ms) / 4.0
    min_sustain_ms = float(min_sustain_steps) * step_crochet
    min_release_gap_ms = float(min_release_gap_steps) * step_crochet

    by_lane: Dict[int, List[dict]] = {0: [], 1: [], 2: [], 3: []}
    for ev in raw_events:
        by_lane.setdefault(int(ev["lane"]), []).append(ev)

    orphan_starts = 0
    orphan_ends = 0
    micro_holds = 0
    overlaps = 0

    for lane_evs in by_lane.values():
        lane_evs.sort(key=lambda e: float(e["time_ms"]))
        open_start: Optional[float] = None
        last_hold_end: Optional[float] = None

        for ev in lane_evs:
            t = float(ev["time_ms"])
            nt = int(ev["type"])

            if last_hold_end is not None and nt in (1, 2):
                if t < last_hold_end + min_release_gap_ms - 1e-6:
                    overlaps += 1
                last_hold_end = None

            if nt == 1:
                if open_start is not None:
                    orphan_starts += 1
                    overlaps += 1
                    open_start = None
            elif nt == 2:
                if open_start is not None:
                    orphan_starts += 1
                    overlaps += 1
                open_start = t
            elif nt == 3:
                if open_start is None:
                    orphan_ends += 1
                else:
                    dur = t - open_start
                    if dur < min_sustain_ms - 1e-6:
                        micro_holds += 1
                    last_hold_end = t
                    open_start = None

        if open_start is not None:
            orphan_starts += 1

    return {
        "orphan_hold_starts": int(orphan_starts),
        "orphan_hold_ends": int(orphan_ends),
        "micro_holds": int(micro_holds),
        "same_lane_overlaps": int(overlaps),
    }


def raw_events_to_notes_unmodified(
    raw_events: List[dict],
    grid_times_ms: Optional[np.ndarray] = None,
) -> List[NoteEvent]:
    """
    Convierte eventos crudos de Variante A (sin snapping ni sanitización) a NoteEvents
    para evaluación justa contra el Ground Truth.
    """
    by_lane: Dict[int, List[dict]] = {0: [], 1: [], 2: [], 3: []}
    for ev in raw_events:
        by_lane.setdefault(int(ev["lane"]), []).append(ev)

    def _nearest_grid_err(t_ms: float) -> float:
        if grid_times_ms is None or len(grid_times_ms) == 0:
            return 0.0
        pos = int(np.searchsorted(grid_times_ms, t_ms))
        best = float("inf")
        for idx in (pos - 1, pos):
            if 0 <= idx < len(grid_times_ms):
                best = min(best, abs(float(grid_times_ms[idx]) - t_ms))
        return 0.0 if not np.isfinite(best) else float(best)

    notes: List[NoteEvent] = []
    for lane, lane_evs in by_lane.items():
        lane_evs.sort(key=lambda e: float(e["time_ms"]))
        pending_hold: Optional[dict] = None

        for ev in lane_evs:
            t = float(ev["time_ms"])
            nt = int(ev["type"])
            sc = float(ev.get("score", 1.0))
            if nt == 1:
                if pending_hold is not None:
                    notes.append(
                        NoteEvent(
                            time_ms=float(pending_hold["time_ms"]),
                            lane=lane,
                            sustain_ms=0.0,
                            score=float(pending_hold.get("score", 1.0)),
                            grid_error_ms=_nearest_grid_err(float(pending_hold["time_ms"])),
                        )
                    )
                    pending_hold = None
                notes.append(
                    NoteEvent(
                        time_ms=t,
                        lane=lane,
                        sustain_ms=0.0,
                        score=sc,
                        grid_error_ms=_nearest_grid_err(t),
                    )
                )
            elif nt == 2:
                if pending_hold is not None:
                    notes.append(
                        NoteEvent(
                            time_ms=float(pending_hold["time_ms"]),
                            lane=lane,
                            sustain_ms=0.0,
                            score=float(pending_hold.get("score", 1.0)),
                            grid_error_ms=_nearest_grid_err(float(pending_hold["time_ms"])),
                        )
                    )
                pending_hold = ev
            elif nt == 3:
                if pending_hold is not None:
                    t_start = float(pending_hold["time_ms"])
                    dur = max(0.0, t - t_start)
                    notes.append(
                        NoteEvent(
                            time_ms=t_start,
                            lane=lane,
                            sustain_ms=dur,
                            score=float(pending_hold.get("score", 1.0)),
                            grid_error_ms=_nearest_grid_err(t_start),
                        )
                    )
                    pending_hold = None

        if pending_hold is not None:
            t_start = float(pending_hold["time_ms"])
            notes.append(
                NoteEvent(
                    time_ms=t_start,
                    lane=lane,
                    sustain_ms=0.0,
                    score=float(pending_hold.get("score", 1.0)),
                    grid_error_ms=_nearest_grid_err(t_start),
                )
            )

    notes.sort(key=lambda n: (n.time_ms, n.lane))
    return notes


def sanitize_events_to_notes(
    raw_events: List[dict],
    beat_length_ms: float,
    cfg: SnappingConfig,
    grid_times_ms: Optional[np.ndarray] = None,
    metric_weights: Optional[np.ndarray] = None,
) -> Tuple[List[NoteEvent], Dict[str, int]]:
    """
    Máquina de estados determinista por carril para LNs (2 -> 3), cuantización de
    sustainLength a múltiplos de stepCrochet, colapso de micro-holds, garantía de
    release gap y poda opcional por densidad (max_heads_per_sec).
    """
    step_crochet = float(beat_length_ms) / 4.0
    min_sustain_ms = float(cfg.min_sustain_steps) * step_crochet
    min_release_gap_ms = float(cfg.min_release_gap_steps) * step_crochet
    max_hold_ms = float(cfg.max_hold_beats) * float(beat_length_ms)

    stats = {
        "repaired_orphan_starts": 0,
        "repaired_orphan_ends": 0,
        "collapsed_micro_holds": 0,
        "trimmed_release_gaps": 0,
        "deduped_same_tick": 0,
        "pruned_density_heads": 0,
    }

    def _nearest_grid_err(t_ms: float) -> float:
        if grid_times_ms is None or len(grid_times_ms) == 0:
            return 0.0
        pos = int(np.searchsorted(grid_times_ms, t_ms))
        best = float("inf")
        for idx in (pos - 1, pos):
            if 0 <= idx < len(grid_times_ms):
                best = min(best, abs(float(grid_times_ms[idx]) - t_ms))
        return 0.0 if not np.isfinite(best) else float(best)

    def _quantize_sustain(dur_ms: float) -> float:
        if dur_ms <= 0.0:
            return 0.0
        steps = round(dur_ms / step_crochet)
        q_dur = float(steps) * step_crochet
        if q_dur < min_sustain_ms - 1e-6:
            return 0.0
        return q_dur

    by_lane: Dict[int, List[dict]] = {l: [] for l in range(cfg.num_keys)}
    for ev in raw_events:
        by_lane.setdefault(int(ev["lane"]), []).append(ev)

    priority = {2: 3, 1: 2, 3: 1}
    all_notes: List[NoteEvent] = []

    for lane in range(cfg.num_keys):
        lane_evs = sorted(by_lane.get(lane, []), key=lambda e: float(e["time_ms"]))
        # 1. Deduplicar eventos en el mismo timestamp (prioridad 2 > 1 > 3)
        deduped: List[dict] = []
        for ev in lane_evs:
            if deduped and abs(float(ev["time_ms"]) - float(deduped[-1]["time_ms"])) < 1e-3:
                stats["deduped_same_tick"] += 1
                if priority.get(int(ev["type"]), 0) > priority.get(int(deduped[-1]["type"]), 0):
                    deduped[-1] = ev
            else:
                deduped.append(ev)

        # 2. Máquina de estados 2 -> 3
        lane_notes: List[NoteEvent] = []
        open_hold: Optional[dict] = None

        for ev in deduped:
            t = float(ev["time_ms"])
            nt = int(ev["type"])
            sc = float(ev.get("score", 1.0))

            if nt in (1, 2):
                if open_hold is not None:
                    stats["repaired_orphan_starts"] += 1
                    t_start = float(open_hold["time_ms"])
                    max_avail = min(t - min_release_gap_ms - t_start, max_hold_ms)
                    if max_avail >= min_sustain_ms - 1e-6:
                        steps = math.floor((max_avail + 1e-6) / step_crochet)
                        q_dur = float(steps) * step_crochet
                        if q_dur < min_sustain_ms - 1e-6:
                            q_dur = 0.0
                            stats["collapsed_micro_holds"] += 1
                    else:
                        q_dur = 0.0
                        stats["collapsed_micro_holds"] += 1

                    lane_notes.append(
                        NoteEvent(
                            time_ms=t_start,
                            lane=lane,
                            sustain_ms=q_dur,
                            score=float(open_hold.get("score", 1.0)),
                            grid_error_ms=_nearest_grid_err(t_start),
                        )
                    )
                    open_hold = None

                if nt == 1:
                    lane_notes.append(
                        NoteEvent(
                            time_ms=t,
                            lane=lane,
                            sustain_ms=0.0,
                            score=sc,
                            grid_error_ms=_nearest_grid_err(t),
                        )
                    )
                else:
                    open_hold = ev

            elif nt == 3:
                if open_hold is None:
                    stats["repaired_orphan_ends"] += 1
                    continue
                t_start = float(open_hold["time_ms"])
                dur = min(max(0.0, t - t_start), max_hold_ms)
                q_dur = _quantize_sustain(dur)
                if q_dur == 0.0:
                    stats["collapsed_micro_holds"] += 1
                lane_notes.append(
                    NoteEvent(
                        time_ms=t_start,
                        lane=lane,
                        sustain_ms=q_dur,
                        score=float(open_hold.get("score", 1.0)),
                        grid_error_ms=_nearest_grid_err(t_start),
                    )
                )
                open_hold = None

        if open_hold is not None:
            stats["repaired_orphan_starts"] += 1
            t_start = float(open_hold["time_ms"])
            lane_notes.append(
                NoteEvent(
                    time_ms=t_start,
                    lane=lane,
                    sustain_ms=0.0,
                    score=float(open_hold.get("score", 1.0)),
                    grid_error_ms=_nearest_grid_err(t_start),
                )
            )

        # 3. Segundo pase de release gap entre notas consecutivas del mismo carril
        for j in range(len(lane_notes) - 1):
            cur = lane_notes[j]
            nxt = lane_notes[j + 1]
            if cur.sustain_ms > 0.0:
                limit_end = nxt.time_ms - min_release_gap_ms
                if cur.time_ms + cur.sustain_ms > limit_end + 1e-6:
                    stats["trimmed_release_gaps"] += 1
                    avail = limit_end - cur.time_ms
                    if avail < min_sustain_ms - 1e-6:
                        cur.sustain_ms = 0.0
                        stats["collapsed_micro_holds"] += 1
                    else:
                        steps = math.floor((avail + 1e-6) / step_crochet)
                        q_dur = float(steps) * step_crochet
                        if q_dur < min_sustain_ms - 1e-6:
                            cur.sustain_ms = 0.0
                            stats["collapsed_micro_holds"] += 1
                        else:
                            cur.sustain_ms = q_dur

        all_notes.extend(lane_notes)

    # 4. Poda opcional por densidad (max_heads_per_sec)
    if cfg.max_heads_per_sec is not None and cfg.max_heads_per_sec > 0 and all_notes:
        all_notes, pruned = _prune_by_density(
            all_notes,
            max_heads_per_sec=float(cfg.max_heads_per_sec),
            grid_times_ms=grid_times_ms,
            metric_weights=metric_weights,
        )
        stats["pruned_density_heads"] = pruned

    all_notes.sort(key=lambda n: (n.time_ms, n.lane))
    return all_notes, stats


def _prune_by_density(
    notes: List[NoteEvent],
    max_heads_per_sec: float,
    grid_times_ms: Optional[np.ndarray],
    metric_weights: Optional[np.ndarray],
) -> Tuple[List[NoteEvent], int]:
    """Poda notas en ventanas deslizantes de 1000 ms conservando pulsos fuertes y alto score."""
    groups: Dict[float, List[NoteEvent]] = {}
    for n in notes:
        key = round(n.time_ms, 3)
        groups.setdefault(key, []).append(n)

    def _metric_w(t_ms: float) -> float:
        if grid_times_ms is None or metric_weights is None or len(grid_times_ms) == 0:
            return 0.5
        pos = int(np.searchsorted(grid_times_ms, t_ms))
        best_i = -1
        best_d = float("inf")
        for idx in (pos - 1, pos):
            if 0 <= idx < len(grid_times_ms):
                d = abs(float(grid_times_ms[idx]) - t_ms)
                if d < best_d:
                    best_d = d
                    best_i = idx
        return float(metric_weights[best_i]) if best_i >= 0 else 0.5

    max_allowed = max(1, int(math.floor(max_heads_per_sec)))
    times_sorted = sorted(groups.keys())
    alive = {t: True for t in times_sorted}
    pruned_count = 0

    left = 0
    window: List[float] = []
    for t in times_sorted:
        window.append(t)
        while window and window[0] < t - 1000.0 + 1e-6:
            window.pop(0)
        while sum(len(groups[wt]) for wt in window if alive[wt]) > max_allowed:
            active_ts = [wt for wt in window if alive[wt]]
            if not active_ts:
                break
            worst_t = min(
                active_ts,
                key=lambda wt: max(n.score for n in groups[wt]) + 0.25 * _metric_w(wt),
            )
            alive[worst_t] = False
            pruned_count += len(groups[worst_t])

    kept: List[NoteEvent] = []
    for t in times_sorted:
        if alive[t]:
            kept.extend(groups[t])
    return kept, pruned_count


@torch.inference_mode()
def prepare_ns_inputs(
    model: torch.nn.Module,
    specs: torch.Tensor,
    beat_phases: torch.Tensor,
    beat_nums: torch.Tensor,
    difficulties: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ejecuta np_forward y arma el tensor base ns_in compatible con OsuModel."""
    conv_outs, bp_emb, bn_emb, diff_proj, np_proj_1_out, np_pred = model.np_forward(
        specs, beat_phases, beat_nums, difficulties
    )
    model_name = type(model).__name__
    if model_name == "OsuModelNpPred":
        ns_pre_proj = model.ns_pre_proj(np_pred.unsqueeze(-1))
        ns_in = torch.cat([conv_outs, ns_pre_proj, bp_emb, bn_emb, diff_proj], dim=-1)
    elif model_name == "ControlModel":
        ns_pre_proj = model.gelu(model.ns_pre_proj(np_pred))
        ns_in = torch.cat([ns_pre_proj, bp_emb, bn_emb, diff_proj], dim=-1)
    else:
        ns_pre_proj = model.gelu(model.ns_pre_proj(np_proj_1_out))
        ns_in = torch.cat([conv_outs, ns_pre_proj, bp_emb, bn_emb, diff_proj], dim=-1)
    return np_pred, ns_in


_prepare_ns_inputs = prepare_ns_inputs


@torch.inference_mode()
def decode_raw_and_posthoc(
    model: torch.nn.Module,
    specs: torch.Tensor,
    beat_phases: torch.Tensor,
    beat_nums: torch.Tensor,
    difficulties: torch.Tensor,
    offset_ms: float,
    beat_length_ms: float,
    cfg_posthoc: SnappingConfig,
) -> dict:
    """
    Ejecuta OsuModel.infer() una sola vez y produce:
      - Variante A (raw): tokens sin snapping ni sanitización + auditoría de defectos.
      - Variante B (posthoc): proyección a la rejilla + chord thinning + sanitización LN.
    """
    model.eval()
    device = specs.device
    num_frames = int(specs.shape[2])
    duration_ms = float(num_frames) * float(cfg_posthoc.hop_ms)

    np_pred_t, ns_in = _prepare_ns_inputs(model, specs, beat_phases, beat_nums, difficulties)
    np_pred = np_pred_t[0].detach().cpu().numpy().astype(np.float64)

    tokens = np.zeros(num_frames, dtype=np.int64)
    nonzero_logits: Dict[int, np.ndarray] = {}

    action_emb = model.action_emb(torch.zeros([1, 1], dtype=torch.long, device=device))
    last_hidden = torch.zeros([model.ns_num_layers, 1, model.ns_hidden_size], device=device)

    for i in range(num_frames):
        ns_in_temp = torch.cat([ns_in[:, i : i + 1], action_emb], dim=-1)
        ns_out, last_hidden = model.ns_gru(ns_in_temp, last_hidden)
        ns_proj_1_out = model.gelu(model.ns_proj_1(ns_out))
        ns_logit = model.ns_proj_2(ns_proj_1_out)
        ns_pred = ns_logit.argmax(dim=-1)
        tok = int(ns_pred.item())
        tokens[i] = tok
        if tok != 0:
            nonzero_logits[i] = ns_logit[0, 0].detach().cpu().numpy()
        action_emb = model.action_emb(ns_pred)

    grid_times, metric_weights = build_beat_grid(
        duration_ms=duration_ms,
        offset_ms=offset_ms,
        beat_length_ms=beat_length_ms,
        subdivision=cfg_posthoc.snap_grid_subdivision,
        note_shift_ms=cfg_posthoc.note_shift_ms,
        allow_triplets=cfg_posthoc.allow_triplets,
    )

    # Variante A: Raw
    raw_events = extract_raw_events_from_tokens(
        tokens, hop_ms=cfg_posthoc.hop_ms, np_scores=np_pred, num_keys=cfg_posthoc.num_keys
    )
    raw_defects = measure_raw_structural_defects(
        raw_events,
        beat_length_ms=beat_length_ms,
        min_sustain_steps=cfg_posthoc.min_sustain_steps,
        min_release_gap_steps=cfg_posthoc.min_release_gap_steps,
    )
    raw_notes = raw_events_to_notes_unmodified(raw_events, grid_times_ms=grid_times)

    # Variante B: Snapping Post-Hoc
    step_ms = float(beat_length_ms) / float(cfg_posthoc.snap_grid_subdivision)
    tol_ms = (
        float(cfg_posthoc.snap_tolerance_ms)
        if cfg_posthoc.snap_tolerance_ms is not None
        else min(35.0, 0.45 * step_ms)
    )

    # Mapear cada frame no nulo al tick más cercano dentro de tol_ms
    # Si múltiples eventos caen en (grid_idx, lane), conservar prioridad 2 > 1 > 3 y mayor np_score
    priority = {2: 3, 1: 2, 3: 1}
    snapped_grid_lane: Dict[Tuple[int, int], dict] = {}
    grid_best_frame: Dict[int, Tuple[float, int]] = {}
    dropped_out_of_tol = 0

    for ev in raw_events:
        if len(grid_times) == 0:
            dropped_out_of_tol += 1
            continue
        t_ms = float(ev["time_ms"])
        pos = int(np.searchsorted(grid_times, t_ms))
        best_idx = -1
        best_err = float("inf")
        for cand_idx in (pos - 1, pos):
            if 0 <= cand_idx < len(grid_times):
                err = abs(float(grid_times[cand_idx]) - t_ms)
                if err < best_err:
                    best_err = err
                    best_idx = cand_idx
        if best_idx < 0 or best_err > tol_ms:
            dropped_out_of_tol += 1
            continue

        lane = int(ev["lane"])
        nt = int(ev["type"])
        sc = float(ev["score"])
        f_idx = int(ev["frame_idx"])

        prev_f = grid_best_frame.get(best_idx)
        if prev_f is None or sc > prev_f[0]:
            grid_best_frame[best_idx] = (sc, f_idx)

        key = (best_idx, lane)
        prev = snapped_grid_lane.get(key)
        cand_rank = (priority.get(nt, 0), sc)
        if prev is None or cand_rank > (priority.get(int(prev["type"]), 0), float(prev["score"])):
            snapped_grid_lane[key] = {
                "time_ms": float(grid_times[best_idx]),
                "lane": lane,
                "type": nt,
                "score": sc,
                "grid_idx": best_idx,
            }

    # Agrupar por grid_idx para aplicar chord_thinning usando los logits del mejor frame del tick
    events_by_grid: Dict[int, List[dict]] = {}
    for ev in snapped_grid_lane.values():
        events_by_grid.setdefault(int(ev["grid_idx"]), []).append(ev)

    posthoc_events: List[dict] = []
    thinned_heads = 0
    for grid_idx in sorted(events_by_grid.keys()):
        evs = events_by_grid[grid_idx]
        if cfg_posthoc.chord_thinning:
            lane_arr = np.zeros(cfg_posthoc.num_keys, dtype=np.int64)
            for ev in evs:
                lane_arr[int(ev["lane"])] = int(ev["type"])
            tok_before = _encode_lanes(lane_arr, cfg_posthoc.num_keys)
            best_f = grid_best_frame[grid_idx][1]
            tok_after = apply_chord_thinning(
                tok_before,
                nonzero_logits.get(best_f),
                max_chord_size=cfg_posthoc.max_chord_size,
                num_keys=cfg_posthoc.num_keys,
            )
            if tok_after != tok_before:
                lanes_after = get_token_tables(cfg_posthoc.num_keys)["lanes"][tok_after]
                kept_evs = []
                for ev in evs:
                    if int(lanes_after[int(ev["lane"])]) != 0:
                        kept_evs.append(ev)
                    else:
                        thinned_heads += 1
                evs = kept_evs
        posthoc_events.extend(evs)

    posthoc_notes, posthoc_repairs = sanitize_events_to_notes(
        posthoc_events,
        beat_length_ms=beat_length_ms,
        cfg=cfg_posthoc,
        grid_times_ms=grid_times,
        metric_weights=metric_weights,
    )
    posthoc_repairs["dropped_out_of_tolerance"] = int(dropped_out_of_tol)
    posthoc_repairs["thinned_chord_heads"] = int(thinned_heads)

    return {
        "raw_notes": raw_notes,
        "raw_defects": raw_defects,
        "posthoc_notes": posthoc_notes,
        "posthoc_repairs": posthoc_repairs,
        "np_pred": np_pred,
        "grid_times_ms": grid_times,
    }


@torch.inference_mode()
def decode_guided_np(
    model: torch.nn.Module,
    specs: Optional[torch.Tensor],
    beat_phases: Optional[torch.Tensor],
    beat_nums: Optional[torch.Tensor],
    difficulties: Optional[torch.Tensor],
    offset_ms: float,
    beat_length_ms: float,
    cfg: SnappingConfig,
    precomputed: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    collect_hold_gaps: bool = False,
) -> dict:
    """
    Variante C (Guided-NP):
      1. Peak-picking Hamming sobre np_pred -> ticks anclados en la rejilla.
      2. Decodificación autoregresiva con máscara de validez de estados por carril y
         enmascaramiento de T0 en onsets validados.
      3. Chord thinning con probabilidades marginales + anti-minijack + sesgos opcionales
         de holds/jumps + sanitización determinista LN.
    """
    model.eval()
    if precomputed is not None:
        np_pred_t, ns_in = precomputed
        device = ns_in.device
        num_frames = int(ns_in.shape[1])
    else:
        assert specs is not None and beat_phases is not None and beat_nums is not None and difficulties is not None
        device = specs.device
        num_frames = int(specs.shape[2])
        np_pred_t, ns_in = prepare_ns_inputs(model, specs, beat_phases, beat_nums, difficulties)

    duration_ms = float(num_frames) * float(cfg.hop_ms)
    np_pred = np_pred_t[0].detach().cpu().numpy().astype(np.float64)

    grid_times, metric_weights = build_beat_grid(
        duration_ms=duration_ms,
        offset_ms=offset_ms,
        beat_length_ms=beat_length_ms,
        subdivision=cfg.snap_grid_subdivision,
        note_shift_ms=cfg.note_shift_ms,
        allow_triplets=cfg.allow_triplets,
    )

    peak_frames, peak_scores, smooth_np = pick_onset_peaks(np_pred, beat_length_ms, cfg)
    snapped_onsets = snap_peaks_to_grid(
        peak_frames=peak_frames,
        peak_scores=peak_scores,
        grid_times_ms=grid_times,
        num_frames=num_frames,
        beat_length_ms=beat_length_ms,
        cfg=cfg,
    )

    # Mapa frame_idx -> exact_grid_time_ms para todos los ticks (habilita cierres '3' on-grid)
    grid_frame_to_time: Dict[int, float] = {}
    for tg in grid_times.tolist():
        f_idx = int(np.clip(round(tg / float(cfg.hop_ms)), 0, num_frames - 1))
        if f_idx not in grid_frame_to_time:
            grid_frame_to_time[f_idx] = float(tg)

    tables = get_token_tables(cfg.num_keys)
    lanes_lut = tables["lanes"]
    has_head_mask = tables["has_head"]
    only_tails_or_empty = tables["only_tails_or_empty"]
    is_head_lut = tables["is_head"]
    is_tail_lut = tables["is_tail"]
    has_hold_start_mask = tables["has_hold_start"]
    is_tap_only_head_mask = tables["is_tap_only_head"]
    is_multi_head_mask = tables["is_multi_head"]
    has_tail_mask = tables["has_tail"]
    head_count_lut = tables["head_count"]

    step_crochet = float(beat_length_ms) / 4.0
    min_sustain_ms = float(cfg.min_sustain_steps) * step_crochet
    max_hold_ms = float(cfg.max_hold_beats) * float(beat_length_ms)

    open_holds = [False] * cfg.num_keys
    open_start_ms = [0.0] * cfg.num_keys
    last_lane_ms = [-1e9] * cfg.num_keys

    action_emb = model.action_emb(torch.zeros([1, 1], dtype=torch.long, device=device))
    last_hidden = torch.zeros([model.ns_num_layers, 1, model.ns_hidden_size], device=device)

    collected_events: List[dict] = []
    tap_vs_hold_gaps: List[float] = []
    thinned_heads = 0
    reassigned_minijacks = 0
    unresolved_minijacks = 0

    for i in range(num_frames):
        ns_in_temp = torch.cat([ns_in[:, i : i + 1], action_emb], dim=-1)
        ns_out, last_hidden = model.ns_gru(ns_in_temp, last_hidden)

        is_onset_frame = i in snapped_onsets
        has_open = any(open_holds)

        if not is_onset_frame and (not has_open or i not in grid_frame_to_time):
            tok = 0
            tok_tensor = torch.zeros([1, 1], dtype=torch.long, device=device)
        else:
            ns_proj_1_out = model.gelu(model.ns_proj_1(ns_out))
            logits_np = model.ns_proj_2(ns_proj_1_out)[0, 0].detach().cpu().numpy().astype(np.float64)

            valid = np.ones(len(lanes_lut), dtype=bool)
            cur_t_ms = (
                snapped_onsets[i][0] if is_onset_frame else grid_frame_to_time[i]
            )

            for l in range(cfg.num_keys):
                if open_holds[l]:
                    valid &= ~is_head_lut[:, l]
                    held_dur = cur_t_ms - open_start_ms[l]
                    if held_dur >= max_hold_ms - 1e-6:
                        valid &= is_tail_lut[:, l]
                    elif held_dur < min_sustain_ms - 1e-6:
                        valid &= ~is_tail_lut[:, l]
                else:
                    valid &= ~is_tail_lut[:, l]

            if is_onset_frame:
                if not all(open_holds):
                    valid_with_head = valid & has_head_mask
                    if np.any(valid_with_head):
                        valid = valid_with_head
            else:
                valid_tails = valid & only_tails_or_empty
                if np.any(valid_tails):
                    valid = valid_tails

            if not np.any(valid):
                tok = 0
            else:
                if is_onset_frame and collect_hold_gaps:
                    tap_mask = valid & is_tap_only_head_mask
                    hold_mask = valid & has_hold_start_mask & (head_count_lut <= cfg.max_chord_size)
                    if np.any(tap_mask) and np.any(hold_mask):
                        best_tap = float(np.max(logits_np[tap_mask]))
                        best_hold = float(np.max(logits_np[hold_mask]))
                        tap_vs_hold_gaps.append(best_tap - best_hold)

                adjusted_logits = logits_np.copy()
                if is_onset_frame:
                    if cfg.jump_logit_penalty != 0.0:
                        adjusted_logits[is_multi_head_mask] -= float(cfg.jump_logit_penalty)
                    if cfg.hold_start_bias != 0.0:
                        hold_bias_mask = has_hold_start_mask & (head_count_lut <= cfg.max_chord_size)
                        adjusted_logits[hold_bias_mask] += float(cfg.hold_start_bias)
                    if cfg.hold_end_bias != 0.0 and has_open:
                        can_close_mask = np.zeros(len(lanes_lut), dtype=bool)
                        for l in range(cfg.num_keys):
                            if open_holds[l] and (cur_t_ms - open_start_ms[l] >= min_sustain_ms - 1e-6):
                                can_close_mask |= is_tail_lut[:, l]
                        adjusted_logits[can_close_mask] += float(cfg.hold_end_bias)
                else:
                    if cfg.hold_end_bias != 0.0:
                        adjusted_logits[has_tail_mask] += float(cfg.hold_end_bias)

                masked_logits = np.where(valid, adjusted_logits, -1e9)
                tok = int(np.argmax(masked_logits))

                if is_onset_frame and cfg.chord_thinning:
                    tok_thinned = apply_chord_thinning(
                        tok, adjusted_logits, max_chord_size=cfg.max_chord_size, num_keys=cfg.num_keys
                    )
                    if tok_thinned != tok:
                        thinned_heads += int(head_count_lut[tok] - head_count_lut[tok_thinned])
                        tok = tok_thinned

                if is_onset_frame and cfg.min_same_lane_gap_ms > 0.0 and tok != 0:
                    tok_aj, r_cnt, u_cnt = apply_anti_minijack(
                        tok,
                        t_ms=cur_t_ms,
                        last_lane_ms=last_lane_ms,
                        open_holds=open_holds,
                        logits_256=adjusted_logits,
                        min_gap_ms=cfg.min_same_lane_gap_ms,
                        num_keys=cfg.num_keys,
                    )
                    tok = tok_aj
                    reassigned_minijacks += r_cnt
                    unresolved_minijacks += u_cnt

            tok_tensor = torch.tensor([[tok]], dtype=torch.long, device=device)

            if tok != 0:
                lane_vals = lanes_lut[tok]
                ev_time = snapped_onsets[i][0] if is_onset_frame else grid_frame_to_time[i]
                ev_score = snapped_onsets[i][1] if is_onset_frame else float(np_pred[i])
                for l in range(cfg.num_keys):
                    nt = int(lane_vals[l])
                    if nt == 0:
                        continue
                    if nt == 2:
                        open_holds[l] = True
                        open_start_ms[l] = ev_time
                    elif nt == 3:
                        open_holds[l] = False
                    if nt in (1, 2, 3):
                        last_lane_ms[l] = float(ev_time)
                    collected_events.append(
                        {
                            "time_ms": float(ev_time),
                            "lane": l,
                            "type": nt,
                            "score": float(ev_score),
                        }
                    )

        action_emb = model.action_emb(tok_tensor)

    notes, repairs = sanitize_events_to_notes(
        collected_events,
        beat_length_ms=beat_length_ms,
        cfg=cfg,
        grid_times_ms=grid_times,
        metric_weights=metric_weights,
    )
    repairs["thinned_chord_heads"] = int(thinned_heads)
    repairs["reassigned_minijacks"] = int(reassigned_minijacks)
    repairs["unresolved_minijacks"] = int(unresolved_minijacks)

    return {
        "notes": notes,
        "repairs": repairs,
        "num_peaks_raw": int(len(peak_frames)),
        "num_peaks_snapped": int(len(snapped_onsets)),
        "np_pred": np_pred,
        "np_smooth": smooth_np,
        "grid_times_ms": grid_times,
        "tap_vs_hold_gaps": tap_vs_hold_gaps,
    }
