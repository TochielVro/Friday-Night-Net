import sys
from pathlib import Path
import unittest

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import OsuModel
from snapping import (
    NoteEvent,
    SnappingConfig,
    apply_anti_minijack,
    apply_chord_thinning,
    build_beat_grid,
    compute_minijack_stats,
    decode_guided_np,
    estimate_timing_from_tensors,
    measure_raw_structural_defects,
    pick_onset_peaks,
    prepare_ns_inputs,
    sanitize_events_to_notes,
    snap_peaks_to_grid,
)


class TestSnapping(unittest.TestCase):
    def test_estimate_timing_from_tensors(self):
        bpm_gt = 185.0
        bl_gt = 60000.0 / bpm_gt
        offset_gt = 142.5
        hop_ms = 10
        num_frames = 12000  # 120s
        times = np.arange(num_frames, dtype=np.float64) * hop_ms

        base = round(1.0 / 48.0, 5)
        bp = np.round((((times - offset_gt) % bl_gt) / bl_gt) / base).astype(np.int64)
        bn = np.floor(((times - offset_gt) / bl_gt) % 4.0).astype(np.int64)

        offset_est, bl_est, bpm_est = estimate_timing_from_tensors(bp, bn, hop_ms=hop_ms, beat_division=48)
        self.assertLess(abs(bpm_est - bpm_gt), 0.01)
        self.assertLess(abs(bl_est - bl_gt), 0.05)

        period = 4.0 * bl_gt
        diff = abs((offset_est - offset_gt) % period)
        diff = min(diff, period - diff)
        self.assertLess(diff, 0.6)

    def test_hamming_and_peak_picking_185bpm(self):
        bl_ms = 60000.0 / 185.0  # 324.324ms -> step = 81.081ms
        probs = np.zeros(200, dtype=np.float64)
        # Doble pico separado por 10-20ms
        probs[50] = 0.85
        probs[51] = 0.80
        probs[52] = 0.78
        # Dos semicorcheas consecutivas a 185 BPM (~80ms = 8 frames)
        probs[100] = 0.90
        probs[108] = 0.88

        cfg = SnappingConfig(hamming_window=3, onset_threshold=0.4755, snap_grid_subdivision=4)
        peaks, scores, _ = pick_onset_peaks(probs, bl_ms, cfg)

        self.assertEqual(len(peaks), 3)
        self.assertTrue(49 <= peaks[0] <= 53)
        self.assertTrue(99 <= peaks[1] <= 101)
        self.assertTrue(107 <= peaks[2] <= 109)
        self.assertTrue(np.all(scores >= 0.4755))

    def test_snap_peaks_to_grid_collision_and_tolerance(self):
        bl_ms = 500.0  # 120 BPM -> step = 125ms
        grid_times, _ = build_beat_grid(duration_ms=2000.0, offset_ms=0.0, beat_length_ms=bl_ms, subdivision=4)
        cfg = SnappingConfig(snap_grid_subdivision=4, hop_ms=10)
        # tol_ms = min(35, 0.45 * 125) = 35ms
        # Ticks cerca de 500ms (frame 50) y 1000ms (frame 100):
        # frames 49 (490ms, score 0.6) y 52 (520ms, score 0.9) colisionan en tick 500ms -> gana 0.9
        # frame 80 (800ms) esta a 50ms del tick 750ms y 75ms de 875ms -> fuera de tol (35ms), descartado
        peak_frames = np.array([49, 52, 80], dtype=np.int64)
        peak_scores = np.array([0.60, 0.90, 0.95], dtype=np.float64)

        snapped = snap_peaks_to_grid(peak_frames, peak_scores, grid_times, num_frames=200, beat_length_ms=bl_ms, cfg=cfg)
        self.assertEqual(len(snapped), 1)
        self.assertIn(50, snapped)
        t_grid, sc, err = snapped[50]
        self.assertAlmostEqual(t_grid, 500.0, places=4)
        self.assertAlmostEqual(sc, 0.90, places=4)
        self.assertAlmostEqual(err, 20.0, places=4)

    def test_apply_chord_thinning_uses_marginal_probs(self):
        # T81 = (1, 0, 1, 1) -> l0=1, l1=0, l2=1, l3=1
        # T17 = (1, 0, 1, 0) -> l0=1, l1=0, l2=1, l3=0
        logits = np.full(256, -10.0, dtype=np.float64)
        logits[1] = 3.0    # masa fuerte en carril 0
        logits[16] = 2.5   # masa fuerte en carril 2
        logits[64] = -1.0  # poca masa en carril 3

        thinned = apply_chord_thinning(token=81, logits_256=logits, max_chord_size=2, num_keys=4)
        self.assertEqual(thinned, 17)

    def test_sanitize_holds_state_machine(self):
        bl_ms = 400.0  # 150 BPM -> stepCrochet = 100ms
        step_ms = bl_ms / 4.0
        raw_events = [
            {"time_ms": 100.0, "lane": 0, "type": 3, "score": 0.8},  # 3 huérfano
            {"time_ms": 200.0, "lane": 0, "type": 2, "score": 0.9},  # micro-hold 30ms
            {"time_ms": 230.0, "lane": 0, "type": 3, "score": 0.9},
            {"time_ms": 400.0, "lane": 1, "type": 2, "score": 0.9},  # hold largo solapando nota en 600ms
            {"time_ms": 620.0, "lane": 1, "type": 3, "score": 0.9},
            {"time_ms": 600.0, "lane": 1, "type": 1, "score": 0.85},  # tap antes del 3!
            {"time_ms": 900.0, "lane": 2, "type": 2, "score": 0.8},  # 2 sin cierre al final
            {"time_ms": 1000.0, "lane": 3, "type": 2, "score": 0.9},  # hold válido 250ms -> cuantiza a 200ms o 300ms
            {"time_ms": 1250.0, "lane": 3, "type": 3, "score": 0.9},
        ]

        raw_defects = measure_raw_structural_defects(raw_events, beat_length_ms=bl_ms)
        self.assertGreater(sum(raw_defects.values()), 0)

        cfg = SnappingConfig(min_sustain_steps=1.0, min_release_gap_steps=0.5, max_heads_per_sec=None)
        grid_times, weights = build_beat_grid(2000.0, 0.0, bl_ms, subdivision=4)
        notes, stats = sanitize_events_to_notes(raw_events, bl_ms, cfg, grid_times, weights)

        # Verificar 0 defectos tras sanitización reconstruyendo eventos
        rebuilt = []
        for n in notes:
            if n.sustain_ms > 0.0:
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 2})
                rebuilt.append({"time_ms": n.time_ms + n.sustain_ms, "lane": n.lane, "type": 3})
            else:
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 1})

        after_defects = measure_raw_structural_defects(rebuilt, beat_length_ms=bl_ms)
        self.assertEqual(sum(after_defects.values()), 0)
        self.assertGreater(stats["repaired_orphan_ends"], 0)
        self.assertGreater(stats["repaired_orphan_starts"], 0)
        self.assertGreater(stats["collapsed_micro_holds"], 0)

        for n in notes:
            if n.sustain_ms > 0.0:
                ratio = n.sustain_ms / step_ms
                self.assertAlmostEqual(ratio, round(ratio), places=5)
                self.assertGreaterEqual(n.sustain_ms, step_ms - 1e-6)

    def test_guided_np_decoding_constraints(self):
        torch.manual_seed(0)
        hp = {
            "bp_emb_dim": 8,
            "bn_emb_dim": 4,
            "diff_emb_dim": 4,
            "np_hidden_size": 16,
            "np_num_layers": 1,
            "ns_pre_proj_size": 8,
            "ns_hidden_size": 16,
            "ns_num_layers": 1,
            "action_emb_dim": 8,
        }
        model = OsuModel(hp).eval()

        num_frames = 120
        bl_ms = 324.3243  # ~185 BPM
        offset_ms = 20.0
        times = np.arange(num_frames, dtype=np.float64) * 10.0
        base = round(1.0 / 48.0, 5)
        bp = torch.from_numpy(np.round((((times - offset_ms) % bl_ms) / bl_ms) / base)).long().unsqueeze(0)
        bn = torch.from_numpy(np.floor(((times - offset_ms) / bl_ms) % 4.0)).long().unsqueeze(0)
        specs = torch.randn(1, 3, num_frames, 80)
        diff = torch.full((1, num_frames, 1), 0.8, dtype=torch.float32)

        # Umbral bajo 0.1 para garantizar activación en modelo aleatorio
        cfg = SnappingConfig(
            mode="guided_np",
            snap_grid_subdivision=4,
            hamming_window=3,
            onset_threshold=0.1,
            chord_thinning=True,
            max_chord_size=2,
        )
        res = decode_guided_np(model, specs, bp, bn, diff, offset_ms, bl_ms, cfg)
        notes = res["notes"]
        self.assertGreater(len(notes), 0)

        step_ms = bl_ms / cfg.snap_grid_subdivision
        tol = min(35.0, 0.45 * step_ms)
        by_time = {}
        rebuilt = []
        for n in notes:
            self.assertLessEqual(n.grid_error_ms, tol)
            self.assertLess(n.grid_error_ms, 1e-4)
            key = round(n.time_ms, 3)
            by_time[key] = by_time.get(key, 0) + 1
            if n.sustain_ms > 0.0:
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 2})
                rebuilt.append({"time_ms": n.time_ms + n.sustain_ms, "lane": n.lane, "type": 3})
            else:
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 1})

        self.assertTrue(all(cnt <= 2 for cnt in by_time.values()))
        defects = measure_raw_structural_defects(rebuilt, beat_length_ms=bl_ms)
        self.assertEqual(sum(defects.values()), 0)

    def test_anti_minijack_reassigns_to_highest_prob_free_lane(self):
        last_lane_ms = [500.0, 0.0, 0.0, 0.0]
        open_holds = [False, True, False, False]  # carril 1 ocupado por hold abierto
        logits = np.full(256, -10.0, dtype=np.float64)
        logits[1] = 2.0
        logits[4] = 5.0    # carril 1 aunque alto no es elegible por open_holds[1]=True
        logits[16] = 4.0   # carril 2 libre con mayor prob marginal
        logits[64] = 1.0   # carril 3 libre con menor prob

        tok_new, reassigned, unresolved = apply_anti_minijack(
            token=1,
            t_ms=580.0,
            last_lane_ms=last_lane_ms,
            open_holds=open_holds,
            logits_256=logits,
            min_gap_ms=120.0,
            num_keys=4,
        )
        self.assertEqual(tok_new, 16)
        self.assertEqual(reassigned, 1)
        self.assertEqual(unresolved, 0)

        mj = compute_minijack_stats([NoteEvent(500.0, 0), NoteEvent(580.0, 2)], gap_ms=120.0)
        self.assertEqual(mj["minijack_count"], 0)

    def test_hold_start_bias_produces_valid_quantized_sustains(self):
        torch.manual_seed(7)
        hp = {
            "bp_emb_dim": 8,
            "bn_emb_dim": 4,
            "diff_emb_dim": 4,
            "np_hidden_size": 16,
            "np_num_layers": 1,
            "ns_pre_proj_size": 8,
            "ns_hidden_size": 16,
            "ns_num_layers": 1,
            "action_emb_dim": 8,
        }
        model = OsuModel(hp).eval()

        num_frames = 240
        bl_ms = 400.0  # 150 BPM -> stepCrochet = 100ms
        step_ms = bl_ms / 4.0
        offset_ms = 10.0
        times = np.arange(num_frames, dtype=np.float64) * 10.0
        base = round(1.0 / 48.0, 5)
        bp = torch.from_numpy(np.round((((times - offset_ms) % bl_ms) / bl_ms) / base)).long().unsqueeze(0)
        bn = torch.from_numpy(np.floor(((times - offset_ms) / bl_ms) % 4.0)).long().unsqueeze(0)
        specs = torch.randn(1, 3, num_frames, 80)
        diff = torch.full((1, num_frames, 1), 0.6, dtype=torch.float32)

        cfg = SnappingConfig(
            mode="guided_np",
            snap_grid_subdivision=4,
            hamming_window=3,
            onset_threshold=0.1,
            chord_thinning=True,
            max_chord_size=2,
            hold_start_bias=8.0,
            hold_end_bias=2.0,
            max_hold_beats=2.0,
        )
        res = decode_guided_np(model, specs, bp, bn, diff, offset_ms, bl_ms, cfg)
        notes = res["notes"]
        holds = [n for n in notes if n.sustain_ms > 0.0]
        self.assertGreater(len(holds), 0)

        rebuilt = []
        for n in notes:
            if n.sustain_ms > 0.0:
                ratio = n.sustain_ms / step_ms
                self.assertAlmostEqual(ratio, round(ratio), places=5)
                self.assertGreaterEqual(n.sustain_ms, step_ms - 1e-6)
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 2})
                rebuilt.append({"time_ms": n.time_ms + n.sustain_ms, "lane": n.lane, "type": 3})
            else:
                rebuilt.append({"time_ms": n.time_ms, "lane": n.lane, "type": 1})

        defects = measure_raw_structural_defects(rebuilt, beat_length_ms=bl_ms)
        self.assertEqual(sum(defects.values()), 0)

    def test_precomputed_ns_inputs_matches_full_decode(self):
        torch.manual_seed(11)
        hp = {
            "bp_emb_dim": 8,
            "bn_emb_dim": 4,
            "diff_emb_dim": 4,
            "np_hidden_size": 16,
            "np_num_layers": 1,
            "ns_pre_proj_size": 8,
            "ns_hidden_size": 16,
            "ns_num_layers": 1,
            "action_emb_dim": 8,
        }
        model = OsuModel(hp).eval()

        num_frames = 120
        bl_ms = 324.3243
        offset_ms = 20.0
        times = np.arange(num_frames, dtype=np.float64) * 10.0
        base = round(1.0 / 48.0, 5)
        bp = torch.from_numpy(np.round((((times - offset_ms) % bl_ms) / bl_ms) / base)).long().unsqueeze(0)
        bn = torch.from_numpy(np.floor(((times - offset_ms) / bl_ms) % 4.0)).long().unsqueeze(0)
        specs = torch.randn(1, 3, num_frames, 80)
        diff = torch.full((1, num_frames, 1), 0.8, dtype=torch.float32)

        cfg = SnappingConfig(
            mode="guided_np",
            snap_grid_subdivision=4,
            hamming_window=3,
            onset_threshold=0.1,
            min_same_lane_gap_ms=120.0,
        )
        res_direct = decode_guided_np(model, specs, bp, bn, diff, offset_ms, bl_ms, cfg)
        precomp = prepare_ns_inputs(model, specs, bp, bn, diff)
        res_pre = decode_guided_np(model, None, None, None, None, offset_ms, bl_ms, cfg, precomputed=precomp)

        self.assertEqual(res_direct["notes"], res_pre["notes"])


if __name__ == "__main__":
    unittest.main()
