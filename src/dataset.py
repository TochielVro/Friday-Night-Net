import random
from pathlib import Path
import torch


def _build_4k_mirror_lut():
    """Build lookup table [256] mapping 4K base-4 token (l0, l1, l2, l3) -> (l3, l2, l1, l0)."""
    lut = []
    for token in range(256):
        l0 = (token // 1) % 4
        l1 = (token // 4) % 4
        l2 = (token // 16) % 4
        l3 = (token // 64) % 4
        mirrored = l3 * 1 + l2 * 4 + l1 * 16 + l0 * 64
        lut.append(mirrored)
    return torch.tensor(lut, dtype=torch.int32)


MIRROR_4K_LUT = _build_4k_mirror_lut()


def split_indices_by_song(beatmap_fns, train_ratio: float = 0.85, seed: int = 42):
    """Group beatmaps by song stem (`<song_id>-...`) to prevent audio leakage between train and val."""
    song_to_indices = {}
    for idx, fn in enumerate(beatmap_fns):
        song_id = fn.stem.split('-')[0]
        song_to_indices.setdefault(song_id, []).append(idx)

    unique_songs = sorted(song_to_indices.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_songs)

    n_songs = len(unique_songs)
    if n_songs < 2:
        train_songs = unique_songs
        val_songs = []
    else:
        n_train = max(1, min(n_songs - 1, int(round(n_songs * train_ratio))))
        train_songs = sorted(unique_songs[:n_train])
        val_songs = sorted(unique_songs[n_train:])

    train_indices = [idx for s in train_songs for idx in song_to_indices[s]]
    val_indices = [idx for s in val_songs for idx in song_to_indices[s]]
    return train_indices, val_indices, train_songs, val_songs


class OsuDataset:
    """
    Loads pre-converted .pt beatmaps and audio spectrograms into memory.
    Supports subsetting by indices, multi-window sampling per epoch, and
    deterministic slicing for reproducible validation metrics.
    """

    def __init__(
        self,
        beatmap_path: Path,
        audio_path: Path,
        indices=None,
        windows_per_epoch: int = 1,
        deterministic: bool = False,
        lane_mirror: bool = False,
    ):
        self.beatmap_fns = sorted(list(Path(beatmap_path).glob('*.pt')))
        self.audio_fns = sorted(list(Path(audio_path).glob('*.pt')))

        self.beatmap_stems = [fn.stem.split('-')[0] for fn in self.beatmap_fns]
        self.audio_stems = [fn.stem for fn in self.audio_fns]
        self.audio_index_map = {stem: i for i, stem in enumerate(self.audio_stems)}

        if indices is None:
            self.active_indices = list(range(len(self.beatmap_fns)))
        else:
            self.active_indices = list(indices)

        self.windows_per_epoch = max(1, int(windows_per_epoch))
        self.deterministic = bool(deterministic)
        self.lane_mirror = bool(lane_mirror)

        # Load only active beatmaps and their corresponding audio files into RAM
        needed_audio_indices = sorted({
            self.audio_index_map[self.beatmap_stems[idx]]
            for idx in self.active_indices
            if self.beatmap_stems[idx] in self.audio_index_map
        })
        missing = [
            self.beatmap_stems[idx]
            for idx in self.active_indices
            if self.beatmap_stems[idx] not in self.audio_index_map
        ]
        if missing:
            raise FileNotFoundError(f"Audio .pt not found for song stems: {missing[:5]}")

        self.beatmaps = {
            idx: torch.load(self.beatmap_fns[idx], map_location='cpu', weights_only=False)
            for idx in self.active_indices
        }
        self.audio = {
            a_idx: torch.load(self.audio_fns[a_idx], map_location='cpu', weights_only=False)
            for a_idx in needed_audio_indices
        }

    def __len__(self):
        return len(self.active_indices) * self.windows_per_epoch

    def __getitem__(self, item_idx):
        base_pos = item_idx // self.windows_per_epoch
        rep = item_idx % self.windows_per_epoch
        idx = self.active_indices[base_pos]
        song_stem = self.beatmap_stems[idx]
        audio_idx = self.audio_index_map[song_stem]

        actions, onsets, _, difficulty = self.beatmaps[idx].values()
        specs, beat_phase, beat_num = self.audio[audio_idx].values()

        if specs.shape[1] <= 3001:
            raise IndexError(f'Beatmap shorter than 30s: {song_stem}')

        max_start = specs.shape[1] - 3001
        if self.deterministic:
            if self.windows_per_epoch == 1:
                start = max_start // 2
            else:
                start = int(round(rep * max_start / (self.windows_per_epoch - 1)))
        else:
            start = random.randint(0, max_start)

        actions_slice = actions[start:start + 3001]
        if self.lane_mirror and not self.deterministic and random.random() < 0.5:
            actions_slice = MIRROR_4K_LUT[actions_slice.long()]
        onsets_slice = onsets[start + 1:start + 3001]
        specs_slice = specs[:, start + 1:start + 3001, :]
        beat_phase_slice = beat_phase[start + 1:start + 3001]
        beat_num_slice = beat_num[start + 1:start + 3001]
        diff_tensor = (torch.FloatTensor([difficulty]) * 0.2).expand(3000).unsqueeze(-1)

        return (
            specs_slice,
            beat_phase_slice,
            beat_num_slice,
            diff_tensor,
            onsets_slice,
            actions_slice,
        )


def collate(batch):
    specs = []
    beat_phases = []
    beat_nums = []
    difficulties = []
    onsets = []
    actions = []

    for x in batch:
        specs.append(x[0])
        beat_phases.append(x[1])
        beat_nums.append(x[2])
        difficulties.append(x[3])
        onsets.append(x[4])
        actions.append(x[5])

    return (
        torch.stack(specs),
        torch.stack(beat_phases),
        torch.stack(beat_nums),
        torch.stack(difficulties),
        torch.stack(onsets),
        torch.stack(actions),
    )
