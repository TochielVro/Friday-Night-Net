from sys import platform
from pathlib import Path
from time import localtime, strftime
from math import floor
import argparse
import subprocess
import tempfile
import torch
import torchaudio
from tqdm.auto import tqdm
from utils import round_base, combination_to_index, move_file, find_file_by_stem

is_macos = platform == 'darwin'
torch.set_printoptions(sci_mode=False)


def _load_audio_with_fallbacks(audio_fn: Path):
    """Load audio waveform (C, N) and sample rate using torchaudio, soundfile, or ffmpeg CLI."""
    errors = []
    try:
        if is_macos:
            return torchaudio.load(audio_fn, backend='ffmpeg')
        return torchaudio.load(audio_fn)
    except BaseException as err:
        errors.append(f"torchaudio: {err}")

    try:
        import soundfile as sf
        data, sr = sf.read(str(audio_fn), dtype='float32')
        if data.ndim == 1:
            y = torch.from_numpy(data).unsqueeze(0)
        else:
            y = torch.from_numpy(data.T)
        return y, sr
    except BaseException as err:
        errors.append(f"soundfile: {err}")

    try:
        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            cmd = [
                'ffmpeg', '-y', '-v', 'error',
                '-i', str(audio_fn),
                '-ac', '1', '-ar', '44100', '-f', 'wav',
                str(tmp_wav)
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(res.stderr.strip() or f"ffmpeg exit {res.returncode}")
            data, sr = sf.read(str(tmp_wav), dtype='float32')
            if data.ndim == 1:
                y = torch.from_numpy(data).unsqueeze(0)
            else:
                y = torch.from_numpy(data.T)
            return y, sr
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink()
    except BaseException as err:
        errors.append(f"ffmpeg: {err}")

    raise RuntimeError(" | ".join(errors))


class BeatmapConverter:
    def __init__(self,
                 osu_path: Path,
                 audio_path: Path,
                 beatmap_output_path: Path,
                 audio_output_path: Path,
                 n_fft_list: list = None,
                 hop_ms: int = 10,
                 beat_division=48):

        if n_fft_list is None:
            n_fft_list = [1024, 2048, 4096]
        self.osu_path = osu_path
        self.audio_path = audio_path
        self.beatmap_output_path = beatmap_output_path
        self.audio_output_path = audio_output_path
        self.hop_ms = hop_ms
        self.hop_length = int(44100 * (hop_ms / 1000))
        self.melspec_converters = [torchaudio.transforms.MelSpectrogram(sample_rate=44100,
                                                                        n_fft=n_fft,
                                                                        hop_length=self.hop_length,
                                                                        f_max=11000,
                                                                        n_mels=80,
                                                                        power=2)
                                   for n_fft in n_fft_list]
        self.beat_division_length = round(1 / beat_division, 5)

    def get_beat_phase(self, time, offset: float, beat_length: float):
        beat_phase = ((time - offset) % beat_length) / beat_length
        return round_base(beat_phase, self.beat_division_length, index=True)

    def get_beat_num(self, time, beat_length, meter, anchor):
        beat_num = ((time - anchor) / beat_length) % meter
        if isinstance(beat_num, torch.Tensor):
            beat_num = beat_num.floor()
        elif isinstance(beat_num, int) or isinstance(beat_num, float):
            beat_num = floor(beat_num)
        return beat_num

    def parse_beatmap(self, fn):
        """
        Extract beatmap beat objects from an .osu file.
        RETURNS: Beatmap: Tensor([num_notes X 3(time, key_number, note_type)]),
                 num_keys, offset, beat_length, difficulty
                 (-1 if error)
        """
        with open(fn, mode='r', encoding='utf-8') as f:
            raw_content = [line.strip() for line in f.read().splitlines() if line.strip()]

        difficulty = fn.name.split('-')[1]
        if len(difficulty) == 2:
            difficulty = '0' + difficulty
        difficulty = round_base(
            float(difficulty[:1] + '.' + difficulty[1:]), 0.2, index=True)

        timing_points = []
        i = raw_content.index('[TimingPoints]') + 1
        while i < len(raw_content) and not raw_content[i].startswith('['):
            timing_points.append(raw_content[i])
            i += 1

        beat_lengths = {
            float(tp.split(',')[1]) for tp in timing_points if float(tp.split(',')[1]) > 0}
        if len(beat_lengths) != 1:
            return -1, -1, -1, -1, -1

        meters = {int(tp.split(',')[2])
                  for tp in timing_points if float(tp.split(',')[1]) > 0}
        if len(meters) != 1 or list(meters)[0] != 4:
            return -1, -1, -1, -1, -1

        offset = float(timing_points[0].split(',')[0])
        beat_length = beat_lengths.pop()

        beatmap_start_index = raw_content.index('[HitObjects]')
        beatmap = []
        j = beatmap_start_index + 1
        while j < len(raw_content) and not raw_content[j].startswith('['):
            beatmap.append(raw_content[j])
            j += 1

        obj_list = []
        xpos_set = set()
        for obj in beatmap:
            obj_split = obj.split(',')
            time = int(obj_split[2])
            xpos = int(obj_split[0])
            xpos_set.add(xpos)

            if int(obj_split[3]) > 6:
                end_time = int(obj_split[5].split(':', 1)[0])
                obj_list.append([time, xpos, 2])
                obj_list.append([end_time, xpos, 3])
            else:
                obj_list.append([time, xpos, 1])

        xpos_list = sorted(xpos_set)
        num_keys = len(xpos_list)
        xpos2num = {xpos: num for num, xpos in enumerate(xpos_list)}
        obj_list = [[obj[0], xpos2num[obj[1]], obj[2]] for obj in obj_list]

        obj_tensor = torch.tensor(obj_list, dtype=torch.float32)
        obj_tensor = obj_tensor[obj_tensor[:, 0].argsort()]

        return obj_tensor, num_keys, offset, beat_length, difficulty

    def convert_audio(self, y, offset, beat_length, eps=1e-9):
        """
        Converts audio into 3-channel mel-spectrogram with context windows.
        INPUT: waveform of sr=44100, offset, beat length
        RETURNS: Spectrogram: Tensor([3, num_timesteps, 80]),
                 Beat phase: Tensor([num_timesteps]),
                 Beat num: Tensor([num_timesteps])
        """
        specs = []
        for converter in self.melspec_converters:
            melspec = converter(y + eps)
            specs.append(torch.log(melspec.T))
        specs = torch.stack(specs, dim=0)

        beat_phase = self.get_beat_phase(torch.arange(
            specs.shape[1]) * self.hop_ms, offset, beat_length).int()
        beat_num = self.get_beat_num(torch.arange(
            specs.shape[1]) * self.hop_ms, beat_length, 4, offset).int()

        return specs, beat_phase, beat_num

    def quantize_beatmap(self, beatmap, num_timesteps, num_keys):
        beatmap_new = beatmap.clone()
        timesteps = round_base(beatmap_new[:, 0], self.hop_ms) / self.hop_ms
        beatmap_new[:, 0] = timesteps

        actions = torch.zeros([num_timesteps, num_keys])
        for obj in beatmap_new:
            timestep, key_number, note_type = obj.tolist()
            if 0 <= int(timestep) < num_timesteps:
                actions[int(timestep), int(key_number)] = note_type

        actions = torch.tensor([combination_to_index(
            obj.tolist(), num_keys) for obj in actions]).int()
        onsets = actions.bool().int()

        return actions, onsets

    def convert(self):
        audio_suffixes = {'.mp3', '.MP3', '.wav', '.WAV', '.ogg', '.OGG'}
        audio_fns = sorted([p for p in self.audio_path.glob(
            '*') if p.suffix in audio_suffixes])
        osu_fns = sorted(list(self.osu_path.glob('*.osu')))

        excluded_osu_path = self.osu_path / 'excluded_osu'
        excluded_osu_path.mkdir(exist_ok=True)
        excluded_audio_path = self.audio_path / 'excluded_audio'
        excluded_audio_path.mkdir(exist_ok=True)
        num_keys_paths = []

        self.beatmap_output_path.mkdir(parents=True, exist_ok=True)
        self.audio_output_path.mkdir(parents=True, exist_ok=True)

        log = open(self.beatmap_output_path /
                   (strftime('conversion-log-%Y-%m-%d-%H-%M-%S', localtime()) + '.txt'), 'w', encoding='utf-8')

        for osu_fn in tqdm(osu_fns, desc='Converting beatmaps'):
            beatmap, num_keys, offset, beat_length, difficulty = self.parse_beatmap(osu_fn)
            if num_keys == -1:
                log.write(f'ERROR {osu_fn.name}: Incompatible beatmap. Skipping conversion.\n')
                move_file(osu_fn, excluded_osu_path / osu_fn.name)
                continue

            num_keys_path = self.beatmap_output_path / f'{num_keys}keys/'
            if num_keys_path not in num_keys_paths:
                num_keys_path.mkdir(exist_ok=True)
                num_keys_paths.append(num_keys_path)

            audio_stem = osu_fn.stem.split('-')[0]
            converted_audio_fn = find_file_by_stem(
                list(self.audio_output_path.glob('*.pt')), audio_stem)

            if converted_audio_fn == -1:
                audio_fn = find_file_by_stem(audio_fns, audio_stem)
                if audio_fn == -1:
                    log.write(f'ERROR {osu_fn.name}: Audio file not found. Skipping conversion.\n')
                    move_file(osu_fn, excluded_osu_path / osu_fn.name)
                    continue

                try:
                    y, sr = _load_audio_with_fallbacks(audio_fn)
                except BaseException as err:
                    log.write(f'ERROR {audio_fn.name}: Load error. Skipping conversion.\n({err})\n')
                    move_file(osu_fn, excluded_osu_path / osu_fn.name)
                    move_file(audio_fn, excluded_audio_path / audio_fn.name)
                    continue

                y = y.mean(dim=0)
                if sr != 44100:
                    log.write(f'WARN Sampling rate of file {audio_fn.name} is {sr}: Resampling to 44100.\n')
                    y = torchaudio.functional.resample(y, sr, 44100)

                specs, beat_phase, beat_num = self.convert_audio(y, offset, beat_length)
                torch.save({'specs': specs, 'beat_phase': beat_phase, 'beat_num': beat_num},
                           (self.audio_output_path / f'{audio_fn.stem}.pt'))
            else:
                specs, beat_phase, beat_num = torch.load(
                    converted_audio_fn, map_location='cpu', weights_only=False).values()

            num_timesteps = specs.shape[1]
            try:
                actions, onsets = self.quantize_beatmap(beatmap, num_timesteps, num_keys)
            except BaseException as err:
                log.write(f'ERROR {osu_fn.name}: Quantization error. Skipping conversion.\n({err})\n')
                move_file(osu_fn, excluded_osu_path / osu_fn.name)
                continue

            if not specs.shape[1] == len(beat_phase) == len(beat_num) == len(actions) == len(onsets):
                log.write(f'ERROR {osu_fn.name}: Features dimensions mismatch. Skipping conversion.\n')
                move_file(osu_fn, excluded_osu_path / osu_fn.name)
                continue

            torch.save({'actions': actions, 'onsets': onsets, 'beatmap': beatmap, 'difficulty': difficulty},
                       (num_keys_path / f'{osu_fn.stem}.pt'))

        log.close()


def main(args):
    osu_path = Path(args.beatmap_in)
    audio_path = Path(args.audio_in)
    beatmap_output_path = osu_path if args.beatmap_out == '' else Path(args.beatmap_out)
    audio_output_path = audio_path if args.audio_out == '' else Path(args.audio_out)

    converter = BeatmapConverter(osu_path, audio_path, beatmap_output_path, audio_output_path)
    converter.convert()


if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--beatmap_in', type=str, default='osu_dataset')
    argparser.add_argument('--audio_in', type=str, default='osu_dataset')
    argparser.add_argument('--beatmap_out', type=str, default='')
    argparser.add_argument('--audio_out', type=str, default='')
    args = argparser.parse_args()
    main(args)
