"""
download_data.py — Descarga y extracción del dataset desde Google Drive hacia disco local.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

DEFAULT_DRIVE_FILE_ID = "1P7QASSiOWvEedHteyKp48v8fZ-esCz4S"


def download_from_drive(drive_id: str, download_path: Path):
    import gdown
    download_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DRIVE] Descargando dataset (ID={drive_id})...")
    gdown.download(id=drive_id, output=str(download_path), quiet=False)

    if not download_path.exists():
        print("[ERROR] La descarga falló. Verifica permisos del enlace o conexión.")
        sys.exit(1)

    size_mb = round(download_path.stat().st_size / 1_048_576, 1)
    print(f"[OK]    Descargado: {download_path} ({size_mb} MB)")


def extract_dataset(download_path: Path, extract_path: Path):
    r"""
    Descomprime el .zip normalizando separadores de Windows (\) a Linux (/)
    y eliminando el prefijo 'autoosu_dataset/' si existe.
    """
    print(f"[UNZIP] Descomprimiendo {download_path.name} en {extract_path} ...")
    extracted_files = 0
    with zipfile.ZipFile(download_path, "r") as zf:
        for info in zf.infolist():
            clean_name = info.filename.replace("\\", "/").lstrip("/")
            if not clean_name or clean_name.endswith("/"):
                continue
            if clean_name.startswith("autoosu_dataset/"):
                clean_name = clean_name[len("autoosu_dataset/"):]
            if not clean_name:
                continue

            dest = extract_path / clean_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_files += 1

    download_path.unlink()
    print(f"[OK]    Dataset descomprimido en {extract_path} ({extracted_files} archivos)")


def verify_data(data_dir: Path):
    beatmap_dir = data_dir / "beatmap" / "4keys"
    audio_dir = data_dir / "audio"

    osu_files = list(beatmap_dir.glob("*.osu")) if beatmap_dir.exists() else []
    audio_files = []
    if audio_dir.exists():
        for pat in ("*.mp3", "*.MP3", "*.ogg", "*.OGG", "*.wav", "*.WAV"):
            audio_files.extend(audio_dir.glob(pat))

    if not osu_files:
        print(f"[ERROR] No se encontraron archivos .osu en {beatmap_dir}")
        sys.exit(1)
    if not audio_files:
        print(f"[ERROR] No se encontraron archivos de audio en {audio_dir}")
        sys.exit(1)

    print(f"[OK]    Beatmaps (.osu) : {len(osu_files)}")
    print(f"[OK]    Audio (mp3/ogg/wav) : {len(audio_files)}")


def main():
    parser = argparse.ArgumentParser(description="Descarga y verifica el dataset de AutoOsu desde Drive")
    parser.add_argument("--data-dir", type=str, default="/content/work/data",
                        help="Directorio destino donde extraer los datos")
    parser.add_argument("--drive-id", type=str, default=DEFAULT_DRIVE_FILE_ID,
                        help="ID de archivo en Google Drive")
    parser.add_argument("--force", action="store_true",
                        help="Forzar descarga aunque ya existan archivos")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    beatmap_dir = data_dir / "beatmap" / "4keys"
    download_path = data_dir / "autoosu_dataset.zip"

    (data_dir / "converted" / "beatmap" / "4keys").mkdir(parents=True, exist_ok=True)
    (data_dir / "converted" / "audio").mkdir(parents=True, exist_ok=True)

    if not args.force and beatmap_dir.exists() and list(beatmap_dir.glob("*.osu")):
        print(f"[INFO] Dataset ya presente en {data_dir}. Omitiendo descarga.")
        verify_data(data_dir)
        return

    download_from_drive(args.drive_id, download_path)
    extract_dataset(download_path, data_dir)
    verify_data(data_dir)


if __name__ == "__main__":
    main()
