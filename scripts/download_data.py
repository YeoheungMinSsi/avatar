import argparse
import hashlib
from pathlib import Path
import tarfile
import urllib.request
import zipfile

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "Data"

DATASETS = {
    "character_face": {
        "subdir": "CharacterFace",
        "sha256": "50a8db591f0b9ed219c1d2a4556a97cea9456c2367037dc0d4094b2194a492c3",
        "files": [(
            "v1.4-raw.coco.zip",
            "https://huggingface.co/datasets/deepghs/anime_face_detection/resolve/main/v1.4-raw.coco.zip",
            ".v1.4-raw.complete",
        )],
    },
    "landmark": {
        "subdir": "Landmark",
        "files": [
            (
                "test_data.tar.gz",
                "https://huggingface.co/datasets/duongnguy/WFLW_augmented/resolve/main/test_data.tar.gz",
                "test_data",
            ),
            (
                "train_data.tar.gz",
                "https://huggingface.co/datasets/duongnguy/WFLW_augmented/resolve/main/train_data.tar.gz",
                "train_data",
            ),
        ],
    },
    "face": {
        "subdir": "Face",
        "files": [
            (
                "wider_face_split.zip",
                "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
                "wider_face_split",
            ),
            (
                "WIDER_val.zip",
                "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip",
                "WIDER_val",
            ),
            (
                "WIDER_train.zip",
                "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip",
                "WIDER_train",
            ),
        ],
    },
}


def download_file(url, dest_path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB

        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(
                        f"\r  다운로드 중: {dest_path.name} "
                        f"({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB, {pct:.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r  다운로드 중: {dest_path.name} ({downloaded / 1e6:.1f} MB)", end="", flush=True)
    print()


def extract_archive(archive_path, target_dir):
    print(f"  압축 해제 중: {archive_path.name} -> {target_dir}")
    if archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(target_dir)
    elif archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    else:
        raise ValueError(f"지원하지 않는 압축 형식입니다: {archive_path.name}")


def download_dataset(name, out_root, keep_archive=False, force=False):
    cfg = DATASETS[name]
    target_dir = Path(out_root) / cfg["subdir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{name}] 저장 경로: {target_dir}")

    for filename, url, extracted_dir in cfg["files"]:
        if not force and (target_dir / extracted_dir).exists():
            print(f"  이미 존재하여 건너뜀: {target_dir / extracted_dir}")
            continue

        archive_path = target_dir / filename
        if "sha256" in cfg:
            marker = target_dir / extracted_dir
            marker.unlink(missing_ok=True)
            if force or not archive_path.is_file():
                partial = archive_path.with_suffix(".zip.part")
                download_file(url, partial)
                partial.replace(archive_path)
            with archive_path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != cfg["sha256"]:
                    raise ValueError(f"SHA-256 불일치: {archive_path}. --force로 다시 받으세요.")
        else:
            download_file(url, archive_path)
        extract_archive(archive_path, target_dir)
        if "sha256" in cfg:
            marker.write_text(cfg["sha256"], encoding="ascii")
        if not keep_archive:
            archive_path.unlink(missing_ok=True)

    print(f"[{name}] 준비 완료: {target_dir}")
    return target_dir


def main():
    parser = argparse.ArgumentParser(description="WFLW / WIDER FACE / Anime Face Detection 다운로드")
    parser.add_argument("--character-face", action="store_true", help="캐릭터 얼굴 검출용 COCO 데이터 다운로드")
    parser.add_argument("--landmark", action="store_true", help="WFLW 98점 랜드마크 데이터셋 다운로드")
    parser.add_argument("--face", action="store_true", help="WIDER FACE 얼굴 검출 데이터셋 다운로드")
    parser.add_argument("--all", action="store_true", help="모든 데이터셋 다운로드")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="저장 상위 디렉토리 (기본: ./Data)")
    parser.add_argument("--keep-archive", action="store_true", help="압축 해제 후 원본 압축 파일 유지")
    parser.add_argument("--force", action="store_true", help="이미 폴더가 있어도 다시 다운로드")
    args = parser.parse_args()

    targets = []
    if args.all:
        targets = list(DATASETS)
    else:
        if args.landmark:
            targets.append("landmark")
        if args.face:
            targets.append("face")
        if args.character_face:
            targets.append("character_face")

    if not targets:
        parser.error("--landmark, --face, --character-face, --all 중 하나 이상을 지정하세요.")

    for name in targets:
        saved_dir = download_dataset(name, args.out, keep_archive=args.keep_archive, force=args.force)
        if name == "character_face":
            print(f'  학습 실행 예시: python -m character_detector.train --data-root "{saved_dir}"')
        elif name == "landmark":
            print(f"  학습 실행 예시: python -m face_landmark.train --epochs 20 --data-root \"{saved_dir}\"")
        else:
            print(f"  학습 실행 예시: python -m face_detector.train --data-root \"{saved_dir}\"")


if __name__ == "__main__":
    main()
