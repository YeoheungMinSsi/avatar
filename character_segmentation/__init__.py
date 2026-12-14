"""캐릭터 얼굴·입 내부·머리 전체 분할."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "CharacterSegmentation"
WEIGHTS = ROOT / "pt" / "character_segmentation"
RESULTS = ROOT / "results" / "character_segmentation"
CLASSES = {
    "face": ("background", "skin", "brows", "eyes", "iris", "mouth"),
    "mouth": ("outside", "outline", "cavity", "tongue", "upper_teeth", "lower_teeth"),
    "head": ("background", "face", "hair", "other_skin"),
}


def weights_path(task, new=False, folder=WEIGHTS):
    prefix = f"character_segmentation_{task}_v"
    files = {int(p.stem[len(prefix):]): p for p in folder.glob(prefix + "*.pt")
             if p.stem[len(prefix):].isdecimal() and p.is_file()}
    if new:
        return folder / f"{prefix}{max(files, default=0)+1}.pt"
    if not files:
        raise FileNotFoundError(f"python -m character_segmentation.train --task {task} 를 먼저 실행하세요.")
    return files[max(files)]
