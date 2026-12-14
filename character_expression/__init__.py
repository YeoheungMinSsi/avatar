"""캐릭터 눈·입 윤곽과 획 보정. 사람 표정 추출기와 독립적으로 학습한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "CharacterExpression" / "pairs_v1"
RESULTS = ROOT / "results" / "character_expression"
WEIGHTS = ROOT / "pt" / "character_expression"
SCHEMA = 1
SIZE = 64
KNOTS = 17


def weights_path(task, *, new=False, folder=WEIGHTS):
    prefix = f"{task}_v"
    paths = {int(p.stem[len(prefix):]): p for p in folder.glob(f"{prefix}*.pt")
             if p.is_file() and p.stem[len(prefix):].isdecimal()}
    if new:
        return folder / f"{prefix}{max(paths, default=0)+1}.pt"
    if not paths:
        raise FileNotFoundError(f"{task} 가중치가 없습니다. python -m character_expression.train --task {task}")
    return paths[max(paths)]
