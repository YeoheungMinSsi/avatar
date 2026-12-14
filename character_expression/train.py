"""디자인을 분리한 데이터에서 MLP, 부위 U-Net, 대조군, PatchGAN과 경량 모델 학습."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import DATA, RESULTS, SCHEMA, SIZE, WEIGHTS, weights_path
from .model import TASKS, build, discriminator, guide_points, ink_inputs, load_model

if "." in __package__:
    from ..character_detector.train import device_for_model
else:
    from character_detector.train import device_for_model

EPOCHS = {"mlp": 32, "ink": 10, "polish": 4, "gan": 4, "student": 48}


class Split:
    """작은 좌표 배열은 장치에 두고 큰 획 마스크는 배치 단위로 읽는다."""
    def __init__(self, root, name, device, mlp=None):
        info = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        if info["schema"] != SCHEMA or info["size"] != SIZE:
            raise ValueError("표정 데이터 버전이 일치하지 않습니다.")
        path = root/name
        with np.load(path/"pairs.npz", allow_pickle=False) as data:
            self.features = torch.from_numpy(data["features"]).to(device)
            self.target = torch.from_numpy(data["target"]).to(device)
            self.stroke = torch.from_numpy(data["stroke"]).to(device)
            self.ids = set(data["identity"].tolist())
        self.eye = self.features[:, -1]
        self.active = self.features[:, -9:-1].abs().amax(1) > 0
        self.ink = None
        if mlp is not None:
            with torch.no_grad():
                self.points = torch.cat([mlp(chunk) for chunk in self.features.split(512)])
            self.ink = np.load(path/"ink.npy", mmap_mode="r").reshape(-1, 1, SIZE, SIZE)
            if len(self.ink) != len(self.features):
                raise ValueError("눈·입 마스크 수가 좌표 수와 일치하지 않습니다.")

    def batches(self, batch, rng=None):
        n = len(self.features)
        order = rng.permutation(n) if rng is not None else np.arange(n)
        device = self.features.device
        for start in range(0, n, batch):
            rows = order[start:start+batch]
            i = torch.from_numpy(rows).long().to(device)
            if self.ink is None:
                x, y = self.features[i], self.target[i]
            else:
                x = ink_inputs(self.points[i], self.eye[i], self.stroke[i])
                y = torch.from_numpy(self.ink[rows]).to(device).float().div_(255)
            yield x, y, self.eye[i].bool(), self.active[i]


@torch.no_grad()
def evaluate(data, model, batch=128):
    """눈·입이 실제로 변하는 패치만 대상으로 같은 마스크에서 비교한다."""
    if model is not None:
        model.eval()
    sums = torch.zeros((2, 4), device=data.features.device)
    for x, y, eye, active in data.batches(batch):
        if model is not None:
            pred = model(x)
        else:
            pred = guide_points(x) if data.ink is None else x[:, -1:]
        error = (pred-y).abs().flatten(1).mean(1)
        if data.ink is not None:
            a, b = pred >= .5, y >= .5
            overlap = (a & b).flatten(1).sum(1)
            union = (a | b).flatten(1).sum(1)
        for j, mask in enumerate((eye & active, ~eye & active)):
            sums[j, 0] += mask.sum()
            sums[j, 1] += (error*mask).sum()
            if data.ink is not None:
                sums[j, 2] += (overlap*mask).sum()
                sums[j, 3] += (union*mask).sum()
    result = {}
    for name, (n, err, intersect, union) in zip(("eye", "mouth"), sums.tolist()):
        if not n or not np.isfinite(err):
            raise RuntimeError("비어 있거나 유효하지 않은 평가 결과입니다.")
        result[name] = dict(patches=int(n), mae_pct=100*err/n)
        if data.ink is not None:
            result[name]["iou_pct"] = 100*intersect/max(union, 1.)
    result["mean_mae_pct"] = .5*(result["eye"]["mae_pct"]+result["mouth"]["mae_pct"])
    return result


def ink_loss(pred, target):
    # 배경이 97%인 패치에서 빈 마스크로 수렴하지 않도록 획의 겹침도 학습한다.
    pred = pred.float()
    overlap = 2*(pred*target).sum((1, 2, 3))
    area = (pred.square()+target.square()).sum((1, 2, 3))
    dice_loss = 1-((overlap+1)/(area+1)).mean()
    return dice_loss+F.binary_cross_entropy(pred, target)


def step_disc(disc, opt, guide, target, pred):
    opt.zero_grad(set_to_none=True)
    real = disc(torch.cat([guide, target], 1))
    fake = disc(torch.cat([guide, pred.detach().float()], 1))
    loss = .5*((real-1).square().mean()+fake.square().mean())
    loss.backward()
    opt.step()


def train(args, device):
    task = args.task
    epochs = args.epochs or EPOCHS[task]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    prereq = {} if task == "mlp" else {"mlp": args.mlp or weights_path("mlp")}
    mlp = load_model(prereq["mlp"], device, "mlp") if prereq else None
    train_set, valid = [Split(args.data_root, name, device, mlp) for name in ("train", "valid")]
    if train_set.ids & valid.ids:
        raise ValueError("학습과 검증에 같은 디자인이 있습니다.")
    model = build(task).to(device)
    if task in ("gan", "polish"):
        prereq["base"] = args.base or weights_path("ink")
        base = load_model(prereq["base"], device, "ink", mlp_path=prereq["mlp"])
        model.load_state_dict(base.state_dict())
    if task == "student":
        prereq["teacher"] = args.teacher or weights_path("polish")
        teacher = load_model(prereq["teacher"], device, mlp_path=prereq["mlp"])
        if not hasattr(teacher, "enc"):
            raise ValueError("증류에는 U-Net 교사가 필요합니다.")
    if task == "gan":
        disc = discriminator().to(device)
        disc_opt = torch.optim.Adam(disc.parameters(), lr=.0003, betas=(.5, .999))
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512)
    lr = {"mlp": .003, "ink": .002, "gan": .00035, "polish": .00035, "student": .004}[task]
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr*.07)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    out = weights_path(task, new=True)
    logs = RESULTS/"training"/out.stem
    logs.mkdir(parents=True, exist_ok=True)
    config = dict(task=task, schema=SCHEMA, epochs=epochs, batch=args.batch_size, lr=lr, seed=args.seed,
                  amp=amp, device=str(device), source={k: p.name for k, p in prereq.items()})
    (logs/"config.json").write_text(json.dumps({**config, "data": str(args.data_root)}, indent=2), encoding="utf-8")
    print(config, out.name, flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        model.train()
        for x, y, eye, active in train_set.batches(args.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                prediction = model(x)
                if task == "student":
                    with torch.no_grad():
                        soft = teacher(x)
            pred = prediction.float()
            if task == "mlp":
                diff = (pred-y).abs()
                loss = (diff+5*diff.square()).mean()*20
            else:
                loss = ink_loss(pred, y)
                if task == "student":
                    loss = .45*loss+.55*ink_loss(pred, soft.float())
                if task == "gan":
                    step_disc(disc, disc_opt, x, y, pred)
                    disc.requires_grad_(False)
                    fake = disc(torch.cat([x, pred], 1))
                    loss += .012*(fake-1).square().mean()
                    disc.requires_grad_(True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        schedule.step()
        metrics = evaluate(valid, model, args.batch_size)
        value = metrics["mean_mae_pct"]
        if task != "mlp" and any(metrics[part]["iou_pct"] == 0 for part in ("eye", "mouth")):
            value = float("inf")
        if value < best:
            best = value
            tmp = out.with_suffix(".pt.tmp")
            torch.save(dict(**config, epoch=epoch, valid=metrics, state=model.state_dict()), tmp)
            tmp.replace(out)
        history.append(dict(epoch=epoch, seconds=time.monotonic()-start, valid=metrics))
        (logs/"history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"{epoch}/{epochs}  valid MAE={value:.4f}% best={best:.4f}%  {history[-1]['seconds']:.2f}s", flush=True)
    if not out.is_file():
        raise RuntimeError("검증에서 눈 또는 입의 획을 복원하지 못했습니다. 가중치를 저장하지 않았습니다.")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default="mlp")
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mlp", type=Path)
    p.add_argument("--base", type=Path, help="gan과 polish의 공통 초기 U-Net")
    p.add_argument("--teacher", type=Path, help="student가 따라갈 U-Net")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    args = p.parse_args()
    device = device_for_model()
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        p.error("배치와 에포크는 양수여야 합니다.")
    if device.type == "cpu" and not args.allow_cpu:
        p.error("CUDA와 MPS를 찾지 못했습니다. CPU 학습에는 --allow-cpu를 붙이세요.")
    if not (args.data_root/"manifest.json").is_file():
        p.error("먼저 python -m character_expression.prepare_dataset 을 실행하세요.")
    train(args, device)


if __name__ == "__main__":
    main()
