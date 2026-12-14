"""표정·부위가 바뀌어도 원화와 치열이 같은 합성 표정 쌍을 만든다."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import DATA, SCHEMA, SIZE
from .geometry import SPAN, U, blend_lid, controls, features, order_edges

if "." in __package__:
    from ..avatar_live.blendshape import Lips
    from ..avatar_live.motion import Expression
    from ..character_segmentation.synthetic import teeth_profile
else:
    from avatar_live.blendshape import Lips
    from avatar_live.motion import Expression
    from character_segmentation.synthetic import teeth_profile


def poses(rng):
    fixed = [
        ("neutral", {}), ("blink", dict(blink_l=1, blink_r=1)),
        ("half", dict(blink_l=.5, blink_r=.5)), ("wink_l", dict(blink_l=1)),
        ("wink_r", dict(blink_r=1)), ("smile_l", dict(corner_l=1, cheek_l=.8)),
        ("smile_r", dict(corner_r=1, cheek_r=.8)), ("smile", dict(corner_l=1, corner_r=1,
                                                              cheek_l=1, cheek_r=1, squint_l=.5, squint_r=.5)),
        ("open", dict(mouth=.95)), ("wide", dict(mouth=.33, stretch=1)),
        ("round", dict(mouth=.68, pucker=1)), ("purse", dict(mouth=.26, pucker=.95)),
        ("frown", dict(corner_l=-.85, corner_r=-.85)),
        ("laugh", dict(blink_l=.9, blink_r=.9, cheek_l=1, cheek_r=1,
                       mouth=.8, corner_l=.9, corner_r=.9))]
    for i in range(10):
        w = rng.uniform(-1, 1)
        fixed.append((f"mix_{i}", dict(blink_l=rng.random(), blink_r=rng.random(),
                                        cheek_l=rng.random(), cheek_r=rng.random(),
                                        squint_l=rng.random(), squint_r=rng.random(),
                                        mouth=rng.random(), corner_l=rng.uniform(-1, 1),
                                        corner_r=rng.uniform(-1, 1), stretch=max(0, w),
                                        pucker=max(0, -w))))
    for name, args in fixed:
        yield name, Expression(**args, smile=(args.get("corner_l", 0)+args.get("corner_r", 0))*.5)


def design(rng, idx):
    return dict(id=idx, aspect=rng.uniform(.34, .94), tilt=rng.uniform(-.15, .15),
                eye_curve=rng.uniform(.45, 1.12), lower=rng.uniform(.31, .52),
                smile=rng.uniform(-.075, .135), slope=rng.uniform(-.04, .04),
                stroke=rng.uniform(.015, .035), pupil=rng.uniform(.16, .32),
                iris=rng.integers(35, 220, size=3).tolist(),
                teeth=("none", "normal", "single", "double", "shark")[idx % 5],
                count=int(rng.integers(5, 14)), gray=idx % 7 == 0)


def eye_curves(style, e, side):
    b, cheek, squint = controls(e, side)[:3]
    h = style["aspect"]
    tilt = style["tilt"]*(1 if side == 0 else -1)
    axis = U*tilt
    arch = np.maximum(0., 1-U*U)
    gap = h*arch**style["eye_curve"]
    top = axis-gap*(1-style["lower"])
    bottom = axis+gap*style["lower"]
    rest = np.stack((top, bottom))
    closed = .78*axis+.22*(.44*top+.56*bottom)+.16*h*arch
    guide = blend_lid(top, bottom, closed, arch, h, b, cheek, squint)
    # 독립적으로 구성한 키 포즈. 두 모서리를 고정하고 아래 눈꺼풀을 더 늦게 움직인다.
    center = axis+arch*(.19-.09*h-.31*cheek-.09*squint)*h
    upper = top+(center-top)*(b*(1.12-.12*b))
    lower = bottom+(center-bottom)*b**1.55-.16*h*arch*squint*(1-b)
    return rest, order_edges(np.stack(guide)), order_edges(np.stack([upper, lower])), 1.


def mouth_curves(style, e):
    def line(u):
        return style["smile"]*(.34-u*u)+style["slope"]*u
    def ring(n, scale):
        t = np.arange(n)*2*np.pi/n
        x = -np.cos(t)*scale
        return np.c_[x*.5, line(x)-.015*scale*np.sin(t)]*100
    lips = Lips(np.vstack([ring(12, 1.), ring(8, .7)]))
    w, h = lips.dimensions(e, 1.)
    _, top, bottom = lips.curves(U, e, w, h, style["smile"])
    rest = np.stack([line(U)]*2)
    if not controls(e, 2).any():
        return rest, rest, rest, 1.
    # 목표는 발화 시 중앙이 둥글고, 늘어난 입은 양쪽까지 수평으로 이어지는 독립 곡선이다.
    l, r = e.corners
    corners = np.maximum(-U, 0)**1.75*l+np.maximum(U, 0)**1.75*r
    center = line(U)*(1-.83*e.pucker)-.115*corners+.032*e.smile
    arch = (1-np.abs(U)**(2.+1.25*e.stretch))**(.59-.12*e.pucker)
    gap = e.mouth*(.55+.15*e.pucker-.12*e.stretch)*arch/w
    bow = .023*e.mouth*np.exp(-(U/.24)**2)*(1-e.pucker)
    target = np.stack([center-.34*gap+bow, center+.66*gap])
    return rest, np.stack([top, bottom])/w, order_edges(target), w


def raster(style, curves, eye):
    """2배 해상도에서 원화의 획과 내부를 따로 그린 뒤 축소한다."""
    x = ((np.arange(2*SIZE, dtype=np.float32)+.5)-SIZE)/SPAN
    y = x[:, None]*.5
    upper, lower = [np.interp(x, U, row).astype(np.float32) for row in curves]
    valid = abs(x) <= 1.
    inside = valid & (y >= upper) & (y <= lower)
    width = style["stroke"]*(1.34 if eye else 1.)
    pressure = (.48+.52*np.sqrt(np.maximum(0., 1-x*x))) if eye else (.88+.12*abs(x))
    def stroke(edge, thickness):
        slope = np.gradient(edge)*SPAN*2
        return abs(y-edge) <= thickness*np.sqrt(1+np.clip(slope, -3, 3)**2)
    ink = valid & (stroke(upper, width*pressure) | stroke(lower, width*(.33 if eye else .88)))
    rgb = np.full((SIZE*2, SIZE*2, 3), (255, 226, 205), np.uint8)
    if eye:
        rgb[inside] = [255, 252, 240]
        rad = (x*.5/style["pupil"])**2+(y/(.42*style["aspect"]))**2
        rgb[inside & (rad < 1)] = style["iris"]
        rgb[inside & (rad < .49)] = [44, 34, 65]
        rgb[inside & ((x+.16)**2+(y+.07)**2 < .007)] = 255
    else:
        rgb[inside] = [100, 41, 65]
        rgb[inside & (y > .085+.2*x*x)] = [222, 100, 120]
        kind = style["teeth"]
        if kind != "none":
            depth = np.minimum(.45*(lower-upper), .045+.06*teeth_profile(x, kind, style["count"]))
            rgb[inside & (y < upper+depth)] = 249
            if kind == "shark":
                rgb[inside & (y > lower-depth*.72)] = 246
    rgb[ink] = [45, 30, 54]
    if style["gray"]:
        rgb[:] = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[..., None]
    return (cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
            cv2.resize(ink.astype(np.uint8)*255, (SIZE, SIZE), interpolation=cv2.INTER_AREA))


def write_split(folder, styles, seed):
    folder.mkdir()
    total = len(styles)*24
    def mmap(name, shape):
        return np.lib.format.open_memmap(folder/f"{name}.npy", mode="w+", dtype=np.uint8, shape=shape)
    original = mmap("neutral", (len(styles), 3, SIZE, SIZE, 3))
    images = mmap("target", (total, 3, SIZE, SIZE, 3))
    masks = mmap("ink", (total, 3, SIZE, SIZE))
    samples, targets, ids, commands, names, widths, scales = [], [], [], [], [], [], []
    for index, style in enumerate(styles):
        rng = np.random.default_rng([seed, style["id"], 1])
        for name, e in poses(rng):
            row = len(ids)
            ids.append(style["id"])
            names.append(name)
            commands.append(list(asdict(e).values()))
            for part in range(3):
                eye = part < 2
                rest, guide, target, scale = eye_curves(style, e, part) if eye else mouth_curves(style, e)
                scales.append(scale)
                samples.append(features(rest, guide, controls(e, part), eye))
                targets.append(target)
                widths.append(style["stroke"])
                images[row, part], masks[row, part] = raster(style, target, eye)
            if name == "neutral":
                original[index] = images[row]
    for array in (original, images, masks):
        array.flush()
    np.savez(folder/"pairs.npz", features=np.asarray(samples), target=np.asarray(targets, np.float32),
             stroke=np.asarray(widths, np.float32), width_ratio=np.asarray(scales, np.float32),
             identity=ids, pose=names,
             controls=np.asarray(commands, np.float32), control_names=list(asdict(Expression())))
    (folder/"styles.json").write_text(json.dumps(styles, indent=2), encoding="utf-8")
    return total


def prepare(root, identities=200, seed=42):
    if identities < 10:
        raise ValueError("최소 10개 디자인이 필요합니다.")
    root.mkdir(exist_ok=False, parents=True)
    ids = np.random.default_rng(seed).permutation(identities)
    groups = np.split(ids, [int(identities*.8), int(identities*.9)])
    info = dict(schema=SCHEMA, synthetic=True, seed=seed, parts=["left_eye", "right_eye", "mouth"],
                size=SIZE, splits={})
    for split, group in zip(("train", "valid", "test"), groups, strict=True):
        styles = [design(np.random.default_rng([seed, int(i)]), int(i)) for i in group]
        pairs = write_split(root/split, styles, seed)
        info["splits"][split] = dict(identities=len(group), pairs=pairs, patches=3*pairs)
        print(split, info["splits"][split], flush=True)
    (root/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--identities", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.data_root.exists():
        parser.error("이미 있는 데이터를 보존합니다. 새 --data-root를 지정하세요.")
    prepare(args.data_root, args.identities, args.seed)
