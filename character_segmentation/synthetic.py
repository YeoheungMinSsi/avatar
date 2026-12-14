"""입 내부 픽셀 라벨이 부족해 윤곽과 치열을 바꿔 학습용 입 패치를 만든다."""
import cv2
import numpy as np

from . import DATA
from .prepare_dataset import SIZE, SPLITS

STYLES = ("closed", "none", "normal", "single", "double", "shark")
Y, X = np.mgrid[:SIZE, :SIZE].astype(np.float32)


def teeth_profile(u, style, count, side=-1):
    """u는 왼쪽 -1, 오른쪽 1. 치아의 돌출 정도를 0~1로 반환한다."""
    if style == "shark":
        return 1 - np.abs((u + 1) * count % 2 - 1)
    if style in ("single", "double"):
        position = np.abs(u) if style == "double" else side * u
        return np.maximum(0, 1 - np.abs(position-.68)/.145)
    return np.zeros_like(u)


def sample(rng, style):
    rand = rng.uniform
    width = rand(58, 101)
    height = width * rand(.15, .95)
    cx, cy = rand(57, 71), rand(56, 72)
    u = (X - cx) * (2/width)
    center = cy + rand(-.1, .1)*width*u + rand(-.20, .17)*width*u**2
    center += rand(-2, 2) * np.sin(u*6)
    arc = np.maximum(0, 1 - u**2)**rand(.35, 1.25)
    top = center - height * arc * rand(.29, .52)
    bottom = center + height * arc * rand(.42, .65)
    y = np.zeros((SIZE, SIZE), np.uint8)
    line = rand(.6, 2.8)
    if style == "closed":
        if rng.random() < .92:
            y[(np.abs(Y-center) < line) & (np.abs(u)<1)] = 1
    else:
        interior = (Y >= top) & (Y <= bottom) & (np.abs(u) < 1)
        y[interior] = 2
        if rng.random() < .72:
            tongue = cy + height*(rand(-.16,.5) + rand(.12,.6)*(u-rand(-.4,.4))**2)
            y[interior & (Y > tongue)] = 3
        if style != "none":
            n = int(rng.integers(5, 15))
            upper = teeth_profile(u, style, n, rng.choice([-1, 1]))
            lower = teeth_profile(u, "shark" if style == "shark" else "normal", n)
            depth = min(height*.4, width/n*rand(.55, 1.2)) if style == "shark" else height*rand(.19, .49)
            upper_edge = top + arc * height * rand(.035, .32) + upper * depth
            lower_edge = bottom - arc * height * rand(.05, .26) - lower * depth * rand(.45, .95)
            grin = style == "normal" and rng.random() < .23
            if grin:
                upper_edge = center
                lower_edge = center
            if rng.random() < .48 or style == "shark" or grin:
                y[interior & (Y >= lower_edge)] = 5
            y[interior & (Y <= upper_edge)] = 4
        edge = (np.abs(u) <= 1) & ((np.abs(Y-top)<line) | (np.abs(Y-bottom)<line))
        y[edge] = 1
    skin = np.array([255, 230, 210])*rand(.65, 1.07)
    ink = np.array([65, 31, 40])*rand(.05, 2.1)
    cavity = np.array([145, 64, 78])*rand(.38, 1.34)
    tongue_color = np.array([244, 143, 151])*rand(.68, 1.1)
    teeth = np.array([254, 253, 250])*rand(.82, 1.05)
    colors = np.array([skin, ink, cavity, tongue_color, teeth, teeth*rand(.85, 1.)], np.float32)
    colors += rng.uniform(-13, 13, colors.shape)
    rgb = colors[y]
    if rng.random() < .72:
        for part in (4, 5):
            if (y == part).any():
                contours, _ = cv2.findContours((y == part).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb, contours, -1, tuple(ink), 1)
    rgb += (Y - 64)[:, :, None]*rand(-.35,.35)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rng.random() < .6:
        rgb = cv2.GaussianBlur(rgb, (5, 5), rand(.35, 1.35))
    if rng.random() < .25:
        rgb = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    return np.dstack((rgb, y))


def prepare_mouths():
    for seed, (split, count) in enumerate(zip(SPLITS, (6000, 600, 900)), 713):
        rng = np.random.default_rng(seed)
        tmp = DATA / f"mouth_{split}.tmp"
        with tmp.open("wb") as out:
            for i in range(count):
                out.write(sample(rng, STYLES[i % len(STYLES)]).tobytes())
        tmp.replace(DATA / f"mouth_{split}.bin")
        print(f"mouth {split}: {count}", flush=True)
