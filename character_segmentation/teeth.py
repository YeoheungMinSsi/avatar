"""원본 마스크에서 치열의 모양과 돌출 위치를 측정하고 기준 입 너비에 맞춰 개수를 정한다."""
import json
from pathlib import Path

import cv2
import numpy as np

if "." in __package__:
    from ..character_landmark import as58
else:
    from character_landmark import as58

SAMPLES = Path(__file__).with_name("teeth_samples.json")
ROWS = ("upper_teeth", "lower_teeth")


def mouth_ratio(points):
    p = as58(np.asarray(points, np.float32))
    return float(np.linalg.norm(p[52]-p[46])/max(1., np.linalg.norm(p[16]-p[0])))


def estimate_count(ratio, samples=SAMPLES):
    """한 원화에서 한 줄씩 센 치아 개수와 얼굴 대비 입 너비의 산술평균을 쓴다."""
    rows = json.loads(Path(samples).read_text(encoding="utf-8"))["samples"]
    if not rows or len(set(r["image"] for r in rows)) != len(rows):
        raise ValueError("치아 표본에 서로 다른 원화를 한 줄씩 지정하세요.")
    values = np.array([(r["count"], r["ratio"]) for r in rows], float)
    counts, widths = values.T
    if (not np.isfinite(values).all() or not np.all((counts >= 3) & (counts <= 30))
            or not np.all(counts == counts.round()) or not np.all((widths > 0) & (widths < 1))):
        raise ValueError("치아 개수 또는 입 너비 표본이 올바르지 않습니다.")
    average, base = values.mean(axis=0)
    width = ratio if np.isfinite(ratio) and 0 < ratio < 1 else base
    n = int(np.clip(np.floor(average*width/base+.5), 3, 30))
    return dict(samples=len(rows), mean_count=float(average), mean_ratio=float(base),
                ratio=float(width), count=n)


def row_shape(mask, left, width, lower, origin):
    """열별 두께에서 입술의 완만한 곡선을 제외하고 뾰족하게 튀어나온 구간을 잰다."""
    columns = mask[:, left:left+width]
    depth = columns.sum(0).astype(np.float32)
    active = np.flatnonzero(depth)
    info = dict(style="none", tips=[])
    if not len(active):
        return info
    info["style"] = "unknown"
    if width < 20 or len(active) < 3 or depth.max() < 2:
        return info
    # 폭이 1~2픽셀인 잡음까지 봉우리로 세지 않도록 완화한다.
    profile = cv2.GaussianBlur(np.pad(depth, 2)[None], (0, 1), max(.55, width*.007))[0]
    radius = max(4, round(width*.16))
    candidates = []
    for peak in np.flatnonzero((profile[1:-1] > profile[:-2]) & (profile[1:-1] >= profile[2:]))+1:
        if not 2 <= peak < width+2:
            continue
        start, end = max(0, peak-radius), min(len(profile), peak+radius+1)
        a = peak-int(profile[start:peak+1][::-1].argmin())
        b = peak+int(profile[peak:end].argmin())
        prominence = float(profile[peak]-max(profile[a], profile[b]))
        if prominence < max(1.45, width*.022, .22*profile[peak]):
            continue
        # 돌출 높이의 절반에서 폭을 재서 넓고 평평한 앞니는 제외한다.
        level = profile[peak]-.5*prominence
        lo = peak-int(np.argmax(profile[a:peak+1][::-1] <= level))
        hi = peak+int(np.argmax(profile[peak:b+1] <= level))
        if hi-lo > width*.21 or prominence < .30*(hi-lo):
            continue
        j = int(peak-2)
        ys = np.flatnonzero(columns[:, j])
        if not len(ys):
            continue
        tip_y = ys[0] if lower else ys[-1]
        candidates.append(dict(x=round((j+.5)/width, 5), side="left" if j+.5 < width*.5 else "right",
                               width=round(float(hi-lo)/width, 5),
                               height=round(prominence/width, 5),
                               tip_px=[int(origin[0]+left+j), int(origin[1]+tip_y)]))
    n = len(candidates)
    if n >= 4:
        gaps = np.diff([p["x"] for p in candidates])
        # 양쪽 덧니 사이의 작은 요철을 반복된 치아로 세지 않는다.
        if (candidates[0]["x"] <= .30 and candidates[-1]["x"] >= .70 and gaps.sum() >= .50
                and (n > 4 or np.median([p["height"] for p in candidates]) >= .04)
                and gaps.std() <= (.22 if n == 4 else .34)*gaps.mean() and gaps.min() >= .035
                and np.median([p["width"] for p in candidates]) <= 1.05*np.median(gaps)):
            info.update(style="shark", tips=candidates)
    elif n and all(abs(p["x"]-.5) > .14 and p["height"] >= .045 for p in candidates):
        if n == 1:
            info.update(style="single", tips=candidates)
        elif n == 2 and candidates[0]["x"] < .5 < candidates[1]["x"]:
            info.update(style="double", tips=candidates)
    elif n == 0 and len(active) > .4*width:
        info["style"] = "normal"
    return info


def repeated_teeth(mask, left, width):
    """끝이 뭉개진 밝은 치열에서 입술 곡선을 제거하고 뚜렷한 반복만 확인한다."""
    if width < 40:
        return False
    depth = mask[:, left:left+width].sum(0).astype(np.float32)
    active = np.flatnonzero(depth)
    if len(active) < .35*width or np.ptp(active) < .65*width:
        return False
    smooth = cv2.GaussianBlur(depth[None], (0, 1), .055*width)[0]
    power = np.abs(np.fft.rfft(depth-smooth))**2
    # 한 쌍의 덧니, 완만한 기울기, 네 픽셀보다 좁은 주기의 잡음을 제외한다.
    peak = power[5:min(width//4, 16)+1].max()
    amplitude = 2*np.sqrt(peak)/width
    return bool(amplitude >= max(.85, .009*width) and peak > .5*power[2:].sum())


def analyze(region, rgb=None):
    result = dict(style="none", rows={})
    if region is None:
        return result
    origin, labels = region
    xs = np.nonzero(labels)[1]
    if not len(xs):
        return result
    left, width = int(xs.min()), int(np.ptp(xs)+1)
    result["width_px"] = width
    if rgb is not None:
        x, y = origin
        crop = rgb[y:y+labels.shape[0], x:x+labels.shape[1]]
    for i, key in enumerate(ROWS, 4):
        mask = labels == i
        row = row_shape(mask, left, width, i == 5, origin)
        if rgb is not None and mask.any():
            colors = crop[mask]
            light = float(np.median(colors.min(1)))
            if np.median(np.ptp(colors, axis=1)) > 32:
                row = dict(style="unknown", tips=[])
            elif row["style"] != "shark" and light >= 165:
                # 저해상도에서 인접한 치아가 붙는 경우 밝은 중심부로만 한 번 더 확인한다.
                core = mask & (crop.min(2) >= light-8)
                detail = row_shape(core, left, width, i == 5, origin)
                if detail["style"] == "shark":
                    row = detail
                elif row["style"] in ("normal", "unknown") and repeated_teeth(mask, left, width):
                    # 주기로 확인한 경우 개별 끝점은 추정해 넣지 않는다.
                    row = dict(style="shark", tips=[], evidence="periodicity")
            row["color"] = np.median(colors, axis=0).round().astype(int).tolist()
        if mask.any():
            cols = np.nonzero(mask)[1]
            row["span"] = [float((cols.min()-left)/width), float((cols.max()+1-left)/width)]
        result["rows"][key] = row
    styles = {r["style"] for r in result["rows"].values()}
    result["style"] = next(k for k in ("shark", "double", "single", "normal", "unknown", "none") if k in styles)
    return result
