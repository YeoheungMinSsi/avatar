"""카메라 없이 양쪽 눈과 입의 움직임을 검증하기 위한 자체 제작 테스트 도안."""
import cv2
import numpy as np


def sample_rgb(mouth="closed"):
    size = 640
    y, x = np.mgrid[:size, :size]
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[:] = (np.array([205, 242, 236]) + (y/size)[..., None]*[-70, -20, -25]).astype(np.uint8)
    ink, hair, light, skin = (41, 33, 63), (54, 56, 99), (81, 92, 144), (255, 224, 201)

    def oval(cx, cy, w, h, color, angle=0, stroke=-1):
        cv2.ellipse(rgb, (cx, cy), (w, h), angle, 0, 360, color, stroke, cv2.LINE_AA)

    def poly(vertices, color):
        cv2.fillPoly(rgb, [np.int32(vertices)], color, lineType=cv2.LINE_AA)

    def line(vertices, color, width):
        cv2.polylines(rgb, [np.int32(vertices)], False, color, width, cv2.LINE_AA)

    oval(320, 355, 243, 296, ink)
    oval(320, 349, 239, 284, hair)
    oval(320, 661, 220, 120, ink)
    oval(320, 666, 218, 120, (245, 123, 74))
    oval(320, 530, 83, 96, ink)
    oval(320, 528, 78, 92, (229, 159, 139))
    for cx in (119, 521):
        oval(cx, 386, 36, 53, ink)
        oval(cx, 386, 32, 48, (252, 185, 162))
    oval(320, 341, 211, 220, ink)
    oval(320, 338, 208, 218, skin)
    for cx in (202, 438):
        oval(cx, 421, 31, 11, (255, 180, 162))
    for cx, sign in ((222, -1), (418, 1)):
        a = np.linspace(-1, 1, 60)
        line(np.c_[cx+a*51, 268+9*a*a-3*sign*a], (99, 61, 73), 7)
        oval(cx, 353, 63, 55, ink)
        oval(cx, 355, 61, 51, (255, 252, 242))
        pupil = cx-sign*6
        oval(pupil, 350, 39, 54, ink)
        oval(pupil, 352, 35, 50, (39, 145, 157))
        oval(pupil, 370, 30, 30, (66, 213, 192))
        oval(pupil, 343, 23, 38, ink)
        oval(pupil-13, 326, 12, 14, (255, 255, 255))
        oval(pupil+19, 369, 6, 6, (239, 255, 240))
        line(np.c_[cx+a*62, 344-47*np.sqrt(1-a*a)], ink, 10)
        poly([(cx+sign*52, 315), (cx+sign*81, 305), (cx+sign*59, 346)], ink)
    a = np.linspace(-1, 1, 80)
    if mouth == "closed":
        line(np.c_[320+57*a, 475-10*a*a], (98, 45, 59), 6)
    else:
        if "." in __package__:
            from ..character_segmentation.synthetic import teeth_profile
        else:
            from character_segmentation.synthetic import teeth_profile
        u = (x-320)/70
        arc = np.maximum(0, 1-u*u)**.65
        top, bottom = 463-32*arc, 463+45*arc
        inside = (abs(u)<1) & (y >= top) & (y <= bottom)
        rgb[inside] = (99, 31, 52)
        rgb[inside & (y > 476+17*u*u)] = (236, 115, 137)
        if mouth != "none":
            upper = top+11*arc+13*teeth_profile(u, mouth, 7)
            lower = bottom-8*arc
            if mouth == "shark":
                lower -= 11*teeth_profile(u, mouth, 7)
            rgb[inside & ((y < upper) | (y > lower))] = (252, 251, 248)
        for lip in (top, bottom):
            line(np.c_[np.arange(250, 391), lip[0, 250:391]], (98, 45, 59), 4)
    # 3차 베지어 곡선으로 앞머리와 옆머리를 겹쳐 그린다.
    def lock(p, *segments, color=hair):
        t = np.linspace(0, 1, 36)[:, None]
        curve = [p]
        for a, b, c in segments:
            curve.extend((1-t)**3*p + 3*t*(1-t)**2*a + 3*t*t*(1-t)*b + t**3*c)
            p = c
        poly(curve, color)
        line(curve, ink, 5)

    lock((98, 391), ((57, 174), (134, 40), (311, 41)), ((528, 28), (580, 203), (541, 391)),
         ((486, 338), (526, 235), (408, 170)), ((412, 195), (425, 210), (446, 230)),
         ((399, 219), (355, 199), (335, 164)), ((333, 222), (340, 244), (355, 274)),
         ((306, 256), (262, 226), (255, 177)), ((214, 230), (146, 205), (137, 309)),
         ((134, 352), (133, 371), (98, 391)))
    oval(231, 117, 59, 13, light, -22)
    oval(314, 98, 16, 9, light)
    for i in range(2):
        line([(439+i*18, 147+i*20), (490+i*18, 197+i*20)], (255, 192, 93), 11)
    return rgb


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mouth", choices=("closed", "none", "normal", "single", "double", "shark"),
                        default="closed")
    args = parser.parse_args()
    name = "sample.png" if args.mouth == "closed" else f"sample_{args.mouth}.png"
    path = Path(__file__).resolve().parents[1] / "results" / "avatar_live" / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("xb") as f:
            Image.fromarray(sample_rgb(args.mouth)).save(f, format="PNG")
    print(path)
