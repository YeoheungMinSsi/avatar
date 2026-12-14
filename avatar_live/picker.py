"""캐릭터 파일과 얼굴 범위를 데스크톱에서 선택한다."""
from pathlib import Path

import cv2
import numpy as np

if "." in __package__:
    from ..character_image import IMAGE_FILETYPES
else:
    from character_image import IMAGE_FILETYPES


def choose_image():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError('파일 선택창을 사용할 수 없습니다. --image "character.png"로 실행하세요.') from exc
    window = None
    try:
        window = tk.Tk()
        window.withdraw()
        filename = filedialog.askopenfilename(
            parent=window, title="캐릭터 얼굴 이미지 선택",
            filetypes=IMAGE_FILETYPES)
        return Path(filename) if filename else None
    except tk.TclError as exc:
        raise RuntimeError('파일 선택창을 열지 못했습니다. --image "character.png"로 경로를 지정하세요.') from exc
    finally:
        if window is not None:
            window.destroy()


def choose_box(image):
    title = "Select character face - drag, Enter to apply, C to cancel"
    width, height = image.size
    scale = min(1100/width, 740/height, 3.)
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    preview = cv2.cvtColor(np.asarray(image.resize((w, h))), cv2.COLOR_RGB2BGR)
    print("사용할 캐릭터 얼굴을 드래그하고 Enter를 누르세요. C로 취소할 수 있습니다.")
    try:
        x, y, dx, dy = cv2.selectROI(title, preview, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(title)
    if dx < 3 or dy < 3:
        return None
    return [round(x*width/w), round(y*height/h), round((x+dx)*width/w), round((y+dy)*height/h)]
