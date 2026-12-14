"""웹캠과 캐릭터 이미지를 원하는 순서로 준비하는 데스크톱 앱."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageDraw, ImageOps, ImageTk
except ImportError as exc:
    raise SystemExit("Tkinter와 Pillow가 필요합니다. 설치 방법은 README.md를 확인하세요.") from exc

if "." in __package__:
    from ..character_image import IMAGE_FILETYPES, open_rgb
else:
    from character_image import IMAGE_FILETYPES, open_rgb

from .sample import sample_rgb
from .session import LiveSession


PAPER, INK, MUTED = "#f1f4f8", "#17273b", "#526579"
STAGE, MINT, GREEN = "#162337", "#71e7cf", "#00695e"
FONT = "Apple SD Gothic Neo" if sys.platform == "darwin" else "Malgun Gothic"
VIEWS = {"points": "얼굴 탐지", "swap": "캐릭터 합성", "avatar": "캐릭터만"}
ANALYZING = "캐릭터의 얼굴과 눈·입을 분석하고 있어요"


def ask_box(parent, path):
    """EXIF 보정 후 원본 픽셀 좌표를 반환한다. Tk 호출은 메인 스레드에서만 한다."""
    image = open_rgb(path)
    ow, oh = image.size
    image.thumbnail((min(940, parent.winfo_screenwidth()-100),
                     min(650, parent.winfo_screenheight()-210)))
    w, h = image.size
    dialog = tk.Toplevel(parent)
    dialog.title("캐릭터 얼굴 지정")
    dialog.transient(parent)
    dialog.configure(bg=PAPER)
    ttk.Label(dialog, text="캐릭터의 이마부터 턱까지 드래그한 뒤 적용하세요.").pack(pady=12, padx=16)
    canvas = tk.Canvas(dialog, width=w, height=h, highlightthickness=0, cursor="crosshair")
    canvas.pack()
    photo = ImageTk.PhotoImage(image, master=dialog)
    canvas.create_image(0, 0, anchor="nw", image=photo)
    rect = canvas.create_rectangle(0, 0, 0, 0, outline="#00ffe0", width=3)
    selection = None
    start = None

    def begin(event):
        nonlocal start
        start = event.x, event.y
        canvas.coords(rect, *start, *start)
        ok.state(["disabled"])

    def drag(event):
        if start is None:
            return
        x, y = max(0, min(w, event.x)), max(0, min(h, event.y))
        canvas.coords(rect, *start, x, y)
        valid = min(abs(x-start[0]), abs(y-start[1])) >= 8
        ok.state(["!disabled" if valid else "disabled"])

    def apply(event=None):
        nonlocal selection
        if ok.instate(["disabled"]):
            return
        x, y, x2, y2 = canvas.coords(rect)
        x, x2 = sorted((x, x2))
        y, y2 = sorted((y, y2))
        selection = [round(x*ow/w), round(y*oh/h), round(x2*ow/w), round(y2*oh/h)]
        dialog.destroy()

    canvas.bind("<Button-1>", begin)
    canvas.bind("<B1-Motion>", drag)
    row = ttk.Frame(dialog)
    row.pack(pady=12)
    ttk.Button(row, text="취소", command=dialog.destroy).pack(side="left", padx=5)
    ok = ttk.Button(row, text="적용", command=apply, style="Accent.TButton", state="disabled")
    ok.pack(side="left")
    dialog.bind("<Return>", apply)
    dialog.bind("<Escape>", lambda _: dialog.destroy())
    dialog.wait_visibility()
    dialog.grab_set()
    parent.wait_window(dialog)
    return selection


def styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=(FONT, -14), background=PAPER, foreground=INK)
    style.configure("TLabel", background=PAPER)
    style.configure("Small.TLabel", foreground=MUTED, font=(FONT, -13))
    style.configure("Title.TLabel", font=(FONT, -17, "bold"))
    style.configure("TButton", font=(FONT, -14, "bold"), background="white", padding=(10, 9),
                    borderwidth=0, focuscolor="#9dadbc")
    style.configure("Tab.TButton", padding=(14, 7))
    for name, bg, fg, hover in (("TButton", "white", INK, "#e0e9f1"),
                                ("Tab.TButton", PAPER, MUTED, "#e1e9f2"),
                                ("Accent.TButton", GREEN, "white", "#00574e"),
                                ("Stop.TButton", "#fbe2e2", "#9f2639", "#f6d4d5")):
        style.configure(name, background=bg, foreground=fg)
        style.map(name, background=[("disabled", "#e7ecf2"), ("pressed", hover),
                                    ("selected", INK), ("active", hover)],
                  foreground=[("disabled", "#8796a8"), ("selected", "white")])
    style.configure("TScale", troughcolor="#d2dce5", background=GREEN)


class AvatarApp:
    def __init__(self, root):
        self.root = root
        root.title("Avatar Live")
        root.geometry("1030x662")
        root.minsize(860, 590)
        root.configure(bg=PAPER)
        root.protocol("WM_DELETE_WINDOW", self.close)
        styles(root)
        self.session = LiveSession()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatar")
        self.loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="character")
        self.running = self.busy = self.loading = self.closed = False
        self.revision = 0
        self.view = "points"
        self.portrait = None
        self.scale = tk.DoubleVar(value=1.06)
        self.manual = tk.BooleanVar()
        self.frames = 0
        self.sample = Image.fromarray(sample_rgb())
        self._build()
        self._controls()
        self._idle()

    def _build(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=24, pady=(18, 14))
        mark = tk.Canvas(top, width=36, height=36, highlightthickness=0, bg=PAPER)
        mark.pack(side="left")
        mark.create_oval(1, 1, 35, 35, fill=GREEN, outline="")
        for x in (12, 24):
            mark.create_line(x, 11, x, 17, width=3, fill="white", capstyle="round")
        mark.create_arc(10, 13, 26, 26, start=205, extent=130, style="arc", outline=MINT, width=2)
        ttk.Label(top, text="Avatar Live", font=(FONT, -23, "bold")).pack(side="left", padx=10)
        self.device = ttk.Label(top, text="카메라 꺼짐", style="Small.TLabel")
        self.device.pack(side="right")
        side = ttk.Frame(self.root, width=254)
        side.pack(side="right", fill="y", padx=(0, 24), pady=(8, 22))
        side.pack_propagate(False)
        ttk.Label(side, text="캐릭터 이미지", style="Title.TLabel").pack(anchor="w")
        self.name = ttk.Label(side, text="눈과 입이 선명한 정면 그림을 골라 주세요", style="Small.TLabel")
        self.name.pack(anchor="w", pady=(6, 12))
        self.pick = ttk.Button(side, text="이미지 선택", command=self.choose)
        self.pick.pack(fill="x")
        self.example = ttk.Button(side, text="예제 캐릭터 사용", command=lambda: self.load(None))
        self.example.pack(fill="x", pady=7)
        self.box_option = ttk.Checkbutton(side, text="이미지에서 얼굴 직접 지정", variable=self.manual)
        self.box_option.pack(anchor="w", pady=4)
        ttk.Separator(side).pack(fill="x", pady=18)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Label(row, text="웹캠 번호", style="Title.TLabel").pack(side="left")
        self.camera = ttk.Combobox(row, width=5, state="readonly", values=tuple(range(10)))
        self.camera.current(0)
        self.camera.pack(side="right")
        self.start = ttk.Button(side, command=self.toggle_camera)
        self.start.pack(fill="x", pady=(14, 7))
        self.calibrate = ttk.Button(side, text="정면 다시 맞추기", command=self.reset)
        self.calibrate.pack(fill="x")
        ttk.Separator(side).pack(fill="x", pady=18)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Label(row, text="합성 크기", style="Title.TLabel").pack(side="left")
        self.percent = ttk.Label(row, text="106%", foreground=GREEN)
        self.percent.pack(side="right")
        self.slider = ttk.Scale(side, from_=.85, to=1.45, variable=self.scale,
                                command=lambda v: self.percent.configure(text=f"{float(v):.0%}"))
        self.slider.pack(fill="x", pady=(10, 5))
        ttk.Label(side, text="얼굴 탐지 화면에는 내 얼굴이 보입니다.\n웹캠 영상은 녹화하지 않습니다.",
                  style="Small.TLabel", justify="left").pack(side="bottom", anchor="w")
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=(24, 22), pady=(4, 22))
        modes = ttk.Frame(main)
        modes.pack(fill="x", pady=(0, 12))
        self.tabs = {}
        for mode, title in VIEWS.items():
            button = ttk.Button(modes, text=title, style="Tab.TButton", command=lambda m=mode: self.switch(m))
            button.pack(side="left", padx=(0, 4))
            self.tabs[mode] = button
        self.status = ttk.Label(main, foreground=GREEN, font=(FONT, -14, "bold"))
        self.status.pack(side="bottom", anchor="w", pady=(12, 0))
        self.canvas = tk.Canvas(main, bg=STAGE, highlightthickness=0, width=1, height=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self._idle() if not self.running else None)

    def _controls(self):
        locked = self.busy or self.loading
        for button in (self.pick, self.example, self.box_option):
            button.state(["disabled" if locked else "!disabled"])
        self.camera.configure(state="disabled" if self.running or locked else "readonly")
        # 이미지 분석 중에도 이미 열린 카메라는 독립적으로 중지할 수 있다.
        self.start.state(["disabled" if self.busy or (self.loading and not self.running) else "!disabled"])
        self.start.configure(text="웹캠 중지" if self.running else "웹캠 시작",
                             style="Stop.TButton" if self.running else "Accent.TButton")
        self.calibrate.state(["!disabled" if self.running and not locked else "disabled"])
        self.slider.state(["!disabled" if self.view == "swap" else "disabled"])
        for mode, button in self.tabs.items():
            enabled = self.running and not locked and (mode == "points" or self.portrait is not None)
            button.state(["!disabled" if enabled else "disabled", "selected" if mode == self.view else "!selected"])

    def _idle(self):
        canvas = self.canvas
        canvas.delete("all")
        cx, cy = canvas.winfo_width()//2, canvas.winfo_height()//2
        if min(cx, cy) < 40:
            return
        size = min(300, int(1.16*cy))
        if self.portrait is None:
            size = min(size, 194)
            picture = self.sample.resize((size, size), Image.Resampling.LANCZOS)
            mask = Image.new("L", (size, size))
            ImageDraw.Draw(mask).ellipse((0, 0, size-1, size-1), fill=255)
            picture.putalpha(mask)
            for offset in (12, 26):
                r = size/2+offset
                canvas.create_oval(cx-r, cy-34-r, cx+r, cy-34+r, outline="#2d495e", width=2)
            text = "캐릭터 이미지를 선택하세요"
            hint = "그림이 없으면 예제 캐릭터로 시작할 수 있어요"
        else:
            picture = ImageOps.contain(self.portrait, (size, size))
            text, hint = "캐릭터 준비 완료", "웹캠을 시작하고 정면을 바라보세요"
        self.photo = ImageTk.PhotoImage(picture)
        canvas.create_image(cx, cy-34, image=self.photo)
        canvas.create_text(cx, cy+size//2+26, text=text, fill="white", font=(FONT, -20, "bold"))
        canvas.create_text(cx, cy+size//2+56, text=hint, fill="#b6cadb", font=(FONT, -14))
        if not self.busy and not self.loading:
            self.status.configure(text="웹캠이 꺼져 있습니다" if self.portrait else "이미지 없이 웹캠으로 얼굴 탐지부터 시작해도 됩니다")

    def _submit(self, work, done, failed, *, executor=None):
        # 한 번에 한 프레임만 요청한다. UI를 기다리는 동안 영상이 쌓이지 않는다.
        future = (executor or self.worker).submit(work)

        def poll():
            if self.closed:
                return
            if not future.done():
                self.root.after(5, poll)
                return
            error = future.exception()
            if error is None:
                done(future.result())
            else:
                failed(error)

        self.root.after(5, poll)

    def _operation(self, label, work, done, *, character=False):
        self.revision += 1
        if character:
            self.loading = True
        else:
            self.busy = True
        self._controls()
        self.status.configure(text=label)

        def finish(error=None):
            if character:
                self.loading = False
            else:
                self.busy = False
            self._controls()
            if not self.busy:
                if self.loading:
                    self.status.configure(text=ANALYZING)
                elif self.running:
                    self._next()
                else:
                    self._idle()
            if error is not None:
                messagebox.showerror("Avatar Live", str(error), parent=self.root)

        def complete(result):
            done(result)
            finish()

        if character:
            def install(prepared):
                self._submit(lambda: self.session.install(prepared), complete, finish)

            self._submit(work, install, finish, executor=self.loader)
        else:
            self._submit(work, complete, finish)

    def choose(self):
        name = filedialog.askopenfilename(parent=self.root, title="캐릭터 이미지 선택",
                                          filetypes=IMAGE_FILETYPES)
        if not name:
            return
        path = Path(name)
        box = None
        if self.manual.get():
            try:
                box = ask_box(self.root, path)
            except (OSError, ValueError) as exc:
                messagebox.showerror("이미지를 열 수 없습니다", str(exc), parent=self.root)
                return
            if box is None:
                return
        self.load(path, box)

    def load(self, path, box=None):
        def ready(portrait):
            self.portrait = portrait
            self.view = "swap"
            name = path.name if path else "예제 캐릭터"
            self.name.configure(text=name if len(name) <= 20 else name[:12]+"…"+name[-7:])
            self.canvas.delete("all")

        def load_character():
            try:
                return self.session.prepare_character(path, box)
            except ValueError as exc:
                if box is None and path is not None:
                    raise ValueError("캐릭터를 준비하지 못했습니다. ‘이미지에서 얼굴 직접 지정’을 체크한 뒤 "
                                     "다시 선택해 주세요.\n\n"+str(exc)) from exc
                raise

        self._operation(ANALYZING, load_character, ready, character=True)

    def toggle_camera(self):
        if self.running:
            self._stop()
            return
        index = int(self.camera.get())

        def opened(device):
            self.running = True
            self.view = "swap" if self.portrait else "points"
            self.device_name = device
            self.device.configure(text=f"웹캠 {index}   ·   {device}")
            self.frames, self.clock = 0, time.perf_counter()
            self.canvas.delete("all")

        self._operation("얼굴 추적 모델과 웹캠을 준비하고 있어요", lambda: self.session.start(index), opened)

    def _stop(self, error=None):
        self.running = False
        self.canvas.delete("all")
        self.photo = None
        self.device.configure(text="카메라 중지 중")
        self._operation("웹캠 연결을 해제하고 있어요", self.session.stop,
                        lambda _: self.device.configure(text="카메라 꺼짐"))
        if error:
            messagebox.showerror("웹캠을 중지했습니다", str(error), parent=self.root)

    def reset(self):
        self._operation("정면 기준을 초기화하고 있어요", self.session.reset, lambda _: None)

    def switch(self, view):
        self.view = view
        self.canvas.delete("all")
        self._controls()

    def _next(self):
        view, scale = self.view, self.scale.get()
        revision = self.revision

        def display(result):
            if revision != self.revision or not self.running:
                return
            if view == self.view:
                image, status = result
                w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
                image = ImageOps.contain(image, (max(2, w), max(2, h)), Image.Resampling.BILINEAR)
                self.photo = ImageTk.PhotoImage(image)
                self.canvas.delete("all")
                self.canvas.create_image(w//2, h//2, image=self.photo)
                self.status.configure(text=status)
                self.frames += 1
                elapsed = time.perf_counter()-self.clock
                if elapsed >= 1:
                    self.device.configure(text=f"웹캠 {self.camera.get()}   ·   {self.device_name}   ·   {self.frames/elapsed:.1f} fps")
                    self.frames, self.clock = 0, time.perf_counter()
            self._next()

        self._submit(lambda: self.session.frame(view, scale), display,
                     lambda error: self._stop(error) if revision == self.revision else None)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.session.request_close()
        self.loader.shutdown(wait=False, cancel_futures=True)
        self.worker.submit(self.session.stop)
        self.worker.shutdown(wait=False)
        self.root.destroy()


def main():
    root = tk.Tk()
    app = AvatarApp(root)
    try:
        root.mainloop()
    finally:
        if not app.closed:
            app.close()


if __name__ == "__main__":
    main()
