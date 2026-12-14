"""사람 얼굴 검출과 WFLW 98점 추론. 화면 기준 좌우를 유지한다."""
import cv2
import numpy as np
import torch

if "." in __package__:
    from ..face_detector import detect_webcam as detection
    from ..face_landmark import train as landmarks
    from ..face_landmark.model import INPUT_SIZE
else:
    from face_detector import detect_webcam as detection
    from face_landmark import train as landmarks
    from face_landmark.model import INPUT_SIZE


def landmark_crop(frame, box):
    """WIDER의 이마까지 포함한 박스를 눈썹부터 턱까지의 학습 영역에 맞춘다."""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    side = max(1.26*w, .96*h)
    center = np.array([x1 + w*.5, y1 + h*.61])
    origin = center - side*.5
    step = side/INPUT_SIZE
    x, y = origin + (step-1)*.5
    crop = cv2.warpAffine(frame, np.array([[step, 0, x], [0, step, y]]), (INPUT_SIZE, INPUT_SIZE),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), origin, side


class BoxFilter:
    """검출 박스의 픽셀 떨림이 랜드마크 입력 전체로 전파되는 것을 줄인다."""
    def __init__(self, smooth=.55, hold=.12):
        self.smooth, self.hold = smooth, hold
        self.reset()

    def reset(self):
        self.box = None
        self.missing = 0.

    def update(self, rect, dt):
        if rect is None:
            self.missing += dt
            if self.missing >= self.hold:
                self.box = None
            return None
        elapsed = max(1/240, dt+self.missing)
        self.missing = 0.
        if self.box is not None:
            size = max(1., min(rect[2:]-rect[:2]))
            change = np.max(np.abs(rect-self.box))/size
            # 30fps에서 한 프레임에 얼굴 폭의 8%를 옮기면 이전 박스를 섞지 않는다.
            frames = 30*elapsed
            keep = self.smooth**(.5*frames)*max(0., 1.-change/(.08*min(2., frames)))
            rect = rect+keep*(self.box-rect)
        self.box = rect
        return rect


class Tracker:
    def __init__(self, threshold=.45, detector_weights=None, landmark_weights=None, device=None,
                 *, smooth=.55, hold=.12):
        self.device = device or detection.get_device()
        self.threshold = threshold
        self.box_filter = BoxFilter(smooth, hold)
        self.detector = detection.create_face_detector()
        self.landmarks = landmarks.create_landmark_model()
        for model, path in ((self.detector, detector_weights or detection.latest_weights_path()),
                            (self.landmarks, landmark_weights or landmarks.latest_weights_path())):
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.to(self.device).eval()
            print(f"{self.device} | {path.name}")

    @torch.inference_mode()
    def detect(self, frame, dt=1/30):
        image, meta = detection.preprocess_frame(frame)
        grid = self.detector(image.to(self.device))
        # 격자는 한 번에 옮겨 GPU에서 개별 좌표를 읽을 때마다 동기화하지 않는다.
        score, box = detection.decode_weighted_box(grid.cpu())
        rect = np.array(detection.box_to_frame_pixels(box, meta), dtype=float)
        size = min(rect[2:] - rect[:2])
        if not np.isfinite(rect).all() or not np.isfinite(score) or score < self.threshold or size < 32:
            self.box_filter.update(None, dt)
            return None, score
        rect = self.box_filter.update(rect, dt)
        crop, origin, side = landmark_crop(frame, rect)
        x = torch.from_numpy(crop).to(self.device).permute(2, 0, 1)[None].float().div_(255)
        p = self.landmarks(x)[0].cpu().numpy() * side + origin
        if not np.isfinite(p).all() or np.linalg.norm(p[60]-p[72]) < .2*size:
            return None, score
        return p, score
