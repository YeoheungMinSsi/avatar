"""선택한 캐릭터 얼굴을 웹캠 또는 동영상 속 한 사람의 얼굴에 맞춰 실시간으로 합성한다."""
import argparse
from pathlib import Path
import time

import cv2
import numpy as np

if "." in __package__:
    from ..character_segmentation.correct import read_layers
    from ..character_segmentation.detect_image import add_character_options, extract_image, head_weights, open_source
    from ..character_segmentation.head import head_region
    from ..character_segmentation.model import device_for_model, load_model
    from ..character_expression.runtime import MODES, load_runtime
else:
    from character_segmentation.correct import read_layers
    from character_segmentation.detect_image import add_character_options, extract_image, head_weights, open_source
    from character_segmentation.head import head_region
    from character_segmentation.model import device_for_model, load_model
    from character_expression.runtime import MODES, load_runtime

from . import expression_demo
from .motion import DEFAULT_LIMITS, Motion, demo_expression
from .composite import FaceComposite, StableOutput
from .head import HeadComposite, HeadRig
from .picker import choose_box, choose_image
from .render import Avatar
from .tracking import Tracker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    character = parser.add_mutually_exclusive_group()
    character.add_argument("--image", type=Path, help="캐릭터 이미지 한 장. 생략하면 파일 선택창 표시")
    character.add_argument("--layers", type=Path, help="기존 또는 수정한 layers.json")
    parser.add_argument("--source-image", type=Path, help="분할 후 이동한 원본 캐릭터 파일")
    parser.add_argument("--face", type=int, default=1, help="layers.json 안의 얼굴 번호")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    selection.add_argument("--pick-face", action="store_true", help="캐릭터 얼굴 범위를 마우스로 지정")
    add_character_options(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path, help="카메라 대신 사용할 사람 영상")
    source.add_argument("--demo", action="store_true", help="카메라 없이 6초 동작 점검")
    source.add_argument("--demo-expressions", action="store_true", help="합성 사람 좌표로 12초 표정·자세 점검")
    parser.add_argument("--human-detector", type=Path)
    parser.add_argument("--human-landmark", type=Path)
    parser.add_argument("--threshold", type=float, default=.45, help="사람 얼굴 검출 기준")
    parser.add_argument("--smooth", type=float, default=.55, help="이전 프레임 유지 비율, 0이면 끔")
    parser.add_argument("--no-adaptive", action="store_true", help="표정 속도에 따른 추가 떨림 보정 끄기")
    parser.add_argument("--hold-ms", type=int, default=120, help="추적 누락 시 직전 합성 유지 시간. 0이면 즉시 흐림")
    parser.add_argument("--pose-limits", nargs=3, type=float, default=DEFAULT_LIMITS,
                        metavar=("YAW", "PITCH", "ROLL"), help="변형을 멈출 좌우·상하·기울기 각도")
    parser.add_argument("--calibration", type=int, default=15, help="무표정 기준을 잡는 프레임 수")
    parser.add_argument("--no-flip", action="store_true", help="웹캠 거울 모드 끄기")
    parser.add_argument("--no-refine", action="store_true", help="고해상도 눈·눈썹의 획 보정 끄기")
    parser.add_argument("--no-mesh", action="store_true", help="캐릭터 98점 삼각형 변형 끄기")
    parser.add_argument("--no-blendshapes", action="store_true", help="기존 눈·입 곡선 사용")
    parser.add_argument("--expression-mode", choices=MODES, default="auto",
                        help="98점 눈·입 학습 보정. auto는 경량 모델부터 확인하며 off로 끌 수 있습니다.")
    parser.add_argument("--no-depth-layers", action="store_true", help="머리 전체에 기존 단일 깊이 표면 사용")
    parser.add_argument("--mesh-out", type=Path, help="최초 캐릭터의 메시 PNG·JSON을 저장할 새 폴더")
    parser.add_argument("--no-hair-motion", action="store_true", help="머리카락의 관성 움직임 끄기")
    parser.add_argument("--nose", choices=("auto", "hide", "show"), default="auto")
    parser.add_argument("--size", type=int, default=512, help="아바타 화면 한 변의 픽셀 수")
    parser.add_argument("--face-scale", type=float, default=1.06, help="웹캠 얼굴 합성 크기 (기본 1.06)")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--avatar-only", action="store_true", help="아바타 단독 화면")
    view.add_argument("--debug", action="store_true", help="원본 98점과 아바타를 나란히 표시")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="아바타만 저장할 새 .mp4 파일")
    output.add_argument("--composite-output", type=Path, help="배경·몸을 포함한 합성 화면을 저장할 새 .mp4 파일")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--frames", type=int, help="최대 처리 프레임 수")
    args = parser.parse_args(argv)
    if not 0 <= args.hold_ms <= 500 or not all(6 <= a <= 60 for a in args.pose_limits):
        parser.error("유지 시간은 0~500ms, 회전 한계는 각 축 6~60도로 지정하세요.")
    args.demo = args.demo or args.demo_expressions
    if args.mesh_out and (args.no_mesh or args.mesh_out.exists()):
        parser.error("--mesh-out은 메시를 켠 상태에서 새 폴더를 지정하세요.")
    if ((args.tooth_count is not None and not 3 <= args.tooth_count <= 30)
            or not 0 < args.threshold <= 1 or not 0 <= args.smooth < 1):
        parser.error("치아 개수 3~30, threshold 0 초과 1 이하, smooth 0 이상 1 미만으로 지정하세요.")
    if args.layers and (args.box or args.pick_face or args.reference or args.no_ensemble or args.teeth_style != "auto"
                        or args.tooth_count is not None or args.teeth_samples or args.detector_weights or args.landmark_weights
                        or args.face_weights or args.mouth_weights or args.head_weights):
        parser.error("기존 분할을 바꾸려면 --image로 새로 추출하세요. --layers는 저장된 설정을 사용합니다.")
    if not args.layers and (args.face != 1 or args.source_image):
        parser.error("--face와 --source-image는 --layers와 함께 사용하세요.")
    if args.no_gui and (args.pick_face or not (args.image or args.layers)):
        parser.error("--no-gui에는 --image 또는 --layers가 필요합니다. 얼굴 범위는 --box로 지정하세요.")
    if not .85 <= args.face_scale <= 1.45:
        parser.error("--face-scale은 0.85~1.45로 지정하세요.")
    if not (128 <= args.size <= 1536 and args.size % 2 == 0):
        parser.error("size는 128~1536 사이의 짝수로 지정하세요.")
    if args.camera < 0 or args.calibration < 1 or args.frames is not None and args.frames < 1:
        parser.error("카메라 번호는 0 이상, 기준 프레임 수와 최대 프레임 수는 1 이상이어야 합니다.")
    target = args.output or args.composite_output
    if target and (target.suffix.lower() != ".mp4" or target.exists()):
        parser.error("저장할 새 .mp4 파일 경로를 지정하세요.")
    if args.demo and args.composite_output:
        parser.error("합성 저장에는 웹캠 또는 --video가 필요합니다. --demo에는 --output을 사용하세요.")
    if args.no_gui and not (args.video or args.demo or args.frames):
        parser.error("창 없이 카메라를 사용할 때는 종료 시점을 --frames로 지정하세요.")
    return args


def prepare(args, *, layer_dir=None):
    path = args.layers
    if not path:
        opts = argparse.Namespace(**vars(args))
        opts.image = args.image or choose_image()
        if opts.image is None:
            return None
        if args.pick_face:
            opts.box = choose_box(open_source(opts.image)[0])
            if opts.box is None:
                return None
        opts.no_gui, opts.all_faces, opts.out, opts.threshold = True, False, layer_dir, None
        path = extract_image(opts, select_box=None if args.no_gui else choose_box)
        if path is None:
            return None
    data = read_layers(path, args.face, args.source_image)
    if args.face_only:
        data.regions.pop("head", None)
    elif args.layers and "head" not in data.regions:
        # 과거 분할 파일을 변경하지 않고 빠진 머리 영역만 계산한다.
        weights = head_weights(args)
        if weights is not None:
            model = load_model("head", weights, device_for_model())
            data.regions["head"] = head_region(model, data.rgb, data.original, data.face["landmarks"])
    avatar = Avatar(data, args.size, args.nose, not args.no_refine, mesh=not args.no_mesh,
                    blendshapes=not args.no_blendshapes, depth_layers=not args.no_depth_layers)
    if avatar.blendshapes and args.expression_mode != "off":
        avatar.expression_model = load_runtime(args.expression_mode, device_for_model())
    elif args.expression_mode not in ("auto", "off"):
        raise ValueError("학습 보정에는 98점 레이어와 블렌드셰이프가 필요합니다.")
    print(f"분할 파일 {path}")
    if "teeth" in data.face:
        print(f"원본 치열 {data.face['teeth']['style']}")
        for name, entry in data.face.get("fallback", {}).items():
            if entry.get("style") == "shark":
                print(f"{name} 상어 이빨 {entry['count']}개 ({entry['source']})")
    print(f"캐릭터 {len(avatar.landmarks)}점 | 삼각형 메시 "
          + (f"{len(avatar.mesh.triangles)}개" if avatar.mesh else "꺼짐"))
    print(f"눈·입 블렌드셰이프 {'켜짐' if avatar.blendshapes else '꺼짐'} | "
          f"머리 깊이 분리 {'자동' if avatar.depth_layers else '꺼짐'}")
    for warning in avatar.warnings:
        print(warning)
    return avatar


def make_composite(avatar, scale, smooth, hair_motion=True):
    if avatar.head is None:
        return FaceComposite(avatar, scale, smooth)
    return HeadComposite(avatar, scale, smooth, hair_motion)


def dashboard(frame, points, result, motion, score, fps, device):
    size = result.shape[0]
    h, w = frame.shape[:2]
    scale = min(size/w, size/h)
    view = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))))
    if points is not None:
        for point in np.rint(points*scale).astype(int):
            cv2.circle(view, tuple(point), 2, (98, 245, 168), -1, cv2.LINE_AA)
    panel = np.full((size+76, 2*size, 3), (33, 27, 23), np.uint8)
    y, x = (size-view.shape[0])//2, (size-view.shape[1])//2
    panel[y:y+view.shape[0], x:x+view.shape[1]] = view
    panel[:size, size:] = result
    e = motion.current
    status = "Tracking"
    if motion.limited:
        status = "Turn toward camera"
    elif motion.holding:
        status = "Holding"
    elif motion.lost:
        status = "Face lost"
    elif motion.neutral is None:
        status = f"Look forward, relax  {len(motion.samples)}/{motion.calibration}"
    lines = [f"{status}    {device}   {fps:.1f} fps    score {score:.2f}    C reset   D swap   Q quit",
             f"Blink {e.blink_l:.2f} / {e.blink_r:.2f}    Mouth {e.mouth:.2f}    Smile {e.smile:+.2f}    "
             f"Yaw {e.yaw:+.0f}   Pitch {e.pitch:+.0f}   Roll {e.roll:+.0f}",
             f"Corners {e.corner_l:+.2f} / {e.corner_r:+.2f}   Stretch {e.stretch:.2f}   "
             f"Pucker {e.pucker:.2f}   Jaw {e.jaw:.2f}"]
    for i, text in enumerate(lines):
        cv2.putText(panel, text, (10, size+20+i*23), cv2.FONT_HERSHEY_SIMPLEX,
                    min(.54, size/890), (225, 237, 242), 1, cv2.LINE_AA)
    return panel


def change_character(args, current):
    """새 이미지 준비가 모두 끝나야 기존 캐릭터를 교체한다."""
    opts = argparse.Namespace(**vars(args))
    opts.image = opts.layers = opts.box = opts.source_image = opts.reference = None
    opts.face = 1
    try:
        new = prepare(opts)
        if new is not None:
            updated = make_composite(new, current.scale, current.smooth, not args.no_hair_motion)
            if isinstance(updated, HeadComposite) and isinstance(current, HeadComposite):
                updated.background = current.background
            return updated
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"기존 캐릭터를 유지합니다. {exc}")
    return current


def status_bar(image, motion, output):
    if output.held:
        return image
    if motion.limited:
        text = "Turn toward camera"
    elif motion.lost or output.last is None:
        text = "Looking for a face"
    elif motion.neutral is None:
        text = f"Look forward, relax   {len(motion.samples)}/{motion.calibration}"
    else:
        return image
    view = image.copy()
    cv2.putText(view, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(view, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def run(args):
    avatar = prepare(args)
    if avatar is None:
        return
    if args.mesh_out:
        if avatar.mesh is None:
            raise ValueError("--mesh-out에는 유효한 98점 캐릭터가 필요합니다. --image로 다시 추출하세요.")
        avatar.mesh.export(args.mesh_out, avatar.rgb)
        print(f"메시 저장 {args.mesh_out}")
    view = "avatar" if args.demo or args.avatar_only else ("debug" if args.debug else "swap")
    swap = None
    preview_rig = None
    target = args.output or args.composite_output
    tracker = None if args.demo else Tracker(args.threshold, args.human_detector, args.human_landmark,
                                             smooth=args.smooth, hold=args.hold_ms/1000.)
    motion = Motion(args.calibration, args.smooth, adaptive=not args.no_adaptive,
                    hold=args.hold_ms/1000., limits=args.pose_limits)
    stable = StableOutput()
    cap = writer = None
    fps, rate = 0., 30.
    count = tracked = 0
    title = "Avatar"
    try:
        if tracker:
            cap = cv2.VideoCapture(str(args.video) if args.video else args.camera)
            if not cap.isOpened():
                raise RuntimeError("사람 영상 파일을 확인하세요." if args.video else
                                   "카메라를 열 수 없습니다. 카메라 번호, 사용 중인 앱과 카메라 권한을 확인하세요.")
            nominal = cap.get(cv2.CAP_PROP_FPS)
            if 1 <= nominal <= 240:
                rate = nominal
            print("정면을 보고 눈을 뜬 채 입을 다무세요. C 기준 재설정 / I 이미지 변경 / +/- 얼굴 크기")
            print("H 아바타 단독 / D 원본과 비교 / Q 종료")
            if avatar.head is not None and not args.video:
                print("고정 웹캠에서 화면 밖으로 이동 후 B를 누르면 빈 배경을 기억합니다. 다시 누르면 해제됩니다.")
            if args.composite_output:
                print("합성 영상에 카메라 배경과 주변 사람이 포함될 수 있습니다.")
        if not args.no_gui:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        previous = start = time.perf_counter()
        while args.frames is None or count < args.frames:
            tick = time.perf_counter()
            if args.demo:
                if count >= int((expression_demo.DURATION if args.demo_expressions else 6)*rate):
                    break
                if args.demo_expressions:
                    p = expression_demo.landmarks(count/rate)
                    command = motion.step(p, expression_demo.FRAME_SIZE, 1/rate)
                else:
                    command = demo_expression(count/rate)
            else:
                ok, frame = cap.read()
                if not ok:
                    if not count or not args.video:
                        raise RuntimeError("입력 프레임을 읽지 못했습니다.")
                    break
                if not args.video and not args.no_flip:
                    frame = cv2.flip(frame, 1)
                if swap is None:
                    swap = make_composite(avatar, args.face_scale, args.smooth, not args.no_hair_motion)
                dt = (1/rate if args.video or not count else min(.25, tick-previous))
                points, score = tracker.detect(frame, dt)
                command = motion.step(points, frame.shape[:2][::-1], dt)
                tracked += int(not motion.lost)
            previous = tick
            if view == "swap" or args.composite_output:
                composite = stable.apply(swap, frame, motion, dt)
            else:
                stable.reset()
            if view != "swap" or args.output:
                if avatar.head is not None:
                    if preview_rig is None or preview_rig.avatar is not avatar:
                        preview_rig = HeadRig(avatar, not args.no_hair_motion)
                    result = preview_rig.preview(command, 1/rate if args.demo else dt)
                else:
                    result = cv2.cvtColor(avatar.render(command), cv2.COLOR_RGB2BGR)
            if target:
                video_frame = composite if args.composite_output else result
                if writer is None:
                    target.parent.mkdir(exist_ok=True, parents=True)
                    video_size = video_frame.shape[:2][::-1]
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), rate, video_size)
                    if not writer.isOpened():
                        raise RuntimeError("MP4 저장에 실패했습니다. 경로와 OpenCV의 영상 코덱을 확인하세요.")
                if video_size != video_frame.shape[:2][::-1]:
                    raise RuntimeError("녹화 중 입력 해상도가 변경됐습니다.")
                writer.write(video_frame)
            count += 1
            if not args.no_gui:
                if view == "swap":
                    display = status_bar(composite, motion, stable)
                elif view == "debug":
                    display = dashboard(frame, points, result, motion, score, fps, tracker.device)
                else:
                    display = result
                cv2.imshow(title, display)
                delay = max(1, round(1000*(1/rate-time.perf_counter()+tick))) if args.demo or args.video else 1
                key = cv2.waitKey(delay) & 255
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) == 0:
                    break
                if not args.demo and key in (ord("c"), ord("C")):
                    motion.reset()
                    tracker.box_filter.reset()
                    swap.reset()
                    stable.reset()
                elif not args.demo and key in (ord("h"), ord("H")):
                    view = "swap" if view == "avatar" else "avatar"
                elif not args.demo and key in (ord("d"), ord("D")):
                    view = "swap" if view == "debug" else "debug"
                elif not args.demo and key in (ord("i"), ord("I")):
                    swap = change_character(args, swap)
                    avatar = swap.avatar
                    stable.reset()
                elif not args.video and isinstance(swap, HeadComposite) and key in (ord("b"), ord("B")):
                    if swap.background is not None:
                        swap.background = None
                        print("빈 배경 사용 해제")
                    elif points is not None:
                        print("카메라에 얼굴이 보입니다. 화면에서 벗어난 뒤 B를 다시 누르세요.")
                    else:
                        swap.background = frame.copy()
                        print("빈 배경 사용 중. 카메라가 움직이면 B로 해제 후 다시 지정하세요.")
                elif not args.demo and key in (ord("+"), ord("="), ord("-")):
                    step = -.03 if key == ord("-") else .03
                    swap.scale = min(1.45, max(.85, swap.scale+step))
                    print(f"얼굴 크기 {swap.scale:.2f}")
            fps = .9*fps + .1/max(1e-5, time.perf_counter()-tick)
        print(f"{count}프레임 | 평균 {count/max(.001, time.perf_counter()-start):.1f} fps")
        if tracker:
            print(f"유효한 사람 얼굴 {tracked}/{count}프레임")
            if motion.neutral is None:
                print("기준 표정을 잡지 못했습니다. 정면 얼굴이 분명한 영상을 사용하세요.")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        raise SystemExit(str(error)) from error
