"""실제 카메라 없이 추적 이후의 전체 경로를 반복 점검하는 12초 WFLW 입력."""
import cv2
import numpy as np


FRAME_SIZE = (640, 480)
DURATION = 12


def landmarks(t, *, angles=None):
    """3D 얼굴의 표정만 바꾼 뒤 마지막 구간에서 좌우로 회전한다."""
    def pulse(center, radius):
        return .5+.5*np.cos(np.pi*min(1., abs(t-center)/radius))

    p = np.zeros((98, 3))
    a = np.linspace(0, np.pi, 33)
    p[:33] = np.c_[-66*np.cos(a), -33+98*np.sin(a), 22+22*np.cos(a)**2]
    p[51:55] = [[0, -34, 22], [0, -23, 14], [0, -11, 6], [0, 0, 0]]
    p[55:60] = [[-15, 5, 15], [-8, 7, 10], [0, 9, 9], [8, 7, 10], [15, 5, 15]]
    blink = pulse(1., .28)
    for i, (eye, center, brow) in enumerate(((60, -30, 33), (68, 30, 42))):
        wink = pulse(1.85, .38) if not i else 0.
        a = np.linspace(-np.pi, np.pi, 8, endpoint=False)
        p[eye:eye+8] = np.c_[center+14*np.cos(a), -34+5*(1-blink-wink)*np.sin(a), 32-np.linspace(0, 7, 8)]
        p[eye, 2], p[eye+4, 2] = (32, 25) if not i else (25, 32)
        p[96+i] = [center+2*pulse(2., .75), -34, 27]
        p[brow:brow+9] = np.c_[np.linspace(center-20, center+20, 9), np.full(9, -48-6*wink), np.full(9, 26)]
    left, right = pulse(2.75, .55), pulse(3.75, .55)
    wide, round_lips, opening = pulse(4.75, .56), pulse(5.82, .65), pulse(6.95, .62)
    opened = wide*.30+round_lips*.54+opening
    p[16, 1] += 10*opened
    for start, count, ratio in ((76, 12, 1.), (88, 8, .86)):
        a = np.linspace(-np.pi, np.pi, count, endpoint=False)
        x = np.cos(a)
        lift = 8*(np.maximum(-x, 0)**2*left+np.maximum(x, 0)**2*right)
        p[start:start+count, 0] = ratio*26*(1+.20*wide-.30*round_lips)*x
        p[start:start+count, 1] = 28+5*opened+np.sin(a)*((6 if start == 76 else 0)+10*opened)-lift
        p[start:start+count, 2] = 23.
    yaw = 25*pulse(8.5, 1.1)-28*pulse(10.5, 1.1)
    camera = np.array([[550., 0, 320], [0, 550., 240], [0, 0, 1.]])
    yaw, pitch, roll = (yaw, 11*pulse(10.4, .8), 0) if angles is None else angles
    rotation = np.deg2rad([pitch, -yaw, roll])
    xy, _ = cv2.projectPoints(p, rotation, np.array([0., 0., 450.]), camera, None)
    return xy.reshape(-1, 2)
