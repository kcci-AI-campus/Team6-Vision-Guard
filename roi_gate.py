"""화면 중앙의 원(ROI)을 관리한다.

- 사람이 원 안에 HOLD_SECONDS(3초) 이상 계속 있어야 판정을 트리거한다 (지나가기만 해선 탐지 안 됨)
- 원의 위치/크기는 'c' 키로 보정 모드에 들어가 WASD/+-로 조정하고, roi_config.json에 저장/자동 로드된다
- 원 색상: 기본 흰색 -> 판정 순간 safe/warning/danger 색으로 바뀌고 RESULT_HOLD_SECONDS 동안 유지
"""
import json
import os
import time

import cv2

import korean_text

CONFIG_PATH = 'roi_config.json'

DEFAULT_RADIUS_RATIO = 0.35  # 설정 파일이 없을 때: 프레임 짧은 변의 35%를 기본 반지름으로
HOLD_SECONDS = 3.0           # 원 안에 이만큼 계속 있어야 판정
RESULT_HOLD_SECONDS = 2.0    # 판정 후 원/LED 색을 유지하는 시간 (LED와 동일하게 맞춤)

MOVE_STEP = 5
RESIZE_STEP = 5
MIN_RADIUS = 20

WHITE = (255, 255, 255)
STATE_COLOR = {
    'safe': (0, 200, 0),
    'warning': (0, 220, 255),
    'danger': (0, 0, 255),
}


class RoiGate:
    def __init__(self, frame_w, frame_h):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.cx, self.cy, self.r = self._load(frame_w, frame_h)
        self.calibrating = False
        self.hold_start = None
        self.result_state = None
        self.result_until = 0.0

    def _load(self, w, h):
        default = (w // 2, h // 2, int(min(w, h) * DEFAULT_RADIUS_RATIO))
        if not os.path.exists(CONFIG_PATH):
            return default
        try:
            with open(CONFIG_PATH) as f:
                d = json.load(f)
            return int(d['cx']), int(d['cy']), int(d['r'])
        except Exception as e:
            print(f'roi_config.json을 읽지 못해 기본값을 사용합니다: {e}')
            return default

    def save(self):
        with open(CONFIG_PATH, 'w') as f:
            json.dump({'cx': self.cx, 'cy': self.cy, 'r': self.r}, f)
        print(f'ROI 저장됨: center=({self.cx},{self.cy}) r={self.r}')

    def handle_key(self, key):
        # 메인 루프의 cv2.waitKey() 반환값을 그대로 넘겨주면 됨
        if key == ord('c'):
            self.calibrating = not self.calibrating
            if not self.calibrating:
                self.save()
            return
        if not self.calibrating:
            return
        if key == ord('w'):
            self.cy = max(0, self.cy - MOVE_STEP)
        elif key == ord('s'):
            self.cy = min(self.frame_h, self.cy + MOVE_STEP)
        elif key == ord('a'):
            self.cx = max(0, self.cx - MOVE_STEP)
        elif key == ord('d'):
            self.cx = min(self.frame_w, self.cx + MOVE_STEP)
        elif key in (ord('='), ord('+')):
            self.r += RESIZE_STEP
        elif key == ord('-'):
            self.r = max(MIN_RADIUS, self.r - RESIZE_STEP)

    def contains(self, point):
        if point is None:
            return False
        x, y = point
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 <= self.r ** 2

    def update(self, box_center):
        """매 프레임 호출. 이번 프레임에 판정을 실행해야 하면 True를 반환한다."""
        now = time.time()

        if self.result_state is not None:
            if now >= self.result_until:
                self.result_state = None
                self.hold_start = None
            return False  # 결과 유지 중엔 새로 판정하지 않음

        if self.calibrating:
            self.hold_start = None
            return False

        if self.contains(box_center):
            if self.hold_start is None:
                self.hold_start = now
            return (now - self.hold_start) >= HOLD_SECONDS
        else:
            self.hold_start = None
            return False

    def show_result(self, state):
        self.result_state = state
        self.result_until = time.time() + RESULT_HOLD_SECONDS
        self.hold_start = None

    def progress(self):
        if self.hold_start is None:
            return 0.0
        return min((time.time() - self.hold_start) / HOLD_SECONDS, 1.0)

    def color(self):
        if self.result_state is not None:
            return STATE_COLOR[self.result_state]
        return WHITE

    def draw(self, frame):
        color = self.color()
        cv2.circle(frame, (self.cx, self.cy), self.r, color, 3, lineType=cv2.LINE_AA)

        p = self.progress()
        if p > 0:
            # 유지 진행률을 12시 방향부터 시계방향 호(arc)로 표시
            cv2.ellipse(frame, (self.cx, self.cy), (self.r, self.r), -90, 0, int(360 * p),
                        color, 6, lineType=cv2.LINE_AA)

        if self.calibrating:
            hint = 'CALIBRATION: WASD move, +/- resize, c to save & exit'
            cv2.putText(frame, hint, (10, self.frame_h - 10), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
        elif self.result_state is None and self.hold_start is None:
            tx, ty = self.cx, self.cy + self.r + 25
            if not korean_text.draw(frame, '원 안에 위치해주세요', tx, ty, size=22, color=WHITE, center_x=True):
                text = 'Please stand in the circle'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.2, 2)
                cv2.putText(frame, text, (tx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.2, WHITE, 2)

        if not self.calibrating:
            hint = "[c] calibrate ROI"
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_PLAIN, 1, 1)
            cv2.putText(frame, hint, (self.frame_w - hw - 10, self.frame_h - 10),
                        cv2.FONT_HERSHEY_PLAIN, 1, (150, 150, 150), 1)
