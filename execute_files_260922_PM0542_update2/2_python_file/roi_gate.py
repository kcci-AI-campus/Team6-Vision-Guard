"""화면 중앙의 네모(ROI)를 관리한다.

- 원이 아니라 사각형을 쓰는 이유: 넓이 계산이 w*h로 끝나 원(넓이=pi*r^2, 게다가 점-포함
  판정에 sqrt 비교까지 필요)보다 라즈베리파이에서 계산량이 적다.
- "네모 안에 있다"는 점 포함이 아니라 [탐지 박스 IOU(rect, box) >= IOU_HOLD_TH] 로 판정한다.
- HOLD_SECONDS(3초) 동안 계속 안에 있어야 판정을 트리거한다. 유지 중 IOU가 임계치 아래로
  떨어지면(=흔들림/이탈) 진행 게이지를 0으로 리셋하고 "움직이지 마세요" 경고를 띄운다.
- 게이지는 사각형 둘레를 시계방향(상->우->하->좌)으로 0.75초씩 4구간에 걸쳐 채운다.
  채우는 색상은 프레임 단위 깜빡임을 막기 위해 COLOR_SAMPLE_INTERVAL(0.5초)마다만
  다시 샘플링하고, 그 색은 다음 0.5초 동안 고정 유지된다.
- 3초가 되는 순간의 최종 판정은 단일 프레임이 아니라 최근 FINAL_VOTE_FRAMES(5)개
  프레임의 다수결로 정해서, 막판 한 프레임의 오탐으로 결과가 뒤집히지 않게 한다.
"""
import json
import os
import time
from collections import deque

import cv2

import korean_text

CONFIG_PATH = 'roi_config.json'

DEFAULT_WIDTH_RATIO = 0.55   # 설정 파일이 없을 때 기본 네모 크기(프레임 너비 대비)
DEFAULT_HEIGHT_RATIO = 0.75  # 기본 네모 크기(프레임 높이 대비)

HOLD_SECONDS = 3.0             # 네모 안에 이만큼 계속 있어야 판정
RESULT_HOLD_SECONDS = 2.0      # 판정 후 네모/LED 색을 유지하는 시간 (LED와 동일하게 맞춤)
COLOR_SAMPLE_INTERVAL = 0.5    # 이 주기로만 게이지 색상을 다시 샘플링(깜빡임 방지, 최소 유지시간)
NUM_COLOR_SAMPLES = int(HOLD_SECONDS / COLOR_SAMPLE_INTERVAL) - 1  # 0.5,1.0,...,2.5초 = 5개
FINAL_VOTE_FRAMES = 5          # 3초 시점 최종 판정에 쓸 최근 프레임 수
SHAKE_WARNING_SECONDS = 1.5    # "움직이지 마세요" 경고를 띄우는 시간

IOU_HOLD_TH = 0.5   # 이 값 이상이어야 "네모 안에 있다"고 판정 (이 아래로 떨어지면 흔들림/이탈로 리셋)

MOVE_STEP = 5
RESIZE_STEP = 5
MIN_SIZE = 40

WHITE = (255, 255, 255)
NEUTRAL = (255, 255, 255)      # 첫 색상 샘플(0.5초) 전까지 게이지 기본색
SHAKE_COLOR = (0, 140, 255)    # 흔들림 경고 색(주황)
STATE_COLOR = {
    'safe': (0, 200, 0),
    'warning': (0, 220, 255),
    'danger': (0, 0, 255),
}


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter)


def _perimeter_point(rect, frac):
    # frac(0~1)을 사각형 둘레 위의 좌표로 변환: 0~0.25 윗변(좌->우), 0.25~0.5 오른변(상->하),
    # 0.5~0.75 아랫변(우->좌), 0.75~1.0 왼변(하->상) — 시계방향
    x1, y1, x2, y2 = rect
    frac = max(0.0, min(1.0, frac))
    q = frac * 4.0
    side = min(int(q), 3)
    local = q - side
    if side == 0:
        return (x1 + (x2 - x1) * local, y1)
    elif side == 1:
        return (x2, y1 + (y2 - y1) * local)
    elif side == 2:
        return (x2 - (x2 - x1) * local, y2)
    else:
        return (x1, y2 - (y2 - y1) * local)


def _draw_arc(frame, rect, frac_start, frac_end, color, thickness):
    frac_start = max(0.0, min(1.0, frac_start))
    frac_end = max(0.0, min(1.0, frac_end))
    if frac_end <= frac_start:
        return
    n = max(2, int((frac_end - frac_start) * 160) + 2)
    pts = [_perimeter_point(rect, frac_start + (frac_end - frac_start) * i / (n - 1)) for i in range(n)]
    for (x0, y0), (x1p, y1p) in zip(pts, pts[1:]):
        cv2.line(frame, (int(x0), int(y0)), (int(x1p), int(y1p)), color, thickness, lineType=cv2.LINE_AA)


class RoiGate:
    def __init__(self, frame_w, frame_h):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.x1, self.y1, self.x2, self.y2 = self._load(frame_w, frame_h)
        self.calibrating = False

        self.hold_start = None
        self.samples = []            # 0.5초 체크포인트마다 기록된 (state, cid, score)
        self.next_sample_at = None
        self.recent_frames = deque(maxlen=FINAL_VOTE_FRAMES)

        self.result_state = None
        self.result_until = 0.0
        self.shake_until = 0.0

    # ---- 위치/크기 ----
    def rect(self):
        return (self.x1, self.y1, self.x2, self.y2)

    def _load(self, w, h):
        rw, rh = int(w * DEFAULT_WIDTH_RATIO), int(h * DEFAULT_HEIGHT_RATIO)
        cx, cy = w // 2, h // 2
        default = (cx - rw // 2, cy - rh // 2, cx + rw // 2, cy + rh // 2)
        if not os.path.exists(CONFIG_PATH):
            return default
        try:
            with open(CONFIG_PATH) as f:
                d = json.load(f)
            return int(d['x1']), int(d['y1']), int(d['x2']), int(d['y2'])
        except Exception as e:
            print(f'roi_config.json을 읽지 못해 기본값을 사용합니다: {e}')
            return default

    def save(self):
        with open(CONFIG_PATH, 'w') as f:
            json.dump({'x1': self.x1, 'y1': self.y1, 'x2': self.x2, 'y2': self.y2}, f)
        print(f'ROI 저장됨: ({self.x1},{self.y1}) - ({self.x2},{self.y2})')

    def handle_key(self, key):
        if key == ord('c'):
            self.calibrating = not self.calibrating
            if not self.calibrating:
                self.save()
            return
        if not self.calibrating:
            return
        w, h = self.x2 - self.x1, self.y2 - self.y1
        if key == ord('w'):
            self.y1 -= MOVE_STEP; self.y2 -= MOVE_STEP
        elif key == ord('s'):
            self.y1 += MOVE_STEP; self.y2 += MOVE_STEP
        elif key == ord('a'):
            self.x1 -= MOVE_STEP; self.x2 -= MOVE_STEP
        elif key == ord('d'):
            self.x1 += MOVE_STEP; self.x2 += MOVE_STEP
        elif key == ord('r'):    # 너비 증가
            self.x1 -= RESIZE_STEP; self.x2 += RESIZE_STEP
        elif key == ord('f') and w - 2 * RESIZE_STEP >= MIN_SIZE:  # 너비 감소
            self.x1 += RESIZE_STEP; self.x2 -= RESIZE_STEP
        elif key == ord('t'):    # 높이 증가
            self.y1 -= RESIZE_STEP; self.y2 += RESIZE_STEP
        elif key == ord('g') and h - 2 * RESIZE_STEP >= MIN_SIZE:  # 높이 감소
            self.y1 += RESIZE_STEP; self.y2 -= RESIZE_STEP

    def iou_with(self, box):
        if box is None:
            return 0.0
        return _iou(self.rect(), box)

    # ---- 판정 상태 머신 ----
    def _reset(self):
        self.hold_start = None
        self.samples = []
        self.next_sample_at = None
        self.recent_frames.clear()

    def update(self, iou, state, cid, score):
        """매 프레임 호출. iou는 이번 프레임 대표 탐지와 이 ROI 간의 IOU (없으면 0.0).
        반환값 True면 이번 프레임에 최종 판정을 실행해야 함(그 직후 final_vote()+show_result() 호출)."""
        now = time.time()

        if self.result_state is not None:
            if now < self.result_until:
                return False  # 아직 결과 유지 중
            self.result_state = None
            self._reset()
            # 결과가 막 해제됐으므로 이번 프레임부터 바로 새로 판정을 시작할 수 있게 아래로 계속 진행

        if self.calibrating:
            self._reset()
            return False

        in_position = iou >= IOU_HOLD_TH

        if not in_position:
            was_holding = self.hold_start is not None
            self._reset()
            if was_holding:
                self.shake_until = now + SHAKE_WARNING_SECONDS  # 유지 중이었는데 이탈 -> 흔들림 경고
            return False

        if self.hold_start is None:
            self.hold_start = now
            self.next_sample_at = now + COLOR_SAMPLE_INTERVAL

        # 0.5초 체크포인트를 지날 때마다 현재 상태를 게이지 색상으로 고정
        while self.next_sample_at is not None and now >= self.next_sample_at and len(self.samples) < NUM_COLOR_SAMPLES:
            self.samples.append((state, cid, score))
            self.next_sample_at += COLOR_SAMPLE_INTERVAL

        self.recent_frames.append((state, cid, score))

        return (now - self.hold_start) >= HOLD_SECONDS

    def final_vote(self):
        """최근 FINAL_VOTE_FRAMES 프레임의 다수결로 최종 (state, cid, score)를 정한다.
        상태(safe/warning/danger)를 먼저 다수결로 정하고, 그 안에서 가장 많이 나온 클래스를 고른다."""
        if not self.recent_frames:
            return None, None, None
        state_votes = {}
        for state, cid, score in self.recent_frames:
            state_votes.setdefault(state, []).append((cid, score))
        winning_state = max(state_votes, key=lambda s: len(state_votes[s]))

        cid_scores = {}
        for cid, score in state_votes[winning_state]:
            cid_scores.setdefault(cid, []).append(score)
        winning_cid = max(cid_scores, key=lambda c: (len(cid_scores[c]), sum(cid_scores[c]) / len(cid_scores[c])))
        avg_score = sum(cid_scores[winning_cid]) / len(cid_scores[winning_cid])
        return winning_state, winning_cid, avg_score

    def show_result(self, state):
        self.result_state = state
        self.result_until = time.time() + RESULT_HOLD_SECONDS
        self._reset()

    # ---- 그리기 ----
    def color(self):
        if self.result_state is not None:
            return STATE_COLOR[self.result_state]
        return WHITE

    def _draw_gauge(self, frame):
        if self.hold_start is None:
            return
        elapsed = time.time() - self.hold_start
        frac_now = min(elapsed / HOLD_SECONDS, 1.0)
        rect = self.rect()
        thickness = 6

        neutral_end = min(COLOR_SAMPLE_INTERVAL / HOLD_SECONDS, frac_now)
        if neutral_end > 0:
            _draw_arc(frame, rect, 0.0, neutral_end, NEUTRAL, thickness)

        for i, (state, _, _) in enumerate(self.samples):
            seg_start = (COLOR_SAMPLE_INTERVAL * (i + 1)) / HOLD_SECONDS
            seg_end = min((COLOR_SAMPLE_INTERVAL * (i + 2)) / HOLD_SECONDS, frac_now)
            if seg_end > seg_start:
                _draw_arc(frame, rect, seg_start, seg_end, STATE_COLOR[state], thickness)

    def draw(self, frame):
        # 항상 얇은 테두리(전체 경계)를 먼저 그리고, 그 위에 진행 게이지를 겹쳐 그린다
        cv2.rectangle(frame, (self.x1, self.y1), (self.x2, self.y2), self.color(), 2, lineType=cv2.LINE_AA)
        if self.result_state is None:
            self._draw_gauge(frame)

        cx = (self.x1 + self.x2) // 2
        ty = self.y2 + 25
        now = time.time()

        if self.calibrating:
            hint = 'CALIBRATION: WASD move, R/F width, T/G height, c save&exit'
            cv2.putText(frame, hint, (10, self.frame_h - 10), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
        elif now < self.shake_until:
            if not korean_text.draw(frame, '움직이지 마세요! 다시 측정합니다', cx, ty, size=20, color=SHAKE_COLOR, center_x=True):
                text = 'Please hold still! Restarting...'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.1, 2)
                cv2.putText(frame, text, (cx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.1, SHAKE_COLOR, 2)
        elif self.result_state is None and self.hold_start is None:
            if not korean_text.draw(frame, '네모 안에 위치해주세요', cx, ty, size=22, color=WHITE, center_x=True):
                text = 'Please stand in the box'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.2, 2)
                cv2.putText(frame, text, (cx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.2, WHITE, 2)

        if not self.calibrating:
            hint = "[c] calibrate ROI"
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_PLAIN, 1, 1)
            cv2.putText(frame, hint, (self.frame_w - hw - 10, self.frame_h - 10),
                        cv2.FONT_HERSHEY_PLAIN, 1, (150, 150, 150), 1)
