"""무인으로 운영되는 시스템이 실제로 살아있는지 자체 점검하는 지표.

- 화면에 상태 점 + 문구로 표시 (SYSTEM OK / SYSTEM ERROR)
- 일정 주기로 heartbeat.txt에 현재 시각을 기록해서, 관리자나 외부 감시 스크립트가
  "이 파일이 오래전에 멈췄다"는 사실만으로 무인 상태에서의 다운을 알아챌 수 있게 한다
"""
import time

import cv2

HEARTBEAT_PATH = 'heartbeat.txt'
HEARTBEAT_INTERVAL = 10.0   # 이 주기(초)로 heartbeat 파일 갱신
ERROR_STREAK_LIMIT = 10    # 연속으로 이만큼 프레임을 못 읽으면 오류로 판단

OK_COLOR = (0, 200, 0)
ERROR_COLOR = (0, 0, 255)


class SystemHealth:
    def __init__(self):
        self.fail_streak = 0
        self.ok = True
        self._last_heartbeat = 0.0

    def report_frame_ok(self):
        self.fail_streak = 0
        self.ok = True

    def report_frame_fail(self):
        self.fail_streak += 1
        if self.fail_streak >= ERROR_STREAK_LIMIT:
            self.ok = False

    def heartbeat(self):
        now = time.time()
        if now - self._last_heartbeat < HEARTBEAT_INTERVAL:
            return
        self._last_heartbeat = now
        try:
            with open(HEARTBEAT_PATH, 'w') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S'))
        except OSError as e:
            print('heartbeat 파일 기록 실패:', e)

    def draw(self, frame):
        color = OK_COLOR if self.ok else ERROR_COLOR
        text = 'SYSTEM OK' if self.ok else 'SYSTEM ERROR'
        cx, cy = 18, frame.shape[0] - 30
        cv2.circle(frame, (cx, cy), 5, color, -1, lineType=cv2.LINE_AA)
        cv2.putText(frame, text, (cx + 12, cy + 5), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 0), 3)
        cv2.putText(frame, text, (cx + 12, cy + 5), cv2.FONT_HERSHEY_PLAIN, 1, color, 1)
