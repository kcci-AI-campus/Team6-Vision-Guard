"""화면 중앙의 네모(ROI)를 관리한다.

- 원이 아니라 사각형을 쓰는 이유: 넓이 계산이 w*h로 끝나 원(넓이=pi*r^2, 게다가 점-포함
  판정에 sqrt 비교까지 필요)보다 라즈베리파이에서 계산량이 적다. 실제로 얼마나 적은지는
  iou_with()에서 사각형 IOU와 원 IOU(근사)를 함께 시간 측정해 _report_benchmark()로
  "평균 몇 FPS 상당인지" 수치로 남긴다(판정 로직에는 영향 없는 순수 비교용).
- 카메라 각도와 사람이 서는 위치가 고정된 무인 설치 환경이므로, 네모는 항상 화면
  정중앙에 고정된 정사각형이다. 이동은 없고 "크기"만 보정 가능하다('~' 또는 '`'로 관리자
  모드 진입 후 x=확대/v=축소, ADMIN_TIMEOUT_SECONDS(10초) 동안 입력이 없으면 자동 종료).
  관리자 모드 중에는 YOLO 추론 자체를 건너뛴다(결과 표시 중과 동일하게 연산량 절감).
- "네모 안에 있다"는 전통적인 IoU(교집합/합집합)가 아니라 [교집합 / 탐지 박스 넓이] 로
  판정한다(코드·화면에서는 관례상 계속 'IOU'라 부른다). ROI가 탐지 박스보다 훨씬 큰 게
  보통인데, 합집합 기준 IoU를 쓰면 박스가 ROI 안에 완전히 들어가 있어도 값이 (박스넓이/ROI
  넓이)로 눌려 임계치를 못 넘는 버그가 있어서, "박스가 ROI 안에 얼마나 들어와 있는지"를
  직접 재는 이 방식으로 바꿨다. 현재 값은 화면에 항상 "IOU: N%"로 표시된다.
- HOLD_SECONDS(3초) 동안 계속 안에 있어야(IOU_HOLD_TH=0.7 이상) 판정을 트리거한다. 유지 중
  IOU가 임계치 아래로 떨어져도 LEAVE_GRACE_SECONDS(0.3초) 안에 복귀하면 리셋하지 않는다
  (박스가 프레임 단위로 미세하게 흔들려 매번 리셋되는 문제 방지). 그보다 오래 벗어나면
  그제서야 진행 게이지를 0으로 리셋하고 "움직이지 마세요" 경고를 띄운다.
- 관리자 모드(x=확대/v=축소)의 스텝 카운트는 원래 기본 크기를 기준으로 계속 유지되며,
  관리자 모드를 껐다 켜도('~' 토글) 초기화되지 않는다(최대 ±MAX_RESIZE_STEPS칸).
- 게이지 테두리는 항상 연한 하늘색이고, 진행 게이지는 사각형 둘레를 시계방향
  (상->우->하->좌)으로 3초에 걸쳐 진한 파란색 한 가지로 채운다 (예측 클래스에 따라
  색이 실시간으로 바뀌던 이전 방식은 제거함).
- 3초가 되는 순간의 최종 판정은 vote_frames(1 또는 5, '1'/'5' 키로 전환)개 최근 프레임의
  다수결로 정한다. 1이면 마지막 프레임 단독 판정, 5면 막판 한 프레임의 오탐으로 결과가
  안 뒤집히는 다수결 판정이 되어 두 방식을 영상으로 직접 비교할 수 있다.
"""
import json
import math
import os
import time
from collections import deque

import cv2

import korean_text

CONFIG_PATH = 'roi_config.json'
BENCHMARK_LOG_PATH = 'iou_benchmark.log'

DEFAULT_SIZE_RATIO = 0.47  # 설정 파일이 없을 때 기본 정사각형 크기(프레임 짧은 변 기준 비율).
                            # 기존 0.7이 너무 커서 그 2/3 정도로 줄인 근사치.

HOLD_SECONDS = 3.0             # 네모 안에 이만큼 계속 있어야 판정
RESULT_HOLD_SECONDS = 2.0      # 판정 후 네모/LED 색을 유지하는 시간 (LED와 동일하게 맞춤)
SHAKE_WARNING_SECONDS = 1.5    # "움직이지 마세요" 경고를 띄우는 시간
MODE_MSG_SECONDS = 1.5         # 판정 모드 전환 시 안내 문구를 띄우는 시간

IOU_HOLD_TH = 0.7   # 이 값 이상이어야 "네모 안에 있다"고 판정 (이 아래로 떨어지면 흔들림/이탈로 리셋)
LEAVE_GRACE_SECONDS = 0.5  # 유지 중 프레임 노이즈로 잠깐 임계치 아래로 떨어져도 이 시간 안에 복귀하면
                            # 진행을 리셋하지 않는다(실제 카메라에서 박스가 미세하게 흔들리는 정도로
                            # 매 프레임 계속 리셋되어 3초를 못 채우는 문제 방지). 이보다 오래 벗어나야
                            # 진짜 이탈/흔들림으로 보고 리셋한다.

RESIZE_STEP = 20         # 보정 모드에서 x/v 한 번 누를 때마다 커지거나 작아지는 크기(px)
MAX_RESIZE_STEPS = 2     # 원래 기본 크기 기준으로 x(확대), v(축소) 각각 최대 2칸까지만 이동 가능.
                          # 이 스텝 카운트는 보정 모드를 껐다 켜도(~ 토글) 초기화되지 않고 계속 유지된다
                          # (한쪽으로 2칸 간 뒤 반대키를 누르면 원점을 지나 반대쪽 2칸까지, 최대 4번).
MIN_SIZE = 40

ADMIN_KEY = ord('~')          # 관리자 모드(보정) 진입/종료 키 (기존 'c'에서 변경)
ADMIN_KEY_ALT = ord('`')      # '~'는 Shift+`라서 X11 포워딩 등 일부 환경에서 Shift가 안 먹혀
                                # 안 눌리는 경우가 있다. 그런 환경에서도 동작하도록 backtick(`)도 같이 받는다.
ADMIN_TIMEOUT_SECONDS = 10.0  # 관리자 모드에서 x/v 등 아무 키도 안 누르고 이 시간이 지나면 자동 종료

DEFAULT_VOTE_FRAMES = 5             # 기본 판정 모드: 최근 5프레임 다수결
VOTE_MODE_KEYS = {ord('1'): 1, ord('5'): 5}  # '1'키: 1프레임 단독 판정, '5'키: 5프레임 다수결
MAX_VOTE_FRAMES = max(VOTE_MODE_KEYS.values())

BENCH_GRID = 16     # 원 IOU 근사 계산에 쓰는 샘플 격자 크기 (클수록 정확하지만 느림 -> 벤치마크 취지에 부합)

WAIT_COLOR = (250, 206, 135)   # 연한 하늘색(대기 중 네모 테두리, BGR)
GAUGE_COLOR = (139, 0, 0)      # 진한 파랑(진행 게이지, BGR)
SHAKE_COLOR = (0, 140, 255)    # 흔들림 경고 색(주황)
STATE_COLOR = {
    'safe': (0, 200, 0),
    'warning': (0, 220, 255),
    'danger': (0, 0, 255),
}


def _iou(a, b):
    """a(ROI 사각형) 안에 b(탐지 박스)가 얼마나 들어와 있는지: 교집합 / b의 넓이.
    전통적인 IoU(교집합/합집합)를 쓰면 ROI가 박스보다 훨씬 클 때 박스가 ROI 안에
    완전히 들어가 있어도 값이 (박스넓이/ROI넓이)로 눌려버려 임계치를 못 넘는 문제가
    있었다. 코드/화면에서는 관례상 계속 'IOU'라고 부르지만 실제 계산은 포함 비율이다."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_b <= 0:
        return 0.0
    return min(inter / area_b, 1.0)


def _circle_iou_approx(cx, cy, radius, box, grid=BENCH_GRID):
    """원(cx,cy,radius) 안에 박스가 얼마나 들어와 있는지를 grid*grid 격자 샘플링으로
    근사 계산한다(_iou()와 같은 '교집합/박스넓이' 정의라야 계산 비용 비교가 공정하다).
    실제 판정에는 쓰지 않고, "원이었다면 계산량이 얼마나 더 드는지"를 사각형 버전(_iou)과
    같은 조건으로 시간 측정해 비교하기 위한 벤치마크 전용 함수다(점-포함 판정에 sqrt가
    반복적으로 필요한 원의 계산 비용을 재현)."""
    bx1, by1, bx2, by2 = box
    step_x, step_y = (bx2 - bx1) / grid, (by2 - by1) / grid
    if step_x <= 0 or step_y <= 0:
        return 0.0
    inter = box_count = 0
    r2 = radius * radius
    for i in range(grid):
        px = bx1 + (i + 0.5) * step_x
        for j in range(grid):
            py = by1 + (j + 0.5) * step_y
            box_count += 1
            if (px - cx) ** 2 + (py - cy) ** 2 <= r2:
                inter += 1
    return inter / box_count if box_count else 0.0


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
        self.cx, self.cy = frame_w // 2, frame_h // 2   # 항상 화면 정중앙에 고정 (이동 불가)
        self.max_size = min(frame_w, frame_h)
        self.size = self._load(frame_w, frame_h)
        self.base_size = self.size    # x/v 스텝의 기준점. 보정 모드를 껐다 켜도 유지된다
        self.size_step = 0            # -MAX_RESIZE_STEPS ~ +MAX_RESIZE_STEPS, c 토글에도 초기화 안 됨
        self.x1 = self.y1 = self.x2 = self.y2 = 0
        self._recompute_rect()
        self.calibrating = False
        self.admin_last_activity = 0.0   # 관리자 모드 마지막 입력 시각 (ADMIN_TIMEOUT_SECONDS 판단용)

        self.hold_start = None
        self.out_since = None   # 유지 중 임계치 아래로 떨어진 시작 시각(LEAVE_GRACE_SECONDS 판단용)
        self.recent_frames = deque(maxlen=MAX_VOTE_FRAMES)  # 항상 최근 5개까지 보관, 실제 사용 개수는 vote_frames
        self.vote_frames = DEFAULT_VOTE_FRAMES              # '1'/'5' 키로 전환하는 판정 모드
        self.mode_msg_until = 0.0
        self.mode_msg_text = ''
        self.last_iou = 0.0   # 매 프레임 계산된 최신 IOU(포함 비율). 화면에 상시 표시해 디버깅에 씀

        self.result_state = None
        self.result_until = 0.0
        self.shake_until = 0.0

        # ---- 원 vs 사각형 IOU 계산 비용 벤치마크(판정에는 영향 없음, 순수 참고용) ----
        self._bench_rect_time = 0.0
        self._bench_rect_count = 0
        self._bench_rect_iou_sum = 0.0
        self._bench_circle_time = 0.0
        self._bench_circle_count = 0
        self._bench_circle_iou_sum = 0.0
        self._bench_box_area_sum = 0.0
        self.last_benchmark_text = ''

    # ---- 위치/크기 (항상 정중앙 고정, 크기만 보정 가능) ----
    def rect(self):
        return (self.x1, self.y1, self.x2, self.y2)

    def _recompute_rect(self):
        half = self.size // 2
        self.x1, self.y1 = self.cx - half, self.cy - half
        self.x2, self.y2 = self.cx + half, self.cy + half

    def _load(self, w, h):
        default = int(min(w, h) * DEFAULT_SIZE_RATIO)
        if not os.path.exists(CONFIG_PATH):
            return default
        try:
            with open(CONFIG_PATH) as f:
                d = json.load(f)
            return int(d['size'])
        except Exception as e:
            print(f'roi_config.json을 읽지 못해 기본값을 사용합니다: {e}')
            return default

    def save(self):
        with open(CONFIG_PATH, 'w') as f:
            json.dump({'size': self.size}, f)
        print(f'ROI 저장됨: 크기 {self.size}px (정중앙 고정)')

    def handle_key(self, key):
        # '~': 관리자 모드 진입/저장 후 종료 (기준점/스텝은 안 건드림 -> 다시 들어가도 이어짐).
        #      진입 후 ADMIN_TIMEOUT_SECONDS 동안 x/v 입력이 없으면 update()에서 자동 종료됨.
        # 'x'/'v': 관리자 모드 중 확대/축소(원래 기본 크기 기준 최대 ±2칸, 토글해도 안 풀림).
        # '1'/'5': 판정 모드 전환.
        if key == ADMIN_KEY or key == ADMIN_KEY_ALT:
            self.calibrating = not self.calibrating
            if self.calibrating:
                self.admin_last_activity = time.time()
            else:
                self.save()
            return
        if key in VOTE_MODE_KEYS:
            self.vote_frames = VOTE_MODE_KEYS[key]
            self.mode_msg_text = f'판정 모드: 최근 {self.vote_frames}프레임'
            self.mode_msg_until = time.time() + MODE_MSG_SECONDS
            print(f'판정 모드 전환: vote_frames={self.vote_frames}')
            return
        if not self.calibrating:
            return
        if key == ord('x'):      # 확대: 최대 +MAX_RESIZE_STEPS칸
            self.size_step = min(self.size_step + 1, MAX_RESIZE_STEPS)
        elif key == ord('v'):    # 축소: 최대 -MAX_RESIZE_STEPS칸 (반대쪽 끝에서 오는 경우 최대 2*MAX_RESIZE_STEPS번)
            self.size_step = max(self.size_step - 1, -MAX_RESIZE_STEPS)
        else:
            return
        self.admin_last_activity = time.time()   # 입력이 있었으니 자동 종료 타이머 갱신
        new_size = self.base_size + self.size_step * RESIZE_STEP
        self.size = max(MIN_SIZE, min(new_size, self.max_size))
        self._recompute_rect()

    def iou_with(self, box):
        if box is None:
            return 0.0
        t0 = time.perf_counter()
        val = _iou(self.rect(), box)
        self._bench_rect_time += time.perf_counter() - t0
        self._bench_rect_count += 1
        self._bench_rect_iou_sum += val

        # 벤치마크 전용: "지금 이 순간"의 사각형(보정으로 x/v를 눌러 크기가 바뀌었어도 rect()가
        # 매번 최신값을 돌려주므로 항상 현재 크기 기준) 자리에 내접원이 있었다면 드는 계산 비용과
        # 그 원 기준 포함 비율을 같은 조건으로 함께 측정한다.
        rcx, rcy = (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0
        radius = (self.x2 - self.x1) / 2.0
        t1 = time.perf_counter()
        circle_val = _circle_iou_approx(rcx, rcy, radius, box)
        self._bench_circle_time += time.perf_counter() - t1
        self._bench_circle_count += 1
        self._bench_circle_iou_sum += circle_val

        bx1, by1, bx2, by2 = box
        self._bench_box_area_sum += max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        return val

    def _reset_benchmark(self):
        self._bench_rect_time = 0.0
        self._bench_rect_count = 0
        self._bench_rect_iou_sum = 0.0
        self._bench_circle_time = 0.0
        self._bench_circle_count = 0
        self._bench_circle_iou_sum = 0.0
        self._bench_box_area_sum = 0.0

    def _report_benchmark(self, elapsed):
        rect_n, circle_n = self._bench_rect_count, self._bench_circle_count
        if rect_n == 0 or circle_n == 0 or elapsed <= 0:
            return

        # 계산 시간(속도) 비교
        rect_ms = (self._bench_rect_time / rect_n) * 1000
        circle_ms = (self._bench_circle_time / circle_n) * 1000
        rect_fps = (1000 / rect_ms) if rect_ms > 0 else float('inf')
        circle_fps = (1000 / circle_ms) if circle_ms > 0 else float('inf')
        detect_fps = rect_n / elapsed  # 3초간 실제 탐지(=IOU 계산) 횟수 기준 평균 FPS
        speedup = (circle_ms / rect_ms) if rect_ms > 0 else float('inf')

        # 실제 넓이·IOU 값 (지금 크기의 네모, 그 안에 내접한 원, 3초간 평균 탐지 박스)
        cx, cy = (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0
        side = self.x2 - self.x1
        radius = side / 2.0
        square_area = side * side
        circle_area = math.pi * radius * radius   # 파이 * 반지름^2
        avg_box_area = self._bench_box_area_sum / rect_n
        avg_rect_iou = self._bench_rect_iou_sum / rect_n
        avg_circle_iou = self._bench_circle_iou_sum / circle_n

        text = (
            f'[IOU 벤치마크] {elapsed:.2f}초간 탐지 {rect_n}회 (평균 {detect_fps:.1f}FPS)\n'
            f'  네모: 중심({cx:.0f},{cy:.0f}), 한 변 {side}px, 넓이 {square_area:.0f}px^2\n'
            f'  원(같은 자리 내접원): 반지름 {radius:.0f}px, 넓이 {circle_area:.0f}px^2 (=pi*r^2, 네모 넓이의 {circle_area/square_area*100:.1f}%)\n'
            f'  평균 탐지 박스 넓이: {avg_box_area:.0f}px^2\n'
            f'  사각형 IOU(포함비율) 평균: {avg_rect_iou*100:.1f}% (raw={avg_rect_iou:.4f}) | '
            f'계산 {rect_ms:.4f}ms/회(환산 {rect_fps:.0f}FPS)\n'
            f'  원 IOU(근사, 포함비율) 평균: {avg_circle_iou*100:.1f}% (raw={avg_circle_iou:.4f}) | '
            f'계산 {circle_ms:.4f}ms/회(환산 {circle_fps:.0f}FPS)\n'
            f'  -> 계산 속도: 사각형이 원(근사)보다 약 {speedup:.1f}배 빠름 '
            f'(원은 격자 {BENCH_GRID}x{BENCH_GRID}={BENCH_GRID * BENCH_GRID}개 점을 sqrt 없이 거리 비교하는 '
            f'근사 알고리즘 기준 수치이며, 실제 원-사각형 수식 대비 절대치가 아니라 '
            f'"점-포함 판정을 반복해야 하는 원이 한 번에 계산되는 사각형보다 느리다"는 경향을 보여주기 위한 값)'
        )
        self.last_benchmark_text = text
        print(text)
        try:
            with open(BENCHMARK_LOG_PATH, 'a', encoding='utf-8') as f:
                f.write(time.strftime('[%Y-%m-%d %H:%M:%S] ') + text + '\n')
        except OSError as e:
            print('iou_benchmark.log 기록 실패:', e)

    # ---- 판정 상태 머신 ----
    def _reset(self):
        self.hold_start = None
        self.out_since = None
        self.recent_frames.clear()

    def update(self, iou, state, cid, score):
        """매 프레임 호출. iou는 이번 프레임 대표 탐지와 이 ROI 간의 IOU (없으면 0.0).
        반환값 True면 이번 프레임에 최종 판정을 실행해야 함(그 직후 final_vote()+show_result() 호출)."""
        now = time.time()

        if self.result_state is not None:
            if now < self.result_until:
                return False  # 아직 결과 유지 중 (last_iou는 트리거 시점 값으로 고정 -> 여기서 안 건드림)
            self.result_state = None
            self._reset()
            # 결과가 막 해제됐으므로 이번 프레임부터 바로 새로 판정을 시작할 수 있게 아래로 계속 진행

        self.last_iou = iou   # 실제 탐지가 반영되는 경우에만 화면 표시용 최신값 갱신

        if self.calibrating:
            if now - self.admin_last_activity >= ADMIN_TIMEOUT_SECONDS:
                # 관리자 모드 진입 후 한동안 입력이 없으면 자동 저장 후 종료
                self.calibrating = False
                self.save()
                self.mode_msg_text = f'관리자 모드 자동 종료 ({ADMIN_TIMEOUT_SECONDS:.0f}초 미입력)'
                self.mode_msg_until = now + MODE_MSG_SECONDS
                print(f'관리자 모드 자동 종료: {ADMIN_TIMEOUT_SECONDS:.0f}초간 입력 없음')
                # 계속 아래로 진행해서 이번 프레임부터 바로 탐지를 재개함
            else:
                self._reset()
                return False

        in_position = iou >= IOU_HOLD_TH

        if not in_position:
            if self.hold_start is None:
                # 애초에 시작도 안 한 상태 -> grace 없이 그냥 대기
                self.out_since = None
                return False
            # 유지 중에 잠깐 임계치 아래로 떨어진 경우: 카메라/박스 미세 흔들림으로 프레임 하나하나
            # 마다 리셋되는 걸 막기 위해 LEAVE_GRACE_SECONDS 동안은 진행(hold_start)을 그대로 둔다
            if self.out_since is None:
                self.out_since = now
            if now - self.out_since < LEAVE_GRACE_SECONDS:
                return False
            # grace 시간을 넘겨서도 계속 벗어나 있으면 그제서야 진짜 이탈/흔들림으로 보고 리셋
            self._reset()
            self.shake_until = now + SHAKE_WARNING_SECONDS
            return False

        self.out_since = None   # 다시 임계치 이상으로 돌아왔으면 grace 타이머 해제

        if self.hold_start is None:
            self.hold_start = now
            self._reset_benchmark()   # 이번 3초 유지 구간에 대한 IOU 계산 비용을 새로 측정 시작

        self.recent_frames.append((state, cid, score))

        elapsed = now - self.hold_start
        triggered = elapsed >= HOLD_SECONDS
        if triggered:
            self._report_benchmark(elapsed)
        return triggered

    def final_vote(self):
        """최근 vote_frames('1' 또는 '5' 키로 전환) 프레임의 다수결로 최종 (state, cid, score)를 정한다.
        vote_frames=1이면 마지막 프레임 단독 판정, 5면 상태를 먼저 다수결로 정하고
        그 안에서 가장 많이 나온 클래스를 고르는 방식으로 막판 오탐을 방지한다."""
        frames = list(self.recent_frames)[-self.vote_frames:]
        if not frames:
            return None, None, None
        state_votes = {}
        for state, cid, score in frames:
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
        return WAIT_COLOR

    def _draw_gauge(self, frame):
        # 예측 클래스와 무관하게 진한 파랑 한 가지 색으로, 사각형 둘레를 시계방향으로 3초에 걸쳐 채움
        if self.hold_start is None:
            return
        elapsed = time.time() - self.hold_start
        frac_now = min(elapsed / HOLD_SECONDS, 1.0)
        _draw_arc(frame, self.rect(), 0.0, frac_now, GAUGE_COLOR, thickness=6)

    def draw(self, frame):
        # 항상 얇은 테두리(연한 하늘색, 판정 후엔 결과색)를 먼저 그리고, 그 위에 진행 게이지를 겹쳐 그린다
        cv2.rectangle(frame, (self.x1, self.y1), (self.x2, self.y2), self.color(), 2, lineType=cv2.LINE_AA)
        if self.result_state is None:
            self._draw_gauge(frame)

        # 네모(연한 하늘색) 좌상단 바로 위에 IOU(포함 비율)를 항상 표시
        # -> 게이지가 왜 안 차는지 화면만 보고 바로 확인 가능. 네모 위치는 self.x1/y1이므로
        #    x/v로 확대·축소해도 텍스트가 그 자리를 따라 자동으로 움직인다.
        # 판정 결과 표시 중(2초)에는 last_iou가 트리거 시점 값으로 고정되어, 탐지를 쉬는 동안에도
        # 0%로 보이지 않고 "그때 얼마였는지"를 계속 보여준다.
        iou_text = f'IOU: {round(self.last_iou * 100)}%'
        (_, iou_th), _ = cv2.getTextSize(iou_text, cv2.FONT_HERSHEY_PLAIN, 1, 1)
        iou_tx = max(2, self.x1)
        iou_ty = max(iou_th + 2, self.y1 - 6)   # 화면 위로 넘어가지 않게 clamp
        cv2.putText(frame, iou_text, (iou_tx, iou_ty), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 0), 3)
        cv2.putText(frame, iou_text, (iou_tx, iou_ty), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 1)

        cx = (self.x1 + self.x2) // 2
        ty = self.y2 + 25
        now = time.time()

        if now < self.mode_msg_until:
            if not korean_text.draw(frame, self.mode_msg_text, cx, ty, size=20, color=(255, 220, 0), center_x=True):
                text = f'Mode: last {self.vote_frames} frame(s)'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.1, 2)
                cv2.putText(frame, text, (cx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.1, (255, 220, 0), 2)
        elif self.calibrating:
            remaining = max(0.0, ADMIN_TIMEOUT_SECONDS - (now - self.admin_last_activity))
            hint = (f'ADMIN MODE: x zoom-in / v zoom-out ({self.size}px, step {self.size_step:+d}/'
                    f'{MAX_RESIZE_STEPS}), ~/` save&exit, auto-exit in {remaining:.0f}s')
            cv2.putText(frame, hint, (10, self.frame_h - 10), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
        elif now < self.shake_until:
            if not korean_text.draw(frame, '움직이지 마세요! 다시 측정합니다', cx, ty, size=20, color=SHAKE_COLOR, center_x=True):
                text = 'Please hold still! Restarting...'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.1, 2)
                cv2.putText(frame, text, (cx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.1, SHAKE_COLOR, 2)
        elif self.result_state is None and self.hold_start is None:
            if not korean_text.draw(frame, '네모 안에 위치해주세요', cx, ty, size=22, color=WAIT_COLOR, center_x=True):
                text = 'Please stand in the box'
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.2, 2)
                cv2.putText(frame, text, (cx - tw // 2, ty + 15), cv2.FONT_HERSHEY_PLAIN, 1.2, WAIT_COLOR, 2)

        if not self.calibrating:
            hint = "[~/`] admin mode  [1]/[5] vote mode"
            (hw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_PLAIN, 1, 1)
            cv2.putText(frame, hint, (self.frame_w - hw - 10, self.frame_h - 10),
                        cv2.FONT_HERSHEY_PLAIN, 1, (150, 150, 150), 1)

        # 좌측 하단: 현재 판정 모드(1프레임 단독 / 5프레임 다수결) 상시 표시
        mode_label = f'MODE: {self.vote_frames}FRAME {"VOTE" if self.vote_frames > 1 else "SINGLE"}'
        cv2.putText(frame, mode_label, (10, self.frame_h - 45), cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 0), 3)
        cv2.putText(frame, mode_label, (10, self.frame_h - 45), cv2.FONT_HERSHEY_PLAIN, 1, (255, 220, 0), 1)
