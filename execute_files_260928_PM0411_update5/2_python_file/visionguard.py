# 모듈 로딩
import ai_edge_litert.interpreter as tflite
import numpy as np
import time
import cv2

from gpio_controller import AlertController
from helmet_logic import CLASS_NAMES, CLASS_TO_STATE
from model_benchmark import ModelBenchmark
from roi_gate import RoiGate
import violation_log
from system_health import SystemHealth
import korean_text

# LiteRT 모델 선택
#modelPath = "best.tflite"
#modelPath = "best_int8.tflite"
modelPath = "best_w8a32.tflite"
print('model path:', modelPath)

# LiteRT 모델 로딩
interpreter = tflite.Interpreter(model_path = modelPath) # 모델 로딩
interpreter.allocate_tensors() # tensor 할당

# 모델 정보 얻기
input_details = interpreter.get_input_details()  # input tensor 정보 얻기
output_details = interpreter.get_output_details() # output tensor 정보 얻기
print(input_details)
print(output_details)
input_index = input_details[0]['index']
output_index = output_details[0]['index']
input_dtype = input_details[0]['dtype']
output_dtype = output_details[0]['dtype']
height = input_details[0]['shape'][2]
width = input_details[0]['shape'][3]
print('model input shape:', (height, width))

# 모델 출력은 (1, 4+클래스 수, 2100). 모델의 클래스 수와 CLASS_NAMES 개수가 다르면 라벨이 어긋나므로 바로 중단
num_classes = output_details[0]['shape'][1] - 4
if num_classes != len(CLASS_NAMES):
    raise SystemExit(f'모델의 클래스 수({num_classes})와 helmet_logic.py의 CLASS_NAMES({len(CLASS_NAMES)}개)가 다릅니다.')

# 모델별 평균 추론 속도/평균 신뢰도 측정 (기본은 꺼짐, 'g' 키로 토글)
benchmark = ModelBenchmark(modelPath, CLASS_NAMES)

# 상태별 박스/글자 색상 (OpenCV는 BGR 순서)
STATE_COLOR = {
    'safe': (0, 200, 0),       # 초록
    'warning': (0, 220, 255),  # 노랑
    'danger': (0, 0, 255),     # 빨강
}
STATE_TEXT = {
    'safe': 'HELMET OK',
    'warning': 'LOOSE HELMET',
    'danger': 'NO HELMET!',
}

# 위반/주의 상태일 때 화면에 추가로 띄우는 한글 안내 문구 (korean_text로 렌더링, 폰트 없으면 영어로 대체)
STATE_DETAIL_KO = {
    'warning': '헬멧이 비스듬합니다! 바로 착용해주세요!',
    'danger': '위반 감지됨! 헬멧을 똑바로 착용하세요!',
}
STATE_DETAIL_EN = {
    'warning': 'Please wear your helmet properly!',
    'danger': 'Violation detected! Please wear a helmet!',
}

# 모델 입력 크기
IMG_SIZE = 320

# Threshold 설정
CONF_TH = 0.65  # no_helmet을 helmet_loose/cap 등으로 오탐지하는 경우가 늘어서 0.4->0.65로 엄격하게 조정
IOU_TH  = 0.45

# ---- 엄격한 규칙: 클래스가 달라도 같은 물체를 가리키는 중복 박스는 신뢰도 높은 것만 남김 ----
#      (예: 같은 머리에 no_helmet과 cap이 동시에 높은 confidence로 잡히는 경우 대비.
#       cv2.dnn.NMSBoxesBatched는 클래스별로만 억제하므로 클래스가 다르면 안 걸러짐)
AGNOSTIC_IOU_TH = 0.5

# 카메라 캡처 해상도
FRAME_W = 320
FRAME_H = 240

def letterbox(img, new_shape=(320,320), color=(114,114,114)):
    h, w = img.shape[:2]
    nh, nw = new_shape
    r = min(nw / w, nh / h)

    new_w, new_h = int(w * r), int(h * r)
    resized = cv2.resize(img, (new_w, new_h))

    pad_w = nw - new_w
    pad_h = nh - new_h
    pad_x = pad_w // 2
    pad_y = pad_h // 2

    padded = cv2.copyMakeBorder(
        resized,
        pad_y, pad_y,
        pad_x, pad_x,
        cv2.BORDER_CONSTANT,
        value=color
    )

    return padded, r, pad_x, pad_y

def _iou_xyxy(a, b):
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

def processImage(frame, roi_rect=None):
    # 탐지 결과를 화면에 그리고, ROI 판정에 쓸 [(class_id, score, x1, y1, x2, y2), ...]를 돌려준다
    # roi_rect가 주어지면 네모(ROI)와 전혀 겹치지 않는 박스는 애초에 화면에 그리지도, 판정에 쓰지도 않는다
    # (카메라 각도/사람 위치가 고정된 환경이므로 네모 밖은 관심 대상이 아님)

    # BGR을 RGB로 변경
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # letterbox 적용
    img_lb, r, pad_x, pad_y = letterbox(img_rgb, (IMG_SIZE, IMG_SIZE))

    # 0 ~ 1 사이 값으로 변경
    img = img_lb.astype(np.float32) / 255.0

    # 모델의 입력 형태로 수정: (1,3,320,320)
    #   최상위 차원 증가: (320,320,3) -> (1,320,320,3)
    img = np.expand_dims(img, axis=0)
    #   축 위치 변경: (1,320,320,3) -> (1,3,320,320)
    img = np.transpose(img, (0, 3, 1, 2))

    # 모델에 입력하여 결과 얻기
    #   input tensor 설정
    interpreter.set_tensor(input_index, img)
    #   모델 실행 (모델 벤치마크가 켜져 있을 때만 순수 추론 시간을 잼)
    t0 = time.perf_counter()
    interpreter.invoke()
    benchmark.record_inference((time.perf_counter() - t0) * 1000)
    #   output tensor 얻기: (1,8,2100) -> (8,2100) -> (2100,8)
    raw = interpreter.get_tensor(output_index)[0].transpose()

    # raw에서 각 Object 별로 confidence score의 최대값과 해당 클래스의 id를 추출
    class_scores = raw[:, 4:]                      # confidence score: (2100, 클래스 수)
    confidences = np.max(class_scores, axis=1)     # confidence score의 최대값: (2100,)
    class_ids = np.argmax(class_scores, axis=1)    # 해당 클래스의 id: (2100,)

    # confidence score가 설정한 임계값(CONF_TH)보다 높은 Object만 필터링
    keep_mask = confidences > CONF_TH
    filtered_raw = raw[keep_mask] # (N,8)
    scores = confidences[keep_mask] # (N,)
    classes = class_ids[keep_mask]  # (N,)

    # 중심점 좌표 [cx, cy, w, h]를 추출하고 좌상단 좌표 [x, y, w, h]로 변환
    cx, cy, w, h = filtered_raw[:, 0], filtered_raw[:, 1], filtered_raw[:, 2], filtered_raw[:, 3]
    x = cx - (w / 2)
    y = cy - (h / 2)
    boxes = np.stack([x, y, w, h], axis=-1) # (N,4)

    # Batched NMS 처리 (같은 클래스끼리의 중복만 걸러짐)
    keep = cv2.dnn.NMSBoxesBatched(
            boxes,
            scores,
            classes,
            score_threshold=CONF_TH,
            nms_threshold=IOU_TH
    )

    # 최종 BB만 남기고 프레임 픽셀 좌표로 먼저 변환
    draw_boxes = [(boxes[i], scores[i], classes[i]) for i in keep]
    boxes_px = []
    for (x,y,w,h), sc, cid in draw_boxes:
        x *= IMG_SIZE; y *= IMG_SIZE
        w *= IMG_SIZE; h *= IMG_SIZE

        x1 = int(np.clip((x - pad_x) / r, 0, frame.shape[1]))
        y1 = int(np.clip((y - pad_y) / r, 0, frame.shape[0]))
        x2 = int(np.clip((x + w - pad_x) / r, 0, frame.shape[1]))
        y2 = int(np.clip((y + h - pad_y) / r, 0, frame.shape[0]))
        boxes_px.append((x1, y1, x2, y2, float(sc), int(cid)))

    # ---- 엄격한 규칙: 클래스 무관하게 많이 겹치는 박스는 신뢰도 높은 것만 남김 ----
    boxes_px.sort(key=lambda b: b[4], reverse=True)
    kept = []
    for b in boxes_px:
        if all(_iou_xyxy(b[:4], k[:4]) < AGNOSTIC_IOU_TH for k in kept):
            kept.append(b)

    # ---- 네모(ROI) 안에서만 탐지: ROI와 전혀 안 겹치는 박스는 여기서 버림 ----
    if roi_rect is not None:
        kept = [b for b in kept if _iou_xyxy(b[:4], roi_rect) > 0]

    detections = []
    for x1, y1, x2, y2, sc, cid in kept:
        # BB 표시: 클래스가 속한 상태(초록/노랑/빨강) 색상 사용
        name = CLASS_NAMES[cid]
        color = STATE_COLOR[CLASS_TO_STATE[name]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 판정 결과 표시
        cv2.putText(frame, f'{name} {int(sc*100)}%', (x1,y1-7), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)

        detections.append((cid, sc, x1, y1, x2, y2))

    return detections

def drawResultBanner(frame, state, x, y):
    # ROI 네모 바로 아래에 판정 결과 문구 표시 (글자 테두리를 먼저 그려 밝은 배경에서도 잘 보이게)
    text = STATE_TEXT[state]
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1.5, 2)
    tx = x - tw // 2
    cv2.putText(frame, text, (tx, y), cv2.FONT_HERSHEY_PLAIN, 1.5, (0,0,0), 4)
    cv2.putText(frame, text, (tx, y), cv2.FONT_HERSHEY_PLAIN, 1.5, STATE_COLOR[state], 2)

    # 주의/위반 상태는 한 줄 더: 구체적인 조치 안내를 한글로 표시 (폰트 없으면 영어로 대체)
    detail_ko = STATE_DETAIL_KO.get(state)
    if detail_ko:
        dy = y + 24
        if not korean_text.draw(frame, detail_ko, x, dy, size=20, color=STATE_COLOR[state], center_x=True):
            detail_en = STATE_DETAIL_EN[state]
            (dw, _), _ = cv2.getTextSize(detail_en, cv2.FONT_HERSHEY_PLAIN, 1, 2)
            dtx = x - dw // 2
            cv2.putText(frame, detail_en, (dtx, dy + 15), cv2.FONT_HERSHEY_PLAIN, 1, (0,0,0), 3)
            cv2.putText(frame, detail_en, (dtx, dy + 15), cv2.FONT_HERSHEY_PLAIN, 1, STATE_COLOR[state], 1)

def drawFps(frame, fps):
    # 좌측 상단에 작게 표시
    fpsText = f'FPS: {fps:.1f}'
    cv2.putText(frame, fpsText, (10, 15), cv2.FONT_HERSHEY_PLAIN, 1, (0,0,0), 2)
    cv2.putText(frame, fpsText, (10, 15), cv2.FONT_HERSHEY_PLAIN, 1, (0,255,255), 1)

def drawTimestamp(frame):
    # 우측 상단에 CCTV처럼 현재 시각 표시
    text = time.strftime('%Y-%m-%d %H:%M:%S')
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1, 1)
    x = frame.shape[1] - w - 10
    cv2.putText(frame, text, (x, h + 10), cv2.FONT_HERSHEY_PLAIN, 1, (0,0,0), 2)
    cv2.putText(frame, text, (x, h + 10), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1)

# 카메라 설정
cap = cv2.VideoCapture(0) # 0번 카메라 열기
cap.set(cv2.CAP_PROP_FRAME_WIDTH,FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,FRAME_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))

# 카메라가 요청한 해상도를 그대로 지원하지 않는 기종도 있어, cap.set() 이후 실제로
# 협상된 해상도를 다시 읽어와 사용한다. 여기서 FRAME_W/FRAME_H(요청값)를 그대로 썼더니
# 실제 프레임 크기와 어긋나 네모(ROI)가 화면 정중앙이 아닌 곳에 그려지는 버그가 있었음.
actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or FRAME_W
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or FRAME_H
print(f'카메라 실제 해상도: {actual_w}x{actual_h} (요청값: {FRAME_W}x{FRAME_H})')

# 윈도우 설정
cv2.namedWindow('cam', cv2.WINDOW_NORMAL)
cv2.resizeWindow('cam', actual_w+40, actual_h+60)

# LED 제어 준비: 상태 이름 -> LED 동작
alert = AlertController()
setLed = {
    'safe': alert.safe,
    'warning': alert.warning,
    'danger': alert.danger,
    'idle': alert.idle,
}

# 중앙 ROI 네모 + 시스템 헬스 인디케이터 준비
# 네모는 항상 화면 정중앙에 고정(카메라 각도/사람 위치가 고정된 환경). 관리자 모드('~')에서
# x(확대)/v(축소) 키로 크기만 조절한다 (이동은 없음, 10초간 미입력 시 자동 종료)
# 반드시 실제 카메라 해상도(actual_w/actual_h)로 만들어야 정중앙에 그려진다
roi = RoiGate(actual_w, actual_h)
health = SystemHealth()

startTime = time.time()
frame = None
fps = 0.0
try:
    while(cap.isOpened()):
        ret, new_frame = cap.read() # 사진 찍기 -> (240,320,3)

        if ret:
            frame = new_frame
            health.report_frame_ok()

            if roi.result_state is None and not roi.calibrating:
                # 이미지 처리: 박스를 그리며 ROI 판정에 쓸 탐지 목록을 얻음 (네모 밖 탐지는 버려짐)
                detections = processImage(frame, roi.rect())

                # ROI와 IOU가 가장 큰 탐지를 이번 프레임의 대표로 사용 (점 포함이 아니라 겹침 면적 기준)
                best_iou, best_state, best_cid, best_score, best_box = 0.0, None, None, None, None
                for cid, sc, x1, y1, x2, y2 in detections:
                    box = (x1, y1, x2, y2)
                    iou = roi.iou_with(box)
                    if iou > best_iou:
                        best_iou = iou
                        best_state = CLASS_TO_STATE[CLASS_NAMES[cid]]
                        best_cid, best_score, best_box = cid, sc, box

                # ---- 3초 유지 판정: ROI와 IOU_HOLD_TH 이상 겹친 상태가 3초 이상 계속돼야 트리거됨 ----
                #      (겹침이 임계치 아래로 떨어지면 흔들림/이탈로 간주해 게이지가 0으로 리셋됨)
                #      여러 프레임을 모아 평균/다수결 내지 않고, 3초가 되는 바로 그 순간의
                #      1프레임 탐지 결과(best_state/best_cid/best_score)를 그대로 최종 판정으로 쓴다.
                triggered = roi.update(best_iou, best_state, best_cid, best_score)
                # 모델 벤치마크: roi.update() '직후'에 불러야 이번 프레임의 hold_start 상태가
                # 정확함(막 시작된 첫 프레임도 놓치지 않고, 트리거된 마지막 프레임도 포함됨)
                benchmark.note_frame(roi.hold_start is not None, best_cid, best_score)
                if triggered:
                    roi.show_result(best_state)
                    benchmark.finalize_cycle(best_cid)  # 이번 3초 사이클을 best_cid의 측정값으로 확정

                    # 판정이 날 때마다(위반이든 아니든) 그 순간의 카메라 프레임을 snapshot/ 폴더에
                    # 사진으로 남김 — run_N(이번 실행 횟수)/위반 또는 정상 폴더로 자동 분류됨
                    # (frame은 이 시점에 processImage가 그린 탐지 박스까지 포함된 상태)
                    violation_log.save_snapshot(frame, best_state, CLASS_NAMES[best_cid], best_score)

                    # 판정 결과 + IOU 벤치마크를 한 번에 번호 매겨 출력
                    extra_lines = []
                    if roi.last_benchmark_text:
                        extra_lines.append(roi.last_benchmark_text)
                    violation_log.log_combined(best_state, CLASS_NAMES[best_cid], best_score, extra_lines)
            else:
                # ---- 판정 결과를 보여주는 동안(RESULT_HOLD_SECONDS) 또는 관리자 모드 중에는 ----
                #      연산량 절감을 위해 YOLO 추론 자체를 건너뛴다. 네모 안에 계속 있어도 다음
                #      판정은 결과/관리자 모드가 끝난 뒤부터 새로 시작된다. roi.update()는 계속
                #      불러서 결과 만료·관리자 모드 자동 종료(10초 미입력)만 감지시킨다.
                roi.update(0.0, None, None, None)
        else:
            # 카메라 프레임 읽기 실패: 무인 운영 중 죽지 않도록 마지막 프레임으로 계속 화면을 유지
            health.report_frame_fail()
            if frame is None:
                frame = np.zeros((actual_h, actual_w, 3), dtype=np.uint8)
            else:
                frame = frame.copy()

        # LED는 ROI 판정 결과에 맞춰 켜지고, 결과 유지시간이 끝나면 자동으로 idle로 돌아감
        setLed[roi.result_state or 'idle']()

        roi.draw(frame)
        if roi.result_state is not None:
            drawResultBanner(frame, roi.result_state, (roi.x1 + roi.x2) // 2, roi.y2 + 25)

        # FPS: 좌측 상단에 작게
        # (관리자 모드·결과 표시 중처럼 추론을 건너뛰는 구간은 한 프레임이 매우 빨리 끝나서
        # time.time()의 해상도보다 짧은 간격이 나올 수 있음 -> 그대로 나누면 0으로 나누기 오류
        # 발생 가능. 최소 간격을 둬서 그 경우엔 이전 FPS 표시를 그대로 유지한다.)
        curTime = time.time()
        elapsed = curTime - startTime
        if elapsed > 0:
            fps = 1 / elapsed
        startTime = curTime
        drawFps(frame, fps)

        # 현재 시각: 우측 상단에 CCTV 스타일로
        drawTimestamp(frame)

        # 시스템 헬스: 좌측 하단 (주기적으로 heartbeat.txt 갱신)
        health.heartbeat()
        health.draw(frame)

        # 이미지 출력
        cv2.imshow('cam',frame)

        # 10ms 동안 키 입력 대기
        key = cv2.waitKey(10)
        # 일부 환경(X11 포워딩 등)에서 cv2.waitKey()가 8비트를 넘는 값을 돌려줘서 ord(...)와
        # 안 맞는 경우가 있어(예: '~'가 아예 안 눌리는 것처럼 보임) 항상 하위 8비트로 정규화한다
        if key != -1:
            key &= 0xFF
        roi.handle_key(key)  # '~'(또는 '`'): 관리자 모드 진입/저장(10초 미입력 시 자동 종료, 그 동안 탐지 중단). 'x'/'v': 확대/축소(각 최대 2칸)
        if key == ord('g'): benchmark.toggle()  # 모델 평균 추론속도/신뢰도 측정 on/off (기본 꺼짐)
        if  key == ord('q'): break
finally:
    benchmark.save_summary()  # 4개 클래스를 다 못 채웠으면 파일 없이 진행상황만 콘솔에 출력
    cap.release() # 카메라 닫기
    cv2.destroyAllWindows() # 모든 창 닫기
    alert.close() # LED 모두 끄고 GPIO 해제
