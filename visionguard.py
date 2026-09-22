# 모듈 로딩
import ai_edge_litert.interpreter as tflite
import numpy as np
import time
import cv2

from gpio_controller import AlertController
from helmet_logic import CLASS_NAMES, CLASS_TO_STATE, pick_state
from roi_gate import RoiGate
import violation_log
from system_health import SystemHealth
import korean_text

# LiteRT 모델 선택
#modelPath = "best.tflite"
modelPath = "best_int8.tflite"
#modelPath = "best_w8a32.tflite"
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
CONF_TH = 0.4
IOU_TH  = 0.45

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

def processImage(frame):
    # 탐지 결과를 화면에 그리고, ROI 판정에 쓸 [(class_id, score, center_x, center_y), ...]를 돌려준다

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
    #   모델 실행
    interpreter.invoke()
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

    # Batched NMS 처리
    keep = cv2.dnn.NMSBoxesBatched(
            boxes,
            scores,
            classes,
            score_threshold=CONF_TH,
            nms_threshold=IOU_TH
    )

    # 최종 BB만 그리기
    draw_boxes = [(boxes[i], scores[i], classes[i]) for i in keep]

    detections = []
    for (x,y,w,h), sc, cid in draw_boxes:
        x *= IMG_SIZE; y *= IMG_SIZE
        w *= IMG_SIZE; h *= IMG_SIZE

        x1 = (x - pad_x) / r
        y1 = (y - pad_y) / r
        x2 = (x + w - pad_x) / r
        y2 = (y + h - pad_y) / r

        x1 = int(np.clip(x1,0,frame.shape[1]))
        y1 = int(np.clip(y1,0,frame.shape[0]))
        x2 = int(np.clip(x2,0,frame.shape[1]))
        y2 = int(np.clip(y2,0,frame.shape[0]))

        # BB 표시: 클래스가 속한 상태(초록/노랑/빨강) 색상 사용
        name = CLASS_NAMES[cid]
        color = STATE_COLOR[CLASS_TO_STATE[name]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 판정 결과 표시
        cv2.putText(frame, f'{name} {int(sc*100)}%', (x1,y1-7), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)

        box_cx = (x1 + x2) / 2.0
        box_cy = (y1 + y2) / 2.0
        detections.append((int(cid), float(sc), box_cx, box_cy))

    return detections

def drawResultBanner(frame, state, x, y):
    # ROI 원 바로 아래에 판정 결과 문구 표시 (글자 테두리를 먼저 그려 밝은 배경에서도 잘 보이게)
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

# 윈도우 설정
cv2.namedWindow('cam', cv2.WINDOW_NORMAL)
cv2.resizeWindow('cam', FRAME_W+40, FRAME_H+60)

# LED 제어 준비: 상태 이름 -> LED 동작
alert = AlertController()
setLed = {
    'safe': alert.safe,
    'warning': alert.warning,
    'danger': alert.danger,
    'idle': alert.idle,
}

# 중앙 ROI 원 + 시스템 헬스 인디케이터 준비
roi = RoiGate(FRAME_W, FRAME_H)
health = SystemHealth()

startTime = time.time()
frame = None
try:
    while(cap.isOpened()):
        ret, new_frame = cap.read() # 사진 찍기 -> (240,320,3)

        if ret:
            frame = new_frame
            health.report_frame_ok()

            # 이미지 처리: 박스를 그리며 ROI 판정에 쓸 탐지 목록을 얻음
            detections = processImage(frame)

            # ROI 원 안에 있는 탐지들 중 신뢰도가 가장 높은 것을 이번 프레임의 대표로 사용
            in_circle = [(cid, sc) for cid, sc, cx, cy in detections if roi.contains((cx, cy))]
            best_center = None
            if in_circle:
                best_idx = max(range(len(detections)),
                                key=lambda i: detections[i][1] if roi.contains(detections[i][2:4]) else -1)
                best_center = detections[best_idx][2:4]

            # ---- 3초 유지 판정: 원 안에 HOLD_SECONDS 이상 계속 있어야 트리거됨 ----
            if roi.update(best_center):
                state, cid, score = pick_state(in_circle)
                roi.show_result(state)
                violation_log.log_result(state, CLASS_NAMES[cid], score)
        else:
            # 카메라 프레임 읽기 실패: 무인 운영 중 죽지 않도록 마지막 프레임으로 계속 화면을 유지
            health.report_frame_fail()
            if frame is None:
                frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            else:
                frame = frame.copy()

        # LED는 ROI 판정 결과에 맞춰 켜지고, 결과 유지시간이 끝나면 자동으로 idle로 돌아감
        setLed[roi.result_state or 'idle']()

        roi.draw(frame)
        if roi.result_state is not None:
            drawResultBanner(frame, roi.result_state, roi.cx, roi.cy + roi.r + 25)

        # FPS: 좌측 상단에 작게
        curTime = time.time()
        fps = 1/(curTime - startTime)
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
        roi.handle_key(key)  # 'c'로 보정 모드 진입, WASD/+- 로 원 위치·크기 조정
        if  key == ord('q'): break
finally:
    cap.release() # 카메라 닫기
    cv2.destroyAllWindows() # 모든 창 닫기
    alert.close() # LED 모두 끄고 GPIO 해제
