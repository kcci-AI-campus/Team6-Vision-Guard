"""판정 결과를 콘솔과 파일(violations.log)에 기록하고, 위반(danger) 순간에는
카메라 프레임에 시각+문구를 합성한 스냅샷 이미지도 snapshot/ 폴더에 남긴다.
텍스트 로그(cv2 없이 순수 print/파일쓰기라 한글 문제없이 출력됨)와 스냅샷 이미지는
서로 보완 관계다: 로그는 검색·집계에, 스냅샷은 "그 순간 실제로 어땠는지" 증거에 쓴다."""
import os
import time

import cv2

import korean_text

LOG_PATH = 'violations.log'
SNAPSHOT_DIR = 'snapshot'   # 프로젝트 폴더(visionguard) 아래 snapshot/ 에 저장됨


def _append(line):
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError as e:
        print('로그 파일 기록 실패:', e)


def save_snapshot(frame, now=None):
    """위반(danger) 판정 순간의 카메라 프레임 하단에 반투명 띠를 깔고 그 위에
    시각과 "안전 보호 위반 감지됨" 문구를 합성해 snapshot/ 폴더에 이미지로 저장한다.
    (클래스명·confidence 같은 세부값은 이미지엔 안 넣고 violations.log 쪽에만 남긴다 —
    스냅샷은 한눈에 보는 사진 증거, 로그는 상세 기록으로 역할을 나눈 것)
    실패해도(폴더 생성/저장 오류) 예외를 던지지 않고 None을 반환해 메인 루프를 막지 않는다."""
    if frame is None:
        return None
    if now is None:
        now = time.strftime('%Y-%m-%d %H:%M:%S')

    try:
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    except OSError as e:
        print('snapshot 폴더 생성 실패:', e)
        return None

    img = frame.copy()
    h, w = img.shape[:2]

    # 하단에 반투명 검정 띠를 깔아 밝은 배경에서도 글자가 잘 보이게 함
    band_h = min(48, h)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - band_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    if not korean_text.draw(img, '안전 보호 위반 감지됨', 8, h - band_h + 4, size=18, color=(0, 0, 255)):
        cv2.putText(img, 'Safety violation detected', (8, h - band_h + 20),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 255), 2)
    cv2.putText(img, now, (8, h - 6), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    filename = now.replace(' ', '_').replace(':', '-') + '.jpg'
    path = os.path.join(SNAPSHOT_DIR, filename)
    try:
        cv2.imwrite(path, img)
    except Exception as e:
        print('snapshot 저장 실패:', e)
        return None
    print(f'스냅샷 저장됨: {path}')
    return path


def _result_text(state, class_name, score):
    detail = f'({class_name} {int(score * 100)}%)'
    if state == 'danger':
        return f'안전 보호 위반 감지됨 {detail}'
    elif state == 'warning':
        return f'착용 상태 주의 {detail}'
    else:
        return f'정상 통과 {detail}'


def log_result(state, class_name, score):
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    line = _result_text(state, class_name, score)
    print(f'[{now}] {line}')
    if state == 'danger':
        _append(f'[{now}] {line}')  # 위반은 감사 기록을 위해 파일에도 남김


def log_combined(state, class_name, score, extra_console_lines=None):
    """판정 결과 한 줄과, 그 판정에 딸린 부가 정보(IOU 벤치마크 등)를 한 타임스탬프
    아래 번호를 매겨 콘솔에 함께 출력한다. 예:

    [2026-09-23 12:25:47]
    1: 정상 통과 (helmet 94%)
    2: [IOU 벤치마크] ...

    violations.log 감사 기록은 기존처럼 위반(danger)일 때만, 부가 정보 없이 한 줄로 남긴다
    (부가 정보는 콘솔 확인용이며, IOU 벤치마크는 iou_benchmark.log에 이미 따로 남는다)."""
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    result_line = _result_text(state, class_name, score)
    lines = [result_line] + [line for line in (extra_console_lines or []) if line]

    print(f'[{now}] ')
    for i, line in enumerate(lines, 1):
        print(f'{i}: {line}')

    if state == 'danger':
        _append(f'[{now}] {result_line}')
