"""판정 결과를 콘솔과 파일(violations.log)에 기록하고, 판정이 날 때마다
카메라 프레임에 시각+문구를 합성한 스냅샷 이미지도 snapshot/ 폴더에 남긴다.
텍스트 로그(cv2 없이 순수 print/파일쓰기라 한글 문제없이 출력됨)와 스냅샷 이미지는
서로 보완 관계다: 로그는 검색·집계에, 스냅샷은 "그 순간 실제로 어땠는지" 증거에 쓴다.

스냅샷은 다음 구조로 정리된다:
    snapshot/
      run_260923_0001/    <- 날짜(YYMMDD) + 실행 횟수(1번째 실행, 4자리 0채움)
        violated/          <- danger로 판정된 경우
        normal/            <- safe/warning으로 판정된 경우(위반 아님)
      run_260923_0002/    <- 다음 번 실행(같은 날 두 번째)
        violated/
        normal/
실행 횟수는 RUN_COUNTER_PATH 파일에 정수로 저장해두고, 이 모듈을 import할 때마다
1씩 늘려서 이번 실행의 번호(RUN_NUMBER)로 쓴다. 폴더명의 날짜는 그 실행이 시작된
날짜 기준이라, 다음날 실행하면 번호는 이어지되 날짜 부분만 바뀐다."""
import os
import time

import cv2

import korean_text

LOG_PATH = 'violations.log'
SNAPSHOT_DIR = 'snapshot'                     # 프로젝트 폴더(visionguard) 아래 snapshot/ 에 저장됨
RUN_COUNTER_PATH = 'snapshot_run_count.txt'   # "몇 번째 실행인지"를 기억해두는 카운터 파일

# 스냅샷 캡션 색상(BGR) — roi_gate.STATE_COLOR와 동일하게 맞춤
_CAPTION_COLOR = {
    'safe': (0, 200, 0),
    'warning': (0, 220, 255),
    'danger': (0, 0, 255),
}


def _next_run_number():
    """RUN_COUNTER_PATH를 읽어 1 증가시키고 다시 저장한 뒤, 이번 실행 번호를 돌려준다.
    파일이 없거나 내용이 이상하면 1번째 실행으로 간주한다(프로그램이 죽지 않게)."""
    n = 0
    if os.path.exists(RUN_COUNTER_PATH):
        try:
            with open(RUN_COUNTER_PATH, encoding='utf-8') as f:
                n = int(f.read().strip())
        except Exception:
            n = 0
    n += 1
    try:
        with open(RUN_COUNTER_PATH, 'w', encoding='utf-8') as f:
            f.write(str(n))
    except OSError as e:
        print('실행 횟수 카운터 기록 실패(1번째 실행으로 간주하고 계속 진행):', e)
    return n


RUN_NUMBER = _next_run_number()
RUN_FOLDER_NAME = f'run_{time.strftime("%y%m%d")}_{RUN_NUMBER:04d}'   # 예: run_260923_0001


def _append(line):
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError as e:
        print('로그 파일 기록 실패:', e)


def _result_text(state, class_name, score):
    detail = f'({class_name} {int(score * 100)}%)'
    if state == 'danger':
        return f'안전 보호 위반 감지됨 {detail}'
    elif state == 'warning':
        return f'착용 상태 주의 {detail}'
    else:
        return f'정상 통과 {detail}'


def save_snapshot(frame, state, class_name, score, now=None):
    """판정이 날 때마다(위반이든 아니든) 그 순간의 카메라 프레임 하단에 반투명 띠를
    깔고 시각+판정 문구를 합성해서, 이번 실행 폴더와 클래스에 따라 나뉜 폴더
    (snapshot/run_YYMMDD_NNNN/violated/ 또는 snapshot/run_YYMMDD_NNNN/normal/)에
    이미지로 저장한다. class_name이 'helmet'이면 normal, 그 외(helmet_loose/no_helmet/
    cap 등 사람이 판단하기에 조금이라도 정상이 아닌 모든 경우)는 violated로 분류한다
    (state의 safe/warning/danger 3단계가 아니라 클래스 기준 이분류라는 점에 주의).
    실패해도(폴더 생성/저장 오류) 예외를 던지지 않고 None을 반환해 메인 루프를 막지 않는다."""
    if frame is None:
        return None
    if now is None:
        now = time.strftime('%Y-%m-%d %H:%M:%S')

    subdir = 'normal' if class_name == 'helmet' else 'violated'
    out_dir = os.path.join(SNAPSHOT_DIR, RUN_FOLDER_NAME, subdir)
    try:
        os.makedirs(out_dir, exist_ok=True)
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

    caption = _result_text(state, class_name, score)
    color = _CAPTION_COLOR.get(state, (255, 255, 255))
    if not korean_text.draw(img, caption, 8, h - band_h + 4, size=18, color=color):
        fallback = {
            'danger': 'Safety violation detected',
            'warning': 'Wearing status caution',
        }.get(state, 'Passed safety check')
        cv2.putText(img, f'{fallback} ({class_name} {int(score * 100)}%)', (8, h - band_h + 20),
                    cv2.FONT_HERSHEY_PLAIN, 1.1, color, 2)
    cv2.putText(img, now, (8, h - 6), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    filename = now.replace(' ', '_').replace(':', '-') + '.jpg'
    path = os.path.join(out_dir, filename)
    # cv2.imwrite()는 한글이 섞인 경로에서 (특히 Windows에서) 예외 없이 조용히 실패하는
    # 경우가 있어서, cv2.imencode()로 메모리에서 인코딩한 뒤 파이썬 자체 파일쓰기로
    # 저장한다(경로의 유니코드 처리를 OpenCV가 아니라 파이썬이 하게 됨 -> 더 안전).
    ok, buf = cv2.imencode('.jpg', img)
    if not ok:
        print('snapshot 인코딩 실패')
        return None
    try:
        with open(path, 'wb') as f:
            f.write(buf.tobytes())
    except OSError as e:
        print('snapshot 저장 실패:', e)
        return None
    print(f'스냅샷 저장됨: {path}')
    return path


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