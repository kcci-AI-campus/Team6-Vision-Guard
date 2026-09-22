"""판정 결과를 콘솔과 파일(violations.log)에 기록한다.
cv2를 거치지 않는 순수 텍스트라 한글이 문제없이 출력된다."""
import time

LOG_PATH = 'violations.log'


def _append(line):
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except OSError as e:
        print('로그 파일 기록 실패:', e)


def log_result(state, class_name, score):
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    detail = f'({class_name} {int(score * 100)}%)'

    if state == 'danger':
        line = f'[{now}] 안전 보호 위반 감지됨 {detail}'
        print(line)
        _append(line)  # 위반은 감사 기록을 위해 파일에도 남김
    elif state == 'warning':
        print(f'[{now}] 착용 상태 주의 {detail}')
    else:
        print(f'[{now}] 정상 통과 {detail}')
