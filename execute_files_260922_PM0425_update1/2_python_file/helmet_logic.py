# ★ 학습에 쓴 data.yaml의 names 순서와 반드시 같아야 한다. (리스트 번호 = 모델이 출력하는 클래스 번호)
CLASS_NAMES = ['helmet', 'helmet_loose', 'no_helmet', 'cap']

# 클래스 -> 상태(LED/ROI 색상) 규칙
CLASS_TO_STATE = {
    'helmet': 'safe',           # 초록 LED / 초록 원
    'helmet_loose': 'warning',  # 노랑 LED / 노랑 원
    'no_helmet': 'danger',      # 빨강 LED / 빨강 원
    'cap': 'danger',            # 빨강 LED / 빨강 원 (캡모자는 안전모가 아님)
}


def pick_state(detections):
    """[(class_id, score), ...]에서 신뢰도가 가장 높은 탐지 하나를 기준으로 (상태, class_id, score)를 돌려준다.
    탐지가 없으면 ('idle', None, None)."""
    if not detections:
        return 'idle', None, None
    class_id, score = max(detections, key=lambda d: d[1])
    return CLASS_TO_STATE[CLASS_NAMES[class_id]], class_id, score
