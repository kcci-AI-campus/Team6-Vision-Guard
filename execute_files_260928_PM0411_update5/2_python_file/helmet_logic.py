# ★ 학습에 쓴 data.yaml의 names 순서와 반드시 같아야 한다. (리스트 번호 = 모델이 출력하는 클래스 번호)
CLASS_NAMES = ['helmet', 'helmet_loose', 'no_helmet', 'cap']

# 클래스 -> 상태(LED/ROI 색상) 규칙
CLASS_TO_STATE = {
    'helmet': 'safe',           # 초록 LED / 초록 게이지
    'helmet_loose': 'warning',  # 노랑 LED / 노랑 게이지
    'no_helmet': 'danger',      # 빨강 LED / 빨강 게이지
    'cap': 'danger',            # 빨강 LED / 빨강 게이지 (캡모자는 안전모가 아님)
}
