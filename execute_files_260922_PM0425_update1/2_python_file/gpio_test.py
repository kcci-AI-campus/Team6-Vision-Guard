import time

from gpio_controller import AlertController

alert = AlertController()
try:
    print('1) 초록 LED 켜짐 (helmet: safe) - 2초')
    alert.safe()
    time.sleep(2)

    print('2) 노랑 LED 켜짐 (helmet_loose: warning) - 2초')
    alert.warning()
    time.sleep(2)

    print('3) 빨강 LED 켜짐 (no_helmet / cap: danger) - 2초')
    alert.danger()
    time.sleep(2)
    # [부저] 부저를 추가하면 위 danger() 구간에서 부저가 함께 울립니다 (gpio_controller.py의 [부저] 주석 참고)

    print('4) 모두 꺼짐 (idle) - 1초')
    alert.idle()
    time.sleep(1)

    print('테스트 완료')
except KeyboardInterrupt:
    print('중단 (Ctrl+C)')
finally:
    alert.close()
