from gpiozero import LED

# ---- 핀 배정 (BCM 번호 / 물리 핀 번호) ----
GREEN_LED_PIN = 17    # 물리 핀 11
RED_LED_PIN = 27      # 물리 핀 13
YELLOW_LED_PIN = 22   # 물리 핀 15


class AlertController:
    """LED로 안전모 착용 상태를 표시한다.

    safe()    : 초록 LED만 켜짐  (helmet)
    warning() : 노랑 LED만 켜짐  (helmet_loose)
    danger()  : 빨강 LED만 켜짐  (no_helmet, cap)
    idle()    : 모두 꺼짐        (사람 없음)
    같은 상태로 반복 호출해도 아무 일도 하지 않으므로 매 프레임 호출해도 된다.
    """

    STATE_IDLE = 'idle'
    STATE_SAFE = 'safe'
    STATE_WARNING = 'warning'
    STATE_DANGER = 'danger'

    def __init__(self):
        self.green = LED(GREEN_LED_PIN)
        self.yellow = LED(YELLOW_LED_PIN)
        self.red = LED(RED_LED_PIN)

        self._state = None
        self.idle()

    @staticmethod
    def _set(led, on):
        if on:
            led.on()
        else:
            led.off()

    def _apply(self, state, green=False, yellow=False, red=False):
        # 상태가 바뀔 때만 LED를 갱신한다. 바뀌었으면 True
        if self._state == state:
            return False
        self._set(self.green, green)
        self._set(self.yellow, yellow)
        self._set(self.red, red)
        self._state = state
        return True

    def idle(self):
        self._apply(self.STATE_IDLE)

    def safe(self):
        self._apply(self.STATE_SAFE, green=True)

    def warning(self):
        self._apply(self.STATE_WARNING, yellow=True)

    def danger(self):
        self._apply(self.STATE_DANGER, red=True)

    def close(self):
        self.idle()
        for device in (self.green, self.yellow, self.red):
            device.close()
