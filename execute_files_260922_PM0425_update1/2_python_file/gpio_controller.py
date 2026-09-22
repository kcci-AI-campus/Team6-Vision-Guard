from gpiozero import LED
# from gpiozero import Buzzer, TonalBuzzer   # [부저] 부저를 추가할 때 주석 해제
# from gpiozero.tones import Tone            # [부저] passive 부저(TonalBuzzer)를 쓸 때만 주석 해제

# ---- 핀 배정 (BCM 번호 / 물리 핀 번호) ----
GREEN_LED_PIN = 17    # 물리 핀 11
RED_LED_PIN = 27      # 물리 핀 13
YELLOW_LED_PIN = 22   # 물리 핀 15
# BUZZER_PIN = 18         # [부저] 물리 핀 12
# BUZZER_TYPE = 'active'  # [부저] 'active': 전원만 넣으면 소리 나는 부저 / 'passive': 주파수를 줘야 소리 나는 부저
# PASSIVE_BUZZER_HZ = 2000  # [부저] passive 부저일 때 음 높이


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
        # [부저] 부저를 추가할 때 사용하는 종류의 한 줄만 주석 해제
        # self.buzzer = Buzzer(BUZZER_PIN)        # active 부저
        # self.buzzer = TonalBuzzer(BUZZER_PIN)   # passive 부저

        self._state = None
        self.idle()

    # [부저] 아래 두 함수의 주석을 해제하고, danger() 안의 pass 자리에 self._buzzer_on()을 넣으세요.
    # def _buzzer_on(self):
    #     self.buzzer.beep(on_time=0.2, off_time=0.2, background=True)   # active 부저: 삐- 삐- (추론 루프를 막지 않음)
    #     # self.buzzer.play(Tone(frequency=PASSIVE_BUZZER_HZ))          # passive 부저는 위 줄 대신 이 줄을 사용
    #
    # def _buzzer_off(self):
    #     self.buzzer.off()                                              # active 부저
    #     # self.buzzer.stop()                                           # passive 부저는 위 줄 대신 이 줄을 사용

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
        # self._buzzer_off()   # [부저] 상태가 바뀔 때마다 먼저 부저를 끈다 (주석 해제)
        self._state = state
        return True

    def idle(self):
        self._apply(self.STATE_IDLE)

    def safe(self):
        self._apply(self.STATE_SAFE, green=True)

    def warning(self):
        self._apply(self.STATE_WARNING, yellow=True)

    def danger(self):
        if self._apply(self.STATE_DANGER, red=True):
            # [부저] 빨강으로 바뀌는 순간에만 부저를 시작: pass 대신 self._buzzer_on() 사용
            pass

    def close(self):
        self.idle()
        for device in (self.green, self.yellow, self.red):
            device.close()
        # self.buzzer.close()   # [부저] 주석 해제
