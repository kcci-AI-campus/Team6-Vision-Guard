"""cv2.putText는 한글(Hangul)을 그리지 못하므로, PIL로 한글 문구를 미리 렌더링해서
캐시해두고 매 프레임에는 넘파이 배열 합성(빠른 연산)만 수행한다.

이 파일을 import하는 시점에 Pillow(pip)와 나눔고딕 폰트(apt)가 이미 설치되어 있는지
확인하고, 없으면 자동으로 설치를 시도한다 (다른 보드로 옮겨도 수동 설치 없이 바로 동작
하도록 하기 위함). 설치에 실패해도 프로그램이 죽지 않고, draw()가 False를 반환해서
호출하는 쪽이 cv2.putText로 영어 문구를 대신 그리도록 되어 있다.
"""
import os
import subprocess
import sys

import numpy as np


def _ensure_pillow():
    """Pillow가 없으면 'pip install Pillow'를 시도한다. 이미 있으면 아무것도 안 함."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        return Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow가 설치되어 있지 않아 'pip install Pillow'를 시도합니다...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'Pillow'])
            from PIL import Image, ImageDraw, ImageFont
            return Image, ImageDraw, ImageFont
        except Exception as e:
            print('Pillow 자동 설치 실패, 한글 표시 없이 진행합니다:', e)
            return None


_pil = _ensure_pillow()
_PIL_OK = _pil is not None
if _PIL_OK:
    Image, ImageDraw, ImageFont = _pil

# 라즈베리파이 OS(Debian 계열)에서 'sudo apt install fonts-nanum'으로 설치되는 경로
_FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf',
    '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
]


def _find_font():
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def _ensure_nanum_font():
    """나눔고딕 폰트가 없으면 'sudo apt-get install -y fonts-nanum'을 시도한다.
    이미 설치돼 있으면(경로가 존재하면) 설치를 건너뛴다."""
    found = _find_font()
    if found:
        return found

    print("나눔고딕 폰트가 없어 'sudo apt-get install -y fonts-nanum'을 시도합니다...")
    try:
        subprocess.check_call(['sudo', 'apt-get', 'install', '-y', 'fonts-nanum'])
    except Exception as e:
        print('나눔고딕 자동 설치 실패, 화면 문구는 영어로 대체됩니다:', e)
        return None

    return _find_font()


_FONT_PATH = _ensure_nanum_font() if _PIL_OK else None
_cache = {}


def available():
    return _FONT_PATH is not None


def _render(text, size, color):
    key = (text, size, color)
    if key in _cache:
        return _cache[key]

    if _FONT_PATH is None:
        _cache[key] = None
        return None

    font = ImageFont.truetype(_FONT_PATH, size)
    dummy = Image.new('RGBA', (1, 1))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font, stroke_width=2)
    w = bbox[2] - bbox[0] + 4
    h = bbox[3] - bbox[1] + 4

    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    b, g, r = color  # 입력은 OpenCV 관례에 맞춰 BGR
    # 검정 테두리를 먼저 그려서 밝은 배경에서도 잘 보이게 함
    draw.text((2 - bbox[0], 2 - bbox[1]), text, font=font, fill=(r, g, b, 255),
              stroke_width=2, stroke_fill=(0, 0, 0, 255))

    arr = np.array(img)          # RGBA
    bgr = arr[:, :, 2::-1]       # R,G,B -> B,G,R
    alpha = arr[:, :, 3:4]
    result = np.concatenate([bgr, alpha], axis=2)  # BGRA
    _cache[key] = result
    return result


def draw(frame, text, x, y, size=24, color=(255, 255, 255), center_x=False):
    """frame에 한글 문구를 합성한다. (x,y)는 텍스트 좌측 상단 기준(center_x=True면 x가 중앙).
    한글 폰트를 못 찾으면 아무것도 그리지 않고 False를 반환한다."""
    arr = _render(text, size, color)
    if arr is None:
        return False

    h, w = arr.shape[:2]
    if center_x:
        x = x - w // 2
    x = max(0, min(x, frame.shape[1] - w))
    y = max(0, min(y, frame.shape[0] - h))

    bgr = arr[:, :, :3].astype(np.float32)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[y:y + h, x:x + w].astype(np.float32)
    frame[y:y + h, x:x + w] = (roi * (1 - alpha) + bgr * alpha).astype(np.uint8)
    return True
