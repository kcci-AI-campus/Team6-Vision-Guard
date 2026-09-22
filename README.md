# VisionGuard

**AI 작업자 안전관리 및 실시간 위험 대응 시스템 (안전모 착용 감지, YOLO11)**

라즈베리파이 보드 위에서 경량화된 YOLO11 모델을 실시간으로 구동하여, 작업자의 안전모 착용 상태를 자동으로 감지하고 LED로 즉시 알려주는 On-Device AI 안전 감시 시스템입니다.

## 목차
1. [프로젝트 개요](#프로젝트-개요)
2. [문제 정의 및 개발 배경](#문제-정의-및-개발-배경)
3. [탐지 클래스](#탐지-클래스)
4. [시스템 구조](#시스템-구조)
5. [하드웨어 구성](#하드웨어-구성)
6. [파일 구성](#파일-구성)
7. [데이터셋 파이프라인](#데이터셋-파이프라인)
8. [모델 경량화 비교](#모델-경량화-비교)
9. [실행 방법](#실행-방법)
10. [향후 계획](#향후-계획)

---

## 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 프로젝트명 | VisionGuard |
| 부제 | AI 작업자 안전관리 및 실시간 위험 대응 시스템(안전모) |
| 사용 모델 | YOLO11 (사전학습 후 커스텀 데이터로 파인튜닝) |
| 실행 환경 | Raspberry Pi 5 |
| 학습 환경 | Google Colab |
| 개발 환경 | VSCode (편집) + MobaXterm (SSH 접속 및 카메라 화면 실행) |
| 팀 구성 | 4인 (데이터 수집 접두사: dh, dj, er, jy) |

작업 현장에서 안전모 미착용은 중대재해로 이어질 수 있는 대표적인 안전 수칙 위반입니다. VisionGuard는 고정된 카메라 앞을 지나는 작업자의 안전모 착용 상태를 실시간으로 판단하여, 별도의 인력 배치 없이도 즉각적인 시각적 경고(LED)를 제공하는 것을 목표로 합니다.

## 문제 정의 및 개발 배경

- 안전모 미착용 적발을 사람이 직접 감시하는 것은 비효율적이고 사각지대가 발생하기 쉬움
- 저사양 엣지 디바이스(Raspberry Pi)에서도 실시간으로 동작해야 하므로 모델 경량화가 필수
- 안전모 착용뿐 아니라 **비스듬히 걸친 상태(helmet_loose)**, **안전모가 아닌 모자(cap) 착용**까지 구분하여 실질적인 안전 위반을 정밀하게 판별

### 데이터 편향(Bias) 대응
학습에 사용한 안전모가 흰색 하나뿐이고, 캡모자와 머리카락이 모두 검은색이라 모델이 "형태"가 아닌 "색상"만으로 판단하는 **색상 지름길 학습(shortcut learning)** 위험이 있었습니다. 이를 방지하기 위해 Roboflow 증강 단계에서 Hue/Saturation을 완만한 범위(±15~20°/%)로 적용하여, 색이 달라져도 안전모로 인식하도록 일반화를 유도했습니다.

## 탐지 클래스

| ID | 클래스명 | 의미 | LED 반응 |
|---|---|---|---|
| 0 | `helmet` | 안전모 정상 착용 | 🟢 초록 |
| 1 | `helmet_loose` | 안전모를 비스듬히 착용(턱끈 미체결 등) | 🟡 노랑 |
| 2 | `no_helmet` | 안전모 미착용 | 🔴 빨강 |
| 3 | `cap` | 안전모가 아닌 캡모자 착용 | 🔴 빨강 |

- `CLASS_NAMES`의 순서는 학습 시 사용한 `data.yaml`의 `names` 순서와 반드시 일치해야 합니다.
- 탐지 대상이 없으면(사람 없음) 모든 LED가 꺼집니다.

## 시스템 구조

```
[카메라] → [letterbox 320x320 전처리] → [YOLO11 tflite 추론] → [클래스별 NMS]
   → [클래스 무관 중복 박스 제거(visionguard.py)] → [ROI 사각형과 IOU 계산(roi_gate.py)]
   → [IOU≥0.5 3초 유지(흔들리면 리셋) → 최근 5프레임 다수결로 최종 판정]
   → [LED 제어(gpio_controller.py)] + [게이지/한글 안내(roi_gate.py, korean_text.py)]
   + [위반 로그(violation_log.py)] + [시스템 헬스 표시(system_health.py)]
```

- **사각형 ROI + IOU 판정**: 화면 중앙 사각형과 탐지 박스의 IOU가 0.5 이상인 상태로 3초 유지돼야 판정합니다. 중간에 크게 흔들리면(IOU 급락) 게이지가 0으로 리셋되고 "움직이지 마세요!" 경고가 뜹니다.
- **진행 게이지**: 사각형 둘레를 시계방향 4구간(상→우→하→좌)으로 3초에 걸쳐 채우며, 채우는 색은 0.5초마다만 재샘플링해 프레임 단위 깜빡임을 방지합니다.
- **다수결 최종 판정**: 3초 시점에 최근 5프레임의 다수결로 결과를 확정해, 막판 1프레임의 오탐으로 결과가 뒤집히지 않게 합니다.
- **한글 안내 문구**: `korean_text.py`가 PIL로 한글을 렌더링(폰트 없으면 영어로 자동 대체)해서 "위반 감지됨! 헬멧을 똑바로 착용하세요!" 같은 구체적 안내를 표시합니다.
- **화면 표시**: 좌측 상단 FPS, 우측 상단 CCTV 스타일 시각, 좌측 하단 시스템 헬스(`SYSTEM OK`/`ERROR`), 중앙 판정 배너.
- **로그**: 위반 시 `[YYYY-MM-DD HH:MM:SS] 안전 보호 위반 감지됨 (클래스 confidence%)` 형식으로 콘솔과 `violations.log`에 기록됩니다.

## 하드웨어 구성

| 부품 | 역할 | 비고 |
|---|---|---|
| Raspberry Pi 5 | 추론 및 GPIO 제어 | 액티브 쿨러 장착 |
| USB 카메라 | 영상 입력 | 320x240 캡처 |
| 초록 LED (GPIO17) | `helmet` 표시 | 저항 330Ω 직렬 |
| 노랑 LED (GPIO22) | `helmet_loose` 표시 | 저항 330Ω 직렬 |
| 빨강 LED (GPIO27) | `no_helmet`/`cap` 표시 | 저항 330Ω 직렬 |
| (예정) 부저 (GPIO18) | 위험 상태 경고음 | 코드에 `[부저]` 주석으로 자리만 마련해둠 |

> 브레드보드·점퍼선을 통해 Pi의 3.3V/GND와 LED, 저항을 연결합니다. 적외선·초음파 센서는 검토 후 제외하고 LED 단독 구성으로 단순화했습니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `visionguard.py` | 메인 실행 파일. 카메라 캡처, YOLO 추론, 클래스 무관 중복 박스 제거, 화면 표시, LED 연동까지 전체 파이프라인 |
| `roi_gate.py` | 중앙 사각형 ROI 관리: IOU 기반 3초 유지 판정, 흔들림 감지, 0.5초 단위 게이지 색상 샘플링, 5프레임 다수결, 키보드 보정(WASD/R,F/T,G) + `roi_config.json` 저장 |
| `helmet_logic.py` | 클래스 → 상태(safe/warning/danger) 매핑 |
| `gpio_controller.py` | LED(초록/노랑/빨강) 제어. 부저 확장 자리를 주석으로 마련 |
| `gpio_test.py` | 모델·카메라 없이 LED 배선만 단독으로 확인하는 테스트 스크립트 |
| `korean_text.py` | PIL 기반 한글 렌더링+캐시. Pillow/나눔고딕이 없으면 실행 시점에 자동 설치 시도, 실패해도 영어로 자동 대체 |
| `violation_log.py` | 위반 판정 시 콘솔+`violations.log` 파일에 한글로 기록 |
| `system_health.py` | 화면에 `SYSTEM OK`/`ERROR` 표시 + `heartbeat.txt` 주기 기록(무인 운영 중 다운 감지용) |
| `rename_files.py` | 데이터셋 파일명을 `{접두사}_{번호}` 형식으로 일괄 정리 (단일 접두사) |
| `rename_augmented_files.py` | Roboflow 증강 결과물을 접두사별(dh/dj/er/jy)로 자동 인식해 번호를 재정렬 |

## 데이터셋 파이프라인

1. **촬영**: 팀원 4명이 고정된 카메라·거리·정면 구도로 4개 클래스를 각각 촬영 (인당 클래스별 데이터 보유)
2. **라벨링**: `labelImg`로 Pascal VOC(xml) 형식 라벨링
3. **파일 정리**: `rename_files.py` / `rename_augmented_files.py`로 `{접두사}_no_helmet_0001.jpg/.xml` 형식으로 통일 (이미지-xml 짝, xml 내부 `<filename>`/`<path>`까지 일괄 갱신)
4. **증강(Roboflow)**:
   - Rotation ±5~7°, Horizontal Flip
   - Brightness/Exposure ±15%, Blur 최대 1~1.5px, Noise 최대 2%
   - Hue ±15~20°, Saturation ±15~20% (색상 편향 완화 목적)
   - Outputs per training example: 3배
5. **분할**: Train/Valid/Test 분리 (같은 원본에서 나온 증강본이 양쪽에 섞이지 않도록 주의)
6. **학습**: Google Colab에서 YOLO11 파인튜닝 후 320×320 기준 tflite로 export

## 모델 경량화 비교

| 파일 | 가중치 | 활성화 | 특징 |
|---|---|---|---|
| `best.tflite` (FP32) | 32비트 | 32비트 | 정확도 최고, 속도·용량 최저 성능 |
| `best_w8a32.tflite` | 8비트 | 32비트 | 용량 절감, 정확도 손실 적음 |
| `best_int8.tflite` | 8비트 | 8비트 | 속도·용량 최적, 정확도 손실 가능성 있음 |

세 모델의 FPS·정확도를 비교하여 속도-정확도 트레이드오프를 결과 분석 자료로 활용합니다.

## 실행 방법

```bash
# 가상환경 활성화
cd ~/work/visionguard
source ~/work/env/bin/activate

# GPIO 배선 단독 확인 (모델/카메라 불필요)
python3 gpio_test.py

# 전체 시스템 실행 (best.tflite가 같은 폴더에 있어야 함)
python3 visionguard.py
```

- 카메라 창은 X11 forwarding이 되는 환경(MobaXterm 또는 VcXsrv + `ssh -X`)에서 실행해야 화면이 표시됩니다.
- `q` 키로 종료하며, 종료 시 LED와 GPIO 리소스가 자동으로 해제됩니다.

## 향후 계획

- **부저 추가**: `gpio_controller.py`에 마련해둔 `[부저]` 주석을 해제하여 `danger` 상태에서 경고음 재생
- **위반 카운터 / 지속시간 표시**: 오늘 누적 위반 횟수, 위험 상태 지속시간 등 화면 오버레이 추가
- **경량화 모델 성능 비교 실험**: FP32/W8A32/INT8 간 FPS·정확도 정량 비교 결과 정리
- **색상 편향 검증 실험**: Hue 증강 적용 전/후 성능 비교로 색상 의존도 개선 효과 검증

## 업데이트 내역

> `python3 visionguard.py`(또는 관련 모듈)가 바뀔 때마다 아래에 새 항목을 위로 추가합니다.
> 형식: `### YYYY-MM-DD 오전/오후 H:MM — 한 줄 요약` → **변경된 파일** → 무엇을 왜 바꿨는지 → `업데이트 후:` 줄바꿈 → 320x320 크기로 고정한 데모 사진.
> 사진 태그 예시: `<img width="320" height="320" alt="image" src="깃허브에 올린 이미지 URL" />`

### 2026-09-22 오후 5:42 — ROI를 원 → 사각형(IOU 기반)으로 전면 개편
**변경된 파일**: `roi_gate.py`(전면 재작성), `visionguard.py`(`processImage`/메인 루프 수정), `helmet_logic.py`(미사용 함수 제거)

**추가할 내용**
- 네모(ROI)는 카메라 각도·사람 위치가 고정된 무인 설치 환경이므로 항상 화면 정중앙에 고정, 이동 기능은 없앰
- 보정 모드(`c`)에서 크기 조절은 마우스 휠로만: 위로 굴리면 확대, 아래로 굴리면 축소
- 네모와 전혀 안 겹치는 탐지 박스는 화면에 그리지도, 판정에도 쓰지 않음(네모 안에서만 탐지)

| 항목 | 변경 전 | 변경 후 | 변경된 파일 |
|---|---|---|---|
| ROI 형태 | 원, 넓이 πr² | 사각형, 넓이 w×h | `roi_gate.py` |
| 포함 판정 | 중심점이 원 안에 있는지 | 탐지 박스-ROI IOU ≥ 0.5 | `roi_gate.py` |
| 이탈/흔들림 | 없음(벗어나면 그냥 리셋) | IOU 급락 시 "흔들림"으로 인식 → 게이지 리셋 + 경고 문구 | `roi_gate.py` |
| 중복 박스 | 같은 클래스끼리만 NMS 억제 | 클래스 달라도 겹치면 신뢰도 높은 것만 남김 | `visionguard.py` |
| 탐지 범위 | 화면 전체 탐지 후 ROI와 겹치는 것만 사용 | 네모 밖 탐지는 애초에 무시 | `visionguard.py` |
| 진행 게이지 | 없음(단색 테두리만) | 사각형 둘레를 시계방향 4구간, 3초에 걸쳐 채움 | `roi_gate.py` |
| 게이지 색상 | 고정 흰색 | 실시간 예측 색으로 채워짐(0.5초마다 재샘플링) | `roi_gate.py` |
| 최종 판정 | 3초 시점 단일 프레임 | 최근 5프레임 다수결 | `roi_gate.py` |
| 위치/보정 | 원 중심 `WASD` 이동, `+`/`-` 반지름 | 정중앙 고정, 마우스 휠로 크기만 조절 | `roi_gate.py` |

업데이트 후:
<br>
<img width="320" height="320" alt="image" src="https://github.com/user-attachments/assets/8b272c7f-93a1-4bac-80fb-5fc8f3b842c6" />

### 2026-09-22 오후 4:25 — 최초 실행 성공 (원형 ROI + LED 연동)
**변경/추가된 파일**: `visionguard.py`, `gpio_controller.py`, `gpio_test.py`, `helmet_logic.py`, `korean_text.py`, `roi_gate.py`(원형), `violation_log.py`, `system_health.py`

- 라즈베리파이에서 `python3 visionguard.py`가 카메라 창까지 정상적으로 뜨는 것을 처음 확인함 (MobaXterm/VcXsrv X11 전달 문제 해결 후)
- YOLO11 tflite 모델(`best_int8.tflite`)을 로딩해 4클래스(helmet/helmet_loose/no_helmet/cap)를 실시간 추론하고, 클래스별 색상으로 박스를 표시함
- 화면 중앙 원형 ROI에 3초간 머무르면 판정하고, 결과에 맞춰 초록/노랑/빨강 LED가 점등되도록 구현함
- 판정 결과에 따라 화면에 한글 안내 문구("위반 감지됨! 헬멧을 똑바로 착용하세요!" 등)를 표시하도록 `korean_text.py`(PIL 기반, 폰트 없으면 영어 자동 대체) 구현
- 위반 발생 시 `violations.log`에 한글로 기록하는 `violation_log.py` 구현
- 무인 운영 중 시스템 다운을 감지하기 위한 `SYSTEM OK/ERROR` 표시 + `heartbeat.txt` 기록(`system_health.py`) 구현
- 화면 좌측 상단 FPS, 우측 상단 CCTV 스타일 시각 표시 추가

업데이트 후:
<br>
<img width="320" height="320" alt="image" src="https://github.com/user-attachments/assets/8528cf79-d66c-4a65-97a0-127e339c56c2" />
