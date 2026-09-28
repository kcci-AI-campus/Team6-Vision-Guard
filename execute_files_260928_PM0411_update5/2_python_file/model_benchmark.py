"""모델(FP32/INT8/W8A32) 성능 비교용: "3초 유지 판정 사이클" 단위로 평균 추론 속도와
평균 신뢰도를 잰다.

측정 방식:
- roi_gate의 3초 유지가 진행되는 동안(roi.hold_start가 채워져 있는 동안)의 프레임들만
  모아서, 그 판정이 실제로 트리거된 순간 "이번 3초 사이클의 평균 추론 시간 / 평균 신뢰도"를
  그 클래스의 값으로 기록한다.
- 클래스별로 0/1 -> 1/1로 진행률을 표시한다. 이미 1/1인 클래스를 다시 보여줘서 또 판정이
  나면, 그 값으로 덮어쓴다('g'가 켜져 있는 한 몇 번이든 다시 찍어서 값을 바꿀 수 있음).
- 파일은 "4개 클래스가 전부 1/1인 상태가 될 때마다"(처음 다 채웠을 때든, 이미 다 채운 뒤
  하나를 다시 찍어도 여전히 4/4라서든) 그 스냅샷을 visionguard/benchmark/ 폴더 아래
  model_bm_YYMMDD_NNN_AM또는PM+HHMM.txt 로 새로 만든다. 4개를 다 못 채운 채로 프로그램이
  끝나면 파일은 만들지 않는다(콘솔에만 진행 상황을 남김).
- 측정은 기본적으로 꺼져 있다('g' 키로 토글, visionguard.py에서 처리).
"""
import os
import time

BENCHMARK_DIR = 'benchmark'                            # 프로젝트 폴더 아래 benchmark/ 에 저장됨
FILE_COUNTER_PATH = 'benchmark_file_count.txt'          # "몇 번째로 저장된 결과 파일인지" 카운터


class ModelBenchmark:
    def __init__(self, model_path, class_names):
        self.model_path = model_path
        self.class_names = class_names
        self.enabled = False              # 기본값 꺼짐. 'g' 키로 toggle()
        self.last_inference_ms = 0.0      # 이번 프레임의 추론 시간(매 프레임 갱신)

        # ---- 지금 진행 중인 3초 유지 사이클의 누적치 ----
        self._cycle_active = False
        self._cycle_infer_sum = 0.0
        self._cycle_infer_count = 0
        self._cycle_conf_sum = 0.0
        self._cycle_conf_count = 0

        # ---- 클래스별 최신 측정값. None이면 아직 0/1 ----
        self.class_result = {i: None for i in range(len(class_names))}

    # ---- 켜기/끄기 ----
    def toggle(self):
        self.enabled = not self.enabled
        self._cycle_active = False
        if self.enabled:
            print(f'[모델 벤치마크] 측정 시작 (모델: {self.model_path}) '
                  f'- 클래스마다 3초 유지 판정을 보여주세요 (이미 1/1인 클래스를 다시 보여주면 값을 덮어씁니다)')
            self._print_progress()
        else:
            print('[모델 벤치마크] 측정 중지')

    # ---- 매 프레임 호출 ----
    def record_inference(self, elapsed_ms):
        """processImage() 안에서 interpreter.invoke() 직후 호출. 이번 프레임 추론 시간만 기록."""
        self.last_inference_ms = elapsed_ms

    def note_frame(self, is_holding, cid, score):
        """메인 루프에서 roi.update() 호출 '직후'에 매 프레임 호출.
        is_holding = roi.hold_start is not None (지금 3초 유지가 진행 중인지).
        'g'가 꺼져 있으면 아무것도 안 한다(이미 4개 다 채워졌어도 계속 재측정 가능하게
        둬야 하므로 여기서는 완료 여부로 막지 않는다)."""
        if not self.enabled:
            return
        if not is_holding:
            # 유지가 끊기면(이탈/흔들림) 그 사이클은 완전히 버린다. 플래그만 내리는 게 아니라
            # 누적치도 같이 지워야, 혹시라도 순서가 꼬여 finalize_cycle()이 잘못 불려도
            # 이 지나간 사이클의 낡은 값으로 확정되는 일이 없다.
            self._cycle_active = False
            self._cycle_infer_sum = 0.0
            self._cycle_infer_count = 0
            self._cycle_conf_sum = 0.0
            self._cycle_conf_count = 0
            return
        if not self._cycle_active:
            # 새 3초 유지 사이클이 막 시작됨 -> 누적치 초기화
            self._cycle_active = True
            self._cycle_infer_sum = 0.0
            self._cycle_infer_count = 0
            self._cycle_conf_sum = 0.0
            self._cycle_conf_count = 0
        self._cycle_infer_sum += self.last_inference_ms
        self._cycle_infer_count += 1
        if cid is not None and score is not None:
            self._cycle_conf_sum += score
            self._cycle_conf_count += 1

    def finalize_cycle(self, cid):
        """3초 유지가 트리거(판정)된 바로 그 순간 메인 루프에서 호출. cid=이번 판정의 최종 클래스.
        'g'가 켜져 있으면, 이미 1/1이던 클래스라도 이번 값으로 덮어쓴다. 그 결과 4개 클래스가
        전부 1/1이 되면(처음이든 재측정 후든) 그 시점 스냅샷을 새 파일로 저장한다."""
        if not self.enabled or cid is None or self._cycle_infer_count == 0:
            self._cycle_active = False
            return

        avg_ms = self._cycle_infer_sum / self._cycle_infer_count
        avg_conf = (self._cycle_conf_sum / self._cycle_conf_count) if self._cycle_conf_count else 0.0
        was_already_done = self.class_result.get(cid) is not None
        self.class_result[cid] = {
            'avg_ms': avg_ms,
            'avg_conf': avg_conf,
            'frames': self._cycle_infer_count,
        }
        self._cycle_active = False

        name = self.class_names[cid]
        fps = 1000 / avg_ms if avg_ms > 0 else 0.0
        action = '재측정(값 덮어씀)' if was_already_done else '측정 완료'
        print(f'[모델 벤치마크] {name} {action} ({self._done_count()}/{len(self.class_names)}개 클래스) '
              f'| 이번 3초 평균: {avg_ms:.2f}ms/회(환산 {fps:.1f}FPS), 신뢰도 {avg_conf * 100:.1f}% '
              f'({self._cycle_infer_count}프레임)')
        self._print_progress()

        if self._all_done():
            self._save_new_file()

    # ---- 진행 상황 표시 ----
    def _done_count(self):
        return sum(1 for v in self.class_result.values() if v is not None)

    def _all_done(self):
        return self._done_count() == len(self.class_names)

    def _print_progress(self):
        parts = [f'{self.class_names[cid]} {1 if self.class_result[cid] is not None else 0}/1'
                 for cid in sorted(self.class_result)]
        print('[모델 벤치마크 진행률] ' + ', '.join(parts))

    # ---- 결과 저장 ----
    def _summary_text(self):
        avg_ms_list = [v['avg_ms'] for v in self.class_result.values()]
        avg_conf_list = [v['avg_conf'] for v in self.class_result.values()]
        overall_ms = sum(avg_ms_list) / len(avg_ms_list)
        overall_conf = sum(avg_conf_list) / len(avg_conf_list)
        overall_fps = 1000 / overall_ms if overall_ms > 0 else 0.0
        lines = [f'모델: {self.model_path} | 클래스 {len(self.class_names)}/{len(self.class_names)}개 측정 완료']
        for cid in sorted(self.class_result):
            v = self.class_result[cid]
            fps = 1000 / v['avg_ms'] if v['avg_ms'] > 0 else 0.0
            lines.append(f"  {self.class_names[cid]}: 평균 {v['avg_ms']:.2f}ms/회(환산 {fps:.1f}FPS), "
                         f"평균 신뢰도 {v['avg_conf'] * 100:.1f}% ({v['frames']}프레임 측정)")
        lines.append(f'  전체 평균(클래스 평균의 평균): {overall_ms:.2f}ms/회(환산 {overall_fps:.1f}FPS), '
                     f'평균 신뢰도 {overall_conf * 100:.1f}%')
        return '\n'.join(lines)

    def _next_file_number(self):
        n = 0
        if os.path.exists(FILE_COUNTER_PATH):
            try:
                with open(FILE_COUNTER_PATH, encoding='utf-8') as f:
                    n = int(f.read().strip())
            except Exception:
                n = 0
        n += 1
        try:
            with open(FILE_COUNTER_PATH, 'w', encoding='utf-8') as f:
                f.write(str(n))
        except OSError as e:
            print('벤치마크 파일 번호 기록 실패:', e)
        return n

    @staticmethod
    def _ampm_hhmm(now_struct):
        # time.strftime('%p')는 시스템 로케일에 따라 'AM'/'PM'이 아닐 수 있어서
        # (한글 로케일이면 '오전'/'오후') 직접 계산해서 항상 영문 AM/PM으로 고정한다.
        hour24 = now_struct.tm_hour
        hour12 = hour24 % 12 or 12
        ampm = 'AM' if hour24 < 12 else 'PM'
        return f'{ampm}{hour12:02d}{now_struct.tm_min:02d}'

    def _save_new_file(self):
        """4개 클래스가 전부 1/1이 된 순간 호출. benchmark/ 폴더에
        model_bm_YYMMDD_NNN_AM또는PM+HHMM.txt 형식으로 새 파일 하나를 만든다(기존 파일에
        이어쓰지 않고, 완성될 때마다 매번 새 파일)."""
        try:
            os.makedirs(BENCHMARK_DIR, exist_ok=True)
        except OSError as e:
            print('benchmark 폴더 생성 실패:', e)
            return

        now_struct = time.localtime()
        n = self._next_file_number()
        date_part = time.strftime('%y%m%d', now_struct)
        time_part = self._ampm_hhmm(now_struct)
        filename = f'model_bm_{date_part}_{n:03d}_{time_part}.txt'
        path = os.path.join(BENCHMARK_DIR, filename)

        text = self._summary_text()
        print(f'===== 모델 벤치마크 파일 저장: {path} =====')
        print(text)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S", now_struct)}] ' + text + '\n')
        except OSError as e:
            print('model_benchmark 파일 저장 실패:', e)

    def save_summary(self):
        """프로그램 종료 시(finally) 호출. 4개를 다 못 채운 채로 끝나면 파일은 만들지 않고,
        어디까지 측정됐는지만 콘솔에 남긴다(이미 4/4라서 저장된 파일이 있다면 그걸로 충분)."""
        if self._all_done() or self._done_count() == 0:
            return
        print(f'[모델 벤치마크] 프로그램 종료 시점까지 {self._done_count()}/{len(self.class_names)}개 클래스만 측정됨 '
              f'- 4개를 모두 채우지 못해 파일은 저장하지 않습니다.')
