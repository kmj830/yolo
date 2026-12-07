# YOLO 객체 검출 도구 (프로젝트 3)

GA3018-02 GUI 프로그래밍 기말 프로젝트 (금오공과대학교 · 담당: Bishal)  
**PyQt5**와 **YOLO11n (`yolo11n.pt`)**을 이용해 사진 속 객체를 검출하고, 경계 상자·클래스 이름·신뢰도를 표시 및 JSON으로 저장·복원하는 데스크톱 앱입니다.

> **일정**
> - 진행 보고(디스커션): `2026-12-14(월)`
> - 발표 및 최종 제출(ZIP 1개): `2026-12-21(월)` (발표 시작 전 제출)

---

## 1. 참여자 및 역할 분담

| 역할 | 담당 | 핵심 기능 | 공통 요구사항 · 오류 처리 | 담당 파일 |
|---|---|---|---|---|
| **A**<br>이미지와 신뢰도 기준 | **이유창** | • 이미지 파일 선택 및 경로 표시<br>• `0.0 ~ 1.0` 신뢰도 기준(`QSlider` + `QDoubleSpinBox`)<br>• B에게 입력(`DetectionRequest`) 전달 | • `QMainWindow` 골격, 메뉴·툴바·단축키(`QAction` 공유)<br>• 입력 필드 `QLabel(setBuddy)`·`accessibleName`<br>• 실행 중 버튼/액션 비활성화 + `QProgressBar` 상태바<br>• **오류:** 미선택, 손상/비지원 파일, 신뢰도 범위 초과<br>• 시연용 샘플 3종 준비 (`samples/`) | `src/yolo/ui_input.py`<br>`src/yolo/main_window.py` |
| **B**<br>객체 검출 | **박근호** | • **`QThread`**에서 `YOLO11n (yolo11n.pt)` 추론<br>• 상자 좌표, 클래스 이름, 신뢰도 추출<br>• 결과(`DetectionResult`)·진행률(`int`)·오류 시그널 전달 | • 추론 중 GUI 응답 유지(프리징 방지)<br>• 모델 캐싱, 중복 실행 차단, `requestInterruption()` 중단<br>• **오류:** `yolo11n.pt` 누락(자동 다운로드 차단), 로딩/추론 예외 | `src/yolo/detector.py` |
| **C**<br>결과 표시와 저장 | **김민중** | • 이미지 위 경계 상자·클래스·신뢰도 표시(리사이즈 비율 유지)<br>• 검출 목록(`QListWidget`) 표시 및 선택 강조<br>• **검출 0개 시 이전 상자 제거 + `"검출 0개"` 표시**<br>• 결과 **JSON 저장 및 재실행 복원** | • **기존 파일 덮어쓰기 확인** (`DontConfirmOverwrite` + `QMessageBox.question`)<br>• **성공/실패 JSONL 로그 기록** (`data/app_log.jsonl`)<br>• **상태 요약 공통 함수** (GUI `"상태 요약"` ↔ `python main.py --summary`)<br>• 이미지 Drag & Drop 수신 | `src/yolo/ui_result.py`<br>`src/yolo/storage.py`<br>`src/yolo/logger.py`<br>`src/yolo/summary.py`<br>`src/yolo/app.py`<br>`main.py` |

- 공통 데이터 계약 파일: `src/yolo/models.py` (이유창 · 박근호 · 김민중 공통 사용)

---

## 2. 데이터 연결 형식 (인터페이스 계약)

모든 공유 타입·오류 코드·상수는 `src/yolo/models.py`에 정의되어 있습니다.

### A → B (입력)
```python
@dataclass(frozen=True)
class DetectionRequest:
    image_path: str    # 유효성 검사를 통과한 이미지 파일 경로
    confidence: float  # 0.0 <= confidence <= 1.0
```

### B → C (결과)
- 경계 상자 좌표는 **원본 이미지 픽셀 기준 `(x1, y1, x2, y2)`**
- `image_size`는 **`(width, height)`** (Ultralytics `orig_shape`의 `(h, w)`를 변환)
- `detections`는 **`confidence` 내림차순** 정렬, 0개이면 `()` (`None` 금지)

```python
@dataclass(frozen=True)
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float                        # 0.0 <= confidence <= 1.0
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)

@dataclass(frozen=True)
class DetectionResult:
    image_path: str
    image_size: tuple[int, int]              # (width, height)
    confidence_threshold: float
    model_name: str                          # "yolo11n.pt"
    detections: tuple[DetectionItem, ...]    # confidence 내림차순, 0개면 ()
    saved_at: str | None = None
```

### C → 앱 (JSON 저장 및 복원, `schema_version = 1`)
```json
{
  "schema_version": 1,
  "saved_at": "2026-12-14T10:30:00",
  "image_path": "samples/street.jpg",
  "image_size": [1280, 720],
  "confidence_threshold": 0.25,
  "model_name": "yolo11n.pt",
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.92,
      "bbox": [100.0, 150.0, 260.0, 480.0]
    }
  ]
}
```

### 오류 전달 방식
- 공통 오류 객체 `AppError(code, message, detail)` 사용 (`ErrorCode` 상수 참조)
- **A (`ui_input.py`):** `validation_failed = pyqtSignal(object)` (`AppError`)
- **B (`detector.py`):** `finished = pyqtSignal(object)` (`DetectionResult`), `progress = pyqtSignal(int)`, `cancelled = pyqtSignal()`, `failed = pyqtSignal(object)` (`AppError`)
- **C (`storage.py`):** `AppException(error: AppError)` 발생 → GUI에서 `QMessageBox.warning` 안내 + `logger.record_event(..., status="error")` 기록

---

## 3. 설치 및 실행 방법

- **요구 환경:** Python `>=3.14` (`.python-version`: `3.14`), `uv`
- **주요 의존성:** `PyQt5`, `ultralytics` (`pyproject.toml` 반영 완료)
- **모델 파일:** `yolo11n.pt` (5.4MB, 프로젝트 루트에 포함됨 · 모델 누락 오류 시연 시 `--model missing.pt` 사용)

```bash
# 1. 환경 동기화
uv sync

# 2. CLI 상태 요약 확인 (GUI 메뉴 "상태 요약"과 동일 함수 사용)
uv run python main.py --summary

# 3. GUI 앱 실행
uv run python main.py

# 4. 모델 없이 Mock 모드로 실행
uv run python main.py --mock

# 5. 단위 테스트 실행 (총 36개: A 11 + B 14 + C 11)
QT_QPA_PLATFORM=offscreen uv run python -m unittest discover -s tests -v
```

---

## 4. 검증 및 오류 처리 결과

필수 검증 항목: 정상 동작 1건, 오류 2건, 복원 1건 (+ 프로젝트 3 특화: 검출 0개 처리)  
*(자동 단위 테스트 `36/36` 통과 + macOS PyQt5 통합 GUI 시연 확인 · `2026-12-07`)*

| 유형 | 상황 | 기대 결과 | 실제 결과 | 담당 |
|---|---|---|---|---|
| 정상 동작 | `samples/sample_objects.png` 로드 후 신뢰도 `0.25`로 검출 실행 | 경계 상자·클래스·신뢰도 및 목록 표시, 성공 로그 기록 | **통과** — 17개 검출(`car 0.91` 등), 추론 중 UI·드롭 잠금 및 진행률 표시, `detect/success` 기록 (`0.75` 재검출 시 6개 필터링) | 박근호 |
| 오류 1 | 손상된 이미지 파일(`samples/sample_corrupted.jpg`) 열기 시도 | 오류 사유 안내, 기존 미리보기 유지, 실패 로그 기록 | **통과** — `CORRUPTED_IMAGE` 경고창 표시, 기존 `sample_objects.png` 유지, `open_image/error` 기록 | 이유창 |
| 오류 2 | `yolo11n.pt` 모델 파일 누락(`--model missing.pt`) 상태에서 검출 실행 | 자동 다운로드 없이 오류 시그널 전달, 실패 로그 기록 | **통과** — `MODEL_NOT_FOUND` 경고창 표시(자동 다운로드 없음), `detect/error` 기록 | 박근호 |
| 복원 | 검출 결과를 JSON으로 저장 → 복원 실행(`Ctrl+L`) | 원본 이미지, 신뢰도 기준, 상자·목록이 동일하게 복원됨 | **통과** — JSON 저장(`3,312B`) 후 17개 상자·목록·신뢰도 `0.25`·상태바(`검출 17개`) 동일 복원, `save`/`restore` 기록 | 김민중 |
| 특화 검증 | 검출 결과가 0개인 이미지(`samples/sample_empty.png`) 검출 | 이전 경계 상자를 지우고 화면에 `"검출 0개"` 표시 | **통과** — 이전 17개 상자·목록 완전 제거, 상단 주황 배너 및 상태바 `"검출 0개"` 표시 | 김민중 |
| 요약 일치 | GUI 메뉴 `"상태 요약"`과 `python main.py --summary` 비교 | 두 출력의 요약 개수가 동일함 | **통과** — 두 출력 문자열 완전 일치 (전체 9건 · 검출 성공 4/실패 2 · 누적 40개 · 저장 1 · 복원 1 · 오류 3) | 김민중 |

---

## 5. 개인 성찰 (각 2~3문장)

- **이유창 (A):** 이미지 파일을 불러오고 검증하는 기능을 구현하면서 파일의 존재 여부나 손상 여부 등을 미리 확인하는 예외 처리가 중요하다는 것을 배웠다. 또한 신뢰도 슬라이더와 `QDoubleSpinBox`를 동기화하고, 시그널과 슬롯을 활용해 UI 기능을 연결하는 방법을 익혔다. 메뉴와 툴바, 단축키를 하나의 `QAction`으로 관리하고 검출 실행 중 버튼을 제어하는 등 PyQt5를 활용한 GUI 프로그램의 전반적인 구조를 경험할 수 있었다.
- **박근호 (B):** `QThread`와 시그널로 추론을 분리하면서 GUI가 멈추지 않게 만드는 비동기 구조를 이해했다. 특히 GUI에 부담이 갈 수 있는 무거운 작업은 더더욱 스레드를 통해 별도의 워커(worker)에서 작동시키는 것이 중요하다는 걸 깨달았다. `(h, w)`를 `(w, h)`로 바꾸는 좌표 변환과 모델 누락 같은 예외를 계약서 기준으로 처리하면서, 팀 인터페이스를 미리 정해 두는 것이 왜 중요한지 느꼈다.
- **김민중 (C):** 초반에 `models.py`로 입출력 타입과 좌표 기준을 먼저 맞춰 두어서 A·B 파트와 따로 개발하고 합칠 때 큰 충돌 없이 연동할 수 있었다. `QLabel`에 이미지를 넣으면 창 크기가 다시 줄어들지 않는 문제를 `QSizePolicy.Ignored`로 해결하고, 원본 `QPixmap`에 먼저 그려 리사이즈 시 경계 상자 오차를 없앴다. JSON 복원 시 잘못된 형식 검증과 GUI·CLI 요약 일치 여부를 단위 테스트로 검증하면서 예외 처리의 중요성을 체감했다.

---

## 6. 외부 자료 출처 및 AI 사용 범위

- **모델 문서 및 가중치:** [Ultralytics YOLO11 Docs](https://docs.ultralytics.com/models/yolo11) (`yolo11n.pt`, AGPL-3.0)
- **수업 참고:** GA3018-02 GUI 프로그래밍 강의 자료 (`lec_02` ~ `lec_14`)
- **테스트 이미지 출처 (`sample_objects.png`):** https://medium.com/data-science/retro-data-science-testing-the-first-versions-of-yolo-799b9c1835d7
- **AI 사용 범위:**
  - **이유창 (A):**
    1. `QSlider`와 `QDoubleSpinBox`의 값 동기화 및 `blockSignals()`를 활용한 시그널 중복 방지 방식 질의
    2. `unittest`를 활용한 이미지 입력 검증 및 UI 기능 테스트 항목 질의
  - **박근호 (B):** `detector.py`의 `QThread` 워커 골격과 단위 테스트 초안 작성 예제 제공 요청 및 적용 방식 논의 (Claude Opus 5.5 활용)
  - **김민중 (C):**
    1. YOLO11n(`ultralytics`) 추론 결과의 좌표 형식(`xyxy` 원본 픽셀 기준, `orig_shape` `(h, w)` → `(w, h)` 변환) 및 검출 0개 표현 방식 질의
    2. Ultralytics 기본 `yolo` CLI와의 명령어 충돌 해결(`yolo-gui` 분리) 및 `yolo11n.pt` 가중치 관리·자동 다운로드 방지 방식 질의
