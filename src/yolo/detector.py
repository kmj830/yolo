"""백그라운드 QThread 기반 YOLO11n 객체 검출 모듈.

담당: 박근호 (B)

구조 (lec_14 패턴)
- DetectorController(QObject): GUI 스레드에 사는 공개 창구. 워커를 만들고 시그널을 중계한다.
- DetectionWorker(QThread):   run() 안에서만 모델 로딩·추론을 수행한다. (GUI 위젯 접근 금지)

시그널 흐름
    start(request) -> started -> progress(10/40/80/100) + status_message
                   -> finished(DetectionResult) | failed(AppError) | cancelled()
    QThread.finished -> self.worker = None, deleteLater()

좌표 규칙
- Ultralytics orig_shape 는 (height, width) -> image_size 는 (width, height) 로 변환
- bbox 는 box.xyxy (원본 픽셀) 를 [0, width] x [0, height] 로 클램핑
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtGui import QImage

from yolo.models import (
    DEFAULT_MODEL_NAME,
    AppError,
    DetectionItem,
    DetectionRequest,
    DetectionResult,
    ErrorCode,
)

MOCK_FALLBACK_SIZE: tuple[int, int] = (640, 480)
MOCK_EMPTY_CONFIDENCE: float = 0.95
MOCK_STEP_SECONDS: float = 0.15


# ---------------------------------------------------------------------------
# 순수 함수 (스레드와 무관, 단위 테스트 대상)
# ---------------------------------------------------------------------------
def sort_detections(items: list[DetectionItem] | tuple[DetectionItem, ...]) -> tuple[DetectionItem, ...]:
    """confidence 내림차순, 동률이면 class_id 오름차순."""
    return tuple(sorted(items, key=lambda item: (-item.confidence, item.class_id)))


def clamp_bbox(
    bbox: list[float] | tuple[float, ...],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    """(x1, y1, x2, y2)를 이미지 경계로 자르고, 넓이가 없는 상자는 None."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x1 < x2 and y1 < y2:
        return (x1, y1, x2, y2)
    return None


def _to_list(value: Any) -> list:
    """torch.Tensor / numpy / list 를 파이썬 list 로."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if isinstance(value, (list, tuple)) else [value]


def parse_yolo_result(
    yolo_result: Any,
    request: DetectionRequest,
    model_name: str,
) -> DetectionResult:
    """Ultralytics Results 1개를 계약 DetectionResult 로 변환."""
    height, width = (int(v) for v in yolo_result.orig_shape[:2])  # (h, w) 주의!
    names = getattr(yolo_result, "names", {}) or {}

    items: list[DetectionItem] = []
    boxes = yolo_result.boxes
    if boxes is not None:
        for box in boxes:
            class_id = int(_to_list(box.cls)[0])
            confidence = float(_to_list(box.conf)[0])
            raw = _to_list(box.xyxy)
            coords = raw[0] if raw and isinstance(raw[0], (list, tuple)) else raw
            bbox = clamp_bbox(coords, width, height)
            if bbox is None:
                continue
            items.append(
                DetectionItem(
                    class_id=class_id,
                    class_name=str(names.get(class_id, class_id)),
                    confidence=min(max(confidence, 0.0), 1.0),
                    bbox=bbox,
                )
            )

    return DetectionResult(
        image_path=request.image_path,
        image_size=(width, height),
        confidence_threshold=float(request.confidence),
        model_name=model_name,
        detections=sort_detections(items),
    )


def build_mock_result(request: DetectionRequest, model_name: str) -> DetectionResult:
    """모델 없이 쓰는 예시 결과. 'empty' 파일명 또는 conf>=0.95 이면 0개."""
    size = QImage(request.image_path).size()
    if size.width() > 0 and size.height() > 0:
        width, height = size.width(), size.height()
    else:
        width, height = MOCK_FALLBACK_SIZE

    is_empty = "empty" in Path(request.image_path).name.lower() or request.confidence >= MOCK_EMPTY_CONFIDENCE
    if is_empty:
        detections: tuple[DetectionItem, ...] = ()
    else:
        candidates = [
            DetectionItem(2, "car", 0.78, (width * 0.50, height * 0.55, width * 0.90, height * 0.90)),
            DetectionItem(0, "person", 0.91, (width * 0.10, height * 0.15, width * 0.35, height * 0.90)),
        ]
        detections = sort_detections(
            [item for item in candidates if item.confidence >= request.confidence]
        )

    return DetectionResult(
        image_path=request.image_path,
        image_size=(width, height),
        confidence_threshold=float(request.confidence),
        model_name=model_name,
        detections=detections,
    )


# ---------------------------------------------------------------------------
# 워커 스레드
# ---------------------------------------------------------------------------
class DetectionWorker(QThread):
    """run() 안에서만 모델 로딩·추론. 결과는 시그널로만 전달한다."""

    progress = pyqtSignal(int)
    status_message = pyqtSignal(str)
    result_ready = pyqtSignal(object)  # DetectionResult (QThread.finished 와 이름 충돌 방지)
    failed = pyqtSignal(object)        # AppError
    cancelled = pyqtSignal()

    def __init__(
        self,
        request: DetectionRequest,
        model_path: Path,
        use_mock: bool,
        model_cache: dict[str, Any],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.request = request
        self.model_path = model_path
        self.use_mock = use_mock
        self.model_cache = model_cache  # 컨트롤러와 공유하는 {경로: YOLO 모델}

    # --- 헬퍼 -------------------------------------------------------------
    def _stop_if_requested(self) -> bool:
        if self.isInterruptionRequested():
            self.status_message.emit("객체 검출이 중단되었습니다.")
            self.cancelled.emit()
            return True
        return False

    def _fail(self, code: str, message: str, detail: str = "") -> None:
        self.status_message.emit(message)
        self.failed.emit(AppError(code, message, detail))

    # --- 실행 -------------------------------------------------------------
    def run(self) -> None:
        if not Path(self.request.image_path).is_file():
            self._fail(
                ErrorCode.IMAGE_NOT_FOUND,
                "이미지 파일을 찾을 수 없습니다.",
                self.request.image_path,
            )
            return
        if self.use_mock:
            self._run_mock()
        else:
            self._run_yolo()

    def _run_mock(self) -> None:
        self.status_message.emit("[Mock] 객체 검출 중...")
        for value in (20, 50, 80):
            if self._stop_if_requested():
                return
            time.sleep(MOCK_STEP_SECONDS)
            self.progress.emit(value)
        if self._stop_if_requested():
            return
        result = build_mock_result(self.request, f"mock:{self.model_path.name}")
        self.progress.emit(100)
        self.status_message.emit(f"[Mock] 검출 완료: {result.count}개")
        self.result_ready.emit(result)

    def _run_yolo(self) -> None:
        self.progress.emit(10)
        if self._stop_if_requested():
            return

        # 1) 모델 준비: 자동 다운로드를 막기 위해 파일 존재를 먼저 확인
        if not self.model_path.is_file():
            self._fail(
                ErrorCode.MODEL_NOT_FOUND,
                "모델 파일(yolo11n.pt)을 찾을 수 없습니다.",
                str(self.model_path),
            )
            return

        cache_key = str(self.model_path.resolve())
        model = self.model_cache.get(cache_key)
        if model is None:
            self.status_message.emit("모델 불러오는 중...")
            try:
                from ultralytics import YOLO

                model = YOLO(str(self.model_path))
            except Exception as exc:  # ImportError 포함
                self._fail(ErrorCode.MODEL_LOAD_FAILED, "모델을 불러오지 못했습니다.", str(exc))
                return
            self.model_cache[cache_key] = model
        self.progress.emit(40)
        if self._stop_if_requested():
            return

        # 2) 추론
        self.status_message.emit("객체 검출 중...")
        try:
            outputs = model.predict(
                source=self.request.image_path,
                conf=self.request.confidence,
                verbose=False,
            )
        except Exception as exc:
            self._fail(ErrorCode.INFERENCE_FAILED, "객체 검출 중 오류가 발생했습니다.", str(exc))
            return
        self.progress.emit(80)
        if self._stop_if_requested():
            return

        # 3) 결과 정리
        try:
            if not outputs:
                raise ValueError("추론 결과가 비어 있습니다.")
            result = parse_yolo_result(outputs[0], self.request, self.model_path.name)
        except Exception as exc:
            self._fail(ErrorCode.INFERENCE_FAILED, "검출 결과를 해석하지 못했습니다.", str(exc))
            return
        if self._stop_if_requested():
            return
        self.progress.emit(100)
        self.status_message.emit(f"검출 완료: {result.count}개")
        self.result_ready.emit(result)


# ---------------------------------------------------------------------------
# 공개 컨트롤러
# ---------------------------------------------------------------------------
class DetectorController(QObject):
    """GUI 쪽에서 사용하는 검출 창구 (CONTRACT.md §4 B)."""

    started = pyqtSignal()
    progress = pyqtSignal(int)
    status_message = pyqtSignal(str)
    finished = pyqtSignal(object)  # DetectionResult
    cancelled = pyqtSignal()
    failed = pyqtSignal(object)    # AppError

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_NAME,
        use_mock: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_path = Path(model_path)
        self.use_mock = use_mock
        self.worker: DetectionWorker | None = None
        self._model_cache: dict[str, Any] = {}

    def start(self, request: DetectionRequest) -> bool:
        if self.is_running():
            self.failed.emit(
                AppError(ErrorCode.DETECTION_ALREADY_RUNNING, "이미 객체 검출이 진행 중입니다.")
            )
            return False

        worker = DetectionWorker(request, self.model_path, self.use_mock, self._model_cache)
        worker.progress.connect(self.progress)
        worker.status_message.connect(self.status_message)
        worker.result_ready.connect(self.finished)
        worker.failed.connect(self.failed)
        worker.cancelled.connect(self.cancelled)
        worker.finished.connect(lambda w=worker: self._on_worker_finished(w))

        self.worker = worker
        self.progress.emit(0)
        self.started.emit()
        worker.start()
        return True

    def _on_worker_finished(self, worker: DetectionWorker) -> None:
        if self.worker is worker:
            self.worker = None
        worker.deleteLater()

    def cancel(self) -> None:
        if self.is_running():
            self.status_message.emit("검출 중단 요청...")
            self.worker.requestInterruption()

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def set_model_path(self, path: str | Path) -> None:
        new_path = Path(path)
        if new_path != self.model_path:
            self.model_path = new_path
            self._model_cache.clear()

    def shutdown(self, timeout_ms: int = 3000) -> None:
        worker = self.worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait(timeout_ms)
