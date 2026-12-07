"""A(이유창), B(박근호), C(김민중)가 함께 사용하는 공통 데이터 계약.

수업 범위(Python dataclass, pathlib)에 맞춰 단순하고 읽기 쉽게 구성했습니다.
모든 좌표는 원본 이미지 픽셀 기준 (x1, y1, x2, y2), 크기는 (width, height)입니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION: int = 1
DEFAULT_MODEL_NAME: str = "yolo11n.pt"
DEFAULT_CONFIDENCE: float = 0.25
MIN_CONFIDENCE: float = 0.0
MAX_CONFIDENCE: float = 1.0
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)
DEFAULT_LOG_PATH: Path = Path("data/app_log.jsonl")
EMPTY_DETECTION_TEXT: str = "검출 0개"

VALID_LOG_ACTIONS: tuple[str, ...] = ("open_image", "detect", "save", "restore")
VALID_LOG_STATUSES: tuple[str, ...] = ("success", "error")


class ErrorCode:
    """모듈 간 오류를 일관되게 구분하기 위한 오류 코드 상수."""

    # A (이유창): 입력 검증 오류
    NO_IMAGE_SELECTED = "NO_IMAGE_SELECTED"
    IMAGE_NOT_FOUND = "IMAGE_NOT_FOUND"
    UNSUPPORTED_IMAGE_FORMAT = "UNSUPPORTED_IMAGE_FORMAT"
    CORRUPTED_IMAGE = "CORRUPTED_IMAGE"
    INVALID_CONFIDENCE = "INVALID_CONFIDENCE"

    # B (박근호): 모델 / 추론 오류
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    DETECTION_ALREADY_RUNNING = "DETECTION_ALREADY_RUNNING"
    DETECTION_CANCELLED = "DETECTION_CANCELLED"

    # C (김민중): 저장 / 복원 오류
    SAVE_FAILED = "SAVE_FAILED"
    LOAD_FAILED = "LOAD_FAILED"
    INVALID_JSON_FORMAT = "INVALID_JSON_FORMAT"
    RESTORE_IMAGE_MISSING = "RESTORE_IMAGE_MISSING"


@dataclass(frozen=True)
class AppError:
    """GUI 알림과 로그 기록에 공통으로 사용하는 오류 객체."""

    code: str
    message: str      # 사용자에게 QMessageBox/상태바로 보여줄 한국어 문구
    detail: str = ""  # 로그에 남길 상세 예외 문자열


class AppException(Exception):
    """저장·복원 같은 일반 함수에서 AppError를 전달할 때 사용하는 예외."""

    def __init__(self, error: AppError) -> None:
        super().__init__(error.message)
        self.error = error


@dataclass(frozen=True)
class DetectionRequest:
    """A -> B 입력 계약."""

    image_path: str    # 유효성 검사를 통과한 이미지 파일 경로
    confidence: float  # 0.0 <= confidence <= 1.0


@dataclass(frozen=True)
class DetectionItem:
    """검출된 객체 1개. bbox는 원본 이미지 픽셀 기준 (x1, y1, x2, y2)."""

    class_id: int
    class_name: str
    confidence: float                        # 0.0 <= confidence <= 1.0
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class DetectionResult:
    """B -> C 결과 계약 및 C -> 앱 JSON 복원 결과."""

    image_path: str
    image_size: tuple[int, int]              # (width, height) — numpy (h, w) 주의
    confidence_threshold: float
    model_name: str                          # 예: "yolo11n.pt"
    detections: tuple[DetectionItem, ...]    # confidence 내림차순, 0개면 ()
    saved_at: str | None = None              # ISO-8601 문자열 (저장 시 C가 채움)

    @property
    def count(self) -> int:
        return len(self.detections)


@dataclass(frozen=True)
class LogEntry:
    """성공/실패 기록 1줄 (data/app_log.jsonl)."""

    timestamp: str
    action: str
    status: str
    message: str
    count: int | None = None
    image_path: str | None = None
    output_path: str | None = None
    error_code: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class SummaryStats:
    """GUI '상태 요약'과 'python main.py --summary'가 함께 사용하는 요약 값."""

    total_events: int
    detect_success_count: int
    detect_error_count: int
    save_success_count: int
    restore_success_count: int
    total_error_count: int
    total_detected_objects: int
    last_detection_count: int | None
