"""검출 결과(DetectionResult)를 JSON으로 저장하고 복원하는 모듈.

담당: 김민중 (C)
참고 수업: lec_12 파일 입출력 (open, encoding='utf-8', OSError/UnicodeError 처리)
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from yolo.models import (
    MAX_CONFIDENCE,
    MIN_CONFIDENCE,
    SCHEMA_VERSION,
    AppError,
    AppException,
    DetectionItem,
    DetectionResult,
    ErrorCode,
)


def result_to_dict(result: DetectionResult) -> dict[str, Any]:
    """DetectionResult를 JSON 직렬화용 dict로 변환한다."""
    saved_at = result.saved_at or datetime.now().isoformat(timespec="seconds")
    sorted_items = _sort_detections(result.detections)

    return {
        "schema_version": SCHEMA_VERSION,
        "saved_at": saved_at,
        "image_path": result.image_path,
        "image_size": [int(result.image_size[0]), int(result.image_size[1])],
        "confidence_threshold": round(float(result.confidence_threshold), 4),
        "model_name": result.model_name,
        "count": len(sorted_items),
        "detections": [
            {
                "class_id": int(item.class_id),
                "class_name": item.class_name,
                "confidence": round(float(item.confidence), 4),
                "bbox": [round(float(v), 2) for v in item.bbox],
            }
            for item in sorted_items
        ],
    }


def save_result(result: DetectionResult, output_path: str | Path) -> Path:
    """검출 결과를 UTF-8 JSON 파일로 저장한다.

    GUI에서는 이 함수를 호출하기 전에 기존 파일 덮어쓰기 확인(QMessageBox.question)을 수행한다.
    """
    path = Path(output_path)
    payload = result_to_dict(result)
    temp_path = path.with_name(path.name + ".tmp")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
        temp_path.replace(path)
    except OSError as exc:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise AppException(
            AppError(
                code=ErrorCode.SAVE_FAILED,
                message=f"결과 파일을 저장하지 못했습니다: {path.name}",
                detail=str(exc),
            )
        ) from exc

    return path


def load_result(
    input_path: str | Path,
    *,
    verify_image: bool = True,
) -> DetectionResult:
    """저장된 JSON 파일을 검증하며 읽어 DetectionResult로 복원한다."""
    path = Path(input_path)
    if not path.is_file():
        raise AppException(
            AppError(
                code=ErrorCode.LOAD_FAILED,
                message=f"저장된 결과 파일을 찾을 수 없습니다: {path.name}",
                detail=str(path),
            )
        )

    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)
    except (OSError, UnicodeError) as exc:
        raise AppException(
            AppError(
                code=ErrorCode.LOAD_FAILED,
                message=f"결과 파일을 읽지 못했습니다: {path.name}",
                detail=str(exc),
            )
        ) from exc
    except json.JSONDecodeError as exc:
        raise AppException(
            AppError(
                code=ErrorCode.INVALID_JSON_FORMAT,
                message="올바른 JSON 파일이 아닙니다.",
                detail=str(exc),
            )
        ) from exc

    parsed = _validate_payload(raw)

    if verify_image:
        resolved_image = _resolve_image_path(parsed.image_path, json_path=path)
        if resolved_image is None:
            raise AppException(
                AppError(
                    code=ErrorCode.RESTORE_IMAGE_MISSING,
                    message=f"복원할 원본 이미지를 찾을 수 없습니다: {Path(parsed.image_path).name}",
                    detail=parsed.image_path,
                )
            )
        parsed = DetectionResult(
            image_path=str(resolved_image),
            image_size=parsed.image_size,
            confidence_threshold=parsed.confidence_threshold,
            model_name=parsed.model_name,
            detections=parsed.detections,
            saved_at=parsed.saved_at,
        )

    return parsed


def _validate_payload(raw: Any) -> DetectionResult:
    """외부 JSON 데이터를 경계에서 검증한다."""
    if not isinstance(raw, dict):
        raise _invalid_json("JSON 최상위 구조는 객체(dict)여야 합니다.")

    schema_version = raw.get("schema_version")
    if not _is_int(schema_version) or schema_version != SCHEMA_VERSION:
        raise _invalid_json(f"지원하지 않는 schema_version입니다: {schema_version!r}")

    image_path = raw.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        raise _invalid_json("image_path가 비어 있거나 문자열이 아닙니다.")

    model_name = raw.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise _invalid_json("model_name이 비어 있거나 문자열이 아닙니다.")

    saved_at = raw.get("saved_at")
    if saved_at is not None and not isinstance(saved_at, str):
        raise _invalid_json("saved_at은 문자열이어야 합니다.")

    image_size = raw.get("image_size")
    if (
        not isinstance(image_size, list)
        or len(image_size) != 2
        or not all(_is_int(v) and v > 0 for v in image_size)
    ):
        raise _invalid_json("image_size는 양의 정수 [width, height]여야 합니다.")
    width, height = int(image_size[0]), int(image_size[1])

    threshold = raw.get("confidence_threshold")
    if not _is_number(threshold) or not (MIN_CONFIDENCE <= float(threshold) <= MAX_CONFIDENCE):
        raise _invalid_json("confidence_threshold는 0.0~1.0 범위의 숫자여야 합니다.")

    raw_detections = raw.get("detections")
    if not isinstance(raw_detections, list):
        raise _invalid_json("detections는 리스트여야 합니다.")

    if "count" in raw:
        raw_count = raw["count"]
        if not _is_int(raw_count) or raw_count != len(raw_detections):
            raise _invalid_json("count 값이 detections 길이와 일치하지 않습니다.")

    items: list[DetectionItem] = []
    for index, item in enumerate(raw_detections):
        items.append(_validate_item(item, index, width=width, height=height))

    return DetectionResult(
        image_path=image_path,
        image_size=(width, height),
        confidence_threshold=float(threshold),
        model_name=model_name,
        detections=_sort_detections(items),
        saved_at=saved_at,
    )


def _validate_item(item: Any, index: int, *, width: int, height: int) -> DetectionItem:
    if not isinstance(item, dict):
        raise _invalid_json(f"detections[{index}]는 객체여야 합니다.")

    class_id = item.get("class_id")
    if not _is_int(class_id) or class_id < 0:
        raise _invalid_json(f"detections[{index}].class_id가 올바르지 않습니다.")

    class_name = item.get("class_name")
    if not isinstance(class_name, str) or not class_name.strip():
        raise _invalid_json(f"detections[{index}].class_name이 올바르지 않습니다.")

    confidence = item.get("confidence")
    if not _is_number(confidence) or not (MIN_CONFIDENCE <= float(confidence) <= MAX_CONFIDENCE):
        raise _invalid_json(f"detections[{index}].confidence가 0.0~1.0 범위를 벗어났습니다.")

    bbox = item.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
        raise _invalid_json(f"detections[{index}].bbox는 숫자 4개 [x1, y1, x2, y2]여야 합니다.")

    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if x1 >= x2 or y1 >= y2:
        raise _invalid_json(f"detections[{index}].bbox 좌표가 올바르지 않습니다(x1<x2, y1<y2).")
    if x1 < 0 or y1 < 0 or x2 > width + 1 or y2 > height + 1:
        raise _invalid_json(f"detections[{index}].bbox 좌표가 이미지 크기를 벗어났습니다.")

    return DetectionItem(
        class_id=int(class_id),
        class_name=class_name,
        confidence=float(confidence),
        bbox=(x1, y1, x2, y2),
    )


def _resolve_image_path(stored_path: str, *, json_path: Path) -> Path | None:
    """PC나 폴더 위치가 바뀌었을 때도 같은 폴더/작업 디렉터리에서 이미지를 보조 탐색한다."""
    candidate = Path(stored_path)
    search_list = [
        candidate,
        Path.cwd() / candidate,
        json_path.parent / candidate.name,
    ]
    for path in search_list:
        if path.is_file():
            return path.resolve()
    return None


def _sort_detections(items: list[DetectionItem] | tuple[DetectionItem, ...]) -> tuple[DetectionItem, ...]:
    """confidence 내림차순, 동률 시 class_id 오름차순으로 정렬한다."""
    return tuple(sorted(items, key=lambda d: (-d.confidence, d.class_id)))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _invalid_json(detail: str) -> AppException:
    return AppException(
        AppError(
            code=ErrorCode.INVALID_JSON_FORMAT,
            message="저장된 JSON 결과 형식이 올바르지 않습니다.",
            detail=detail,
        )
    )
