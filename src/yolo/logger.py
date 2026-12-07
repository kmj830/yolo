"""성공·실패 기록을 JSONL 파일(한 줄에 JSON 1건)로 남기는 모듈.

담당: 김민중 (C)
참고 수업: lec_12 파일 입출력 (open, 'a'/'r', encoding='utf-8', pathlib.Path)
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from yolo.models import (
    DEFAULT_LOG_PATH,
    VALID_LOG_ACTIONS,
    VALID_LOG_STATUSES,
    LogEntry,
)


def record_event(
    action: str,
    status: str,
    *,
    message: str,
    count: int | None = None,
    image_path: str | None = None,
    output_path: str | None = None,
    error_code: str | None = None,
    detail: str = "",
    log_path: str | Path = DEFAULT_LOG_PATH,
) -> LogEntry:
    """성공 또는 실패 이벤트를 로그 파일 끝에 추가('a')한다."""
    if action not in VALID_LOG_ACTIONS:
        raise ValueError(f"지원하지 않는 action입니다: {action}")
    if status not in VALID_LOG_STATUSES:
        raise ValueError(f"지원하지 않는 status입니다: {status}")

    entry = LogEntry(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        action=action,
        status=status,
        message=message,
        count=count,
        image_path=image_path,
        output_path=output_path,
        error_code=error_code,
        detail=detail,
    )

    path = Path(log_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
    except OSError:
        # 로그 파일 쓰기 실패로 GUI 앱 전체가 종료되지 않도록 보호
        pass

    return entry


def read_events(log_path: str | Path = DEFAULT_LOG_PATH) -> list[LogEntry]:
    """로그 파일을 줄 단위로 읽어 LogEntry 목록을 반환한다."""
    path = Path(log_path)
    if not path.is_file():
        return []

    entries: list[LogEntry] = []
    try:
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                text = line.strip()
                if not text:
                    continue
                entry = _parse_log_line(text)
                if entry is not None:
                    entries.append(entry)
    except (OSError, UnicodeError):
        return []

    return entries


def _parse_log_line(line: str) -> LogEntry | None:
    """손상된 로그 1줄이 있어도 전체 요약이 깨지지 않도록 안전하게 파싱한다."""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError:
        return None

    if not isinstance(raw, dict):
        return None

    timestamp = raw.get("timestamp")
    action = raw.get("action")
    status = raw.get("status")
    message = raw.get("message")
    if not all(isinstance(v, str) for v in (timestamp, action, status, message)):
        return None

    count = raw.get("count")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int)):
        count = None

    return LogEntry(
        timestamp=timestamp,
        action=action,
        status=status,
        message=message,
        count=count,
        image_path=raw.get("image_path") if isinstance(raw.get("image_path"), str) else None,
        output_path=raw.get("output_path") if isinstance(raw.get("output_path"), str) else None,
        error_code=raw.get("error_code") if isinstance(raw.get("error_code"), str) else None,
        detail=raw.get("detail") if isinstance(raw.get("detail"), str) else "",
    )
