"""GUI 메뉴 '상태 요약'과 CLI 'python main.py --summary'가 함께 사용하는 요약 모듈.

담당: 김민중 (C)
두 경로 모두 get_summary()와 format_summary()를 그대로 호출해 같은 개수를 보장합니다.
"""

from __future__ import annotations

from pathlib import Path

from yolo.logger import read_events
from yolo.models import DEFAULT_LOG_PATH, SummaryStats


def get_summary(log_path: str | Path = DEFAULT_LOG_PATH) -> SummaryStats:
    """로그 파일을 읽어 실행/저장/복원/오류/검출 객체 개수를 집계한다."""
    events = read_events(log_path)

    detect_success = 0
    detect_error = 0
    save_success = 0
    restore_success = 0
    total_error = 0
    total_objects = 0
    last_count: int | None = None

    for event in events:
        if event.status == "error":
            total_error += 1
            if event.action == "detect":
                detect_error += 1
            continue

        if event.action == "detect":
            detect_success += 1
            if event.count is not None:
                total_objects += event.count
                last_count = event.count
        elif event.action == "save":
            save_success += 1
        elif event.action == "restore":
            restore_success += 1

    return SummaryStats(
        total_events=len(events),
        detect_success_count=detect_success,
        detect_error_count=detect_error,
        save_success_count=save_success,
        restore_success_count=restore_success,
        total_error_count=total_error,
        total_detected_objects=total_objects,
        last_detection_count=last_count,
    )


def format_summary(stats: SummaryStats) -> str:
    """SummaryStats를 GUI 대화상자와 터미널에 공통으로 출력할 문자열로 만든다."""
    last_text = "없음" if stats.last_detection_count is None else f"{stats.last_detection_count}개"
    lines = [
        "[YOLO 객체 검출 도구 · 상태 요약]",
        f"- 전체 기록: {stats.total_events}건",
        f"- 검출 성공: {stats.detect_success_count}건 (실패 {stats.detect_error_count}건)",
        f"- 누적 검출 객체: {stats.total_detected_objects}개",
        f"- 최근 검출 객체: {last_text}",
        f"- JSON 저장: {stats.save_success_count}건",
        f"- JSON 복원: {stats.restore_success_count}건",
        f"- 전체 오류: {stats.total_error_count}건",
    ]
    return "\n".join(lines)
