"""CLI(--summary)와 PyQt5 GUI 실행을 분기하는 앱 진입점.

담당: 김민중 (C)
- python main.py --summary -> GUI 메뉴 '상태 요약'과 같은 get_summary()/format_summary() 호출
- python main.py           -> PyQt5 MainWindow 실행
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yolo.models import DEFAULT_LOG_PATH, DEFAULT_MODEL_NAME
from yolo.summary import format_summary, get_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yolo",
        description="YOLO11n 객체 검출 도구 (PyQt5)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="GUI를 열지 않고 저장된 실행·검출 상태 요약을 출력합니다.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=f"로그 JSONL 파일 경로 (기본값: {DEFAULT_LOG_PATH})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"YOLO11n 모델 파일 경로 (기본값: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="실제 모델 대신 Mock 검출 워커로 실행합니다.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.summary:
        stats = get_summary(args.log_path)
        print(format_summary(stats))
        return 0

    try:
        from PyQt5.QtWidgets import QApplication
        from yolo.main_window import MainWindow
    except ModuleNotFoundError as exc:
        print(
            f"[안내] GUI 실행에 필요한 모듈이 아직 없습니다: {exc.name}\n"
            "이유창(ui_input.py, main_window.py) / 박근호(detector.py) 모듈을 병합한 뒤 다시 실행하세요.\n"
            "상태 요약은 'uv run python main.py --summary'로 지금 바로 확인할 수 있습니다.",
            file=sys.stderr,
        )
        return 1

    app = QApplication(sys.argv)
    window = MainWindow(
        model_path=args.model,
        log_path=args.log_path,
        use_mock=args.mock,
    )
    window.show()
    return app.exec_()
