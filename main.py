"""루트 실행 파일: python main.py / python main.py --summary."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from yolo.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
