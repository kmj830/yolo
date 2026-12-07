"""역할 C (김민중) 모듈 단위 테스트: storage, logger, summary, ui_result."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from PyQt5.QtGui import QColor, QImage
from PyQt5.QtWidgets import QApplication

from yolo.app import main as app_main
from yolo.logger import read_events, record_event
from yolo.models import (
    EMPTY_DETECTION_TEXT,
    AppException,
    DetectionItem,
    DetectionResult,
    ErrorCode,
)
from yolo.storage import load_result, save_result
from yolo.summary import format_summary, get_summary
from yolo.ui_result import ResultPanel


def _make_sample_image(path: Path, width: int = 320, height: int = 240) -> Path:
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(240, 240, 240))
    ok = image.save(str(path), "PNG")
    assert ok, f"샘플 이미지 생성 실패: {path}"
    return path


class TestStorage(unittest.TestCase):
    def test_save_and_restore_roundtrip_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img = _make_sample_image(tmp_dir / "street.png", 640, 480)
            out_json = tmp_dir / "result.json"

            # 일부러 낮은 신뢰도를 먼저 넣어 정렬 규칙 확인
            result = DetectionResult(
                image_path=str(img),
                image_size=(640, 480),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(
                    DetectionItem(2, "car", 0.72, (100.0, 120.0, 300.0, 260.0)),
                    DetectionItem(0, "person", 0.91, (20.0, 30.0, 90.0, 220.0)),
                ),
            )

            save_result(result, out_json)
            restored = load_result(out_json)

            self.assertEqual(restored.count, 2)
            self.assertEqual(restored.image_size, (640, 480))
            self.assertEqual(restored.detections[0].class_name, "person")
            self.assertEqual(restored.detections[1].class_name, "car")
            self.assertIsNotNone(restored.saved_at)

    def test_save_and_restore_zero_detections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img = _make_sample_image(tmp_dir / "empty.png")
            out_json = tmp_dir / "empty.json"

            result = DetectionResult(
                image_path=str(img),
                image_size=(320, 240),
                confidence_threshold=0.8,
                model_name="yolo11n.pt",
                detections=(),
            )
            save_result(result, out_json)
            restored = load_result(out_json)
            self.assertEqual(restored.count, 0)
            self.assertEqual(restored.detections, ())

    def test_invalid_json_raises_app_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(AppException) as ctx:
                load_result(bad)
            self.assertEqual(ctx.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

    def test_invalid_schema_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "old.json"
            bad.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
            with self.assertRaises(AppException) as ctx:
                load_result(bad)
            self.assertEqual(ctx.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

    def test_missing_image_raises_restore_image_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "orphan.json"
            result = DetectionResult(
                image_path=str(tmp_dir / "deleted.png"),
                image_size=(320, 240),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(),
            )
            save_result(result, out_json)
            with self.assertRaises(AppException) as ctx:
                load_result(out_json)
            self.assertEqual(ctx.exception.error.code, ErrorCode.RESTORE_IMAGE_MISSING)


class TestLoggerAndSummary(unittest.TestCase):
    def test_summary_matches_recorded_events_and_skips_bad_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "app_log.jsonl"
            record_event("detect", "success", message="ok", count=3, log_path=log_file)
            record_event("detect", "error", message="no model", error_code=ErrorCode.MODEL_NOT_FOUND, log_path=log_file)
            record_event("save", "success", message="saved", output_path="a.json", log_path=log_file)
            record_event("detect", "success", message="zero", count=0, log_path=log_file)
            record_event("restore", "success", message="restored", count=3, log_path=log_file)

            # 손상된 로그 1줄 추가
            with open(log_file, "a", encoding="utf-8") as file:
                file.write("broken line\n")

            events = read_events(log_file)
            self.assertEqual(len(events), 5)

            stats = get_summary(log_file)
            self.assertEqual(stats.total_events, 5)
            self.assertEqual(stats.detect_success_count, 2)
            self.assertEqual(stats.detect_error_count, 1)
            self.assertEqual(stats.save_success_count, 1)
            self.assertEqual(stats.restore_success_count, 1)
            self.assertEqual(stats.total_error_count, 1)
            self.assertEqual(stats.total_detected_objects, 3)
            self.assertEqual(stats.last_detection_count, 0)

            text = format_summary(stats)
            self.assertIn("검출 성공: 2건 (실패 1건)", text)
            self.assertIn("누적 검출 객체: 3개", text)
            self.assertEqual(app_main(["--summary", "--log-path", str(log_file)]), 0)


class TestResultPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_zero_detection_clears_previous_boxes_and_shows_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img1 = _make_sample_image(tmp_dir / "one.png", 200, 150)
            img2 = _make_sample_image(tmp_dir / "zero.png", 200, 150)

            panel = ResultPanel()
            panel.resize(600, 500)

            res_found = DetectionResult(
                image_path=str(img1),
                image_size=(200, 150),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(DetectionItem(0, "person", 0.95, (10.0, 10.0, 100.0, 120.0)),),
            )
            panel.display_result(res_found)
            self.assertEqual(panel.detection_list.count(), 1)
            self.assertIn("검출 1개", panel.status_label.text())

            # 이어서 0개 검출 결과 표시: 이전 상자·목록 제거 + "검출 0개" 표시
            res_empty = DetectionResult(
                image_path=str(img2),
                image_size=(200, 150),
                confidence_threshold=0.9,
                model_name="yolo11n.pt",
                detections=(),
            )
            panel.display_result(res_empty)
            self.assertEqual(panel.detection_list.count(), 0)
            self.assertEqual(panel.status_label.text(), EMPTY_DETECTION_TEXT)
            # 원본 픽셀과 렌더링 픽셀이 동일해야 이전 상자가 남지 않은 것
            self.assertEqual(
                panel._rendered_pixmap.toImage(),
                panel._source_pixmap.toImage(),
            )


if __name__ == "__main__":
    unittest.main()
