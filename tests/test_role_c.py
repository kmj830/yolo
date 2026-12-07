"""역할 C (김민중) 모듈 단위 테스트: storage, logger, summary, ui_result, CLI --summary."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PyQt5.QtGui import QColor, QImage
from PyQt5.QtWidgets import QApplication, QMessageBox, QSizePolicy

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
from yolo.ui_result import ResultPanel, choose_save_json_path


def _make_sample_image(path: Path, width: int = 320, height: int = 240) -> Path:
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(240, 240, 240))
    ok = image.save(str(path), "PNG")
    assert ok, f"샘플 이미지 생성 실패: {path}"
    return path


class TestStorage(unittest.TestCase):
    def test_save_and_restore_roundtrip_sorted_with_tiebreak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img = _make_sample_image(tmp_dir / "street.png", 640, 480)
            out_json = tmp_dir / "result.json"

            # 낮은 신뢰도와 동률 class_id 역순으로 넣어 정렬 규칙 검증
            result = DetectionResult(
                image_path=str(img),
                image_size=(640, 480),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(
                    DetectionItem(5, "bus", 0.72, (320.0, 100.0, 500.0, 280.0)),
                    DetectionItem(2, "car", 0.72, (100.0, 120.0, 300.0, 260.0)),
                    DetectionItem(0, "person", 0.91, (20.0, 30.0, 90.0, 220.0)),
                ),
            )

            save_result(result, out_json)
            restored = load_result(out_json)

            self.assertEqual(restored.count, 3)
            self.assertEqual(restored.image_size, (640, 480))
            self.assertEqual(
                [d.class_name for d in restored.detections],
                ["person", "car", "bus"],
            )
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

    def test_moved_image_resolved_from_json_folder(self) -> None:
        """PC나 폴더가 바뀌어 절대경로가 깨져도 JSON 같은 폴더의 이미지를 복원한다."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            moved_img = _make_sample_image(tmp_dir / "photo.png")
            out_json = tmp_dir / "photo.json"

            result = DetectionResult(
                image_path="/nonexistent/old_pc/photo.png",
                image_size=(320, 240),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(),
            )
            save_result(result, out_json)
            restored = load_result(out_json)
            self.assertEqual(Path(restored.image_path).resolve(), moved_img.resolve())

    def test_invalid_json_raises_app_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(AppException) as ctx:
                load_result(bad)
            self.assertEqual(ctx.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

    def test_invalid_or_bool_schema_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for value in (999, True, "1", None):
                bad = Path(tmp) / "bad_ver.json"
                bad.write_text(json.dumps({"schema_version": value}), encoding="utf-8")
                with self.assertRaises(AppException) as ctx:
                    load_result(bad, verify_image=False)
                self.assertEqual(ctx.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

    def test_count_mismatch_and_out_of_bounds_bbox_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = {
                "schema_version": 1,
                "image_path": "a.png",
                "image_size": [320, 240],
                "confidence_threshold": 0.25,
                "model_name": "yolo11n.pt",
                "count": 5,
                "detections": [],
            }
            p1 = Path(tmp) / "mismatch.json"
            p1.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaises(AppException) as ctx:
                load_result(p1, verify_image=False)
            self.assertEqual(ctx.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

            bad_box = dict(
                base,
                count=1,
                detections=[
                    {"class_id": 0, "class_name": "person", "confidence": 0.9, "bbox": [-5, 10, 50, 50]}
                ],
            )
            p2 = Path(tmp) / "neg_box.json"
            p2.write_text(json.dumps(bad_box), encoding="utf-8")
            with self.assertRaises(AppException) as ctx2:
                load_result(p2, verify_image=False)
            self.assertEqual(ctx2.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

            over_box = dict(
                base,
                count=1,
                detections=[
                    {"class_id": 0, "class_name": "person", "confidence": 0.9, "bbox": [10, 10, 500, 50]}
                ],
            )
            p3 = Path(tmp) / "over_box.json"
            p3.write_text(json.dumps(over_box), encoding="utf-8")
            with self.assertRaises(AppException) as ctx3:
                load_result(p3, verify_image=False)
            self.assertEqual(ctx3.exception.error.code, ErrorCode.INVALID_JSON_FORMAT)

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
    def test_invalid_action_or_status_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "app_log.jsonl"
            with self.assertRaises(ValueError):
                record_event("unknown", "success", message="x", log_path=log_file)
            with self.assertRaises(ValueError):
                record_event("detect", "maybe", message="x", log_path=log_file)

    def test_gui_and_cli_summary_outputs_are_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "app_log.jsonl"
            record_event("detect", "success", message="성공", count=3, log_path=log_file)
            record_event("detect", "error", message="모델 없음", error_code=ErrorCode.MODEL_NOT_FOUND, log_path=log_file)
            record_event("save", "success", message="저장", output_path="한글결과.json", log_path=log_file)
            record_event("detect", "success", message="0개", count=0, log_path=log_file)
            record_event("restore", "success", message="복원", count=3, log_path=log_file)

            with open(log_file, "a", encoding="utf-8") as file:
                file.write("broken line\n")

            self.assertEqual(len(read_events(log_file)), 5)

            stats = get_summary(log_file)
            self.assertEqual(stats.total_events, 5)
            self.assertEqual(stats.detect_success_count, 2)
            self.assertEqual(stats.detect_error_count, 1)
            self.assertEqual(stats.save_success_count, 1)
            self.assertEqual(stats.restore_success_count, 1)
            self.assertEqual(stats.total_error_count, 1)
            self.assertEqual(stats.total_detected_objects, 3)
            self.assertEqual(stats.last_detection_count, 0)

            gui_text = format_summary(stats)
            buf = io.StringIO()
            with redirect_stdout(buf):
                exit_code = app_main(["--summary", "--log-path", str(log_file)])
            self.assertEqual(exit_code, 0)
            self.assertEqual(buf.getvalue().strip(), gui_text.strip())


class TestResultPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])

    def test_render_highlight_zero_detection_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img1 = _make_sample_image(tmp_dir / "one.png", 320, 240)
            img2 = _make_sample_image(tmp_dir / "zero.png", 320, 240)

            panel = ResultPanel()
            panel.resize(700, 560)
            self.assertEqual(panel.image_label.sizePolicy().horizontalPolicy(), QSizePolicy.Ignored)

            selected_rows: list[int] = []
            panel.detection_selected.connect(selected_rows.append)

            res_found = DetectionResult(
                image_path=str(img1),
                image_size=(320, 240),
                confidence_threshold=0.25,
                model_name="yolo11n.pt",
                detections=(
                    DetectionItem(0, "person", 0.95, (10.0, 10.0, 120.0, 200.0)),
                    DetectionItem(2, "car", 0.80, (150.0, 80.0, 300.0, 210.0)),
                ),
            )
            panel.display_result(res_found)
            self.assertEqual(panel.detection_list.count(), 2)
            self.assertIn("검출 2개", panel.status_label.text())
            unselected_img = panel._rendered_pixmap.toImage()
            self.assertNotEqual(unselected_img, panel._source_pixmap.toImage())

            # 목록 0번 선택 시 시그널 발생 + 상자 강조로 픽셀 변화
            panel.detection_list.setCurrentRow(0)
            self.assertEqual(selected_rows, [0])
            self.assertNotEqual(panel._rendered_pixmap.toImage(), unselected_img)

            # 창 확대 후 축소해도 오류 없이 비율 스케일 유지
            panel.resize(1100, 820)
            panel.resize(480, 400)
            self.assertIsNotNone(panel.image_label.pixmap())

            # 이어서 0개 검출 결과 표시: 이전 상자·목록 제거 + "검출 0개" 표시
            res_empty = DetectionResult(
                image_path=str(img2),
                image_size=(320, 240),
                confidence_threshold=0.9,
                model_name="yolo11n.pt",
                detections=(),
            )
            panel.display_result(res_empty)
            self.assertEqual(panel.detection_list.count(), 0)
            self.assertEqual(panel.status_label.text(), EMPTY_DETECTION_TEXT)
            self.assertEqual(panel._rendered_pixmap.toImage(), panel._source_pixmap.toImage())

            # show_image_only 호출 시 current_result 초기화
            panel.show_image_only(str(img1))
            self.assertIsNone(panel.current_result())
            self.assertEqual(panel.detection_list.count(), 0)

            panel.clear()
            self.assertIsNone(panel.current_result())

    def test_overwrite_confirmation_dialog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "exists.json"
            existing.write_text("{}", encoding="utf-8")

            with (
                patch("yolo.ui_result.QFileDialog.getSaveFileName", return_value=(str(existing), "JSON files (*.json)")),
                patch("yolo.ui_result.QMessageBox.question", return_value=QMessageBox.No) as mock_q,
            ):
                self.assertIsNone(choose_save_json_path(None, existing))
                mock_q.assert_called_once()

            with (
                patch("yolo.ui_result.QFileDialog.getSaveFileName", return_value=(str(existing), "JSON files (*.json)")),
                patch("yolo.ui_result.QMessageBox.question", return_value=QMessageBox.Yes) as mock_q,
            ):
                self.assertEqual(choose_save_json_path(None, existing), existing)
                mock_q.assert_called_once()


if __name__ == "__main__":
    unittest.main()
