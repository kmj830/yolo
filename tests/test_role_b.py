"""역할 B (박근호) detector 모듈 테스트: 좌표 변환, 정렬, 오류 코드, Mock 비동기 흐름."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QEventLoop, QTimer
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtWidgets import QApplication

from yolo.detector import (
    DetectorController,
    clamp_bbox,
    parse_yolo_result,
    sort_detections,
)
from yolo.models import AppError, DetectionItem, DetectionRequest, DetectionResult, ErrorCode

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "yolo11n.pt"

try:
    import ultralytics  # noqa: F401

    HAS_ULTRALYTICS = True
except Exception:
    HAS_ULTRALYTICS = False


def _make_image(path: Path, width: int = 320, height: int = 240) -> Path:
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(200, 200, 200))
    assert image.save(str(path), "PNG")
    return path


class SignalRecorder:
    """컨트롤러 시그널을 모으고 종료 시그널까지 이벤트 루프를 돌린다."""

    def __init__(self, controller: DetectorController) -> None:
        self.controller = controller
        self.events: list[tuple[str, object]] = []
        self.loop = QEventLoop()
        controller.started.connect(lambda: self.events.append(("started", None)))
        controller.progress.connect(lambda v: self.events.append(("progress", v)))
        controller.status_message.connect(lambda m: self.events.append(("status", m)))
        for name in ("finished", "failed"):
            getattr(controller, name).connect(lambda obj, n=name: self._end(n, obj))
        controller.cancelled.connect(lambda: self._end("cancelled", None))

    def _end(self, name: str, obj: object) -> None:
        self.events.append((name, obj))
        if name != "failed" or not isinstance(obj, AppError) or obj.code != ErrorCode.DETECTION_ALREADY_RUNNING:
            self.loop.quit()

    def wait(self, timeout_ms: int = 30000) -> None:
        QTimer.singleShot(timeout_ms, self.loop.quit)
        self.loop.exec_()
        # QThread.finished 처리(참조 정리)까지 기다린다
        for _ in range(50):
            if self.controller.worker is None:
                break
            QApplication.processEvents()
            QThread_sleep(20)

    def of(self, name: str) -> list[object]:
        return [obj for n, obj in self.events if n == name]


def QThread_sleep(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec_()


class TestPureFunctions(unittest.TestCase):
    def test_sort_desc_with_class_id_tiebreak(self) -> None:
        items = [
            DetectionItem(5, "bus", 0.7, (0, 0, 1, 1)),
            DetectionItem(2, "car", 0.7, (0, 0, 1, 1)),
            DetectionItem(0, "person", 0.9, (0, 0, 1, 1)),
        ]
        self.assertEqual([i.class_id for i in sort_detections(items)], [0, 2, 5])
        self.assertIsInstance(sort_detections(items), tuple)

    def test_clamp_bbox(self) -> None:
        self.assertEqual(clamp_bbox([-5, -3, 700, 500], 640, 480), (0.0, 0.0, 640.0, 480.0))
        self.assertIsNone(clamp_bbox([700, 10, 800, 20], 640, 480))  # 완전히 밖
        self.assertIsNone(clamp_bbox([10, 10, 10, 20], 640, 480))    # 폭 0

    def test_parse_converts_hw_to_wh_and_sorts(self) -> None:
        fake = SimpleNamespace(
            orig_shape=(480, 640),  # (h, w)
            names={0: "person", 2: "car"},
            boxes=[
                SimpleNamespace(cls=[2.0], conf=[0.55], xyxy=[[600.0, 400.0, 900.0, 520.0]]),
                SimpleNamespace(cls=[0.0], conf=[0.91], xyxy=[[10.0, 20.0, 110.0, 220.0]]),
                SimpleNamespace(cls=[0.0], conf=[0.40], xyxy=[[700.0, 10.0, 800.0, 20.0]]),
            ],
        )
        result = parse_yolo_result(fake, DetectionRequest("a.jpg", 0.25), "yolo11n.pt")
        self.assertEqual(result.image_size, (640, 480))
        self.assertEqual([d.class_name for d in result.detections], ["person", "car"])
        self.assertEqual(result.detections[1].bbox, (600.0, 400.0, 640.0, 480.0))
        self.assertEqual(result.model_name, "yolo11n.pt")

    def test_parse_zero_boxes_is_empty_tuple(self) -> None:
        fake = SimpleNamespace(orig_shape=(100, 200), names={}, boxes=[])
        result = parse_yolo_result(fake, DetectionRequest("a.jpg", 0.5), "yolo11n.pt")
        self.assertEqual(result.detections, ())
        self.assertEqual(result.count, 0)


class TestControllerMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, controller: DetectorController, request: DetectionRequest) -> SignalRecorder:
        rec = SignalRecorder(controller)
        self.assertTrue(controller.start(request))
        rec.wait()
        return rec

    def test_mock_normal_without_model(self) -> None:
        img = _make_image(self.dir / "street.png", 320, 240)
        ctrl = DetectorController("no_such_model.pt", use_mock=True)
        rec = self._run(ctrl, DetectionRequest(str(img), 0.25))
        result = rec.of("finished")[0]
        self.assertIsInstance(result, DetectionResult)
        self.assertEqual(result.image_size, (320, 240))
        self.assertEqual([d.class_name for d in result.detections], ["person", "car"])
        for d in result.detections:
            x1, y1, x2, y2 = d.bbox
            self.assertTrue(0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240)
        self.assertEqual([v for v in rec.of("progress") if v], [20, 50, 80, 100])
        self.assertEqual(len(rec.of("started")), 1)
        self.assertIsNone(ctrl.worker)
        self.assertFalse(ctrl.is_running())

    def test_mock_empty_by_name_and_confidence(self) -> None:
        empty = _make_image(self.dir / "empty_scene.png")
        normal = _make_image(self.dir / "normal.png")
        ctrl = DetectorController(use_mock=True)
        self.assertEqual(self._run(ctrl, DetectionRequest(str(empty), 0.25)).of("finished")[0].detections, ())
        self.assertEqual(self._run(ctrl, DetectionRequest(str(normal), 0.99)).of("finished")[0].detections, ())

    def test_mock_cancel(self) -> None:
        img = _make_image(self.dir / "street.png")
        ctrl = DetectorController(use_mock=True)
        rec = SignalRecorder(ctrl)
        self.assertTrue(ctrl.start(DetectionRequest(str(img), 0.25)))
        ctrl.cancel()
        rec.wait()
        self.assertEqual(len(rec.of("cancelled")), 1)
        self.assertEqual(rec.of("finished"), [])

    def test_already_running(self) -> None:
        img = _make_image(self.dir / "street.png")
        ctrl = DetectorController(use_mock=True)
        rec = SignalRecorder(ctrl)
        self.assertTrue(ctrl.start(DetectionRequest(str(img), 0.25)))
        self.assertTrue(ctrl.is_running())
        self.assertFalse(ctrl.start(DetectionRequest(str(img), 0.25)))
        rec.wait()
        codes = [e.code for e in rec.of("failed")]
        self.assertIn(ErrorCode.DETECTION_ALREADY_RUNNING, codes)
        self.assertEqual(len(rec.of("finished")), 1)

    def test_image_not_found(self) -> None:
        ctrl = DetectorController(use_mock=True)
        rec = self._run(ctrl, DetectionRequest(str(self.dir / "nope.png"), 0.25))
        self.assertEqual(rec.of("failed")[0].code, ErrorCode.IMAGE_NOT_FOUND)

    def test_model_not_found_no_download(self) -> None:
        img = _make_image(self.dir / "street.png")
        ctrl = DetectorController(self.dir / "missing.pt")
        rec = self._run(ctrl, DetectionRequest(str(img), 0.25))
        err = rec.of("failed")[0]
        self.assertEqual(err.code, ErrorCode.MODEL_NOT_FOUND)
        self.assertEqual(err.message, "모델 파일(yolo11n.pt)을 찾을 수 없습니다.")
        self.assertFalse((self.dir / "missing.pt").exists())

    def test_model_load_failed(self) -> None:
        img = _make_image(self.dir / "street.png")
        bad = self.dir / "broken.pt"
        bad.write_bytes(b"not a model")
        rec = self._run(DetectorController(bad), DetectionRequest(str(img), 0.25))
        self.assertEqual(rec.of("failed")[0].code, ErrorCode.MODEL_LOAD_FAILED)

    def test_set_model_path_clears_cache(self) -> None:
        ctrl = DetectorController("a.pt")
        ctrl._model_cache["x"] = object()
        ctrl.set_model_path("a.pt")
        self.assertTrue(ctrl._model_cache)
        ctrl.set_model_path("b.pt")
        self.assertEqual(ctrl._model_cache, {})
        self.assertEqual(ctrl.model_path, Path("b.pt"))

    def test_shutdown_while_running(self) -> None:
        img = _make_image(self.dir / "street.png")
        ctrl = DetectorController(use_mock=True)
        ctrl.start(DetectionRequest(str(img), 0.25))
        ctrl.shutdown(3000)
        self.assertFalse(ctrl.worker.isRunning() if ctrl.worker else False)
        QThread_sleep(50)


@unittest.skipUnless(HAS_ULTRALYTICS and REAL_MODEL.is_file(), "ultralytics 또는 yolo11n.pt 없음")
class TestControllerReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_real_blank_image_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img = _make_image(Path(tmp) / "blank.png", 320, 240)
            ctrl = DetectorController(REAL_MODEL)
            for _ in range(2):
                rec = SignalRecorder(ctrl)
                self.assertTrue(ctrl.start(DetectionRequest(str(img), 0.99)))
                rec.wait(120000)
                result = rec.of("finished")[0]
                self.assertEqual(result.image_size, (320, 240))
                self.assertEqual(result.detections, ())
                self.assertEqual([v for v in rec.of("progress") if v], [10, 40, 80, 100])
            self.assertEqual(len(ctrl._model_cache), 1)


if __name__ == "__main__":
    unittest.main()
