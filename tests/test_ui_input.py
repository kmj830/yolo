
import unittest
from pathlib import Path

from PyQt5.QtWidgets import QApplication, QSlider, QDoubleSpinBox

from yolo.ui_input import InputPanel
from yolo.models import ErrorCode, DetectionRequest


class TestInputPanel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

        cls.sample_dir = Path(__file__).resolve().parents[1] / "samples"
        cls.objects_path = cls.sample_dir / "sample_objects.png"
        cls.corrupted_path = cls.sample_dir / "sample_corrupted.jpg"

    def setUp(self):
        self.panel = InputPanel()
        self.errors = []
        self.panel.validation_failed.connect(self.errors.append)

    def tearDown(self):
        self.panel.close()
        self.panel.deleteLater()

    # 1. 정상 이미지 불러오기
    def test_load_normal_image(self):
        self.assertTrue(self.panel.load_image(str(self.objects_path)))
        self.assertIsNotNone(self.panel.get_image_path())

    # 2. 손상된 이미지 검증 및 기존 이미지 유지
    def test_load_corrupted_image(self):
        self.panel.load_image(str(self.objects_path))
        old_path = self.panel.get_image_path()

        self.assertFalse(self.panel.load_image(str(self.corrupted_path)))
        self.assertEqual(self.errors[-1].code, ErrorCode.CORRUPTED_IMAGE)
        self.assertEqual(self.panel.get_image_path(), old_path)

    # 3. 지원하지 않는 이미지 형식
    def test_unsupported_image_format(self):
        txt_path = self.sample_dir / "unsupported.txt"
        txt_path.write_text("test", encoding="utf-8")

        try:
            self.assertFalse(self.panel.load_image(str(txt_path)))
            self.assertEqual(
                self.errors[-1].code,
                ErrorCode.UNSUPPORTED_IMAGE_FORMAT
            )
        finally:
            txt_path.unlink(missing_ok=True)

    # 4. 존재하지 않는 이미지 파일
    def test_image_not_found(self):
        missing_path = self.sample_dir / "not_exist.png"

        self.assertFalse(self.panel.load_image(str(missing_path)))
        self.assertEqual(self.errors[-1].code, ErrorCode.IMAGE_NOT_FOUND)

    # 5. 신뢰도 변경 및 슬라이더/스핀박스 동기화
    def test_confidence_synchronization(self):
        self.panel.set_confidence(0.75)

        self.assertAlmostEqual(self.panel.get_confidence(), 0.75)

        sliders = self.panel.findChildren(QSlider)
        spinboxes = self.panel.findChildren(QDoubleSpinBox)

        self.assertTrue(any(slider.value() == 75 for slider in sliders))
        self.assertTrue(any(
            abs(spinbox.value() - 0.75) < 0.001
            for spinbox in spinboxes
        ))

    # 6. 잘못된 신뢰도 값 검증
    def test_invalid_confidence(self):
        for value in (1.5, -0.1, float("nan")):
            with self.subTest(value=value):
                self.panel.set_confidence(value)
                self.assertEqual(
                    self.errors[-1].code,
                    ErrorCode.INVALID_CONFIDENCE
                )

    # 7. 이미지 미선택 상태에서 실행
    def test_run_without_image(self):
        self.panel.trigger_run()

        self.assertEqual(
            self.errors[-1].code,
            ErrorCode.NO_IMAGE_SELECTED
        )

    # 8. 실행 중 버튼 활성화 상태
    def test_set_busy(self):
        self.panel.set_busy(True)

        self.assertFalse(self.panel.open_button.isEnabled())
        self.assertFalse(self.panel.run_button.isEnabled())
        self.assertTrue(self.panel.cancel_button.isEnabled())

        self.panel.set_busy(False)

        self.assertTrue(self.panel.open_button.isEnabled())
        self.assertTrue(self.panel.run_button.isEnabled())
        self.assertFalse(self.panel.cancel_button.isEnabled())

    # 9. 슬라이더 -> 스핀박스 동기화
    def test_slider_updates_spinbox(self):
        sliders = self.panel.findChildren(QSlider)
        spinboxes = self.panel.findChildren(QDoubleSpinBox)

        sliders[0].setValue(80)

        self.assertAlmostEqual(spinboxes[0].value(), 0.80)

    # 10. 스핀박스 -> 슬라이더 동기화
    def test_spinbox_updates_slider(self):
        sliders = self.panel.findChildren(QSlider)
        spinboxes = self.panel.findChildren(QDoubleSpinBox)

        spinboxes[0].setValue(0.65)

        self.assertEqual(sliders[0].value(), 65)

    # 11. 유효한 DetectionRequest 전달
    def test_trigger_run_emits_detection_request(self):
        self.panel.load_image(str(self.objects_path))
        self.panel.set_confidence(0.75)

        requests = []
        self.panel.run_requested.connect(requests.append)

        self.panel.trigger_run()

        self.assertEqual(len(requests), 1)
        self.assertIsInstance(requests[0], DetectionRequest)
        self.assertEqual(
            requests[0].image_path,
            str(self.objects_path.resolve())
        )
        self.assertAlmostEqual(requests[0].confidence, 0.75)


if __name__ == "__main__":
    unittest.main()
