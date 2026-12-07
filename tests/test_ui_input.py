
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication, QSlider, QDoubleSpinBox

from yolo.ui_input import InputPanel
from yolo.models import ErrorCode


app = QApplication(sys.argv)
panel = InputPanel()

sample_dir = Path("samples")


# 테스트 1: 정상 이미지 불러오기
print("[테스트 1] 정상 이미지")

objects_path = sample_dir / "sample_objects.png"

assert panel.load_image(str(objects_path)) is True
assert panel.get_image_path() is not None

print("통과: 정상 이미지 불러오기")


# 테스트 2: 신뢰도 변경 및 동기화
print("[테스트 2] 신뢰도 변경")

panel.set_confidence(0.75)

assert panel.get_confidence() == 0.75

sliders = panel.findChildren(QSlider)
spinboxes = panel.findChildren(QDoubleSpinBox)

assert any(slider.value() == 75 for slider in sliders)
assert any(spinbox.value() == 0.75 for spinbox in spinboxes)

print("통과: 신뢰도 동기화")


# 테스트 3: 손상된 이미지 검증
print("[테스트 3] 손상된 이미지")

errors = []
panel.validation_failed.connect(errors.append)

corrupted_path = sample_dir / "sample_corrupted.jpg"

assert panel.load_image(str(corrupted_path)) is False
assert errors[-1].code == ErrorCode.CORRUPTED_IMAGE

# 기존 정상 이미지 경로가 유지되는지 확인
assert panel.get_image_path() == str(objects_path.resolve())

print("통과: 손상된 이미지 검증 및 기존 이미지 유지")


# 테스트 4: 이미지 미선택 상태에서 실행
print("[테스트 4] 이미지 미선택")

empty_panel = InputPanel()
empty_errors = []

empty_panel.validation_failed.connect(empty_errors.append)

empty_panel.trigger_run()

assert empty_errors[-1].code == ErrorCode.NO_IMAGE_SELECTED

print("통과: 이미지 미선택 검증")


# 테스트 결과
print("\n모든 입력 패널 테스트 통과!")

