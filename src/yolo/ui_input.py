
"""이미지 및 신뢰도 입력을 담당하는 패널.

담당: 이유창 (A)
"""

import math
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QWidget,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QDoubleSpinBox,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFileDialog,
)

from yolo.models import (
    DEFAULT_CONFIDENCE,
    MIN_CONFIDENCE,
    MAX_CONFIDENCE,
    SUPPORTED_IMAGE_EXTENSIONS,
    AppError,
    DetectionRequest,
    ErrorCode,
)


class InputPanel(QWidget):
    """이미지 선택, 신뢰도 설정, 검출 요청을 담당하는 위젯."""

    image_selected = pyqtSignal(str)
    confidence_changed = pyqtSignal(float)
    run_requested = pyqtSignal(object)
    cancel_requested = pyqtSignal()
    validation_failed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.image_path = None

        self.setObjectName("input_panel")
        self.setAccessibleName("이미지 입력 패널")

        self.init_ui()

    def init_ui(self):
        """입력 패널의 화면을 구성한다."""

        main_layout = QVBoxLayout(self)

        # 1. 이미지 선택 영역
        image_group = QGroupBox("이미지 입력", self)
        image_layout = QGridLayout(image_group)

        path_label = QLabel("이미지 경로:", image_group)

        self.path_edit = QLineEdit(image_group)
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("이미지를 선택해 주세요.")
        self.path_edit.setObjectName("image_path_edit")
        self.path_edit.setAccessibleName("선택한 이미지 경로")
        path_label.setBuddy(self.path_edit)

        self.open_button = QPushButton("이미지 열기", image_group)
        self.open_button.setObjectName("open_image_button")
        self.open_button.setAccessibleName("이미지 열기 버튼")

        open_label = QLabel("파일 선택:", image_group)
        open_label.setBuddy(self.open_button)

        image_layout.addWidget(path_label, 0, 0)
        image_layout.addWidget(self.path_edit, 0, 1)
        image_layout.addWidget(open_label, 1, 0)
        image_layout.addWidget(self.open_button, 1, 1)

        main_layout.addWidget(image_group)

        # 2. 신뢰도 설정 영역
        confidence_group = QGroupBox("신뢰도 설정", self)
        confidence_layout = QGridLayout(confidence_group)

        slider_label = QLabel("신뢰도 슬라이더:", confidence_group)

        self.confidence_slider = QSlider(
            Qt.Horizontal,
            confidence_group,
        )
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(
            int(DEFAULT_CONFIDENCE * 100)
        )
        self.confidence_slider.setObjectName("confidence_slider")
        self.confidence_slider.setAccessibleName("신뢰도 슬라이더")
        slider_label.setBuddy(self.confidence_slider)

        spin_label = QLabel("신뢰도 값:", confidence_group)

        self.confidence_spinbox = QDoubleSpinBox(confidence_group)
        self.confidence_spinbox.setRange(
            MIN_CONFIDENCE,
            MAX_CONFIDENCE,
        )
        self.confidence_spinbox.setSingleStep(0.05)
        self.confidence_spinbox.setDecimals(2)
        self.confidence_spinbox.setValue(DEFAULT_CONFIDENCE)
        self.confidence_spinbox.setObjectName("confidence_spinbox")
        self.confidence_spinbox.setAccessibleName("신뢰도 입력값")
        spin_label.setBuddy(self.confidence_spinbox)

        confidence_layout.addWidget(slider_label, 0, 0)
        confidence_layout.addWidget(self.confidence_slider, 0, 1)
        confidence_layout.addWidget(spin_label, 1, 0)
        confidence_layout.addWidget(self.confidence_spinbox, 1, 1)

        main_layout.addWidget(confidence_group)

        # 3. 검출 실행 및 취소 영역
        button_layout = QHBoxLayout()

        run_label = QLabel("검출 실행:", self)
        self.run_button = QPushButton("검출 시작", self)
        self.run_button.setObjectName("run_button")
        self.run_button.setAccessibleName("검출 시작 버튼")
        run_label.setBuddy(self.run_button)

        cancel_label = QLabel("작업 취소:", self)
        self.cancel_button = QPushButton("취소", self)
        self.cancel_button.setObjectName("cancel_button")
        self.cancel_button.setAccessibleName("검출 취소 버튼")
        cancel_label.setBuddy(self.cancel_button)

        button_layout.addWidget(run_label)
        button_layout.addWidget(self.run_button)
        button_layout.addWidget(cancel_label)
        button_layout.addWidget(self.cancel_button)

        main_layout.addLayout(button_layout)

        # 4. 현재 작업 상태
        self.status_label = QLabel(
            "이미지를 선택해 주세요.",
            self,
        )
        self.status_label.setObjectName("input_status_label")
        self.status_label.setAccessibleName("입력 작업 상태")

        main_layout.addWidget(self.status_label)

        # 남는 공간을 아래쪽에 배치
        main_layout.addStretch()

        # 초기 상태: 취소 버튼 비활성화
        self.cancel_button.setEnabled(False)

        # 5. 시그널과 슬롯 연결
        self.open_button.clicked.connect(self.open_image_dialog)
        self.run_button.clicked.connect(self.trigger_run)
        self.cancel_button.clicked.connect(
            self.cancel_requested.emit
        )

        self.confidence_slider.valueChanged.connect(
            self._on_slider_changed
        )
        self.confidence_spinbox.valueChanged.connect(
            self._on_spinbox_changed
        )

    def open_image_dialog(self) -> str | None:
        """파일 선택 창을 열고 이미지를 불러온다."""

        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "이미지 선택",
            "",
            "Image Files (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)",
        )

        if not file_name:
            return None

        if self.load_image(file_name):
            return str(Path(file_name).resolve())

        return None

    def load_image(self, path: str) -> bool:
        """이미지를 검증한 후 정상적인 이미지라면 선택 상태를 갱신한다."""

        # 1. 빈 경로를 먼저 검사
        if not path:
            self._emit_error(
                ErrorCode.IMAGE_NOT_FOUND,
                "이미지 파일을 찾을 수 없습니다.",
                str(path),
            )
            return False

        image = Path(path).expanduser()

        # 2. 파일 존재 여부 확인
        if not image.is_file():
            self._emit_error(
                ErrorCode.IMAGE_NOT_FOUND,
                "이미지 파일을 찾을 수 없습니다.",
                str(path),
            )
            return False

        # 3. 이미지 확장자 확인
        if image.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            self._emit_error(
                ErrorCode.UNSUPPORTED_IMAGE_FORMAT,
                "지원하지 않는 이미지 형식입니다.",
                str(image),
            )
            return False

        # 4. 실제 이미지 파일인지 확인
        pixmap = QPixmap(str(image))

        if pixmap.isNull():
            self._emit_error(
                ErrorCode.CORRUPTED_IMAGE,
                "이미지 파일을 읽을 수 없습니다. 파일이 손상되었을 수 있습니다.",
                str(image),
            )
            return False

        # 모든 검증을 통과한 경우에만 기존 상태 변경
        resolved_path = str(image.resolve())

        self.image_path = resolved_path
        self.path_edit.setText(resolved_path)
        self.status_label.setText(
            "이미지가 정상적으로 선택되었습니다."
        )

        self.image_selected.emit(resolved_path)

        return True

    def set_confidence(self, value: float) -> None:
        """슬라이더와 숫자 입력창의 값을 동기화한다."""

        if (
            not math.isfinite(value)
            or not MIN_CONFIDENCE <= value <= MAX_CONFIDENCE
        ):
            self._emit_error(
                ErrorCode.INVALID_CONFIDENCE,
                "신뢰도는 0.00부터 1.00 사이로 설정해야 합니다.",
                str(value),
            )
            return

        self.confidence_slider.blockSignals(True)
        self.confidence_spinbox.blockSignals(True)

        self.confidence_slider.setValue(round(value * 100))
        self.confidence_spinbox.setValue(value)

        self.confidence_slider.blockSignals(False)
        self.confidence_spinbox.blockSignals(False)

        self.confidence_changed.emit(self.get_confidence())

    def get_confidence(self) -> float:
        """현재 신뢰도 값을 반환한다."""

        return self.confidence_spinbox.value()

    def get_image_path(self) -> str | None:
        """현재 선택된 이미지 경로를 반환한다."""

        return self.image_path

    def trigger_run(self) -> None:
        """입력값을 검증한 후 B 파트에 검출 요청을 전달한다."""

        if self.image_path is None:
            self._emit_error(
                ErrorCode.NO_IMAGE_SELECTED,
                "먼저 이미지를 선택해 주세요.",
            )
            return

        confidence = self.get_confidence()

        if (
            not math.isfinite(confidence)
            or not MIN_CONFIDENCE <= confidence <= MAX_CONFIDENCE
        ):
            self._emit_error(
                ErrorCode.INVALID_CONFIDENCE,
                "신뢰도는 0.00부터 1.00 사이여야 합니다.",
                str(confidence),
            )
            return

        if not Path(self.image_path).is_file():
            self._emit_error(
                ErrorCode.IMAGE_NOT_FOUND,
                "선택한 이미지 파일이 더 이상 존재하지 않습니다.",
                self.image_path,
            )
            return

        request = DetectionRequest(
            image_path=self.image_path,
            confidence=confidence,
        )

        self.run_requested.emit(request)

    def set_busy(self, busy: bool) -> None:
        """검출 중에는 입력을 잠그고 취소 버튼만 활성화한다."""

        self.open_button.setEnabled(not busy)
        self.confidence_slider.setEnabled(not busy)
        self.confidence_spinbox.setEnabled(not busy)
        self.run_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)

        if busy:
            self.status_label.setText("검출 중...")
        else:
            self.status_label.setText("검출 대기 중입니다.")

    def _on_slider_changed(self, value: int) -> None:
        """슬라이더 값을 숫자 입력창에 반영한다."""

        self.confidence_spinbox.blockSignals(True)
        self.confidence_spinbox.setValue(value / 100.0)
        self.confidence_spinbox.blockSignals(False)

        self.confidence_changed.emit(self.get_confidence())

    def _on_spinbox_changed(self, value: float) -> None:
        """숫자 입력창의 값을 슬라이더에 반영한다."""

        self.confidence_slider.blockSignals(True)
        self.confidence_slider.setValue(round(value * 100))
        self.confidence_slider.blockSignals(False)

        self.confidence_changed.emit(self.get_confidence())

    def _emit_error(
        self,
        code: str,
        message: str,
        detail: str = "",
    ) -> None:
        """공통 오류 객체를 생성해 시그널로 전달한다."""

        error = AppError(
            code=code,
            message=message,
            detail=detail,
        )

        self.validation_failed.emit(error)
