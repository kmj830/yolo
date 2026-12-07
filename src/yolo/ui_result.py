"""검출 결과(경계 상자 + 검출 목록 + '검출 0개' 표시)를 보여 주는 위젯.

담당: 김민중 (C)
참고 수업:
- lec_04 / lec_05: QGroupBox, QVBoxLayout, QLabel
- lec_12: QPixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation),
          resizeEvent, QListWidget, Drag and Drop(setAcceptDrops, dragEnterEvent, dropEvent)
- lec_08: QMessageBox.question (기존 파일 덮어쓰기 확인)
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QLabel,
    QListWidget,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from yolo.models import (
    EMPTY_DETECTION_TEXT,
    DetectionItem,
    DetectionResult,
)

# 클래스 ID별 경계 상자 색상 (가독성이 좋은 원색 계열)
BOX_COLORS: tuple[QColor, ...] = (
    QColor(37, 99, 235),    # 파랑
    QColor(22, 163, 74),    # 초록
    QColor(220, 38, 38),    # 빨강
    QColor(217, 119, 6),    # 주황
    QColor(147, 51, 234),   # 보라
    QColor(13, 148, 136),   # 청록
    QColor(219, 39, 119),   # 분홍
)


def choose_save_json_path(
    parent: QWidget | None,
    default_path: str | Path = "detection_result.json",
) -> Path | None:
    """저장할 JSON 경로를 선택하고, 이미 존재하는 파일이면 명시적으로 덮어쓰기를 확인한다."""
    options = QFileDialog.Options()
    options |= QFileDialog.DontConfirmOverwrite

    file_name, _ = QFileDialog.getSaveFileName(
        parent,
        "검출 결과 JSON 저장",
        str(default_path),
        "JSON files (*.json);;All files (*)",
        options=options,
    )
    if not file_name:
        return None

    path = Path(file_name)
    if path.suffix.lower() != ".json":
        path = path.with_suffix(".json")

    if path.exists():
        reply = QMessageBox.question(
            parent,
            "파일 덮어쓰기 확인",
            f"이미 같은 이름의 파일이 존재합니다.\n{path.name}\n\n덮어쓰시겠습니까?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return None

    return path


def render_annotated_pixmap(
    source: QPixmap,
    detections: tuple[DetectionItem, ...],
    *,
    selected_index: int = -1,
) -> QPixmap:
    """원본 해상도 QPixmap 복사본에 경계 상자와 라벨을 그린다.

    원본에 직접 그린 뒤 resizeEvent에서 비율을 유지해 축소/확대하면
    창 크기를 바꿔도 경계 상자가 항상 이미지와 정확히 정렬된다.
    """
    canvas = source.copy()
    if canvas.isNull() or not detections:
        return canvas

    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.Antialiasing, True)

    base_dim = max(canvas.width(), canvas.height(), 1)
    normal_width = max(2, round(base_dim / 320))
    font_size = max(10, round(base_dim / 60))
    font = QFont()
    font.setPointSize(font_size)
    font.setBold(True)
    painter.setFont(font)
    metrics = painter.fontMetrics()

    for index, item in enumerate(detections):
        color = BOX_COLORS[item.class_id % len(BOX_COLORS)]
        is_selected = index == selected_index
        pen_width = normal_width * 2 if is_selected else normal_width

        x1, y1, x2, y2 = item.bbox
        rect = QRectF(x1, y1, x2 - x1, y2 - y1)

        painter.setPen(QPen(color, pen_width))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)

        label_text = f"{item.class_name} {item.confidence:.2f}"
        pad_x = max(4, round(font_size * 0.4))
        pad_y = max(2, round(font_size * 0.2))
        text_width = metrics.horizontalAdvance(label_text)
        text_height = metrics.height()

        bg_w = text_width + pad_x * 2
        bg_h = text_height + pad_y * 2
        bg_x = max(0.0, min(x1, canvas.width() - bg_w))
        raw_y = y1 - bg_h if y1 - bg_h >= 0 else y1
        bg_y = max(0.0, min(raw_y, canvas.height() - bg_h))

        painter.fillRect(QRectF(bg_x, bg_y, bg_w, bg_h), color)
        painter.setPen(QPen(Qt.white))
        painter.drawText(
            QRectF(bg_x + pad_x, bg_y + pad_y, text_width, text_height),
            Qt.AlignLeft | Qt.AlignVCenter,
            label_text,
        )

    painter.end()
    return canvas


class ResultPanel(QWidget):
    """이미지 미리보기, 경계 상자 오버레이, 검출 목록을 담당하는 우측 패널."""

    detection_selected = pyqtSignal(int)
    image_dropped = pyqtSignal(str)  # lec_12 Drag & Drop으로 이미지를 놓았을 때

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_pixmap = QPixmap()
        self._rendered_pixmap = QPixmap()
        self._result: DetectionResult | None = None
        self._selected_index: int = -1

        self.setObjectName("result_panel")
        self.setAccessibleName("검출 결과 패널")
        self.setAcceptDrops(True)
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        # 상단 검출 상태 표시 라벨 (0개일 때 반드시 "검출 0개" 표시)
        self.status_label = QLabel("이미지를 열거나 여기에 끌어다 놓으세요.", self)
        self.status_label.setObjectName("detection_status_label")
        self.status_label.setAccessibleName("검출 상태")
        self.status_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; padding: 6px 10px; "
            "background-color: #f3f4f6; border: 1px solid #d1d5db; border-radius: 4px;"
        )
        layout.addWidget(self.status_label)

        # 메인 이미지 캔버스 (lec_12/10.drag_drop_image.py 패턴)
        image_group = QGroupBox("이미지 및 경계 상자", self)
        image_layout = QVBoxLayout(image_group)

        self.image_label = QLabel("표시할 이미지가 없습니다.", image_group)
        self.image_label.setObjectName("result_image_label")
        self.image_label.setAccessibleName("결과 이미지 영역")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(420, 300)
        # Ignored 정책을 써야 pixmap 크기 때문에 창을 다시 줄일 수 없는 현상을 막을 수 있다.
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.image_label.setStyleSheet(
            "background-color: #111827; color: #d1d5db; border: 1px solid #374151;"
        )
        image_layout.addWidget(self.image_label)
        layout.addWidget(image_group, stretch=3)

        # 검출 목록 (lec_12에서 배운 QListWidget 사용)
        list_group = QGroupBox("검출 목록", self)
        list_layout = QVBoxLayout(list_group)

        list_caption = QLabel("목록 항목을 선택하면 해당 경계 상자가 강조됩니다.", list_group)
        self.detection_list = QListWidget(list_group)
        self.detection_list.setObjectName("detection_list_widget")
        self.detection_list.setAccessibleName("검출 객체 목록")
        self.detection_list.setAcceptDrops(False)
        list_caption.setBuddy(self.detection_list)
        self.detection_list.currentRowChanged.connect(self._on_row_changed)

        list_layout.addWidget(list_caption)
        list_layout.addWidget(self.detection_list)
        layout.addWidget(list_group, stretch=1)

    def show_image_only(self, image_path: str) -> None:
        """새 이미지를 열 때 이전 경계 상자와 목록을 지우고 원본만 표시한다."""
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            # lec_12 오류 처리 원칙: 읽을 수 없는 이미지면 기존 미리보기 유지
            return

        self._result = None
        self._selected_index = -1
        self._source_pixmap = pixmap
        self._rendered_pixmap = pixmap

        self.detection_list.blockSignals(True)
        self.detection_list.clear()
        self.detection_list.blockSignals(False)

        self._set_status_style("neutral")
        self.status_label.setText(
            f"원본 이미지: {Path(image_path).name} ({pixmap.width()}×{pixmap.height()}) — 검출 대기"
        )
        self._refresh_scaled_pixmap()

    def display_result(self, result: DetectionResult) -> None:
        """검출 결과를 표시한다. 0개이면 이전 상자를 지우고 '검출 0개'를 표시한다."""
        # 1. 이전 목록·선택 상태부터 초기화
        self._selected_index = -1
        self.detection_list.blockSignals(True)
        self.detection_list.clear()
        self.detection_list.blockSignals(False)

        pixmap = QPixmap(result.image_path)
        if pixmap.isNull():
            self._result = result
            self._source_pixmap = QPixmap()
            self._rendered_pixmap = QPixmap()
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(f"이미지를 불러올 수 없습니다: {result.image_path}")
            self._set_status_style("empty")
            self.status_label.setText(
                EMPTY_DETECTION_TEXT if result.count == 0 else f"검출 {result.count}개 (이미지 로드 실패)"
            )
            return

        self._result = result
        self._source_pixmap = pixmap

        # 2. 필수 검증 조건: 검출이 0개이면 이전 상자를 지우고 화면에 "검출 0개" 표시
        if result.count == 0:
            self._rendered_pixmap = pixmap.copy()
            self._set_status_style("empty")
            self.status_label.setText(EMPTY_DETECTION_TEXT)
            self._refresh_scaled_pixmap()
            return

        # 3. 검출 1개 이상: 상자 오버레이 + 목록 채우기
        self._rendered_pixmap = render_annotated_pixmap(pixmap, result.detections)
        rows = [
            f"[{i + 1}] {item.class_name} | 신뢰도 {item.confidence:.2f} | "
            f"({item.bbox[0]:.0f}, {item.bbox[1]:.0f}, {item.bbox[2]:.0f}, {item.bbox[3]:.0f})"
            for i, item in enumerate(result.detections)
        ]
        self.detection_list.blockSignals(True)
        self.detection_list.addItems(rows)
        self.detection_list.blockSignals(False)

        self._set_status_style("found")
        self.status_label.setText(
            f"검출 {result.count}개 (신뢰도 기준 {result.confidence_threshold:.2f})"
        )
        self._refresh_scaled_pixmap()

    def clear(self) -> None:
        """표시 중인 이미지, 상자, 목록, 결과를 모두 비운다."""
        self._result = None
        self._selected_index = -1
        self._source_pixmap = QPixmap()
        self._rendered_pixmap = QPixmap()
        self.detection_list.clear()
        self.image_label.setPixmap(QPixmap())
        self.image_label.setText("표시할 이미지가 없습니다.")
        self._set_status_style("neutral")
        self.status_label.setText("이미지를 열거나 여기에 끌어다 놓으세요.")

    def current_result(self) -> DetectionResult | None:
        """현재 표시 중인 검출 결과를 반환한다."""
        return self._result

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """창 크기 변경 시 이미지 비율을 유지해 다시 맞춘다 (lec_12 패턴)."""
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()

    def dragEnterEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """로컬 파일 URL이 드래그되면 수신을 허용한다 (lec_12 패턴)."""
        if self._extract_local_file(event.mimeData()) is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """드롭된 파일 경로를 시그널로 보내 A의 경계 검증을 거치게 한다."""
        dropped = self._extract_local_file(event.mimeData())
        if dropped is None:
            event.ignore()
            return
        event.acceptProposedAction()
        self.image_dropped.emit(str(dropped))

    def _extract_local_file(self, mime_data) -> Path | None:
        if not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.is_file():
                    return path
        return None

    def _on_row_changed(self, row: int) -> None:
        self._selected_index = row
        if self._result is not None and not self._source_pixmap.isNull() and self._result.count > 0:
            self._rendered_pixmap = render_annotated_pixmap(
                self._source_pixmap,
                self._result.detections,
                selected_index=row,
            )
            self._refresh_scaled_pixmap()
        self.detection_selected.emit(row)

    def _refresh_scaled_pixmap(self) -> None:
        if self._rendered_pixmap.isNull():
            return
        scaled = self._rendered_pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setText("")
        self.image_label.setPixmap(scaled)

    def _set_status_style(self, kind: str) -> None:
        styles = {
            "neutral": (
                "font-size: 14px; font-weight: bold; padding: 6px 10px; color: #1f2937; "
                "background-color: #f3f4f6; border: 1px solid #d1d5db; border-radius: 4px;"
            ),
            "found": (
                "font-size: 14px; font-weight: bold; padding: 6px 10px; color: #14532d; "
                "background-color: #dcfce7; border: 1px solid #86efac; border-radius: 4px;"
            ),
            "empty": (
                "font-size: 14px; font-weight: bold; padding: 6px 10px; color: #7c2d12; "
                "background-color: #ffedd5; border: 1px solid #fdba74; border-radius: 4px;"
            ),
        }
        self.status_label.setStyleSheet(styles[kind])


def _run_standalone_demo() -> int:
    """A·B 모듈 없이 역할 C(결과 표시·0개 처리·JSON 저장/복원·요약)를 단독 확인한다."""
    import sys
    import tempfile

    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication, QHBoxLayout, QPushButton

    from yolo.logger import record_event
    from yolo.models import AppException
    from yolo.storage import load_result, save_result
    from yolo.summary import format_summary, get_summary

    app = QApplication(sys.argv)
    demo_dir = Path(tempfile.mkdtemp(prefix="yolo_role_c_demo_"))
    demo_image = demo_dir / "demo_scene.png"

    image = QImage(800, 500, QImage.Format_RGB32)
    image.fill(QColor(226, 232, 240))
    painter = QPainter(image)
    painter.fillRect(90, 120, 180, 290, QColor(148, 163, 184))
    painter.fillRect(420, 220, 280, 170, QColor(100, 116, 139))
    painter.end()
    image.save(str(demo_image), "PNG")

    window = QWidget()
    window.setWindowTitle("역할 C 단독 미리보기 — ResultPanel / JSON / 상태 요약")
    window.resize(860, 660)
    root = QVBoxLayout(window)

    panel = ResultPanel(window)
    btn_row = QHBoxLayout()

    btn_orig = QPushButton("원본 보기", window)
    btn_found = QPushButton("검출 2개", window)
    btn_empty = QPushButton("검출 0개", window)
    btn_save = QPushButton("JSON 저장", window)
    btn_load = QPushButton("JSON 복원", window)
    btn_summary = QPushButton("상태 요약", window)
    for btn in (btn_orig, btn_found, btn_empty, btn_save, btn_load, btn_summary):
        btn_row.addWidget(btn)

    root.addLayout(btn_row)
    root.addWidget(panel)

    def show_found() -> None:
        result = DetectionResult(
            image_path=str(demo_image),
            image_size=(800, 500),
            confidence_threshold=0.25,
            model_name="yolo11n.pt",
            detections=(
                DetectionItem(0, "person", 0.93, (90.0, 120.0, 270.0, 410.0)),
                DetectionItem(2, "car", 0.84, (420.0, 220.0, 700.0, 390.0)),
            ),
        )
        panel.display_result(result)
        record_event("detect", "success", message="단독 데모 2개 검출", count=result.count, image_path=result.image_path)

    def show_empty() -> None:
        result = DetectionResult(
            image_path=str(demo_image),
            image_size=(800, 500),
            confidence_threshold=0.95,
            model_name="yolo11n.pt",
            detections=(),
        )
        panel.display_result(result)
        record_event("detect", "success", message="단독 데모 0개 검출", count=0, image_path=result.image_path)

    def handle_save() -> None:
        current = panel.current_result()
        if current is None:
            QMessageBox.information(window, "안내", "먼저 검출 결과를 표시해 주세요.")
            return
        target = choose_save_json_path(window, demo_dir / "result.json")
        if target is None:
            return
        try:
            saved = save_result(current, target)
            record_event("save", "success", message="JSON 저장 완료", count=current.count, output_path=str(saved))
            QMessageBox.information(window, "저장 완료", f"저장됨: {saved}")
        except AppException as exc:
            record_event("save", "error", message=exc.error.message, error_code=exc.error.code, detail=exc.error.detail)
            QMessageBox.warning(window, "저장 실패", exc.error.message)

    def handle_load() -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            window, "저장된 JSON 열기", str(demo_dir), "JSON files (*.json);;All files (*)"
        )
        if not file_name:
            return
        try:
            restored = load_result(file_name)
            panel.display_result(restored)
            record_event("restore", "success", message="JSON 복원 완료", count=restored.count, image_path=restored.image_path)
        except AppException as exc:
            record_event("restore", "error", message=exc.error.message, error_code=exc.error.code, detail=exc.error.detail)
            QMessageBox.warning(window, "복원 실패", exc.error.message)

    def handle_summary() -> None:
        QMessageBox.information(window, "상태 요약", format_summary(get_summary()))

    btn_orig.clicked.connect(lambda: panel.show_image_only(str(demo_image)))
    btn_found.clicked.connect(show_found)
    btn_empty.clicked.connect(show_empty)
    btn_save.clicked.connect(handle_save)
    btn_load.clicked.connect(handle_load)
    btn_summary.clicked.connect(handle_summary)
    panel.image_dropped.connect(panel.show_image_only)

    panel.show_image_only(str(demo_image))
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(_run_standalone_demo())
