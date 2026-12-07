
"""YOLO 객체 검출 도구의 메인 윈도우.

담당: 이유창 (A)
"""

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QAction,
    QToolBar,
    QProgressBar,
    QLabel,
    QFileDialog,
    QMessageBox,
)

from yolo.models import (
    DEFAULT_MODEL_NAME,
    DEFAULT_LOG_PATH,
    AppException,
    ErrorCode,
)
from yolo.ui_input import InputPanel
from yolo.ui_result import ResultPanel, choose_save_json_path
from yolo.detector import DetectorController
from yolo.storage import save_result, load_result
from yolo.logger import record_event
from yolo.summary import get_summary, format_summary


class MainWindow(QMainWindow):
    """YOLO 객체 검출 프로그램의 메인 윈도우."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_NAME,
        log_path: str | Path = DEFAULT_LOG_PATH,
        use_mock: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.model_path = model_path
        self.log_path = Path(log_path)
        self.close_pending = False

        self.setWindowTitle("YOLO 객체 검출 도구")
        self.resize(1200, 750)

        # 입력 패널과 결과 패널 생성
        self.input_panel = InputPanel(self)
        self.result_panel = ResultPanel(self)

        # 중앙 위젯 구성
        self.central_widget = QWidget(self)
        self.main_layout = QHBoxLayout(self.central_widget)

        self.main_layout.addWidget(self.input_panel, 1)
        self.main_layout.addWidget(self.result_panel, 3)

        self.setCentralWidget(self.central_widget)

        # 검출 컨트롤러 생성
        self.detector = DetectorController(
            model_path=model_path,
            use_mock=use_mock,
            parent=self,
        )

        # 메뉴, 툴바, 액션 생성
        self.create_actions()
        self.create_toolbar()
        self.create_menu()

        # 상태바 구성
        self.create_status_bar()

        # 시그널 연결
        self.connect_signals()

    def create_actions(self) -> None:
        """메뉴와 툴바에서 공유할 QAction을 생성한다."""

        # 이미지 열기
        self.open_action = QAction("이미지 열기", self)
        self.open_action.setShortcut(QKeySequence.Open)
        self.open_action.setStatusTip("검출할 이미지를 선택합니다.")
        self.open_action.triggered.connect(
            self.input_panel.open_image_dialog
        )

        # 결과 저장
        self.save_action = QAction("결과 저장", self)
        self.save_action.setShortcut(QKeySequence.Save)
        self.save_action.setStatusTip(
            "검출 결과를 JSON 파일로 저장합니다."
        )
        self.save_action.triggered.connect(
            self.save_detection_result
        )

        # 결과 복원
        self.restore_action = QAction("결과 복원", self)
        self.restore_action.setShortcut("Ctrl+L")
        self.restore_action.setStatusTip(
            "저장된 JSON 결과를 불러옵니다."
        )
        self.restore_action.triggered.connect(
            self.restore_detection_result
        )

        # 프로그램 종료
        self.quit_action = QAction("종료", self)
        self.quit_action.setShortcut(QKeySequence.Quit)
        self.quit_action.setStatusTip("프로그램을 종료합니다.")
        self.quit_action.triggered.connect(self.close)

        # 검출 시작
        self.run_action = QAction("검출 시작", self)
        self.run_action.setShortcut("Ctrl+R")
        self.run_action.setStatusTip(
            "선택한 이미지의 객체 검출을 시작합니다."
        )
        self.run_action.triggered.connect(
            self.input_panel.trigger_run
        )

        # 검출 중단
        self.cancel_action = QAction("검출 중단", self)
        self.cancel_action.setShortcut(Qt.Key_Escape)
        self.cancel_action.setStatusTip(
            "실행 중인 검출을 중단합니다."
        )
        self.cancel_action.triggered.connect(
            self.cancel_detection
        )

        # 상태 요약
        self.summary_action = QAction("상태 요약", self)
        self.summary_action.setShortcut("Ctrl+I")
        self.summary_action.setStatusTip(
            "프로그램 실행 및 검출 기록을 확인합니다."
        )
        self.summary_action.triggered.connect(self.show_summary)

        # 초기 상태
        self._set_busy_ui(False)

    def create_toolbar(self) -> None:
        """툴바를 생성한다."""

        self.toolbar = QToolBar("메인 툴바", self)
        self.toolbar.setObjectName("main_toolbar")

        self.addToolBar(self.toolbar)

        self.toolbar.addAction(self.open_action)
        self.toolbar.addAction(self.save_action)
        self.toolbar.addAction(self.restore_action)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.run_action)
        self.toolbar.addAction(self.cancel_action)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.summary_action)

    def create_menu(self) -> None:
        """메뉴바를 생성한다."""

        menu_bar = self.menuBar()
        menu_bar.setNativeMenuBar(False)

        # File 메뉴
        file_menu = menu_bar.addMenu("&File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.save_action)
        file_menu.addAction(self.restore_action)
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)

        # Run 메뉴
        run_menu = menu_bar.addMenu("&Run")
        run_menu.addAction(self.run_action)
        run_menu.addAction(self.cancel_action)

        # View 메뉴
        view_menu = menu_bar.addMenu("&View")
        view_menu.addAction(self.toolbar.toggleViewAction())

        # Tools 메뉴
        tools_menu = menu_bar.addMenu("&Tools")
        tools_menu.addAction(self.summary_action)

    def create_status_bar(self) -> None:
        """상태바와 진행률 표시줄을 생성한다."""

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedSize(180, 16)
        self.progress_bar.setStyleSheet(
            "QProgressBar { border: 1px solid #cbd5e1; border-radius: 4px;"
            " background: #f1f5f9; text-align: center; color: #0f172a; font-size: 11px; }"
            "QProgressBar::chunk { background: #93c5fd; border-radius: 3px; }"
        )

        self.count_status_label = QLabel("검출: -", self)

        self.statusBar().showMessage(
            "프로그램이 준비되었습니다.",
            3000,
        )
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.statusBar().addPermanentWidget(
            self.count_status_label
        )

    def connect_signals(self) -> None:
        """입력 패널, 결과 패널, 검출 컨트롤러의 시그널을 연결한다."""

        # A 입력 패널 -> C 결과 패널
        self.input_panel.image_selected.connect(
            self.on_image_selected
        )

        # C 결과 패널 -> A 입력 패널
        self.result_panel.image_dropped.connect(
            self.input_panel.load_image
        )

        # A 입력 패널 -> B 검출 컨트롤러
        self.input_panel.run_requested.connect(
            self.start_detection
        )
        self.input_panel.cancel_requested.connect(
            self.cancel_detection
        )
        self.input_panel.validation_failed.connect(
            self.show_validation_error
        )

        # B 검출 컨트롤러 -> GUI
        self.detector.started.connect(
            self.on_detection_started
        )
        self.detector.progress.connect(
            self.progress_bar.setValue
        )
        self.detector.status_message.connect(
            self.statusBar().showMessage
        )
        self.detector.finished.connect(
            self.on_detection_finished
        )
        self.detector.cancelled.connect(
            self.on_detection_cancelled
        )
        self.detector.failed.connect(
            self.on_detection_failed
        )

    def _set_busy_ui(self, busy: bool) -> None:
        """검출 중 UI 활성화 상태를 한곳에서 관리한다."""

        self.input_panel.set_busy(busy)

        self.open_action.setEnabled(not busy)
        self.save_action.setEnabled(not busy)
        self.restore_action.setEnabled(not busy)

        self.run_action.setEnabled(not busy)
        self.cancel_action.setEnabled(busy)

        # 검출 중에는 결과 패널로 파일을 드롭할 수 없다.
        self.result_panel.setAcceptDrops(not busy)

    def on_image_selected(self, image_path: str) -> None:
        """새 이미지 선택 시 결과 화면과 상태바를 초기화한다."""

        self.result_panel.show_image_only(image_path)

        self.count_status_label.setText("검출: -")
        self.progress_bar.setValue(0)

    def start_detection(self, request: object) -> None:
        """입력 패널에서 전달된 검출 요청을 실행한다."""

        self._set_busy_ui(True)

        self.progress_bar.setValue(0)
        self.statusBar().showMessage("검출을 시작합니다.")

        # 검출 시작 실패 시 UI 잠금 해제
        started = self.detector.start(request)

        if not started:
            self._set_busy_ui(False)
            self.statusBar().showMessage(
                "검출을 시작하지 못했습니다.",
                3000,
            )

    def cancel_detection(self) -> None:
        """실행 중인 검출 작업을 취소한다."""

        if self.detector.is_running():
            self.detector.cancel()
            self.statusBar().showMessage(
                "검출 취소를 요청했습니다.",
                3000,
            )

    def on_detection_started(self) -> None:
        """검출 시작 시 호출된다."""

        self._set_busy_ui(True)
        self.statusBar().showMessage("검출 중...")

    def on_detection_finished(self, result) -> None:
        """검출 완료 결과를 화면에 표시한다."""

        self.result_panel.display_result(result)

        self.count_status_label.setText(
            f"검출 {result.count}개"
        )

        self.progress_bar.setValue(100)

        self._set_busy_ui(False)

        self.statusBar().showMessage(
            "검출이 완료되었습니다.",
            3000,
        )

        self._record(
            "detect",
            "success",
            "객체 검출 성공",
            count=result.count,
            image_path=result.image_path,
        )

        self._check_close_pending()

    def on_detection_cancelled(self) -> None:
        """검출 취소 완료 시 호출된다."""

        self._set_busy_ui(False)

        self.statusBar().showMessage(
            "검출이 취소되었습니다.",
            3000,
        )

        self._check_close_pending()

    def on_detection_failed(self, error) -> None:
        """검출 중 오류가 발생했을 때 호출된다."""

        # 이미 실행 중인 작업이 있다는 오류라면
        # 기존 작업의 UI 잠금을 유지한다.
        if error.code == ErrorCode.DETECTION_ALREADY_RUNNING:
            return

        self._set_busy_ui(False)

        # 창 종료 대기 중에는 오류 메시지 창을 표시하지 않는다.
        if not self.close_pending:
            QMessageBox.warning(
                self,
                "검출 오류",
                error.message,
            )

        self._record(
            "detect",
            "error",
            error.message,
            error_code=error.code,
            detail=error.detail,
        )

        self.statusBar().showMessage(
            "검출에 실패했습니다.",
            3000,
        )

        self._check_close_pending()

    def show_validation_error(self, error) -> None:
        """입력 검증 오류를 사용자에게 표시하고 로그에 기록한다."""

        QMessageBox.warning(
            self,
            "입력 오류",
            error.message,
        )

        self.statusBar().showMessage(
            error.message,
            3000,
        )

        # 검출 요청 관련 오류와 이미지 열기 오류를 구분한다.
        if error.code in (
            ErrorCode.NO_IMAGE_SELECTED,
            ErrorCode.INVALID_CONFIDENCE,
        ):
            action = "detect"
        else:
            action = "open_image"

        self._record(
            action,
            "error",
            error.message,
            error_code=error.code,
            detail=error.detail,
        )

    def save_detection_result(self) -> None:
        """현재 검출 결과를 JSON 파일로 저장한다."""

        result = self.result_panel.current_result()

        if result is None:
            QMessageBox.warning(
                self,
                "저장 오류",
                "저장할 검출 결과가 없습니다.",
            )
            return

        path = choose_save_json_path(self)

        if path is None:
            return

        try:
            save_result(result, path)

            self._record(
                "save",
                "success",
                "검출 결과 저장 성공",
                count=result.count,
                image_path=result.image_path,
                output_path=str(path),
            )

            QMessageBox.information(
                self,
                "저장 완료",
                f"검출 결과를 저장했습니다.\n{path}",
            )

        except AppException as exc:
            error = exc.error

            QMessageBox.warning(
                self,
                "저장 오류",
                error.message,
            )

            self._record(
                "save",
                "error",
                error.message,
                error_code=error.code,
                detail=error.detail,
            )

    def restore_detection_result(self) -> None:
        """JSON 파일에서 검출 결과를 복원한다."""

        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "검출 결과 복원",
            "",
            "JSON Files (*.json);;All Files (*)",
        )

        if not file_name:
            return

        try:
            restored = load_result(file_name)

            # 이미지 경로와 신뢰도 복원
            if not self.input_panel.load_image(
                restored.image_path
            ):
                return

            self.input_panel.set_confidence(
                restored.confidence_threshold
            )

            # 검출 결과 표시
            self.result_panel.display_result(restored)

            self.count_status_label.setText(
                f"검출 {restored.count}개"
            )

            self._record(
                "restore",
                "success",
                "검출 결과 복원 성공",
                count=restored.count,
                image_path=restored.image_path,
                output_path=file_name,
            )

            self.statusBar().showMessage(
                "검출 결과를 복원했습니다.",
                3000,
            )

        except AppException as exc:
            error = exc.error

            QMessageBox.warning(
                self,
                "복원 오류",
                error.message,
            )

            self._record(
                "restore",
                "error",
                error.message,
                error_code=error.code,
                detail=error.detail,
            )

    def show_summary(self) -> None:
        """현재까지의 실행 상태 요약을 표시한다."""

        stats = get_summary(self.log_path)
        message = format_summary(stats)

        QMessageBox.information(
            self,
            "상태 요약",
            message,
        )

    def _record(
        self,
        action: str,
        status: str,
        message: str,
        **kwargs,
    ) -> None:
        """실행 이벤트를 로그에 기록한다."""

        record_event(
            action,
            status,
            message=message,
            log_path=self.log_path,
            **kwargs,
        )

    def closeEvent(self, event) -> None:
        """검출 중 창을 닫으면 작업을 취소한 뒤 종료한다."""

        if self.detector.is_running():
            self.close_pending = True
            self.detector.cancel()
            event.ignore()
            return

        # 실행 중인 작업이 없다면 스레드 자원을 정리한다.
        self.detector.shutdown()
        event.accept()

    def _check_close_pending(self) -> None:
        """취소 또는 검출 종료 후 대기 중인 창 종료를 처리한다."""

        if self.close_pending and not self.detector.is_running():
            self.close_pending = False
            self.detector.shutdown()
            self.close()
