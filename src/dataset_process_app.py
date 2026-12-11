import sys
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
from PIL import Image
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config import KA_BINARY_BATCH_SIZE, KA_BINARY_CHECKPOINT, SEED
from dataset_io import find_image_paths, save_crop
from image_canvas import ImageCanvas
from ka_binary import KaClassifier, KaPrediction
from ka_candidates import find_ka_candidates_combined
from pretreatment import (
    DEFAULT_OUTPUT_SIZE,
    CropBox,
    ThresholdMethod,
    prepare_binary_preview,
    prepare_processed_image,
)


class DatasetProcessWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.detector_rng = np.random.default_rng(SEED)
        self.input_image_paths: list[Path] = []
        self.current_image_index = -1
        self.current_source_path: Path | None = None
        self.output_directory: Path | None = None
        self.preview_pixmap: QPixmap | None = None
        self.binary_preview_pixmap: QPixmap | None = None
        self._build_ui()
        self._connect_signals()
        self.statusBar().showMessage("Please select an image or directory")

    def _build_ui(self) -> None:
        self.setWindowTitle("Dataset process")
        self.resize(1200, 820)
        central_widget: QWidget = QWidget(self)
        self.setCentralWidget(central_widget)
        main_layout: QHBoxLayout = QHBoxLayout(central_widget)
        splitter: QSplitter = QSplitter(Qt.Orientation.Horizontal, central_widget)
        splitter.addWidget(self._build_workspace())
        splitter.addWidget(self._build_controls_panel())
        splitter.setSizes([820, 340])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setChildrenCollapsible(False)
        main_layout.addWidget(splitter)

    # place the original canvas next to the binary preview
    def _build_workspace(self) -> QSplitter:
        workspace: QSplitter = QSplitter(Qt.Orientation.Horizontal)
        workspace.addWidget(self._build_canvas_panel())
        workspace.addWidget(self._build_binary_preview_panel())
        workspace.setSizes([540, 280])
        workspace.setStretchFactor(0, 2)
        workspace.setStretchFactor(1, 1)
        workspace.setChildrenCollapsible(False)
        return workspace

    def _build_canvas_panel(self) -> QWidget:
        panel: QWidget = QWidget()
        layout: QVBoxLayout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.source_filename_label: QLabel = QLabel("No image selected", panel)
        self.source_filename_label.setWordWrap(True)
        self.image_canvas: ImageCanvas = ImageCanvas(panel)
        layout.addWidget(self.source_filename_label)
        layout.addWidget(self.image_canvas, stretch=1)
        return panel

    # place the threshold selector above the binary preview
    def _build_binary_preview_panel(self) -> QWidget:
        panel: QWidget = QWidget()
        panel.setMinimumWidth(180)
        layout: QVBoxLayout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.binary_preview_label: QLabel = QLabel("No image selected", panel)
        self.binary_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.binary_preview_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.binary_preview_label.setMinimumHeight(120)
        self.binary_preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("Binarized image", panel))
        self.threshold_method_combo: QComboBox = QComboBox(panel)
        for method in ThresholdMethod:
            self.threshold_method_combo.addItem(method.value, method)
        threshold_row.addWidget(self.threshold_method_combo)
        layout.addLayout(threshold_row)
        layout.addWidget(self.binary_preview_label, stretch=1)
        self.binary_preview_label.installEventFilter(self)
        return panel

    def _build_controls_panel(self) -> QWidget:
        container: QWidget = QWidget()
        container.setMinimumWidth(320)
        container_layout: QVBoxLayout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        scroll_area: QScrollArea = QScrollArea(container)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        panel: QWidget = QWidget()
        layout: QVBoxLayout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(8)
        self._build_file_controls(layout, panel)
        self._build_canvas_tools(layout, panel)
        self._build_size_controls(layout, panel)
        self._build_preview_controls(layout, panel)
        self._build_save_controls(layout, panel)
        layout.addStretch(1)
        scroll_area.setWidget(panel)
        container_layout.addWidget(scroll_area, stretch=1)
        self._build_navigation_controls(container_layout, container)
        return container

    def _build_file_controls(self, layout: QVBoxLayout, parent: QWidget) -> None:
        self.open_image_button: QPushButton = QPushButton("Open image", parent)
        self.source_path_label: QLabel = QLabel("Image path: —", parent)
        self.open_directory_button: QPushButton = QPushButton("Open directory", parent)
        self.input_directory_label: QLabel = QLabel("Input directory: —", parent)
        self.set_output_directory_button: QPushButton = QPushButton("Set output directory", parent)
        self.output_directory_label: QLabel = QLabel("Output directory: —", parent)
        for label in (
            self.source_path_label,
            self.input_directory_label,
            self.output_directory_label,
        ):
            label.setWordWrap(True)
        for widget in (
            self.open_image_button, self.source_path_label,
            self.open_directory_button, self.input_directory_label,
            self.set_output_directory_button, self.output_directory_label,
        ):
            layout.addWidget(widget)

    def _build_canvas_tools(self, layout: QVBoxLayout, parent: QWidget) -> None:
        tools_layout: QGridLayout = QGridLayout()
        self.fit_image_button: QPushButton = QPushButton("Fit image", parent)
        self.delete_selected_button = QPushButton("Delete selected", parent)
        self.clear_boxes_button = QPushButton("Clear boxes", parent)
        self.find_ka_button = QPushButton("Find Ka crops", parent)
        self.find_ka_button.setToolTip("Find candidate crops and classify each one with Glyphnet.")
        tools_layout.addWidget(self.fit_image_button, 0, 0)
        tools_layout.addWidget(self.delete_selected_button, 0, 1)
        tools_layout.addWidget(self.clear_boxes_button, 1, 0)
        tools_layout.addWidget(self.find_ka_button, 1, 1)
        layout.addLayout(tools_layout)

    def _build_size_controls(self, layout: QVBoxLayout, parent: QWidget) -> None:
        layout.addWidget(QLabel("Output size", parent))
        self.output_width_spinbox: QSpinBox = QSpinBox(parent)
        self.output_height_spinbox: QSpinBox = QSpinBox(parent)
        for spinbox, default_value in (
            (self.output_width_spinbox, DEFAULT_OUTPUT_SIZE[0]),
            (self.output_height_spinbox, DEFAULT_OUTPUT_SIZE[1]),
        ):
            spinbox.setRange(32, 2048)
            spinbox.setValue(default_value)
            spinbox.setSuffix(" px")
            spinbox.setMinimumHeight(30)
        size_layout: QHBoxLayout = QHBoxLayout()
        size_layout.setSpacing(2)
        size_layout.addWidget(QLabel("Width"))
        size_layout.addWidget(self.output_width_spinbox)
        size_layout.addWidget(QLabel("height"))
        size_layout.addWidget(self.output_height_spinbox)
        layout.addLayout(size_layout)

    def _build_preview_controls(self, layout: QVBoxLayout, parent: QWidget) -> None:
        layout.addWidget(QLabel("Processed preview", parent))
        self.preview_label: QLabel = QLabel("Select a character to preview", parent)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.preview_label.setMinimumSize(160, 160)
        self.preview_label.setMaximumHeight(220)
        self.preview_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.preview_label.installEventFilter(self)
        self.update_preview_button: QPushButton = QPushButton("Update preview", parent)
        self.classify_button = QPushButton("Classify image or crop", parent)
        layout.addWidget(self.preview_label)
        layout.addWidget(self.update_preview_button)
        layout.addWidget(self.classify_button)

    def _build_save_controls(self, layout: QVBoxLayout, parent: QWidget) -> None:
        self.class_label_edit: QLineEdit = QLineEdit(parent)
        self.class_label_edit.setPlaceholderText("ka / non_ka")
        self.class_label_edit.setToolTip("Use ka or non_ka to label crops for binary training.")
        self.filename_edit: QLineEdit = QLineEdit(parent)
        self.filename_edit.setPlaceholderText("output.png")
        for edit in (self.class_label_edit, self.filename_edit):
            edit.setMinimumWidth(240)
            edit.setFixedHeight(35)
        metadata_layout: QFormLayout = QFormLayout()
        metadata_layout.addRow("Class label", self.class_label_edit)
        metadata_layout.addRow("Filename", self.filename_edit)
        self.save_button: QPushButton = QPushButton("Save character", parent)
        self.save_crops_button: QPushButton = QPushButton("Save candidate crops", parent)
        self.save_crops_button.setToolTip("Save all displayed crops as padded, resized RGB images")
        self.use_crop_filter: QCheckBox = QCheckBox("Keep only Ka predictions on export", parent)
        self.use_crop_filter.setToolTip("Export only crops labeled Ka by the classifier.")
        layout.addLayout(metadata_layout)
        layout.addWidget(self.save_button)
        layout.addWidget(self.use_crop_filter)
        layout.addWidget(self.save_crops_button)

    def _build_navigation_controls(self, layout: QVBoxLayout, parent: QWidget) -> None:
        self.progress_label: QLabel = QLabel("-- / --", parent)
        self.previous_button: QPushButton = QPushButton("Previous image", parent)
        self.next_button: QPushButton = QPushButton("Next image", parent)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)
        navigation_layout: QHBoxLayout = QHBoxLayout()
        navigation_layout.addWidget(self.previous_button)
        navigation_layout.addWidget(self.next_button)
        layout.addWidget(self.progress_label)
        layout.addLayout(navigation_layout)

    def _connect_signals(self) -> None:
        self.open_image_button.clicked.connect(self.open_image)
        self.open_directory_button.clicked.connect(self.open_directory)
        self.set_output_directory_button.clicked.connect(self.set_output_directory)
        self.fit_image_button.clicked.connect(self.image_canvas.fit_image)
        self.delete_selected_button.clicked.connect(self.image_canvas.delete_selected_box)
        self.clear_boxes_button.clicked.connect(self.image_canvas.clear_boxes)
        self.threshold_method_combo.currentIndexChanged.connect(self.update_binary_preview)
        self.image_canvas.crop_changed.connect(self._clear_processed_preview)
        self.output_width_spinbox.valueChanged.connect(self._clear_processed_preview)
        self.output_height_spinbox.valueChanged.connect(self._clear_processed_preview)
        self.find_ka_button.clicked.connect(self.find_ka_crops)
        self.update_preview_button.clicked.connect(self.update_preview)
        self.classify_button.clicked.connect(self.classify_current_image)
        self.previous_button.clicked.connect(self.load_previous_image)
        self.next_button.clicked.connect(self.load_next_image)
        self.save_button.clicked.connect(self.save_current_result)
        self.save_crops_button.clicked.connect(self.save_candidate_crops)

    """ image IO and directory"""
    def open_image(self) -> None:
        selected_path, _ = QFileDialog.getOpenFileName(
            self, "Please select image", "", "Images (*.png *.jpg *.jpeg *.bmp);;All (*)"
        )
        if not selected_path:
            return
        image_path: Path = Path(selected_path)
        if self.load_source_image(image_path):
            self.input_image_paths = [image_path]
            self.current_image_index = 0
            self.input_directory_label.setText("No input directory selected")
            self._update_navigation()

    def open_directory(self) -> None:
        selected_path: str = QFileDialog.getExistingDirectory(
            self, "Please select an input directory", ""
        )
        if not selected_path:
            return
        directory: Path = Path(selected_path)
        try:
            image_paths: list[Path] = find_image_paths(directory)
        except OSError as error:
            QMessageBox.warning(self, "Cannot read directory", str(error))
            return
        if not image_paths:
            self.statusBar().showMessage("No supported images found in this directory")
            return
        if self.load_source_image(image_paths[0]):
            self.input_image_paths = image_paths
            self.current_image_index = 0
            self.input_directory_label.setText(str(directory))
            self._update_navigation()

    def load_source_image(self, image_path: Path) -> bool:
        if not self.image_canvas.load_image(image_path):
            QMessageBox.warning(self, "Failed to open", f"Cannot read image: {image_path.name}")
            return False
        self.current_source_path = image_path.resolve()
        self._clear_processed_preview()
        self.source_filename_label.setText(image_path.name)
        self.source_path_label.setText(str(self.current_source_path))
        self.filename_edit.setText(f"{image_path.stem}.png")
        self.class_label_edit.clear()
        self.statusBar().showMessage(f"Opened image: {image_path.name}")
        self.update_binary_preview()
        return True

    def load_previous_image(self) -> None:
        self._load_image_at_index(self.current_image_index - 1)

    def load_next_image(self) -> None:
        self._load_image_at_index(self.current_image_index + 1)

    def _load_image_at_index(self, index: int) -> None:
        if not 0 <= index < len(self.input_image_paths):
            return
        if self.load_source_image(self.input_image_paths[index]):
            self.current_image_index = index
            self._update_navigation()

    def _update_navigation(self) -> None:
        total: int = len(self.input_image_paths)
        self.progress_label.setText(
            f"{self.current_image_index + 1} / {total}" if total else "-- / --"
        )
        self.previous_button.setEnabled(0 < self.current_image_index < total)
        self.next_button.setEnabled(0 <= self.current_image_index < total - 1)

    def set_output_directory(self) -> None:
        selected_path: str = QFileDialog.getExistingDirectory(
            self, "Please select an output directory", ""
        )
        if selected_path:
            self.output_directory = Path(selected_path).resolve()
            self.output_directory_label.setText(str(self.output_directory))

    # detect candidate boxes, then classify the corresponding crops from the original image
    def find_ka_crops(self) -> None:
        image = self.image_canvas.get_original_image()
        if image is None:
            self.statusBar().showMessage("Please open an image first")
            return
        method: ThresholdMethod = self.threshold_method_combo.currentData()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        predictions: list[KaPrediction] | None = None
        classifier_error: str | None = None
        try:
            candidates, retried = find_ka_candidates_combined(np.asarray(image), self.detector_rng, method)
            boxes = [candidate.box for candidate in candidates]
            if boxes:
                try:
                    predictions = self._classify_boxes(image, boxes)
                except FileNotFoundError:
                    classifier_error = "Ka model checkpoint unavailable."
                except (OSError, ValueError, RuntimeError, KeyError, UnpicklingError) as error:
                    classifier_error = f"Classification failed: {error}"
        finally:
            QApplication.restoreOverrideCursor()
        self.image_canvas.show_crop_boxes(boxes, predictions)
        message = f"Found {len(boxes)} candidate crops."
        if predictions is not None:
            message += f" Glyphnet labeled {sum(result.label == 'ka' for result in predictions)} as Ka."
        elif classifier_error is not None:
            message += f" {classifier_error} Boxes are unscored."
        elif retried:
            message += " Tried a looser adaptive threshold."
        self.statusBar().showMessage(message)

    # use the checkpoint's input size and keep only a batch of prepared crops in memory
    def _classify_boxes(self, image: Image.Image, boxes: list[CropBox]) -> list[KaPrediction]:
        if not boxes:
            return []
        classifier = KaClassifier.load(KA_BINARY_CHECKPOINT)
        predictions: list[KaPrediction] = []
        for start in range(0, len(boxes), KA_BINARY_BATCH_SIZE):
            crops = [
                self._prepare_crop(image, box, output_size=classifier.image_size)
                for box in boxes[start:start + KA_BINARY_BATCH_SIZE]
            ]
            predictions.extend(classifier.predict(crops, batch_size=KA_BINARY_BATCH_SIZE))
        return predictions

    def update_binary_preview(self) -> None:
        image = self.image_canvas.get_original_image()
        if image is None:
            self.binary_preview_pixmap = None
        else:
            method: ThresholdMethod = self.threshold_method_combo.currentData()
            binary = prepare_binary_preview(image, method=method)
            self.binary_preview_pixmap = QPixmap.fromImage(ImageQt(binary))
        self._show_binary_preview()

    def _output_size(self) -> tuple[int, int]:
        return self.output_width_spinbox.value(), self.output_height_spinbox.value()

    # reproduce the padding for the same crop in preview, export and inference
    def _prepare_crop(
        self, image: Image.Image, box: CropBox, *, output_size: tuple[int, int] | None = None,
    ) -> Image.Image:
        rng = np.random.default_rng([SEED, *box])
        return prepare_processed_image(image, box, output_size or self._output_size(), rng)

    def update_preview(self) -> None:
        image = self.image_canvas.get_original_image()
        box = self.image_canvas.get_crop_box()
        if image is None or box is None:
            self._clear_processed_preview()
            self.statusBar().showMessage("Please select a crop box")
            return
        try:
            crop = self._prepare_crop(image, box)
        except (OSError, ValueError) as error:
            self._clear_processed_preview()
            QMessageBox.warning(self, "Processing failed", str(error))
            return
        self.preview_pixmap = QPixmap.fromImage(ImageQt(crop))
        self._show_preview()

    # classify the active crop or an image opened as an already cropped sample
    def classify_current_image(self) -> None:
        image = self.image_canvas.get_original_image()
        if image is None:
            self.statusBar().showMessage("Please open an image first")
            return
        if not KA_BINARY_CHECKPOINT.is_file():
            self.statusBar().showMessage("Train the Ka model with train_ka_binary.py first")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            box = self.image_canvas.get_crop_box()
            if box is None:
                prediction = KaClassifier.load(KA_BINARY_CHECKPOINT).predict([image])[0]
            else:
                prediction = self._classify_boxes(image, [box])[0]
                self.image_canvas.set_active_prediction(prediction)
        except (OSError, ValueError, RuntimeError, KeyError, UnpicklingError) as error:
            QMessageBox.warning(self, "Classification failed", str(error))
            return
        finally:
            QApplication.restoreOverrideCursor()
        label = "Ka" if prediction.label == "ka" else "Non-Ka"
        self.statusBar().showMessage(f"{label} · P(Ka) {prediction.ka_probability:.1%}")

    def _clear_processed_preview(self) -> None:
        self.preview_pixmap = None
        self._show_preview()

    def _show_binary_preview(self) -> None:
        if self.binary_preview_pixmap is None:
            self.binary_preview_label.clear()
            self.binary_preview_label.setText("No image selected")
            return
        self.binary_preview_label.setPixmap(self.binary_preview_pixmap.scaled(
            self.binary_preview_label.contentsRect().size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def _show_preview(self) -> None:
        if self.preview_pixmap is None:
            self.preview_label.clear()
            self.preview_label.setText("Select a character to preview")
            return
        self.preview_label.setPixmap(self.preview_pixmap.scaled(
            self.preview_label.contentsRect().size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Resize:
            # rescale the displayed pixmap when its preview area changes size
            if watched is self.binary_preview_label:
                self._show_binary_preview()
            elif watched is self.preview_label:
                self._show_preview()
        return super().eventFilter(watched, event)



    # export each crop with its displayed prediction and optionally exclude non-Ka boxes
    def save_candidate_crops(self) -> None:
        image = self.image_canvas.get_original_image()
        source_path, directory = self.current_source_path, self.output_directory
        if image is None or source_path is None:
            self.statusBar().showMessage("Please open an image first")
            return
        if directory is None:
            self.statusBar().showMessage("Please select an output directory")
            return
        results = self.image_canvas.get_crop_results()
        if not results:
            self.statusBar().showMessage("No candidate boxes to save")
            return

        use_filter = self.use_crop_filter.isChecked()
        saved = 0
        rejected = 0
        stage = "Export failed"
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if use_filter:
                stage = "Classification failed"
                unscored_boxes = [box for box, prediction in results if prediction is None]
                if unscored_boxes:
                    new_predictions = iter(self._classify_boxes(image, unscored_boxes))
                    results = [(box, prediction or next(new_predictions)) for box, prediction in results]
                    self.image_canvas.set_crop_predictions([prediction for _, prediction in results])
            stage = "Export failed"
            for box, prediction in results:
                if use_filter and prediction is not None and prediction.label == "non_ka":
                    rejected += 1
                    continue
                crop = self._prepare_crop(image, box)
                filename = f"{source_path.stem}_crop_{saved + 1:03d}.png"
                save_crop(crop, directory, filename, source_path, None, box, prediction=prediction)
                saved += 1
        except (OSError, ValueError, RuntimeError, KeyError, UnpicklingError) as error:
            QMessageBox.warning(self, stage, f"{saved} crops saved. {error}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        message = f"Saved {saved} candidate crops."
        if use_filter:
            message += f" Rejected {rejected} as non-Ka."
        self.statusBar().showMessage(message)

    def save_current_result(self) -> None:
        image = self.image_canvas.get_original_image()
        box = self.image_canvas.get_crop_box()
        source_path, directory = self.current_source_path, self.output_directory
        if image is None or source_path is None or box is None:
            self.statusBar().showMessage("Please select a crop box before saving")
            return
        if directory is None:
            self.statusBar().showMessage("Please select an output directory")
            return
        label = self.class_label_edit.text().strip() or None
        filename = self.filename_edit.text().strip()
        try:
            crop = self._prepare_crop(image, box)
            output_path = save_crop(
                crop, directory, filename, source_path, label, box,
                prediction=self.image_canvas.get_active_prediction(),
            )
        except ValueError as error:
            self.statusBar().showMessage(str(error))
            return
        except OSError as error:
            QMessageBox.warning(self, "Save failed", str(error))
            return
        self.filename_edit.setText(Path(filename).with_suffix(".png").name)
        self.statusBar().showMessage(f"Saved: {output_path.name}")


def main() -> None:
    app: QApplication = QApplication(sys.argv)
    window: DatasetProcessWindow = DatasetProcessWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
