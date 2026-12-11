from __future__ import annotations

from math import ceil, floor
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from PIL.ImageQt import fromqpixmap
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPen, QPixmap, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QWidget,
)

from pretreatment import CropBox

if TYPE_CHECKING:
    from ka_binary import KaPrediction


class SelectionBox(QGraphicsRectItem):
    # assign each automatic candidate a color and keep manual boxes yellow
    def __init__(self, bounds: QRectF, candidate_index: int | None = None) -> None:
        super().__init__()
        self.bounds = bounds
        self.unscored_color = (
            QColor("#ffd54f") if candidate_index is None
            else QColor.fromHsv((205 + candidate_index * 137) % 360, 205, 230)
        )
        pen = QPen(self.unscored_color, 4)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setZValue(5)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.prediction: KaPrediction | None = None
        self.score_background = QGraphicsRectItem(self)
        self.score_background.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.score_background.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.score_background.setPen(QPen(Qt.PenStyle.NoPen))
        self.score_background.hide()
        self.score_text = QGraphicsSimpleTextItem(self.score_background)
        self.score_text.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.score_text.setBrush(QColor("white"))
        self.score_text.setPos(4, 2)

    # attach the classifier result to this rectangle and keep its label readable at any zoom
    def set_prediction(self, prediction: KaPrediction | None) -> None:
        self.prediction = prediction
        pen = self.pen()
        pen.setColor(self.unscored_color)
        pen.setStyle(Qt.PenStyle.SolidLine)
        if prediction is None:
            self.score_background.hide()
            self.setToolTip("")
        else:
            is_ka = prediction.label == "ka"
            label = "Ka" if is_ka else "Non-Ka"
            text = f"{label} · P(Ka) {prediction.ka_probability:.1%}"
            pen.setColor(QColor("#37c77a" if is_ka else "#b6b8bf"))
            if not is_ka:
                pen.setStyle(Qt.PenStyle.DashLine)
            self.score_text.setText(text)
            size = self.score_text.boundingRect()
            self.score_background.setRect(0, 0, size.width() + 8, size.height() + 4)
            self.score_background.setBrush(QColor("#145238" if is_ka else "#323740"))
            self.score_background.setPos(self.rect().topLeft())
            self.score_background.show()
            self.setToolTip(text)
        self.setPen(pen)

    # keep the moved rectangle inside the original image
    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: object) -> object:
        if (
            change == QGraphicsItem.GraphicsItemChange.ItemPositionChange
            and isinstance(value, QPointF)
        ):
            rect: QRectF = self.rect()
            return QPointF(
                max(
                    self.bounds.left() - rect.left(),
                    min(value.x(), self.bounds.right() - rect.right()),
                ),
                max(
                    self.bounds.top() - rect.top(),
                    min(value.y(), self.bounds.bottom() - rect.bottom()),
                ),
            )
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.prediction is not None:
            # moving the frame changes the crop, so the old score is no longer valid
            self.set_prediction(None)
        return super().itemChange(change, value)


class ImageCanvas(QGraphicsView):
    crop_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self.box_items: list[SelectionBox] = []
        self.box_item: SelectionBox | None = None  # active box for the crop

        # mouse operation state
        self.draft_box_item: SelectionBox | None = None
        self.box_start_scene_position: QPointF | None = None
        self.pan_last_view_position: QPoint | None = None    # mouse position in view when move the canvas
        self.dragged_item: SelectionBox | None = None
        self.drag_offset_scene: QPointF = QPointF()
        self.auto_fit_enabled: bool = True
        self.fit_scale: float = 1.0

        self.graphics_scene: QGraphicsScene = QGraphicsScene(self)
        self.setScene(self.graphics_scene)
        # image shown currently
        self.image_item: QGraphicsPixmapItem = self.graphics_scene.addPixmap(QPixmap())
        self.image_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

    # replace the source image and reset the canvas tools
    def load_image(self, image_path: Path) -> bool:
        pixmap: QPixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return False
        pixmap.setDevicePixelRatio(1.0)
        self.clear_draft_box()
        self.clear_boxes()
        self.pan_last_view_position = None
        self.dragged_item = None
        self.unsetCursor()
        self.image_item.setPixmap(pixmap)
        self.setSceneRect(self.image_item.boundingRect())
        self.fit_image()
        return True

    # return the same source pixels used by the canvas coordinates
    def get_original_image(self) -> Image.Image | None:
        pixmap: QPixmap = self.image_item.pixmap()
        if pixmap.isNull():
            return None
        return fromqpixmap(pixmap).convert("RGB")

    # reset the view to fit the source image
    def fit_image(self) -> None:
        if self.image_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.fit_scale = self.transform().m11()
        self.auto_fit_enabled = True

    # read the active box for single-crop preview and saving
    def get_crop_box(self) -> CropBox | None:
        return self._crop_box_for_item(self.box_item) if self.box_item is not None else None

    def get_active_prediction(self) -> KaPrediction | None:
        return self.box_item.prediction if self.box_item is not None else None

    def set_active_prediction(self, prediction: KaPrediction) -> None:
        if self.box_item is not None:
            self.box_item.set_prediction(prediction)

    # read all boxes in display order, including edits
    def get_crop_boxes(self) -> list[CropBox]:
        return [crop for box in self.box_items if (crop := self._crop_box_for_item(box)) is not None]

    def get_crop_results(self) -> list[tuple[CropBox, KaPrediction | None]]:
        return [
            (crop, item.prediction)
            for item in self.box_items
            if (crop := self._crop_box_for_item(item)) is not None
        ]

    def set_crop_predictions(self, predictions: list[KaPrediction | None]) -> None:
        items = [item for item in self.box_items if self._crop_box_for_item(item) is not None]
        for item, prediction in zip(items, predictions, strict=True):
            item.set_prediction(prediction)

    def _crop_box_for_item(self, item: SelectionBox) -> CropBox | None:
        rect: QRectF = item.mapRectToScene(item.rect()).intersected(self.image_item.boundingRect())
        if rect.isEmpty():
            return None
        return floor(rect.left()), floor(rect.top()), ceil(rect.right()), ceil(rect.bottom())

    # display candidates and select the first one
    def show_crop_boxes(self, boxes: list[CropBox], predictions: list[KaPrediction] | None = None) -> None:
        self.clear_draft_box()
        self.clear_boxes()
        for index, (left, top, right, bottom) in enumerate(boxes):
            item = SelectionBox(self.image_item.boundingRect(), index)
            item.setRect(QRectF(left, top, right - left, bottom - top))
            self.graphics_scene.addItem(item)
            self.box_items.append(item)
        if predictions is not None:
            self.set_crop_predictions(predictions)
        if self.box_items:
            self._activate_box(self.box_items[0])

    def _activate_box(self, box: SelectionBox) -> None:
        if self.box_item is not None:
            self.box_item.setZValue(5)
        self.box_item = box
        box.setZValue(6)
        self.graphics_scene.clearSelection()
        box.setSelected(True)
        self.crop_changed.emit()

    def clear_draft_box(self) -> None:
        self.box_start_scene_position = None
        if self.draft_box_item is not None:
            self.graphics_scene.removeItem(self.draft_box_item)
            self.draft_box_item = None

    def clear_boxes(self) -> None:
        for box in self.box_items:
            self.graphics_scene.removeItem(box)
        self.box_items.clear()
        self.box_item = None
        self.dragged_item = None
        self.crop_changed.emit()

    def delete_selected_box(self) -> None:
        box = self.box_item
        if box is None or not box.isSelected():
            return
        self.graphics_scene.removeItem(box)
        self.box_items.remove(box)
        self.box_item = None
        self.dragged_item = None
        if self.box_items:
            self._activate_box(self.box_items[0])
        else:
            self.crop_changed.emit()

    # start panning, drawing or moving a crop depending on the mouse gesture
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.image_item.pixmap().isNull():
            event.accept()
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        view_position = event.position().toPoint()
        scene_position = self.mapToScene(view_position)
        wants_pan = event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        )
        if wants_pan:
            self.pan_last_view_position = view_position
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                if self.image_item.boundingRect().contains(scene_position):
                    self._begin_box(scene_position)
            elif (box := self._find_box_border(view_position)) is not None:
                self._activate_box(box)
                self.dragged_item = box
                self.drag_offset_scene = scene_position - box.pos()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        view_position: QPoint = event.position().toPoint()
        scene_position: QPointF = self.mapToScene(view_position)
        if self.pan_last_view_position is not None:
            self._pan_view(view_position)
        elif self.draft_box_item is not None:
            self._update_draft_box(scene_position)
        elif self.dragged_item is not None:
            self.dragged_item.setPos(scene_position - self.drag_offset_scene)
        else:
            super().mouseMoveEvent(event)
            return
        event.accept()

    # finish a pan, a new crop or a box drag
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.pan_last_view_position is not None and event.button() in (
            Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton
        ):
            self.pan_last_view_position = None
            self.unsetCursor()
        elif event.button() == Qt.MouseButton.LeftButton:
            if self.draft_box_item is not None:
                self._update_draft_box(self.mapToScene(event.position().toPoint()))
                self._commit_draft_box()
            if self.dragged_item is not None:
                self.dragged_item = None
                self.crop_changed.emit()
        event.accept()

    # zoom relative to the fit scale
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.image_item.pixmap().isNull():
            event.ignore()
            return
        steps: float = event.angleDelta().y() / 120.0
        if steps == 0:
            steps = event.pixelDelta().y() / 60.0
        if steps == 0:
            event.accept()
            return
        current_scale: float = self.transform().m11()
        # use the fit scale as a reference so we can zoom out past it
        min_scale: float = self.fit_scale * 0.05
        max_scale: float = self.fit_scale * 20.0
        target_scale: float = max(min_scale, min(current_scale * 1.2 ** steps, max_scale))
        self.auto_fit_enabled = False
        self.scale(target_scale / current_scale, target_scale / current_scale)
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected_box()
            event.accept()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.auto_fit_enabled:
            self.fit_image()

    def _begin_box(self, scene_position: QPointF) -> None:
        self.clear_draft_box()
        self.box_start_scene_position = scene_position
        self.draft_box_item = SelectionBox(self.image_item.boundingRect())
        self.draft_box_item.setRect(QRectF(scene_position, scene_position))
        self.draft_box_item.setZValue(6)
        self.graphics_scene.addItem(self.draft_box_item)

    def _update_draft_box(self, scene_position: QPointF) -> None:
        if self.draft_box_item is None or self.box_start_scene_position is None:
            return
        bounds: QRectF = self.image_item.boundingRect()
        clamped_position: QPointF = QPointF(
            max(bounds.left(), min(scene_position.x(), bounds.right())),
            max(bounds.top(), min(scene_position.y(), bounds.bottom())),
        )
        self.draft_box_item.setRect(
            QRectF(self.box_start_scene_position, clamped_position).normalized()
        )

    def _commit_draft_box(self) -> None:
        if self.draft_box_item is None:
            return
        rect: QRectF = self.draft_box_item.rect()
        if rect.width() >= 1 and rect.height() >= 1:
            # only new box is created, we clean old box
            self.clear_boxes()
            box = self.draft_box_item
            self.draft_box_item = None
            self.box_items.append(box)
            self._activate_box(box)
        self.clear_draft_box()

    def _pan_view(self, view_position: QPoint) -> None:
        if self.pan_last_view_position is None:
            return
        delta: QPoint = view_position - self.pan_last_view_position
        self.pan_last_view_position = view_position
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())

    # detect a border in view coordinates so its hit area is independent of zoom
    def _find_box_border(self, view_position: QPoint) -> SelectionBox | None:
        cursor: QPointF = QPointF(view_position)
        for box in sorted(self.box_items, key=lambda item: item.zValue(), reverse=True):
            scene_rect: QRectF = box.mapRectToScene(box.rect())
            view_rect: QRectF = self.viewportTransform().mapRect(scene_rect)
            outer: QRectF = view_rect.adjusted(-5, -5, 5, 5)
            inner: QRectF = view_rect.adjusted(5, 5, -5, -5)
            inside_inner: bool = inner.isValid() and inner.contains(cursor)
            if outer.contains(cursor) and not inside_inner:
                return box
        return None
