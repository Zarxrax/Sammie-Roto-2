"""
GUI utility widgets for Sammie-Roto application.

This module contains reusable UI components including:
- ConsoleRedirect: Redirects stdout/stderr to GUI console
- ColorDisplayWidget: Displays object colors
- UpdateChecker: Checks GitHub for newer releases
- UpdateBanner: Colored bar shown above the main window when an update exists
- UpdateDialog: Shows the release notes for all missed versions
- ClickableLabel: QLabel with double-click support
- HotkeysHelpDialog: Displays keyboard shortcuts
- PointTable: Table widget for displaying segmentation points
- ImageViewer: Custom graphics view for image display with zoom/pan
- FrameSlider: Custom QSlider with visual in/out point indicators and range highlighting
- MemoryIndicator: Status bar readout of system-wide RAM and VRAM usage
"""

import ctypes
import math
import os
import re
import threading
import webbrowser
import requests
import psutil
import torch
from packaging import version
from datetime import datetime
from PySide6.QtWidgets import (
    QLabel, QTableWidget, QTableWidgetItem, QAbstractItemView, 
    QHeaderView, QPushButton, QWidget, QHBoxLayout, QVBoxLayout,
    QDialog, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QColorDialog, QSlider, QStyleOptionSlider, QStyle, QMessageBox,
    QApplication, QLineEdit, QFrame, QTextBrowser
)
from PySide6.QtGui import (
    QPixmap, QMouseEvent, QWheelEvent, QPainter, QColor, QIcon,
    QPen, QPalette, QKeyEvent, QCursor
)
from PySide6.QtCore import (
    Qt, QPointF, QObject, Signal, QRect, QTimer
)

from sammie import core
from sammie.settings_manager import get_settings_manager

# ==================== CONSOLE REDIRECT ====================

class ConsoleRedirect(QObject):
    """Redirects stdout/stderr to GUI console with support for progress updates"""
    text_written = Signal(str, bool)  # text, is_carriage_return

    def __init__(self):
        super().__init__()
        # Create log file
        self.log_file = open("sammie_debug.log", "w", encoding="utf-8")
        self.log_file.write(f"\n=== Started: {datetime.now()} ===\n")
        self.log_file.flush()
        
    def write(self, text):
        if not text:
            return
        # Write to log file
        self.log_file.write(text)
        self.log_file.flush()
        
        # Detect carriage return without newline (tqdm-like progress)
        if "\r" in text and not text.endswith("\n"):
            clean = text.split("\r")[-1]  # take the last part after \r
            self.text_written.emit(clean, True)
        else:
            self.text_written.emit(text, False)

    def flush(self):
        pass
        
    def close(self):
        self.log_file.write(f"=== Ended: {datetime.now()} ===\n")
        self.log_file.close()


# ==================== COLOR DISPLAY ====================

class ColorDisplayWidget(QLabel):
    """Widget to display a colored rectangle representing object colors"""
    
    def __init__(self, color_rgb, size=(20, 16)):
        super().__init__()
        self.color_rgb = color_rgb
        self.swatch_size = size
        self.setFixedSize(*size)
        self.update_color()
    
    def update_color(self):
        """Renders the color rectangle with border"""
        pixmap = QPixmap(*self.swatch_size)
        pixmap.fill(Qt.GlobalColor.transparent)
        
        painter = QPainter(pixmap)
        
        # Fill with the specified color
        if self.color_rgb is None:
            r, g, b = (0, 255, 0)  # fallback default
        else:
            r, g, b = self.color_rgb
        color = QColor(r, g, b)
        painter.fillRect(1, 1, self.swatch_size[0]-2, self.swatch_size[1]-2, color)
        
        # Draw border
        painter.setPen(QColor(100, 100, 100))
        painter.drawRect(0, 0, self.swatch_size[0]-1, self.swatch_size[1]-1)
        painter.end()
        
        self.setPixmap(pixmap)
    
    def set_color(self, color_rgb):
        """Update the displayed color"""
        self.color_rgb = color_rgb
        self.update_color()

class ColorPickerWidget(ColorDisplayWidget):
    """Clickable color display widget that opens a color picker dialog    
    Extends ColorDisplayWidget to add click functionality for choosing colors.
    Used for selecting background colors.
    """

    color_changed = Signal(tuple)  # Emits (r, g, b) tuple
    
    def __init__(self, color_rgb=(0, 255, 0), size=(20, 16)):
        super().__init__(color_rgb, size)
        self.setToolTip("Click to choose background color")
        # Make it look clickable
        self.setCursor(Qt.PointingHandCursor)
    
    def mousePressEvent(self, event):
        """Handle mouse click to open color picker"""
        if event.button() == Qt.LeftButton:
            self._open_color_dialog()
        super().mousePressEvent(event)
    
    def _open_color_dialog(self):
        """Open color picker dialog"""
        
        current_color = QColor(*self.color_rgb)
        color = QColorDialog.getColor(
            current_color,
            self,
            "Choose Greenscreen Color",
            QColorDialog.DontUseNativeDialog  # Use Qt dialog for consistency
        )
        
        if color.isValid():
            new_color = (color.red(), color.green(), color.blue())
            self.set_color(new_color)
            self.color_changed.emit(new_color)

# ==================== UPDATE CHECKER ====================

def _clean_release_notes(text):
    """Remove HTML comments and images (the notes viewer can't load them) and tidy blank lines."""
    text = (text or "").replace("\r\n", "\n")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<img[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class UpdateChecker(QObject):
    """Checks GitHub for newer releases in a background thread.

    Emits `checked(info, silent)` when finished. `info` always has an
    "update_available" key. When it is True, `info` also has "current_version",
    "latest_version", "notes" (release notes of every newer release, newest
    first) and "url". If the check failed, `info` has an "error" message instead.
    """
    checked = Signal(object, bool)  # info dict, silent

    def check_for_updates(self, current_version, silent=True, repo="Zarxrax/Sammie-Roto-2", timeout=5):
        def worker():
            self.checked.emit(self._fetch(current_version, repo, timeout), silent)
        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _fetch(current_version, repo, timeout):
        try:
            response = requests.get(
                f"https://api.github.com/repos/{repo}/releases",
                headers={"Accept": "application/vnd.github+json"},
                timeout=timeout,
            )
            response.raise_for_status()
            current = version.parse(str(current_version).lstrip("v"))

            # Every published (not draft, not pre-release) release newer than the one installed
            newer = []
            for release in response.json():
                if release.get("draft") or release.get("prerelease"):
                    continue
                try:
                    release_version = version.parse(release.get("tag_name", "").lstrip("v"))
                except version.InvalidVersion:
                    continue
                if release_version > current:
                    newer.append((release_version, release))

            if not newer:
                return {"update_available": False}

            newer.sort(key=lambda item: item[0], reverse=True)
            sections = []
            for _, release in newer:
                tag = release["tag_name"].lstrip("v")
                notes = _clean_release_notes(release.get("body")) or "No release notes."
                sections.append(f"## Version {tag}\n\n{notes}")

            return {
                "update_available": True,
                "current_version": str(current_version),
                "latest_version": newer[0][1]["tag_name"].lstrip("v"),
                "notes": "\n\n---\n\n".join(sections),
                "url": f"https://github.com/{repo}/releases",
            }
        except Exception as e:
            return {"update_available": False, "error": str(e)}


class UpdateBanner(QFrame):
    """Colored bar shown at the top of the main window when an update is available."""
    details_requested = Signal()
    ignore_requested = Signal()

    # Fixed colors so the banner stands out in both light and dark themes
    STYLE = """
        QFrame#updateBanner { background-color: #0b5cad; }
        QFrame#updateBanner QLabel { color: white; font-weight: bold; }
        QFrame#updateBanner QPushButton {
            color: white; border: 1px solid white; border-radius: 3px; padding: 3px 12px;
        }
        QFrame#updateBanner QPushButton:hover { background-color: #1a74d1; }
        QFrame#updateBanner QPushButton#dismissButton { border: none; font-size: 16px; padding: 0px 8px; }
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("updateBanner")
        self.setStyleSheet(self.STYLE)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 5, 6, 5)

        self.label = QLabel()
        layout.addWidget(self.label, 1)

        details_button = QPushButton("View changes and update")
        details_button.setCursor(QCursor(Qt.PointingHandCursor))
        details_button.clicked.connect(self.details_requested)
        layout.addWidget(details_button)

        ignore_button = QPushButton("Ignore this update")
        ignore_button.setToolTip("Hide this banner until an even newer version is released")
        ignore_button.setCursor(QCursor(Qt.PointingHandCursor))
        ignore_button.clicked.connect(self.ignore_requested)
        ignore_button.clicked.connect(self.hide)
        layout.addWidget(ignore_button)

        dismiss_button = QPushButton("\u00d7")
        dismiss_button.setObjectName("dismissButton")
        dismiss_button.setToolTip("Dismiss until the next time Sammie-Roto starts")
        dismiss_button.setCursor(QCursor(Qt.PointingHandCursor))
        dismiss_button.clicked.connect(self.hide)
        layout.addWidget(dismiss_button)

        self.hide()

    def show_update(self, latest_version):
        self.label.setText(f"Sammie-Roto {latest_version} is available.")
        self.show()


class UpdateDialog(QDialog):
    """Shows the release notes of every version the user has missed.

    exec() returns QDialog.Accepted only if the user clicked "Exit and Update".
    """

    def __init__(self, parent, info):
        super().__init__(parent)
        self.url = info["url"]
        self.setWindowTitle("Update Available")
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"<b>Sammie-Roto {info['latest_version']}</b> is available. "
            f"You are using {info['current_version']}."
        ))

        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(info["notes"])
        layout.addWidget(notes, 1)

        explanation = QLabel(
            "Sammie-Roto will save your session and close, then the updater "
            "will open in a separate window."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        buttons = QHBoxLayout()
        update_button = QPushButton("Exit and Update")
        update_button.setDefault(True)
        update_button.clicked.connect(self.accept)
        buttons.addWidget(update_button)

        github_button = QPushButton("View on GitHub")
        github_button.clicked.connect(lambda: webbrowser.open(self.url))
        buttons.addWidget(github_button)

        buttons.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)


# ==================== CLICKABLE LABEL ====================

class ClickableLabel(QLabel):
    """A QLabel that emits a signal when double-clicked"""
    doubleClicked = Signal()
    
    def __init__(self, text=""):
        super().__init__(text)
        self.setStyleSheet("QLabel:hover { color: #0078d4; }")  # Visual feedback on hover
    
    def mouseDoubleClickEvent(self, event):
        """Handle double-click events"""
        if event.button() == Qt.LeftButton:
            self.doubleClicked.emit()
        super().mouseDoubleClickEvent(event)


# ==================== HOTKEYS HELP DIALOG ====================

class HotkeysHelpDialog(QDialog):
    """Dialog displaying all keyboard shortcuts"""
    
    def __init__(self, shortcuts, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.resize(500, 600)

        layout = QVBoxLayout(self)

        # Create table
        table = QTableWidget(self)
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Shortcut", "Description"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.NoSelection)

        # Fill table
        table.setRowCount(len(shortcuts))
        for row, (key, desc) in enumerate(shortcuts):
            table.setItem(row, 0, QTableWidgetItem(key))
            table.setItem(row, 1, QTableWidgetItem(desc))

        layout.addWidget(table)

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)


# ==================== POINT TABLE ====================

class PointTable(QTableWidget):
    """Custom table widget for displaying point data with delete functionality"""
    
    point_selected = Signal(list)  # Emits list of selected points data: {frame, object_id, x, y}

    def __init__(self):
        super().__init__()
        self.current_frame = 0  # Track current frame for show_all_points feature
        self._setup_table()
        self.itemSelectionChanged.connect(self._on_selection_changed)
    
    def _setup_table(self):
        """Initialize table structure and appearance"""
        # Set up columns (added one more for delete button)
        self.setColumnCount(6)
        self.setHorizontalHeaderLabels(["Frame", "Object ID", "Type", "X", "Y", "Action"])
        
        # Configure table behavior
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSortingEnabled(False)
        self.setAlternatingRowColors(True)
        
        # Configure column widths
        header = self.horizontalHeader()
        self.setColumnWidth(0, 60)    # Frame
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)  # Object ID auto-resize
        self.setColumnWidth(2, 60)    # Type
        self.setColumnWidth(3, 60)    # X
        self.setColumnWidth(4, 60)    # Y
        self.setColumnWidth(5, 80)    # Action (Delete button)
    
    def _create_colored_object_id_widget(self, object_id):
        """Create a widget with colored square and object ID number"""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(5, 2, 5, 2)
        layout.setSpacing(5)
        
        # Create colored square
        if 0 <= object_id < len(core.PALETTE):
            color_widget = ColorDisplayWidget(core.PALETTE[object_id], size=(16, 12))
        else:
            # Fallback for out-of-range object IDs
            color_widget = ColorDisplayWidget((128, 128, 128), size=(16, 12))
        
        # Create label with object ID number
        id_label = QLabel(str(object_id))
        id_label.setAlignment(Qt.AlignCenter)
        
        # Get object name from settings
        settings_mgr = get_settings_manager()
        object_names = settings_mgr.get_session_setting("object_names", {})
        object_name = object_names.get(str(object_id), "")
        
        # Add to layout
        layout.addWidget(color_widget)
        layout.addWidget(id_label)

        # Add name label if there's a name
        if object_name:
            name_label = QLabel(f"({object_name})")
            name_label.setStyleSheet("color: gray; font-style: italic;")
            layout.addWidget(name_label)
        
        layout.addStretch()  # Push everything to the left

        return widget
    
    def add_point(self, frame, object_id, positive, x, y):
        """Add a new point to the table"""
        # Check if show_all_points is enabled and if frame matches current_frame
        settings_mgr = get_settings_manager()
        show_all_points = settings_mgr.get_session_setting("show_all_points", True)
        
        if not show_all_points and frame != self.current_frame:
            # Don't add the point if show_all_points is disabled and frame doesn't match
            return
        
        row_count = self.rowCount()
        self.insertRow(row_count)

        # Create regular items for most columns
        items = [
            (0, QTableWidgetItem(str(frame))),
            #(2, QTableWidgetItem("➕" if positive else "➖")),
            (3, QTableWidgetItem(str(x))),
            (4, QTableWidgetItem(str(y)))
        ]
        
        # Set regular items
        for col, item in items:
            self.setItem(row_count, col, item)

        # Set icon for positive/negative column
        type_item = QTableWidgetItem()
        if positive:
            type_item.setIcon(QIcon(":/icons/plus.png"))
        else:
            type_item.setIcon(QIcon(":/icons/minus.png"))
        self.setItem(row_count, 2, type_item)

        # Store the boolean value in the item's user data
        #type_item.setData(Qt.UserRole, positive)
        #self.setItem(row_count, 2, type_item)
        
        # Set colored widget for Object ID column
        colored_widget = self._create_colored_object_id_widget(object_id)
        self.setCellWidget(row_count, 1, colored_widget)
        
        # Add delete button in the last column
        self._add_delete_button(row_count)
        
        self.scrollToBottom()
    
    def set_current_frame(self, frame):
        """Update current frame and refresh table if show_all_points is enabled"""
        self.current_frame = frame
        settings_mgr = get_settings_manager()
        show_all_points = settings_mgr.get_session_setting("show_all_points", True)
        
        if not show_all_points:
            # Refresh table to show only points for current frame
            # This will be called by parent window with all points
            pass  # The refresh will be handled by parent window's _refresh_table method
    
    def _add_delete_button(self, row):
        """Add a delete button to the specified row"""
        delete_btn = QPushButton("Delete")
        delete_btn.setMaximumWidth(70)
        
        # Connect the button to delete this specific row
        delete_btn.clicked.connect(lambda _, r=row: self.delete_selected_row(r))
        
        # Create a widget container for centering the button
        widget_container = QWidget()
        layout = QHBoxLayout(widget_container)
        layout.addWidget(delete_btn)
        layout.setContentsMargins(5, 2, 5, 2)
        layout.setAlignment(Qt.AlignCenter)
        
        self.setCellWidget(row, 5, widget_container)
    
    def delete_selected_row(self, single_row):
        """Delete the currently selected rows or a single specified row"""
        selected_rows = self.selectionModel().selectedRows()
        
        # If there are selected rows AND the clicked row is in the selection, delete all selected
        if selected_rows and single_row in [idx.row() for idx in selected_rows]:
            rows = sorted([idx.row() for idx in selected_rows], reverse=True)
        # Otherwise, delete only the single clicked row
        else:
            rows = [single_row] if single_row is not None and single_row < self.rowCount() else []

        if not rows:
            return
        
        # Block signals to prevent selection changes during deletion.
        # try/finally guarantees they are re-enabled even if something raises.
        self.blockSignals(True)
        try:

            # Batch remove all points first
            removed_points = []
            for row in rows:
                if row >= self.rowCount():
                    continue
            
                # Get point data from row
                frame_item = self.item(row, 0)
                if not frame_item:
                    continue
            
                frame = int(frame_item.text())
            
                # Get object ID from the colored widget
                object_id = 0
                widget = self.cellWidget(row, 1)
                if widget:
                    labels = widget.findChildren(QLabel)
                    for label in labels:
                        try:
                            object_id = int(label.text())
                            break
                        except ValueError:
                            continue
            
                # Get coordinates
                x_item = self.item(row, 3)
                y_item = self.item(row, 4)
                if not x_item or not y_item:
                    continue
            
                x, y = int(x_item.text()), int(y_item.text())
            
                # Remove point from manager
                if hasattr(self, 'parent_window') and hasattr(self.parent_window, 'point_manager'):
                    removed_point = self.parent_window.point_manager.remove_point(frame, object_id, x, y)
                    if removed_point:
                        removed_points.append(removed_point)
                        print(f"Deleted point: Frame {frame}, Object {object_id}, Position ({x}, {y})")
                    elif len(rows) == 1:  # Single deletion - print warning
                        print(f"Warning: Point not found in manager: Frame {frame}, Object {object_id}, Position ({x}, {y})")
        
            # Remove all rows from table
            for row in rows:
                self.removeRow(row)
            self.clearSelection()
            self._update_delete_buttons()
        finally:
            self.blockSignals(False)

        # The selection was cleared while signals were blocked, so tell listeners
        # explicitly (otherwise e.g. a selected-point highlight would go stale)
        self.point_selected.emit([])
        
        
        # Remove only the masks the points belonged to, then replay points to regenerate them
        if removed_points and hasattr(self, 'parent_window'):
            self.parent_window.point_manager.remove_masks_of_points(removed_points)
            self.parent_window._invalidate_deduplication()

            # Replay points to regenerate masks for affected frames 
            points = self.parent_window.point_manager.get_all_points()
            self.parent_window.sam_manager.propagated = False
            self.parent_window.update_tracking_status()  # also marks matting and removal as stale
            self.parent_window.sam_manager.replay_points(points)

    def _update_delete_buttons(self):
        """Update all delete button connections after a row is removed"""
        for row in range(self.rowCount()):
            widget_container = self.cellWidget(row, 5)
            if widget_container:
                # Find the delete button in the container
                delete_btn = widget_container.findChild(QPushButton)
                if delete_btn:
                    # Disconnect all previous connections and reconnect with correct row
                    delete_btn.clicked.disconnect()
                    delete_btn.clicked.connect(lambda _, r=row: self.delete_selected_row(r))
    
    def clear_points(self):
        """Remove all points from the table"""
        self.setRowCount(0)
    
    def _on_selection_changed(self):
        """Handle row selection changes"""
        selected_rows = self.selectionModel().selectedRows()
        point_data = []
        if selected_rows:
            for row in selected_rows:
                point = self._get_point_from_row(row.row())
                if point is not None:  # skip rows that couldn't be read
                    point_data.append(point)
            if point_data:
                self.point_selected.emit(point_data)
        else:
            # No selection - emit None or empty dict
            self.point_selected.emit([])
    
    def _get_point_from_row(self, row):
        """Extract point data from a table row"""
        if row >= self.rowCount():
            return None
        
        # Get frame
        frame_item = self.item(row, 0)
        if not frame_item:
            return None
        frame = int(frame_item.text())
        
        # Get object ID
        object_id = 0
        widget = self.cellWidget(row, 1)
        if widget:
            labels = widget.findChildren(QLabel)
            for label in labels:
                try:
                    object_id = int(label.text())
                    break
                except ValueError:
                    continue
        
        # Get coordinates
        x_item = self.item(row, 3)
        y_item = self.item(row, 4)
        if not x_item or not y_item:
            return None
        
        x = int(x_item.text())
        y = int(y_item.text())
        
        return {
            'frame': frame,
            'object_id': object_id,
            'x': x,
            'y': y
        }


# ==================== IMAGE VIEWER ====================

class ImageViewer(QGraphicsView):
    """Custom graphics view for image display with zoom and pan functionality"""
    
    # Add signal for point clicks
    point_clicked = Signal(int, int, bool)  # x, y coordinates, is_positive
    # Add signal for live preview
    preview_requested = Signal(int, int, bool)  # x, y, is_positive
    preview_cancelled = Signal()
    # Add signal for file drops
    file_dropped = Signal(str)  # file path
    
    def __init__(self, status_callback=None, parent_window=None):
        super().__init__()
        self._setup_graphics_view()
        self._init_variables()
        self.status_callback = status_callback
        self.parent_window = parent_window

        # Enable drag and drop
        self.setAcceptDrops(True)
    
    def _setup_graphics_view(self):
        """Initialize the graphics view and scene"""
        self.graphics_scene = QGraphicsScene(self)
        self.setScene(self.graphics_scene)
        
        self.pixmap_item = QGraphicsPixmapItem()
        self.graphics_scene.addItem(self.pixmap_item)
        
        # Rendering hints for higher quality scaling
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        
        self.setDragMode(QGraphicsView.NoDrag)
        # Zoom anchoring is handled explicitly in set_zoom(). Qt's built-in anchors
        # would re-scroll the view when scrollbars appear/disappear during a zoom
        # (which resizes the viewport) and undo the cursor-anchored position.
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setMouseTracking(True)
    
    def _init_variables(self):
        """Initialize state variables"""
        self._is_panning = False
        self._pan_start = QPointF()
        self.point_editing_enabled = True
        self.original_pixmap = None
        self.fit_scale = 1.0
        self.min_scale = 1.0
        self.max_scale = 8.0
        self.current_scale = 1.0
        self.has_been_initialized = False  # Track if we've done initial zoom

        # Preview state
        self._preview_active = False          # True while Shift is held
        self._preview_is_positive = True      # Which point type to preview
        self._preview_pending_pos = None      # Latest mouse position for debounce
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._emit_preview)
        self._preview_last_pos = None
        self._preview_running = False  # throttle flag


    def load_image(self, image, preserve_zoom=True):
        """Load and display an image from file path"""
        pixmap = image
        if pixmap:
            # Store current view state if preserving zoom
            if preserve_zoom and self.original_pixmap and self.has_been_initialized:
                # Save scrollbar positions directly (more reliable than centerOn)
                h_value = self.horizontalScrollBar().value()
                v_value = self.verticalScrollBar().value()
                current_zoom = self.current_scale
                should_restore = True
            else:
                h_value = 0
                v_value = 0
                current_zoom = None
                should_restore = False
            
            # Update the pixmap
            self.original_pixmap = pixmap
            self.pixmap_item.setPixmap(pixmap)
            self.pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            
            # Only update scene rect if dimensions changed
            if self.sceneRect() != pixmap.rect():
                self.setSceneRect(pixmap.rect())
                self._update_fit_scale()
            
            # Apply zoom based on preserve_zoom setting
            if should_restore and current_zoom is not None:
                # Keep the same zoom level
                if abs(self.current_scale - current_zoom) > 0.001:
                    self.resetTransform()
                    self.scale(current_zoom, current_zoom)
                    self.current_scale = current_zoom
                
                # Restore exact scrollbar positions
                self.horizontalScrollBar().setValue(h_value)
                self.verticalScrollBar().setValue(v_value)
                self._update_status_text()
            else:
                # First time loading or explicitly requested reset
                self.set_zoom(self.fit_scale)
                self.has_been_initialized = True
            
            return True
        return False

    def update_image(self, image):
        """Update image while preserving zoom/pan - convenience method"""
        return self.load_image(image, preserve_zoom=True)
    
    def load_image_reset_zoom(self, image):
        """Load image and reset zoom to fit - convenience method"""
        return self.load_image(image, preserve_zoom=False)

    def clear_image(self):
        """Clear the currently displayed image and reset viewer state"""
        # Clear the pixmap from the graphics item
        self.pixmap_item.setPixmap(QPixmap())
        
        # Reset the scene rectangle
        self.setSceneRect(0, 0, 0, 0)
        
        # Clear stored references
        self.original_pixmap = None
        
        # Reset scale values
        self.fit_scale = 0.1
        self.min_scale = 0.1
        self.current_scale = 1.0
        
        # Reset the transform
        self.resetTransform()
    
    def _update_fit_scale(self):
        """Calculate the scale factor needed to fit image in viewport"""
        if not self.original_pixmap:
            return
        
        viewport_size = self.viewport().size()
        image_size = self.original_pixmap.size()
        
        scale_w = viewport_size.width() / image_size.width()
        scale_h = viewport_size.height() / image_size.height()
        
        self.fit_scale = min(scale_w, scale_h)
        self.min_scale = min(1.0, self.fit_scale)
    
    def set_zoom(self, scale_factor, anchor=None):
        """Set the zoom level to a specific scale factor.

        anchor: QPoint in viewport coordinates that should stay fixed on screen
        while zooming (e.g. the mouse cursor). Defaults to the viewport center.
        """
        if not self.original_pixmap:
            return
        
        # Clamp scale factor to valid range
        scale_factor = max(self.min_scale, min(self.max_scale, scale_factor))
        
        if anchor is None:
            anchor = self.viewport().rect().center()
        
        # Remember which scene point is under the anchor before zooming
        scene_anchor = self.mapToScene(anchor)
        
        self.resetTransform()
        self.scale(scale_factor, scale_factor)
        
        # Scroll so that the same scene point is back under the anchor.
        # Done via the scrollbars (rather than relying on Qt's transformation
        # anchor) so the result is deterministic. When the image is smaller than
        # the viewport the scrollbars have no range and Qt keeps it centered.
        drift = self.mapFromScene(scene_anchor) - anchor
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + drift.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + drift.y())
        
        self.current_scale = scale_factor
        self._update_status_text()
    
    def zoom_to_fit(self):
        """Zoom to fit the entire image in the viewport"""
        self._update_fit_scale()
        self.set_zoom(self.fit_scale)
    
    def zoom_to_100(self):
        """Zoom to 100% (1:1 pixel ratio)"""
        self.set_zoom(1.0)
    
    def dragEnterEvent(self, event):
        """Handle drag enter events"""
        # Check if the dragged data contains URLs (files)
        if event.mimeData().hasUrls():
            # Get the first URL
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                # Check if it's a supported file type
                supported_extensions = [
                    '.mp4', '.m4v', '.mkv', '.mov', '.avi', '.webm',
                    '.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.gif', '.webp', '.exr'
                ]
                if any(file_path.lower().endswith(ext) for ext in supported_extensions):
                    event.acceptProposedAction()
                    return
        event.ignore()
    
    def dragMoveEvent(self, event):
        """Handle drag move events"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()
    
    def dropEvent(self, event):
        """Handle drop events"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                # Emit signal to notify parent window
                self.file_dropped.emit(file_path)
                event.acceptProposedAction()
                return
        event.ignore()

    # ==================== EVENT HANDLERS ====================
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel zoom, keeping the point under the cursor fixed"""
        if not self.original_pixmap:
            return
        
        delta = event.angleDelta().y()
        if delta == 0:
            return  # e.g. horizontal-only scroll; don't treat it as zoom-out
        
        # One standard wheel notch (120 units) = 1.5x. Scaling by the actual
        # delta keeps high-resolution wheels/trackpads smooth instead of
        # jumping 1.5x on every tiny event.
        zoom_factor = 1.5 ** (delta / 120)
        cursor_pos = event.position().toPoint()
        self.set_zoom(self.current_scale * zoom_factor, anchor=cursor_pos)
        
        # set_zoom only shows the zoom level; restore the pixel coordinates too
        self._update_mouse_status(cursor_pos)
        event.accept()
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press events for clicking and panning"""
        if event.button() == Qt.MiddleButton:
            self._is_panning = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            super().mousePressEvent(event)
            return
    
        if self.point_editing_enabled:
            if event.button() == Qt.LeftButton:
                # Update preview point type in case shift is held
                self._preview_is_positive = True

                # Left click = positive point
                mouse_pos = self.mapToScene(event.position().toPoint())
                x, y = int(mouse_pos.x()), int(mouse_pos.y())
                
                # Check if click is within image bounds
                if (self.original_pixmap and 
                    0 <= x < self.original_pixmap.width() and 
                    0 <= y < self.original_pixmap.height()):
                    
                    # Ctrl+left click = negative point, plain left click = positive
                    ctrl_held = event.modifiers() & Qt.ControlModifier
                    is_positive = not bool(ctrl_held)
                    self._preview_is_positive = is_positive
                    self.point_clicked.emit(x, y, is_positive)
                    return  # Don't call super() to prevent other handling
            
            elif event.button() == Qt.RightButton:
                # Update preview point type in case shift is held
                self._preview_is_positive = False

                # Right click = negative point
                mouse_pos = self.mapToScene(event.position().toPoint())
                x, y = int(mouse_pos.x()), int(mouse_pos.y())
                
                # Check if click is within image bounds
                if (self.original_pixmap and 
                    0 <= x < self.original_pixmap.width() and 
                    0 <= y < self.original_pixmap.height()):
                    
                    # Emit signal for negative point addition
                    self.point_clicked.emit(x, y, False)
                    return  # Don't call super() to prevent context menu
        
        super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse movement for panning, coordinate display, and live preview"""
        if self._is_panning:
            delta = event.position().toPoint() - self._pan_start
            self._pan_start = event.position().toPoint()
            
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
        else:
            self._update_mouse_status(event.position().toPoint())

            # Grab focus when the mouse enters the viewer, only if Shift is held
            focused = QApplication.focusWidget()
            if not isinstance(focused, QLineEdit):
                modifiers = QApplication.keyboardModifiers()
                if modifiers & Qt.ShiftModifier:
                    if not self.hasFocus():
                        self.setFocus()
                        fake_event = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Shift, Qt.ShiftModifier)
                        self.keyPressEvent(fake_event)

            # Trigger live preview if Shift is held and editing is enabled
            if (self._preview_active and self.point_editing_enabled and self.original_pixmap):
                scene_pos = self.mapToScene(event.position().toPoint())
                x, y = int(scene_pos.x()), int(scene_pos.y())
                if (0 <= x < self.original_pixmap.width() and
                        0 <= y < self.original_pixmap.height()):
                    self._preview_pending_pos = (x, y)
                    if not self._preview_timer.isActive():
                        self._preview_timer.start()
        
        super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release events"""
        if event.button() == Qt.MiddleButton:
            self._is_panning = False
            self.setCursor(Qt.ArrowCursor)
        
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        """Activate or update live preview on Shift/Ctrl press"""
        if event.isAutoRepeat():
            super().keyPressEvent(event)
            return

        if event.key() == Qt.Key_Shift:
            self._preview_active = True
            # Ctrl+Shift = negative preview, Shift alone = positive
            ctrl_held = event.modifiers() & Qt.ControlModifier
            self._preview_is_positive = not bool(ctrl_held)
            # Trigger preview immediately at current mouse position
            cursor_pos = self.viewport().mapFromGlobal(QCursor.pos())
            if self.original_pixmap and self.viewport().rect().contains(cursor_pos):
                scene_pos = self.mapToScene(cursor_pos)
                x, y = int(scene_pos.x()), int(scene_pos.y())
                if (0 <= x < self.original_pixmap.width() and
                        0 <= y < self.original_pixmap.height()):
                    self._preview_pending_pos = (x, y)
                    self._preview_timer.start()
        elif event.key() == Qt.Key_Control and self._preview_active:
            # Ctrl pressed while Shift already held — switch to negative preview
            self._preview_is_positive = False
            self._preview_last_pos = None  # same position, but the preview changes
            # Re-fire the timer so the display updates immediately
            if self._preview_pending_pos is not None:
                self._preview_timer.start()

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        """Deactivate or update live preview on Shift/Ctrl release"""
        if event.isAutoRepeat():
            super().keyReleaseEvent(event)
            return

        if event.key() == Qt.Key_Shift:
            self._cancel_preview()
        elif event.key() == Qt.Key_Control and self._preview_active:
            # Ctrl released while Shift still held — switch back to positive preview
            self._preview_is_positive = True
            self._preview_last_pos = None  # same position, but the preview changes
            # Re-fire the timer so the display updates immediately
            if self._preview_pending_pos is not None:
                self._preview_timer.start()

        super().keyReleaseEvent(event)

    def _cancel_preview(self):
        """Stop live preview and tell listeners to clear it"""
        self._preview_active = False
        self._preview_timer.stop()
        self._preview_pending_pos = None
        self._preview_last_pos = None
        self.preview_cancelled.emit()

    def focusOutEvent(self, event):
        """Cancel live preview if focus is lost while Shift is held (e.g. Alt-Tab),
        since the Shift key-release would never reach us"""
        if self._preview_active:
            self._cancel_preview()
        super().focusOutEvent(event)

    def _emit_preview(self):
        """Emit the preview signal for the latest pending mouse position"""
        if self._preview_pending_pos is not None:
            x, y = self._preview_pending_pos
            if (x, y) != self._preview_last_pos:
                self._preview_last_pos = (x, y)
                self.preview_requested.emit(x, y, self._preview_is_positive)
    
    def resizeEvent(self, event):
        """Handle viewport resize events"""
        super().resizeEvent(event)
        
        if self.original_pixmap:
            previous_fit_scale = self.fit_scale
            self._update_fit_scale()
            
            # If currently at fit scale, maintain fit on resize
            if abs(self.current_scale - previous_fit_scale) < 0.001:
                self.set_zoom(self.fit_scale)
    
    # ==================== STATUS UPDATES ====================
    
    def _update_mouse_status(self, pos):
        """Update status bar with current mouse coordinates"""
        if not self.original_pixmap:
            return
        
        scene_pos = self.mapToScene(pos)
        x, y = int(scene_pos.x()), int(scene_pos.y())
        
        if (0 <= x < self.original_pixmap.width() and 
            0 <= y < self.original_pixmap.height()):
            self._update_status_text(x, y)
    
    def _update_status_text(self, x=None, y=None):
        """Update the status text with coordinates and zoom level"""
        if self.status_callback:
            zoom_text = f"Zoom: {int(self.current_scale * 100)}%"
            if x is not None and y is not None:
                self.status_callback(f"Pos: ({x}, {y})   {zoom_text}")
            else:
                self.status_callback(f"{zoom_text}")


class FrameSlider(QSlider):
    """
    Custom slider with visual feedback for in/out points.
    
    Features:
    - Triangular markers for in/out points
    - Highlighted range between in/out points
    - Gray/unhighlighted areas outside the range
    """
    
    def __init__(self, orientation=Qt.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._in_point = None
        self._out_point = None
        
        # Colors for the range highlight
        self._highlight_color = None  # Will use palette highlight color
        self._background_color = None  # Will use palette mid color
        
    def set_in_point(self, frame):
        """Set the in point to the specified frame"""
        if frame is not None and (frame < self.minimum() or frame > self.maximum()):
            return
        self._in_point = frame
        if self.isVisible():  # Only update if widget is visible and ready
            self.update()
    
    def set_out_point(self, frame):
        """Set the out point to the specified frame"""
        if frame is not None and (frame < self.minimum() or frame > self.maximum()):
            return
        self._out_point = frame
        if self.isVisible():  # Only update if widget is visible and ready
            self.update()
    
    def get_in_point(self):
        """Get the current in point"""
        return self._in_point
    
    def get_out_point(self):
        """Get the current out point"""
        return self._out_point
    
    def clear_in_out_points(self):
        """Clear both in and out points"""
        self._in_point = None
        self._out_point = None
        self.update()
    
    def _frame_to_pixel(self, frame):
        """Convert a frame number to pixel position in the groove"""
        if self.maximum() == self.minimum():
            return 0

        opt = QStyleOptionSlider()
        self.initStyleOption(opt)

        # Get groove rect
        groove = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self
        )

        # Get handle rect for width calculation
        handle = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self
        )

        # Use Qt's built-in position calculation for consistency
        # This matches exactly how Qt calculates the handle position
        slider_pos = QStyle.sliderPositionFromValue(
            self.minimum(),
            self.maximum(),
            frame,
            groove.width() - handle.width(),  # Available span
            opt.upsideDown
        )
        
        # The position is relative to the start of the usable range
        # Add groove left and half handle width to get absolute pixel position
        pixel = groove.left() + handle.width() // 2 + slider_pos
        
        return pixel
    
    def paintEvent(self, event):
        """Custom paint event to draw range highlight and markers"""
        try:
            # Safety check - ensure widget is properly initialized
            if not self.isVisible() or self.width() <= 0 or self.height() <= 0:
                super().paintEvent(event)
                return
                
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            
            # Get style option for the slider
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            
            # Get the groove rectangle
            groove_rect = self.style().subControlRect(
                QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self
            )
            
            # Draw the highlighted range if both in and out points are set
            if self._in_point is not None and self._out_point is not None:
                try:
                    self._draw_range_highlight(painter, groove_rect)
                except Exception as e:
                    print(f"Error drawing range highlight: {e}")
            
            # Let the default slider draw itself
            painter.end()
            super().paintEvent(event)
            
            # Draw the in/out point markers on top
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            
            if self._in_point is not None:
                try:
                    self._draw_marker(painter, self._in_point, is_in_point=True)
                except Exception as e:
                    print(f"Error drawing in point marker: {e}")
            
            if self._out_point is not None:
                try:
                    self._draw_marker(painter, self._out_point, is_in_point=False)
                except Exception as e:
                    print(f"Error drawing out point marker: {e}")
                    
            painter.end()
            
        except Exception as e:
            print(f"Error in paintEvent: {e}")
            import traceback
            traceback.print_exc()
            super().paintEvent(event)
    
    def _draw_range_highlight(self, painter, groove_rect):
        """Draw the highlighted range between in and out points"""
        start_frame = min(self._in_point, self._out_point)
        end_frame = max(self._in_point, self._out_point)
        
        start_pixel = self._frame_to_pixel(start_frame)
        end_pixel = self._frame_to_pixel(end_frame)
        
        # Get colors from palette
        palette = self.palette()
        highlight_color = palette.color(QPalette.Highlight)
        highlight_color.setAlpha(60)  # Semi-transparent
        
        # Draw the highlighted rectangle over the groove
        if self.orientation() == Qt.Horizontal:
            highlight_rect = QRect(
                start_pixel,
                groove_rect.top(),
                end_pixel - start_pixel,
                groove_rect.height()
            )
        else:
            highlight_rect = QRect(
                groove_rect.left(),
                start_pixel,
                groove_rect.width(),
                end_pixel - start_pixel
            )
        
        painter.fillRect(highlight_rect, highlight_color)
    
    def _draw_marker(self, painter, frame, is_in_point):
        """Draw a bracket marker for an in or out point"""
        pixel_pos = self._frame_to_pixel(frame)
        
        # Get groove rectangle for positioning
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove_rect = self.style().subControlRect(
            QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self
        )
        
        # Keep the brackets visible against either light or dark application themes.
        # Read the current palette so the color follows theme changes automatically.
        window_color = self.palette().color(QPalette.ColorRole.Window)
        pen_color = QColor(255, 255, 255) if window_color.lightness() < 128 else QColor(0, 0, 0)
        painter.setPen(QPen(pen_color, 2))  # 2px line thickness
        
        # Bracket centered vertically on the groove
        bracket_height = 15
        bracket_width = 4
        y_center = groove_rect.top() + groove_rect.height() // 2
        y_top = y_center - bracket_height // 2
        y_bottom = y_center + bracket_height // 2
        
        if is_in_point:
            # In point: left bracket [
            painter.drawLine(pixel_pos, y_top, pixel_pos, y_bottom)  # Vertical line
            painter.drawLine(pixel_pos, y_top, pixel_pos + bracket_width, y_top)  # Top horizontal
            painter.drawLine(pixel_pos, y_bottom, pixel_pos + bracket_width, y_bottom)  # Bottom horizontal
        else:
            # Out point: right bracket ]
            painter.drawLine(pixel_pos, y_top, pixel_pos, y_bottom)  # Vertical line
            painter.drawLine(pixel_pos - bracket_width, y_top, pixel_pos, y_top)  # Top horizontal
            painter.drawLine(pixel_pos - bracket_width, y_bottom, pixel_pos, y_bottom)  # Bottom horizontal

def show_message_dialog(parent_widget, title: str, message: str, type: str):
    """Shows a configurable information/error dialog."""
    # parent_widget: The parent QWidget (usually 'self').
    # title: The title of the message box
    # message: The text to display in the message box.
    # type: A string indicating the dialog type ('info', 'error', 'critical', 'warning', etc.).
    
    msg_box = QMessageBox(parent_widget)
    msg_box.setWindowTitle(title)
    msg_box.setText(message)
    # Allows users to copy the message text
    msg_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    # Dictionary mapping type strings to QMessageBox constants and window titles
    config = {
        'info': {
            'icon': QMessageBox.Icon.Information
        },
        'error': {
            'icon': QMessageBox.Icon.Critical
        },
        'critical': {
            'icon': QMessageBox.Icon.Critical
        },
        'warning': { # Example for future expansion
            'icon': QMessageBox.Icon.Warning
        },
        'question': {
            'icon': QMessageBox.Icon.Question
        }
    }
    # Get configuration, defaulting to 'info' if an unknown type is passed
    dialog_config = config.get(type.lower(), config['info'])

    msg_box.setIcon(dialog_config['icon'])
    msg_box.exec()


GIB = 1024 ** 3


class _CounterItem(ctypes.Structure):  # PDH_FMT_COUNTERVALUE_ITEM_W
    _fields_ = [("name", ctypes.c_wchar_p), ("status", ctypes.c_uint32), ("value", ctypes.c_longlong)]


class _WindowsVram:
    """Dedicated GPU memory in use by all processes, from the Windows performance counters.

    Needed because under Windows, PyTorch can leave out what other processes hold.
    With several GPUs, the busiest one is reported.
    """

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        self.query, self.counter = ctypes.c_void_p(), ctypes.c_void_p()
        if (self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) or
                self.pdh.PdhAddEnglishCounterW(self.query, r"\GPU Adapter Memory(*)\Dedicated Usage",
                                               0, ctypes.byref(self.counter))):
            raise OSError("GPU memory counter is not available")

    def used(self):
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        args = (self.counter, 0x400, ctypes.byref(size), ctypes.byref(count))  # 0x400 = 64-bit integer
        self.pdh.PdhCollectQueryData(self.query)
        self.pdh.PdhGetFormattedCounterArrayW(*args, None)  # get the buffer size
        buffer = ctypes.create_string_buffer(size.value)
        if self.pdh.PdhGetFormattedCounterArrayW(*args, buffer):
            raise OSError("Could not read the GPU memory counter")
        items = ctypes.cast(buffer, ctypes.POINTER(_CounterItem))
        return max(items[i].value for i in range(count.value))


class MemoryIndicator(QLabel):
    """Shows 'RAM used/total' and, for CUDA, ROCm and XPU, 'VRAM used/total'.

    CPU has no VRAM, and on MPS the GPU shares system RAM.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gpu = None  # torch.cuda or torch.xpu
        self.windows_vram = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def start(self, device):
        """Begin updating. Call once the torch device has been set up."""
        self.gpu = {"cuda": torch.cuda, "xpu": torch.xpu}.get(device.type)  # ROCm is "cuda"
        if self.gpu and os.name == "nt":
            try:
                self.windows_vram = _WindowsVram()
            except OSError as e:
                print(f"VRAM indicator: {e}")
                self.gpu = None
        self.refresh()
        self.timer.start(1000)

    def refresh(self):
        ram = psutil.virtual_memory()
        text = f"RAM {(ram.total - ram.available) / GIB:.1f}/{math.ceil(ram.total / GIB)} GB   "
        if self.gpu:
            try:
                free, total = self.gpu.mem_get_info()
                used = self.windows_vram.used() if self.windows_vram else total - free
                text += f"VRAM {used / GIB:.1f}/{math.ceil(total / GIB)} GB  "
            except Exception as e:  # e.g. a driver that can't report memory
                print(f"VRAM indicator disabled: {e}")
                self.gpu = None
        self.setText(text)
