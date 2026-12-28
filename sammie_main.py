import sys
import os
import subprocess
import shlex
import shutil
import argparse
import json
import traceback
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QVBoxLayout, QHBoxLayout, 
    QGridLayout, QWidget, QPushButton, QLabel, QStatusBar, QSlider, 
    QTabWidget, QSpinBox, QComboBox, QSplitter, QGroupBox, QTextEdit,
    QCheckBox, QLineEdit, QMessageBox, QDialog, QProgressDialog
)
from PySide6.QtGui import (
    QAction, QShortcut, QKeySequence, QTextCursor, QIcon, QPixmap, QFont, QDesktopServices
)
from PySide6.QtCore import Qt, QTimer, QUrl

# Import external logic functions
from sammie import sammie
from sammie.resources import resources
from sammie import core
from sammie import matting
from sammie import removal
from sammie.export_image_dialog import ImageExportDialog
from sammie.export_dialog import ExportDialog
from sammie.text_search_dialog import TextSearchDialog
from sammie.settings_dialog import SettingsDialog
from sammie import render_queue
from sammie.settings_manager import get_settings_manager, initialize_settings, ApplicationSettings
from sammie.model_downloader import ensure_models

# Import GUI widgets
from sammie.gui_widgets import (
    ConsoleRedirect, ColorDisplayWidget, UpdateChecker, UpdateBanner, UpdateDialog, ClickableLabel,
    HotkeysHelpDialog, PointTable, ImageViewer, ColorPickerWidget,
    FrameSlider, show_message_dialog
)

# ==================== VERSION ====================

__version__ = "2.5.1"

# ==================== LOGGING HELPER ====================

def log_exception(exc_type, exc_value, exc_traceback):
    """Simple exception logger"""
    # Format the exception message
    error_message = f"\nERROR at {datetime.now()}:\n"
    error_message += f"{exc_type.__name__}: {exc_value}\n"
    
    # Get the traceback as a string
    tb_lines = traceback.format_exception(exc_type, exc_value, exc_traceback)
    error_message += ''.join(tb_lines)
    error_message += "-" * 50 + "\n"
    
    try:
        with open("sammie_debug.log", "w", encoding="utf-8") as f:
            f.write(error_message)
    except:
        pass  # Don't let logging errors crash the app
        
    # Also send to console redirect if it exists
    if hasattr(sys, 'stdout') and hasattr(sys.stdout, 'write'):
        try:
            sys.stdout.write(error_message)
            sys.stdout.flush()
        except:
            pass

    # Uncaught I/O errors (disk full, no permission...) mean frames, masks or
    # mattes were not saved: tell the user instead of only logging it.
    if issubclass(exc_type, OSError):
        report_io_error(exc_value)


def report_io_error(error, parent=None):
    """Show a warning dialog for a file I/O error (if a GUI is running)."""
    print(f"I/O error: {error}")
    if QApplication.instance() is None:
        return
    try:
        show_message_dialog(
            parent or QApplication.activeWindow(), title="File Error",
            message=f"Could not read or write project files:\n\n{error}\n\n"
                    "Check free disk space and folder permissions. The result may be incomplete.",
            type="warning")
    except Exception:
        pass  # never let error reporting crash the app

# ==================== ICON HELPER ====================
def get_icon():
    base_dir = Path(__file__).resolve().parent
    """Set the application and window icon based on the platform."""
    if sys.platform == "win32":
        icon_path = base_dir / "sammie" / "resources" / "icon.ico"
    elif sys.platform == "darwin":
        icon_path = base_dir / "sammie" / "resources" / "icon.icns"
    else:
        icon_path = base_dir / "sammie" / "resources" / "icon.png"

    icon = QIcon(str(icon_path))
    return icon

# ==================== TAB WIDGETS ====================

class SegmentationTab(QWidget):
    """Tab containing segmentation controls and parameters"""
    
    def __init__(self):
        super().__init__()
        self._init_ui()
    
    def _init_ui(self):
        """Initialize the segmentation tab layout"""
        layout = QVBoxLayout(self)
        
        # Add Point group
        self._create_add_point_group(layout)

        # Model Selection group
        self._create_model_selection_group(layout)
        
        # Find by Text group
        self._create_text_search_group(layout)

        # Clear Points group
        self._create_clear_points_group(layout)
        
        # Tracking group
        self._create_tracking_group(layout)
        
        # Parameter sliders (renamed to Postprocessing)
        self._create_parameter_sliders(layout)
        
        layout.addStretch()
    
    def _create_add_point_group(self, layout):
        """Create the Add Point group with object selector and point type"""
        add_point_group = QGroupBox("Add Point")
        add_point_layout = QVBoxLayout(add_point_group)
        
        # Object selector with color display
        object_row = QHBoxLayout()
        object_row.addWidget(QLabel("Object:"))
        
        self.object_spinbox = QSpinBox()
        self.object_spinbox.setRange(0, 20)
        self.object_spinbox.setValue(0)
        self.object_spinbox.setToolTip("Select which object ID to assign to new points. Each object gets a unique color.")
        object_row.addWidget(self.object_spinbox)
        
        # Color display widget
        self.color_display = ColorDisplayWidget(core.PALETTE[0])
        object_row.addWidget(self.color_display)
        object_row.addStretch()
        
        add_point_layout.addLayout(object_row)
        
        # Object name input
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        
        self.object_name_input = QLineEdit()
        self.object_name_input.setPlaceholderText("Enter object name...")
        self.object_name_input.setMaxLength(50)  # Reasonable limit
        self.object_name_input.setToolTip("Optional: Give this object a name for easier identification")
        name_row.addWidget(self.object_name_input)
        
        add_point_layout.addLayout(name_row)
        
        # Connect signals
        self.object_spinbox.valueChanged.connect(self._update_color_display)
        self.object_spinbox.valueChanged.connect(self._update_name_display)
        self.object_name_input.textChanged.connect(self._save_object_name)
        
        # Load initial name
        self._update_name_display(0)
        
        # Instructions for mouse clicks
        instructions_label = QLabel("Left-click: Add positive point\nCtrl+Left-click: Add negative point\nRight-click: Add negative point\nHold Shift: Live Preview")
        instructions_label.setStyleSheet("""
            QLabel {
                background-color: palette(alternate-base);
                padding: 10px;
                border: 1px solid palette(mid);
                border-radius: 5px;
                font-size: 11px;
                line-height: 1.3;
            }
        """)

        instructions_label.setAlignment(Qt.AlignCenter)
        add_point_layout.addWidget(instructions_label)
        
        layout.addWidget(add_point_group)
    
    def _create_model_selection_group(self, layout):
        """Create the Model Selection group"""
        model_group = QGroupBox("Model Selection")
        model_layout_row = QHBoxLayout(model_group)
        
        settings_mgr = get_settings_manager()
        settings_mgr.get_session_setting("default_sam_model", "Base")

        self.sam_model_combo = QComboBox()
        self.sam_model_combo.addItems(["Base", "Large", "Efficient", "Anime"])
        self.sam_model_combo.setToolTip("Large model is slower but slightly more accurate.\nEfficient model is faster but less accurate.")
        self.sam_model_btn = QPushButton("Load Model")

        model_layout_row.addWidget(self.sam_model_combo)
        model_layout_row.addWidget(self.sam_model_btn)
        
        layout.addWidget(model_group)

    def _create_text_search_group(self, layout):
        """Create the Find by Text group"""
        text_search_group = QGroupBox("Find by Text")
        text_search_layout = QHBoxLayout(text_search_group)

        self.text_search_input = QLineEdit()
        self.text_search_input.setPlaceholderText("person, red car...")
        self.text_search_btn = QPushButton("Find")
        self.text_search_btn.setToolTip("Find matching objects in the current frame and choose which ones to add.\nSeparate several descriptions with commas.")
        self.text_search_input.returnPressed.connect(self.text_search_btn.click)

        text_search_layout.addWidget(self.text_search_input)
        text_search_layout.addWidget(self.text_search_btn)

        layout.addWidget(text_search_group)

    def _create_clear_points_group(self, layout):
        """Create the Clear Points group with all clearing actions"""
        clear_group = QGroupBox("Clear Points")
        clear_layout = QVBoxLayout(clear_group)
        
        button_configs = [
            ("Remove Last Point", "undo_last_point_btn", 
            "Remove the most recently added point"),
            ("Clear Frame", "clear_frame_btn", 
            "Remove all points from the current frame"),
            ("Clear Object", "clear_object_btn", 
            "Remove all points for the currently selected object"),
            ("Clear All", "clear_all_btn", 
            "Remove all points from all frames and objects")
        ]
        
        for btn_text, attr_name, tooltip in button_configs:
            btn = QPushButton(btn_text)
            btn.setToolTip(tooltip)
            clear_layout.addWidget(btn)
            setattr(self, attr_name, btn)
        
        layout.addWidget(clear_group)
    
    def _create_tracking_group(self, layout):
        """Create the Tracking group with tracking-related actions"""
        tracking_group = QGroupBox("Tracking")
        tracking_layout = QVBoxLayout(tracking_group)

        # Track Objects button (full propagation)
        self.track_objects_btn = QPushButton(" Track Objects ")
        self.track_objects_btn.setToolTip("Propagate segmentation masks to all frames using the added points as guidance")
        self.track_objects_btn.setLayoutDirection(Qt.RightToLeft)  # Put icon on the right side of text
        tracking_layout.addWidget(self.track_objects_btn)

        # Directional tracking buttons - reuse the playback control icons.
        # The backward icon is the play icon mirrored horizontally in code (no extra asset needed).
        directional_layout = QHBoxLayout()
        directional_layout.setSpacing(0)  # reduce space between buttons, matching playback controls

        play_pixmap = QPixmap(":/icons/control-play.png")
        play_pixmap_flipped = QPixmap.fromImage(play_pixmap.toImage().mirrored(True, False))

        directional_button_configs = [
            (QIcon(":/icons/control-step-left.png"), "track_one_frame_backward_btn",
            "Track one frame backward from the current frame"),
            (QIcon(play_pixmap_flipped), "track_backward_btn",
            "Track backward from the current frame to the in point (or start of video)"),
            (QIcon(play_pixmap), "track_forward_btn",
            "Track forward from the current frame to the out point (or end of video)"),
            (QIcon(":/icons/control-step-right.png"), "track_one_frame_forward_btn",
            "Track one frame forward from the current frame"),
        ]

        for icon, attr_name, tooltip in directional_button_configs:
            btn = QPushButton()
            btn.setIcon(icon)
            btn.setToolTip(tooltip)
            directional_layout.addWidget(btn)
            setattr(self, attr_name, btn)

        tracking_layout.addLayout(directional_layout)

        # Remaining tracking buttons
        button_configs = [
            ("Clear Tracking Data", "clear_tracking_data_btn", 
            "Remove all propagated masks but keep the point annotations"),
            (" Deduplicate Similar Masks ", "deduplicate_masks_btn", 
            "Reduce edge chatter in animated content by repeating masks on duplicated frames (requires tracking first)")
        ]
        
        for btn_text, attr_name, tooltip in button_configs:
            btn = QPushButton(btn_text)
            btn.setToolTip(tooltip)
            tracking_layout.addWidget(btn)
            setattr(self, attr_name, btn)
        
        layout.addWidget(tracking_group)
    
    def _create_parameter_sliders(self, layout):
        """Create parameter adjustment sliders"""
        sliders_group = QGroupBox("Postprocessing")
        sliders_layout = QGridLayout(sliders_group)
        
        settings_mgr = get_settings_manager()
        slider_configs = [
            ("Remove Holes:", 0, 50, 0, settings_mgr.get_session_setting("holes", 0), "holes",
            "Remove small holes inside segmented objects."),
            ("Remove Dots:", 0, 50, 0, settings_mgr.get_session_setting("dots", 0), "dots",
            "Remove small isolated regions outside main objects."),
            ("Border Fix:", 0, 10, 0, settings_mgr.get_session_setting("border_fix", 0), "border_fix",
            "Fix artifacts at the edge of the frame by extending masks towards the edge."),
            ("Shrink/Grow:", -20, 20, 0, settings_mgr.get_session_setting("grow", 0), "grow",
            "Shrink (erode) or grow (dilate) the segmented regions."),
            ("Close Gaps:", 0, 20, 0, settings_mgr.get_session_setting("close_gaps", 0), "close_gaps",
            "Close small gaps between adjacent segmented objects.")
        ]
        
        for i, (label_text, min_val, max_val, default_val, current_val, attr_prefix, tooltip) in enumerate(slider_configs):
            # Create clickable label for reset functionality
            label = ClickableLabel(label_text)
            label.setToolTip(f"Double-click to reset to default value ({default_val})")
            sliders_layout.addWidget(label, i, 0)
            
            # Create slider with tooltip
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(current_val)
            slider.setToolTip(tooltip)
            sliders_layout.addWidget(slider, i, 1)
            
            # Create value display
            value_label = QLabel(str(current_val))
            value_label.setMinimumWidth(30)
            value_label.setAlignment(Qt.AlignCenter)
            sliders_layout.addWidget(value_label, i, 2)
            
            # Connect slider to value display and save settings
            slider.valueChanged.connect(
                lambda v, lbl=value_label: lbl.setText(str(v))
            )
            slider.valueChanged.connect(
                lambda v, key=attr_prefix: self._save_slider_value(key, v)
            )
            
            # Connect label double-click to reset slider
            label.doubleClicked.connect(
                lambda default=default_val, s=slider: self._reset_slider_to_default(s, default)
            )
            
            # Store references
            setattr(self, f"{attr_prefix}_slider", slider)
            setattr(self, f"{attr_prefix}_value", value_label)
        
        layout.addWidget(sliders_group)
    
    def _reset_slider_to_default(self, slider, default_value):
        """Reset a slider to its default value"""
        slider.setValue(default_value)

    def _save_slider_value(self, key, value):
        """Save slider value to session settings"""
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting(key, value)

    def _update_color_display(self, object_id):
        """Update the color display when object ID changes"""
        if 0 <= object_id < len(core.PALETTE):
            self.color_display.set_color(core.PALETTE[object_id])

    def get_selected_object_id(self):
        """Get the currently selected object ID"""
        return self.object_spinbox.value()
    
    def _update_name_display(self, object_id):
        """Update the name input field when object ID changes"""
        settings_mgr = get_settings_manager()
        object_names = settings_mgr.get_session_setting("object_names", {})
        current_name = object_names.get(str(object_id), "")
        self.object_name_input.setText(current_name)

    def _save_object_name(self, name):
        """Save object name to session settings"""
        settings_mgr = get_settings_manager()
        object_id = self.object_spinbox.value()
        object_names = settings_mgr.get_session_setting("object_names", {})
        
        if name.strip():
            object_names[str(object_id)] = name.strip()
        elif str(object_id) in object_names:
            # Remove empty names
            del object_names[str(object_id)]
        
        settings_mgr.set_session_setting("object_names", object_names)
        
        # Notify parent window to refresh the point table
        if hasattr(self, 'parent_window') and hasattr(self.parent_window, '_on_object_name_changed'):
            self.parent_window._on_object_name_changed()

    def get_object_name(self, object_id):
        """Get the name for a specific object ID"""
        settings_mgr = get_settings_manager()
        object_names = settings_mgr.get_session_setting("object_names", {})
        return object_names.get(str(object_id), "")
    
        
    def update_tracking_status_helper(self, propagated):
        """Update the Track Objects button icon based on propagation state"""
        if propagated:
            self.track_objects_btn.setIcon(QIcon(":/icons/check-small.png"))
        else:
            self.track_objects_btn.setIcon(QIcon())
            self.deduplicate_masks_btn.setIcon(QIcon())

    def update_deduplicate_status_helper(self, deduplicated):
        """Update the Deduplicate button text/tooltip based on deduplication status"""
        if deduplicated:
            self.deduplicate_masks_btn.setText(" Undo Deduplication ")
            self.deduplicate_masks_btn.setToolTip("Restore the original masks from before deduplication")
            self.deduplicate_masks_btn.setIcon(QIcon())
        else:
            self.deduplicate_masks_btn.setText(" Deduplicate Similar Masks ")
            self.deduplicate_masks_btn.setToolTip(self.deduplicate_masks_btn.toolTip())
            self.deduplicate_masks_btn.setIcon(QIcon())

    def load_values_from_settings(self):
        """Load all values from settings (useful when loading a session)"""
        settings_mgr = get_settings_manager()
        
        # Update object spinbox
        self.object_spinbox.setValue(0)
        
        # Update object name
        self._update_name_display(0)
        
        model = settings_mgr.get_session_setting("sam_model", "Base")
        if model == "Base":
            self.sam_model_combo.setCurrentIndex(0)
        elif model == "Large":
            self.sam_model_combo.setCurrentIndex(1)
        elif model == "Efficient":
            self.sam_model_combo.setCurrentIndex(2)
        elif model == "Anime":
            self.sam_model_combo.setCurrentIndex(3)

        # Update sliders
        slider_mappings = [
            ("holes", self.holes_slider, self.holes_value),
            ("dots", self.dots_slider, self.dots_value),
            ("border_fix", self.border_fix_slider, self.border_fix_value),
            ("close_gaps", self.close_gaps_slider, self.close_gaps_value),
            ("grow", self.grow_slider, self.grow_value)
        ]
        
        for setting_key, slider, value_label in slider_mappings:
            value = settings_mgr.get_session_setting(setting_key, 0)
            slider.setValue(value)
            value_label.setText(str(value))

class MattingTab(QWidget):
    """Tab containing matting controls and parameters"""
    
    def __init__(self):
        super().__init__()
        self._init_ui()
    
    def _init_ui(self):
        """Initialize the matting tab layout"""
        layout = QVBoxLayout(self)
        settings_mgr = get_settings_manager()
        
        # Instructions
        self._create_instructions_section(layout)
        
        # Run/Clear button
        matting_group = QGroupBox("Matting")
        matting_layout = QVBoxLayout(matting_group)
        self.run_matting_btn = QPushButton(" Run Matting ")
        self.run_matting_btn.setLayoutDirection(Qt.RightToLeft)
        matting_layout.addWidget(self.run_matting_btn)
        self.clear_matting_btn = QPushButton("Clear Matting")
        self.clear_matting_btn.setToolTip("Remove all matting data")
        matting_layout.addWidget(self.clear_matting_btn)
        layout.addWidget(matting_group)
        
        # MatAnyone Processing settings
        processing_group = QGroupBox("Processing Settings")
        processing_layout = QVBoxLayout(processing_group)
        model_layout = QHBoxLayout()
        res_layout = QHBoxLayout()
        overlap_layout = QHBoxLayout()
        chunk_layout = QHBoxLayout()
        
        model_label = QLabel("Model:")
        self.matany_model_combo = QComboBox()
        self.matany_model_combo.addItems(["MatAnyone", "MatAnyone2", "MatAnyone-E","VideoMaMa"])
        self.matany_model_combo.setToolTip("MatAnyone models are faster but lower quality.\nMatAnyone-E is the most efficient at higher resolutions.\nVideoMaMa is higher quality but slower and uses more VRAM.")
        self._update_instructions(self.matany_model_combo.currentText())

        res_label = QLabel("Internal Resolution:")
        self.matany_res_combo = QComboBox()
        self.matany_res_combo.addItems(["352", "480", "576", "720", "1080", "1440", "2160", "Full"])
        self.matany_res_combo.setToolTip("If your video's shortest side is larger than this, it will be\ndownsampled to this size before running matting.\nThis reduces VRAM requirements and increases processing speed.")

        self.overlap_label = QLabel("Crossfade overlap frames:")
        self.overlap_combo = QComboBox()
        self.overlap_combo.addItems(["0", "2", "4"])
        self.overlap_combo.setToolTip("Number of overlapping frames between batches.\nHigher values can look smoother on slow or poorly defined subjects.")
        self.overlap_label.setVisible(False)
        self.overlap_combo.setVisible(False)

        self.chunk_label = QLabel("Frames per batch:")
        self.chunk_combo = QComboBox()
        self.chunk_combo.addItems(["16", "32", "64", "128", "256", "512"])
        self.chunk_combo.setToolTip("The number of frames that will be processed at once.\nHigher values require more VRAM.")
        self.chunk_label.setVisible(False)
        self.chunk_combo.setVisible(False)

        self.combined_mask_checkbox = QCheckBox("Combine All Objects")
        self.combined_mask_checkbox.setToolTip("If checked, all objects will be merged and processed as a single object.")

        # Connect to save settings when changed
        self.matany_model_combo.currentTextChanged.connect(self._save_model_setting)
        self.matany_res_combo.currentTextChanged.connect(self._save_resolution_setting)
        self.overlap_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("matany_overlap", int(v))
        )
        self.chunk_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("matany_chunk", int(v))
        )
        self.combined_mask_checkbox.stateChanged.connect(
            lambda state: settings_mgr.set_session_setting("matany_combined", self.combined_mask_checkbox.isChecked())
        )

        model_layout.addWidget(model_label)
        model_layout.addWidget(self.matany_model_combo)
        model_layout.addStretch()
        res_layout.addWidget(res_label)
        res_layout.addWidget(self.matany_res_combo)
        res_layout.addStretch()
        overlap_layout.addWidget(self.overlap_label)
        overlap_layout.addWidget(self.overlap_combo)
        overlap_layout.addStretch()
        chunk_layout.addWidget(self.chunk_label)
        chunk_layout.addWidget(self.chunk_combo)
        chunk_layout.addStretch()
        
        processing_layout.addLayout(model_layout)
        processing_layout.addLayout(res_layout)
        processing_layout.addLayout(overlap_layout)
        processing_layout.addLayout(chunk_layout)
        processing_layout.addWidget(self.combined_mask_checkbox)
        layout.addWidget(processing_group)

        # Parameters
        self._create_parameter_sliders(layout)
        
        layout.addStretch()
    
    def _create_instructions_section(self, layout):
        """Create the instructions section for the matting tab"""
        instructions_group = QGroupBox("Instructions")
        instructions_layout = QVBoxLayout(instructions_group)

        self.instructions_text = QLabel()
        self.instructions_text.setWordWrap(True)
        self.instructions_text.setTextFormat(Qt.RichText)
        self.instructions_text.setOpenExternalLinks(True)
        self.instructions_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.instructions_text.setStyleSheet("""
            QLabel {
                background-color: palette(alternate-base);
                padding: 10px;
                border: 1px solid palette(mid);
                border-radius: 5px;
                font-size: 11px;
                line-height: 1.3;
            }
        """)

        instructions_layout.addWidget(self.instructions_text)
        layout.addWidget(instructions_group)

    def _create_parameter_sliders(self, layout):
        """Create parameter adjustment sliders for matting"""
        sliders_group = QGroupBox("Postprocessing")
        sliders_layout = QGridLayout(sliders_group)
        
        settings_mgr = get_settings_manager()

        # Define slider configurations with tooltips and default values from settings
        slider_configs = [
            ("Gamma:", 1, 1000, "matany_gamma", 1.0,
            "Values < 1.0 darken edges, values > 1.0 brighten edges.",
            lambda v: f"{v/100.0:.1f}", lambda v: int(v * 100), lambda v: v / 100.0),
            ("Shrink/Grow:", -20, 20, "matany_grow", 0,
            "Shrink (erode) or grow (dilate) the matted regions.",
            lambda v: str(v), lambda v: v, lambda v: v)
        ]

        for i, (label_text, min_val, max_val, setting_key, fallback_default, tooltip, 
                display_func, slider_func, save_func) in enumerate(slider_configs):
            
            # Get default from settings manager
            default_val = getattr(settings_mgr.app_settings, f"default_{setting_key}", fallback_default)
            current_val = settings_mgr.get_session_setting(setting_key, default_val)
            
            # Create clickable label for reset functionality
            label = ClickableLabel(label_text)
            label.setToolTip(f"Double-click to reset to default value ({display_func(slider_func(default_val))})")
            sliders_layout.addWidget(label, i, 0)
            
            # Create slider with tooltip
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(slider_func(current_val))
            slider.setToolTip(tooltip)
            sliders_layout.addWidget(slider, i, 1)
            
            # Create value display
            value_label = QLabel(display_func(slider_func(current_val)))
            value_label.setMinimumWidth(35 if setting_key == "matany_gamma" else 30)
            value_label.setAlignment(Qt.AlignCenter)
            sliders_layout.addWidget(value_label, i, 2)
            
            # Connect slider to value display and save settings
            if setting_key == "matany_gamma":
                slider.valueChanged.connect(self._update_gamma_value)
                slider.valueChanged.connect(
                    lambda v, func=save_func: self._save_slider_value("matany_gamma", func(v))
                )
                # Connect label double-click to reset slider
                label.doubleClicked.connect(
                    lambda default=default_val: self._reset_gamma_to_default(default)
                )
                # Store references
                self.gamma_slider = slider
                self.gamma_value = value_label
            else:
                slider.valueChanged.connect(
                    lambda v, lbl=value_label, func=display_func: lbl.setText(func(v))
                )
                slider.valueChanged.connect(
                    lambda v, key=setting_key, func=save_func: self._save_slider_value(key, func(v))
                )
                # Connect label double-click to reset slider
                label.doubleClicked.connect(
                    lambda s=slider, default=default_val, func=slider_func: self._reset_slider_to_default(s, func(default))
                )
                # Store references
                self.shrink_grow_slider = slider
                self.shrink_grow_value = value_label
        
        layout.addWidget(sliders_group)

    def _reset_gamma_to_default(self, default_value):
        """Reset gamma slider to its default value"""
        self.gamma_slider.setValue(int(default_value * 100))

    def _reset_slider_to_default(self, slider, default_value):
        """Reset a slider to its default value"""
        slider.setValue(default_value)
        
    def _update_gamma_value(self, value):
        """Update gamma value display (convert from int to decimal)"""
        gamma_val = value / 100.0
        self.gamma_value.setText(f"{gamma_val:.1f}")

    def _update_instructions(self, model):
        """Update the instructions based on the selected matting model"""

        if model in ("MatAnyone", "MatAnyone2", "MatAnyone-E"):
            instruction_content = """
            • Matting can be used to create mattes for objects with soft or poorly defined edges.<br>
            • The MatAnyone models are faster and require less VRAM than VideoMama, but may be less accurate.<br>
            • <b>Add points to at least one frame in the Segmentation tab</b>, then press Run Matting.<br>
            • If you add points to multiple frames, matting will refresh at each keyframe, which may momentarily affect temporal stability.<br>
            • MatAnyone is free for non-commercial use, requires <a href="https://github.com/pq-yang/MatAnyone?tab=License-1-ov-file">permission for commercial use</a>.<br>
            """

        elif model == "VideoMaMa":
            instruction_content = """
            • Matting can be used to create mattes for objects with soft or poorly defined edges.<br>
            • <b>Add points and run tracking in the Segmentation tab</b> so that a mask is available on every frame, then press Run Matting.<br>
            • VideoMaMa processes the video frames in batches. There may be temporal instability at batch boundaries.<br>
            • VideoMaMa is free for non-commercial use and <a href="https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/blob/main/LICENSE.md">limited commercial use</a>.<br>
            """

        else:
            instruction_content = ""

        self.instructions_text.setText(instruction_content)
    
    def _save_model_setting(self, value):
        """Save model combo box value to session settings"""
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting("matany_model", value)
        self._update_instructions(value)

        # Show overlap and chunk size only for VideoMaMa
        if value == "VideoMaMa":
            self.overlap_label.setVisible(True)
            self.overlap_combo.setVisible(True)
            self.chunk_label.setVisible(True)
            self.chunk_combo.setVisible(True)
        else:
            self.overlap_label.setVisible(False)
            self.overlap_combo.setVisible(False)
            self.chunk_label.setVisible(False)
            self.chunk_combo.setVisible(False)

    def _save_resolution_setting(self, value):
        """Save resolution combo box value to session settings"""
        if value == "Full":
            resolution = 0
        else:
            resolution = int(value)
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting("matany_res", resolution)
        
    def _save_slider_value(self, key, value):
        """Save slider value to session settings"""
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting(key, value)

    def load_values_from_settings(self):
        """Load all values from settings"""
        settings_mgr = get_settings_manager()
        
        # Load model selection
        model = settings_mgr.get_session_setting("matany_model", "MatAnyone2")
        if model == "MatAnyone2":
            self.matany_model_combo.setCurrentIndex(1)
            self.overlap_label.setVisible(False)
            self.overlap_combo.setVisible(False)
            self.chunk_label.setVisible(False)
            self.chunk_combo.setVisible(False)
        elif model == "MatAnyone":
            self.matany_model_combo.setCurrentIndex(0)
            self.overlap_label.setVisible(False)
            self.overlap_combo.setVisible(False)
            self.chunk_label.setVisible(False)
            self.chunk_combo.setVisible(False)
        elif model == "MatAnyone-E":
            self.matany_model_combo.setCurrentIndex(2)
            self.overlap_label.setVisible(False)
            self.overlap_combo.setVisible(False)
            self.chunk_label.setVisible(False)
            self.chunk_combo.setVisible(False)
        else:
            self.matany_model_combo.setCurrentIndex(3)
            self.overlap_label.setVisible(True) # overlap setting is visible for VideoMaMa
            self.overlap_combo.setVisible(True)
            self.chunk_label.setVisible(True) # chunk setting is visible for VideoMaMa
            self.chunk_combo.setVisible(True)

        # Load overlap value
        overlap = settings_mgr.get_session_setting("matany_overlap", 2)
        self.overlap_combo.setCurrentText(str(overlap))

        # Load chunk value
        chunk = settings_mgr.get_session_setting("matany_chunk", 16)
        self.chunk_combo.setCurrentText(str(chunk))

        # Load resolution
        resolution = settings_mgr.get_session_setting("matany_res", 1080)

        if resolution == 0:
            self.matany_res_combo.setCurrentText("Full")
        else:
            index = self.matany_res_combo.findText(str(resolution))
            if index >= 0:
                self.matany_res_combo.setCurrentIndex(index)

        # Load combined checkbox
        combined = settings_mgr.get_session_setting("matany_combined", False)
        self.combined_mask_checkbox.setChecked(combined)

        # Update gamma slider
        gamma = settings_mgr.get_session_setting("matany_gamma", 1.0)
        self.gamma_slider.setValue(round(gamma * 100))
        self.gamma_value.setText(f"{gamma:.1f}")
        
        # Update shrink/grow slider
        shrink_grow = settings_mgr.get_session_setting("matany_grow", 0)
        self.shrink_grow_slider.setValue(shrink_grow)
        self.shrink_grow_value.setText(str(shrink_grow))

    def update_matting_status(self, is_propagated):
        """Update the Run Matting button text based on propagation state"""
        if is_propagated:
            self.run_matting_btn.setIcon(QIcon(":/icons/check-small.png"))
        else:
            self.run_matting_btn.setIcon(QIcon())

class ObjectRemovalTab(QWidget):
    """Tab containing object removal controls and parameters"""
    
    def __init__(self):
        super().__init__()
        self._init_ui()
    
    def _init_ui(self):
        """Initialize the object removal tab layout"""
        layout = QVBoxLayout(self)
        
        # Instructions
        self._create_instructions_section(layout)
        
        # Run/Clear button
        removal_group = QGroupBox("Object Removal")
        removal_layout = QVBoxLayout(removal_group)
        self.run_removal_btn = QPushButton(" Run Object Removal ")
        self.run_removal_btn.setLayoutDirection(Qt.RightToLeft)
        removal_layout.addWidget(self.run_removal_btn)
        self.clear_removal_btn = QPushButton("Clear Object Removal")
        self.clear_removal_btn.setToolTip("Remove all object removal data")
        removal_layout.addWidget(self.clear_removal_btn)
        layout.addWidget(removal_group)

        # Method selection (MiniMax-Remover vs ProPainterX)
        self._create_method_selection(layout)

        # Create both parameter groups (they'll be shown/hidden based on method)
        self._create_propainterx_parameters(layout)
        self._create_minimax_parameters(layout)
        
        # Create shared shrink/grow slider first (used by both methods)
        self._create_shared_shrink_grow(layout)

        # Show appropriate parameters and instructions for initial method
        self._update_instructions(self.method_combo.currentText())
        self._update_parameters_visibility()

        layout.addStretch()
    
    def _create_instructions_section(self, layout):
        """Create the instructions section for the object removal tab"""
        instructions_group = QGroupBox("Instructions")
        instructions_layout = QVBoxLayout(instructions_group)

        self.instructions_text = QLabel()
        self.instructions_text.setWordWrap(True)
        self.instructions_text.setTextFormat(Qt.RichText)
        self.instructions_text.setOpenExternalLinks(True)
        self.instructions_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        self.instructions_text.setStyleSheet("""
            QLabel {
                background-color: palette(alternate-base);
                padding: 10px;
                border: 1px solid palette(mid);
                border-radius: 5px;
                font-size: 11px;
                line-height: 1.3;
            }
        """)

        instructions_layout.addWidget(self.instructions_text)
        layout.addWidget(instructions_group)

    def _update_instructions(self, method):
        """Update the instructions based on the selected removal method"""

        if method == "MiniMax-Remover":
            instruction_content = """
            • Object removal uses inpainting to fill in areas where objects have been removed.<br>
            • You first need to <b>run tracking in the Segmentation tab</b>, so a mask is on every frame.<br>
            • MiniMax-Remover gives good quality, but VRAM use grows with the number of frames in the video. Keep clips to a few seconds.<br>
            • MiniMax-Remover is licensed under <a href="https://spdx.org/licenses/CC-BY-NC-4.0">CC-BY-NC-4.0</a>.<br>
            """

        elif method == "ProPainterX":
            instruction_content = """
            • Object removal uses inpainting to fill in areas where objects have been removed.<br>
            • You first need to <b>run tracking in the Segmentation tab</b>, so a mask is on every frame.<br>
            • ProPainterX handles longer clips more efficiently than MiniMax-Remover, but quality is usually worse.<br>
            • ProPainterX works best on objects that are in motion, and may produce artifacts on static objects.<br>
            • ProPainterX is free for non-commercial use, requires <a href="https://github.com/sczhou/ProPainter?tab=License-1-ov-file">permission for commercial use</a>.<br>
            """

        else:
            instruction_content = ""

        self.instructions_text.setText(instruction_content)

    def _create_method_selection(self, layout):
        """Create method selection (MiniMax-Remover vs ProPainterX)"""
        method_group = QGroupBox("Method")
        method_layout = QHBoxLayout(method_group)
        
        method_layout.addWidget(QLabel("Method:"))
        
        self.method_combo = QComboBox()
        self.method_combo.addItems(["MiniMax-Remover", "ProPainterX"])
        
        settings_mgr = get_settings_manager()
        current_method = settings_mgr.get_session_setting("removal_method", "MiniMax-Remover")
        index = self.method_combo.findText(current_method)
        if index >= 0:
            self.method_combo.setCurrentIndex(index)
        
        self.method_combo.setToolTip("MiniMax-Remover: Good quality but can only process a few seconds of video.<br>ProPainterX: Worse quality but handles longer clips more efficiently.")
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        
        method_layout.addWidget(self.method_combo)
        method_layout.addStretch()
        
        layout.addWidget(method_group)
    
    def _on_method_changed(self, method):
        """Handle method selection change"""
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting("removal_method", method)
        self._update_instructions(method)
        self._update_parameters_visibility()
    
    def _update_parameters_visibility(self):
        """Show/hide parameter groups based on selected method"""
        current_method = self.method_combo.currentText()
        
        if current_method == "ProPainterX":
            self.propainterx_params_group.setVisible(True)
            self.minimax_params_group.setVisible(False)
        else:  # MiniMax-Remover
            self.propainterx_params_group.setVisible(False)
            self.minimax_params_group.setVisible(True)

    def _create_shared_shrink_grow(self, layout):
        """Create the shared shrink/grow slider used by both methods"""
        settings_mgr = get_settings_manager()
        
        shrink_grow_group = QGroupBox("Mask Adjustment")
        shrink_grow_layout = QGridLayout(shrink_grow_group)
        
        default_grow = getattr(settings_mgr.app_settings, "default_inpaint_grow", 5)
        current_grow = settings_mgr.get_session_setting("inpaint_grow", default_grow)
        
        label = ClickableLabel("Shrink/Grow:")
        label.setToolTip(f"Double-click to reset to default value ({default_grow})")
        shrink_grow_layout.addWidget(label, 0, 0)
        
        self.shrink_grow_slider = QSlider(Qt.Horizontal)
        self.shrink_grow_slider.setRange(-20, 20)
        self.shrink_grow_slider.setValue(current_grow)
        self.shrink_grow_slider.setToolTip("Shrink (erode) or grow (dilate) the mask before inpainting. This is additive to the same setting on the Segmentation tab.")
        shrink_grow_layout.addWidget(self.shrink_grow_slider, 0, 1)
        
        self.shrink_grow_value = QLabel(str(current_grow))
        self.shrink_grow_value.setMinimumWidth(30)
        self.shrink_grow_value.setAlignment(Qt.AlignCenter)
        shrink_grow_layout.addWidget(self.shrink_grow_value, 0, 2)
        
        self.shrink_grow_slider.valueChanged.connect(
            lambda v: self.shrink_grow_value.setText(str(v))
        )
        self.shrink_grow_slider.valueChanged.connect(
            lambda v: self._save_slider_value("inpaint_grow", v)
        )
        
        label.doubleClicked.connect(
            lambda: self._reset_slider_to_default(self.shrink_grow_slider, default_grow)
        )
        
        self.removal_crop_checkbox = QCheckBox()
        self.removal_crop_checkbox.setChecked(settings_mgr.get_session_setting("removal_crop", True))
        self.removal_crop_checkbox.setToolTip(
            "Only process the region around the masked objects, which keeps more detail at high resolutions."
        )
        self.removal_crop_checkbox.stateChanged.connect(
            lambda _: settings_mgr.set_session_setting("removal_crop", self.removal_crop_checkbox.isChecked())
        )
        shrink_grow_layout.addWidget(QLabel("Crop to Object:"), 1, 0)
        shrink_grow_layout.addWidget(self.removal_crop_checkbox, 1, 1, 1, 2)

        layout.addWidget(shrink_grow_group)

    def _create_propainterx_parameters(self, layout):
        """Create parameters for ProPainterX method"""
        settings_mgr = get_settings_manager()

        self.propainterx_params_group = QWidget()
        propainterx_layout = QVBoxLayout(self.propainterx_params_group)
        propainterx_layout.setContentsMargins(0, 0, 0, 0)

        params_group = QGroupBox("Parameters")
        params_layout = QGridLayout(params_group)

        # Internal Resolution
        params_layout.addWidget(QLabel("Internal Resolution:"), 0, 0)
        self.propainterx_resolution_combo = QComboBox()
        self.propainterx_resolution_combo.addItems(["352", "480", "720", "1080"])

        current_resolution = str(settings_mgr.get_session_setting("propainterx_resolution", 480))
        index = self.propainterx_resolution_combo.findText(current_resolution)
        if index >= 0:
            self.propainterx_resolution_combo.setCurrentIndex(index)

        self.propainterx_resolution_combo.setToolTip("Internal processing resolution. Higher values produce better quality but are slower and use more VRAM.")
        self.propainterx_resolution_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("propainterx_resolution", int(v))
        )
        params_layout.addWidget(self.propainterx_resolution_combo, 0, 1, 1, 2)

        propainterx_layout.addWidget(params_group)
        layout.addWidget(self.propainterx_params_group)

    def _create_minimax_parameters(self, layout):
        """Create parameters for MiniMax-Remover method"""
        settings_mgr = get_settings_manager()

        self.minimax_params_group = QWidget()
        minimax_layout = QVBoxLayout(self.minimax_params_group)
        minimax_layout.setContentsMargins(0, 0, 0, 0)
        
        params_group = QGroupBox("Parameters")
        params_layout = QGridLayout(params_group)
        
        row = 0
        
        # Internal Resolution
        params_layout.addWidget(QLabel("Internal Resolution:"), row, 0)
        self.minimax_resolution_combo = QComboBox()
        self.minimax_resolution_combo.addItems(["352", "480", "720", "1080"])
        
        current_resolution = str(settings_mgr.get_session_setting("minimax_resolution", 480))
        index = self.minimax_resolution_combo.findText(current_resolution)
        if index >= 0:
            self.minimax_resolution_combo.setCurrentIndex(index)
        
        self.minimax_resolution_combo.setToolTip("Internal processing resolution. Higher values produce better quality but are slower and use more VRAM.")
        self.minimax_resolution_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("minimax_resolution", int(v))
        )
        params_layout.addWidget(self.minimax_resolution_combo, row, 1, 1, 2)
        
        row += 1
        
        # VAE Tiling checkbox
        params_layout.addWidget(QLabel("Use VAE Tiling:"), row, 0)
        self.minimax_vae_tiling_checkbox = QCheckBox()
        
        vae_tiling = settings_mgr.get_session_setting("minimax_vae_tiling", False)
        self.minimax_vae_tiling_checkbox.setChecked(vae_tiling)
        self.minimax_vae_tiling_checkbox.setToolTip("If you get an out of memory error during the VAE decode step, try enabling this option. The VAE steps will take longer but use less VRAM.")
        self.minimax_vae_tiling_checkbox.stateChanged.connect(
            lambda state: settings_mgr.set_session_setting("minimax_vae_tiling", self.minimax_vae_tiling_checkbox.isChecked())
        )
        params_layout.addWidget(self.minimax_vae_tiling_checkbox, row, 1, 1, 2)

        row += 1

        # Chunk length and overlap for long clips
        params_layout.addWidget(QLabel("Chunk Length:"), row, 0)
        self.minimax_chunk_combo = QComboBox()
        self.minimax_chunk_combo.addItems(["Off", "33", "49", "81", "121", "161"])
        chunk = settings_mgr.get_session_setting("minimax_chunk", 81)
        self.minimax_chunk_combo.setCurrentText(str(chunk) if chunk else "Off")
        self.minimax_chunk_combo.setToolTip("Frames processed at once. Shorter chunks use less memory. Off processes the whole range in one pass.")
        self.minimax_chunk_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("minimax_chunk", 0 if v == "Off" else int(v))
        )
        params_layout.addWidget(self.minimax_chunk_combo, row, 1, 1, 2)

        row += 1

        params_layout.addWidget(QLabel("Chunk Overlap:"), row, 0)
        self.minimax_overlap_combo = QComboBox()
        self.minimax_overlap_combo.addItems(["5", "9", "13", "17", "25"])
        self.minimax_overlap_combo.setCurrentText(str(settings_mgr.get_session_setting("minimax_overlap", 9)))
        self.minimax_overlap_combo.setToolTip("Already filled frames shown to the next chunk. More may improve consistency but is slower.")
        self.minimax_overlap_combo.currentTextChanged.connect(
            lambda v: settings_mgr.set_session_setting("minimax_overlap", int(v))
        )
        params_layout.addWidget(self.minimax_overlap_combo, row, 1, 1, 2)
        
        row += 1
        
        # Steps slider
        default_steps = getattr(settings_mgr.app_settings, "default_minimax_steps", 6)
        current_steps = settings_mgr.get_session_setting("minimax_steps", default_steps)
        
        label = ClickableLabel("Steps:")
        label.setToolTip(f"Double-click to reset to default value ({default_steps})")
        params_layout.addWidget(label, row, 0)
        
        self.minimax_steps_slider = QSlider(Qt.Horizontal)
        self.minimax_steps_slider.setRange(4, 12)
        self.minimax_steps_slider.setValue(current_steps)
        self.minimax_steps_slider.setToolTip("Number of diffusion steps. Larger values are better quality but slower.")
        params_layout.addWidget(self.minimax_steps_slider, row, 1)
        
        self.minimax_steps_value = QLabel(str(current_steps))
        self.minimax_steps_value.setMinimumWidth(30)
        self.minimax_steps_value.setAlignment(Qt.AlignCenter)
        params_layout.addWidget(self.minimax_steps_value, row, 2)
        
        self.minimax_steps_slider.valueChanged.connect(
            lambda v: self.minimax_steps_value.setText(str(v))
        )
        self.minimax_steps_slider.valueChanged.connect(
            lambda v: settings_mgr.set_session_setting("minimax_steps", v)
        )
        
        label.doubleClicked.connect(
            lambda: self._reset_slider_to_default(self.minimax_steps_slider, default_steps)
        )
        
        minimax_layout.addWidget(params_group)
        layout.addWidget(self.minimax_params_group)

    def _reset_slider_to_default(self, slider, default_value):
        """Reset a slider to its default value"""
        slider.setValue(default_value)
    
    def _save_slider_value(self, key, value):
        """Save slider value to session settings"""
        settings_mgr = get_settings_manager()
        settings_mgr.set_session_setting(key, value)
    
    def load_values_from_settings(self):
        """Load all values from settings"""
        settings_mgr = get_settings_manager()
        
        # Load method selection
        method = settings_mgr.get_session_setting("removal_method", "MiniMax-Remover")
        index = self.method_combo.findText(method)
        if index >= 0:
            self.method_combo.setCurrentIndex(index)
        
        # Update visibility
        self._update_parameters_visibility()
    
        # Load ProPainterX settings
        propainterx_resolution = str(settings_mgr.get_session_setting("propainterx_resolution", 480))
        index = self.propainterx_resolution_combo.findText(propainterx_resolution)
        if index >= 0:
            self.propainterx_resolution_combo.setCurrentIndex(index)
        
        # Load MiniMax settings
        resolution = str(settings_mgr.get_session_setting("minimax_resolution", 480))
        index = self.minimax_resolution_combo.findText(resolution)
        if index >= 0:
            self.minimax_resolution_combo.setCurrentIndex(index)
        
        vae_tiling = settings_mgr.get_session_setting("minimax_vae_tiling", False)
        self.minimax_vae_tiling_checkbox.setChecked(vae_tiling)
        
        chunk = settings_mgr.get_session_setting("minimax_chunk", 81)
        self.minimax_chunk_combo.setCurrentText(str(chunk) if chunk else "Off")
        self.minimax_overlap_combo.setCurrentText(str(settings_mgr.get_session_setting("minimax_overlap", 9)))

        steps = settings_mgr.get_session_setting("minimax_steps", 6)
        self.minimax_steps_slider.setValue(steps)
        self.minimax_steps_value.setText(str(steps))
        
        # Load shared shrink/grow setting
        shrink_grow = settings_mgr.get_session_setting("inpaint_grow", 5)
        self.shrink_grow_slider.setValue(shrink_grow)
        self.shrink_grow_value.setText(str(shrink_grow))
        self.removal_crop_checkbox.setChecked(settings_mgr.get_session_setting("removal_crop", True))

    def update_removal_status(self, is_completed):
        """Update the Run Object Removal button text based on completion state"""
        if is_completed:
            self.run_removal_btn.setIcon(QIcon(":/icons/check-small.png"))
            #self.run_removal_btn.setText("Run Object Removal ✅")
        else:
            self.run_removal_btn.setIcon(QIcon())
            #self.run_removal_btn.setText("Run Object Removal")

class Sidebar(QWidget):
    """Main sidebar containing segmentation and matting tabs"""
    
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(250)
        self._init_ui()
    
    def _init_ui(self):
        """Initialize the sidebar layout"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        
        self.tab_widget = QTabWidget()
        self.segmentation_tab = SegmentationTab()
        self.matting_tab = MattingTab()
        self.removal_tab = ObjectRemovalTab()
        
        self.tab_widget.addTab(self.segmentation_tab, "Segmentation")
        self.tab_widget.addTab(self.matting_tab, "Matting")
        self.tab_widget.addTab(self.removal_tab, "Object Removal")
        
        layout.addWidget(self.tab_widget)

    def load_values_from_settings(self):
        """Load values for all tabs from settings"""
        self.segmentation_tab.load_values_from_settings()
        self.matting_tab.load_values_from_settings()
        self.removal_tab.load_values_from_settings()


# ==================== MAIN WINDOW ====================

class MainWindow(QMainWindow):
    """Main application window"""

    def __init__(self, initial_file=None):
        super().__init__()
        self.settings_mgr = initialize_settings(core.temp_dir)
        self.setWindowTitle(f"Sammie-Roto {__version__}")
        self.setWindowIcon(get_icon())
        self.is_playing = False
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.play_next_frame)
        self.sam_manager = sammie.SamManager()
        self.matany_manager = matting.create_matting_manager()
        self.removal_manager = removal.RemovalManager()
        self.point_manager = core.PointManager()
        self.highlighted_point = None
        
        # Store initial file to load after initialization
        self.initial_file = initial_file

        # Connect callbacks for both managers
        self.point_manager.add_callback(self._on_points_changed)
        self.sam_manager.add_callback(self._on_segmentation_changed)
        
        # Initialize update checker
        self.update_checker = UpdateChecker()
        self.update_checker.checked.connect(self._on_update_checked)
        self.update_info = None  # Result of the last check that found a newer version
        self.update_menu_action = None  # Will store the update menu action when created
        
        # Load session settings
        self.settings_mgr.load_session_settings()

        # Initialize UI
        self._init_ui()
        self._connect_signals()
        self._setup_hotkeys()
        self._update_point_editing_state()
        print(f"Sammie-Roto version {__version__}")
        if self.settings_mgr.app_settings.check_for_updates_on_startup:
            self.update_checker.check_for_updates(__version__)

        # Show the window immediately so it appears before model loading
        self.show()

        # Load the model and resume the session after window loads
        QTimer.singleShot(0, self._deferred_init)

    def _deferred_init(self):
        """Heavy initialization deferred until after the window is shown"""
        progress = QProgressDialog("Loading...", None, 0, 0, self)
        progress.setWindowTitle("Please Wait")
        progress.setModal(True)
        progress.show()
        QApplication.processEvents()
        try:
            core.DeviceManager.setup_device()
            try:
                if not self.sam_manager.load_segmentation_model(parent_window=self):
                    print("No segmentation model is loaded. It will be downloaded when it is needed.")
            except Exception as e:
                self._report_model_error(e)
            QApplication.processEvents()
            # Load file or resume session
            if self.initial_file:
                if os.path.exists(self.initial_file):
                    print(f"Loading file from command line: {self.initial_file}")
                    QApplication.processEvents()
                    self.load_file(self.initial_file)
                else:
                    print(f"Error: Command line file not found: {self.initial_file}")
                    self.resume_prev_session()
            else:
                self.resume_prev_session()
        finally:
            progress.close()  # it is modal and can't be closed by the user
    
    # ==================== INITIALIZATION ====================
    
    def _init_ui(self):
        """Initialize the main window UI"""
        self._create_menu_bar()
        self._create_main_layout()
        self._setup_status_bar()
        self._setup_console_redirect()
        
        # Load window settings
        self._load_window_settings()
        
    def _load_window_settings(self):
        """Load window size and position from settings"""
        settings_mgr = self.settings_mgr
        
        width = settings_mgr.app_settings.window_width
        height = settings_mgr.app_settings.window_height
        maximized = settings_mgr.app_settings.window_maximized
        
        self.resize(width, height)
        
        if maximized:
            self.showMaximized()

    def _save_current_ui_state(self):
        """Save current UI state to session settings"""
        settings_mgr = self.settings_mgr
        
        # Save view mode
        settings_mgr.set_session_setting("current_view_mode", self.view_combo.currentText())
        
        # Save checkbox states
        if hasattr(self, 'show_masks_checkbox') and self.show_masks_checkbox:
            settings_mgr.set_session_setting("show_masks", self.show_masks_checkbox.isChecked())
        if hasattr(self, 'show_outlines_checkbox') and self.show_outlines_checkbox:
            settings_mgr.set_session_setting("show_outlines", self.show_outlines_checkbox.isChecked())
        if hasattr(self, 'antialias_checkbox') and self.antialias_checkbox:
            settings_mgr.set_session_setting("antialias", self.antialias_checkbox.isChecked())
        if hasattr(self, 'show_removal_mask_checkbox') and self.show_removal_mask_checkbox:
            settings_mgr.set_session_setting("show_removal_mask", self.show_removal_mask_checkbox.isChecked())
        
        # Save tracking state
        settings_mgr.set_session_setting("is_propagated", self.sam_manager.propagated)
        settings_mgr.set_session_setting("is_deduplicated", self.sam_manager.deduplicated)
        settings_mgr.set_session_setting("is_matted", self.matany_manager.propagated)
        settings_mgr.set_session_setting("is_removed", self.removal_manager.propagated)

    # ==================== SIGNAL CONNECTIONS ====================
        
    def _connect_signals(self):
        """Connect all UI signals"""
        # Connect image viewer point clicks and preview
        self.viewer.point_clicked.connect(self.add_point_from_click)
        self.viewer.preview_requested.connect(self.on_preview_requested)
        self.viewer.preview_cancelled.connect(self.on_preview_cancelled)

        # Connect image viewer file drops to file loading
        self.viewer.file_dropped.connect(self.handle_dropped_file)
        
        # Connect tab widget signals
        self.sidebar.tab_widget.currentChanged.connect(self.on_tab_changed)

        # Get the segmentation tab
        seg_tab = self.sidebar.segmentation_tab
        if seg_tab:
            seg_tab.parent_window = self
            # Connect segmentation tab buttons
            seg_tab.sam_model_btn.clicked.connect(self.load_segmentation_model)
            seg_tab.text_search_btn.clicked.connect(self.find_objects_by_text)
            seg_tab.undo_last_point_btn.clicked.connect(self.undo_last_point)
            seg_tab.clear_frame_btn.clicked.connect(self.clear_frame_points)
            seg_tab.clear_object_btn.clicked.connect(self.clear_object_points)
            seg_tab.clear_tracking_data_btn.clicked.connect(self.clear_tracking_data)
            seg_tab.clear_all_btn.clicked.connect(self.clear_all_points)
            seg_tab.track_objects_btn.clicked.connect(self.track_objects)
            seg_tab.track_backward_btn.clicked.connect(self.track_backward)
            seg_tab.track_one_frame_backward_btn.clicked.connect(self.track_one_frame_backward)
            seg_tab.track_one_frame_forward_btn.clicked.connect(self.track_one_frame_forward)
            seg_tab.track_forward_btn.clicked.connect(self.track_forward)
            seg_tab.deduplicate_masks_btn.clicked.connect(self.deduplicate_similar_masks)

            # Connect postprocessing tab sliders

            seg_tab.holes_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            seg_tab.dots_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            seg_tab.border_fix_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            seg_tab.close_gaps_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            seg_tab.grow_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            
            # Store reference to segmentation tab for status updates
            self.segmentation_tab = seg_tab
            # Initialize the button status
            self.segmentation_tab.update_tracking_status_helper(self.sam_manager.propagated)

        # Get the matting tab
        matting_tab = self.sidebar.matting_tab
        if matting_tab:
            matting_tab.parent_window = self
            # Connect matting tab buttons
            matting_tab.run_matting_btn.clicked.connect(self.run_matting)
            matting_tab.clear_matting_btn.clicked.connect(self.clear_matting)

            # Connect postprocessing tab sliders
            matting_tab.shrink_grow_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            matting_tab.gamma_slider.valueChanged.connect(lambda _: self._update_current_frame_display())


            # Store reference to matting tab for status updates
            self.matting_tab = matting_tab
            # Initialize the button status
            self.matting_tab.update_matting_status(self.matany_manager.propagated)

        # Get the object removal tab
        removal_tab = self.sidebar.removal_tab
        if removal_tab:
            removal_tab.parent_window = self
            # Connect removal tab buttons
            removal_tab.run_removal_btn.clicked.connect(self.run_object_removal)
            removal_tab.clear_removal_btn.clicked.connect(self.clear_object_removal)
            
            # Connect method selection to update display
            removal_tab.method_combo.currentTextChanged.connect(lambda _: self._update_current_frame_display())

            # Connect shared shrink/grow slider
            removal_tab.shrink_grow_slider.valueChanged.connect(lambda _: self._update_current_frame_display())

            # Connect ProPainterX parameter controls
            removal_tab.propainterx_resolution_combo.currentTextChanged.connect(lambda _: self._update_current_frame_display())

            # Connect MiniMax parameter controls
            removal_tab.minimax_resolution_combo.currentTextChanged.connect(lambda _: self._update_current_frame_display())
            removal_tab.minimax_vae_tiling_checkbox.stateChanged.connect(lambda _: self._update_current_frame_display())
            removal_tab.minimax_steps_slider.valueChanged.connect(lambda _: self._update_current_frame_display())
            
            # Store reference to removal tab for status updates
            self.removal_tab = removal_tab
            # Initialize the button status
            self.removal_tab.update_removal_status(self.removal_manager.propagated)

    # ==================== UI CREATION ====================

    def _create_menu_bar(self):
        """Create the application menu bar"""
        menubar = self.menuBar()
        
        # File menu
        self.file_menu = menubar.addMenu("File")
        file_actions = [
            ("Load Video", self.open_file),
            ("Load Points", self.load_points),
            ("Load Project", self.load_project),
            (None, None),  # Separator
            ("Save Points", self.save_points),
            ("Save Project", self.save_project),
            (None, None),  # Separator
            ("Export Image", self.export_image),
            ("Export Video", self.export_video),
            (None, None),  # Separator
            ("Settings", self.show_settings),
            (None, None),  # Separator
            ("Exit", self.close)
        ]
        
        self._add_menu_actions(self.file_menu, file_actions)
        
        # View menu
        view_menu = menubar.addMenu("View")
        view_actions = [
            ("Fit to Screen", self.fit_to_screen),
            ("100% Zoom", self.zoom_100),
            ("200% Zoom", self.zoom_200),
            ("400% Zoom", self.zoom_400),
            (None, None),  # Separator
            ("Reset Interface", self.reset_interface)
        ]
        
        self._add_menu_actions(view_menu, view_actions)
        
        # Queue menu
        self.queue_actions = render_queue.QueueActions(self)
        self.queue_menu = menubar.addMenu("Queue")
        self._add_menu_actions(self.queue_menu, [
            ("Add to Queue", self.queue_actions.add_project),
            ("Start Queue", self.queue_actions.start),
            ("Queue Status", self.queue_actions.show_status),
            (None, None),  # Separator
            ("Queue Settings", self.queue_actions.show_settings),
        ])
        # The machines of a shared folder are always waiting, so there is nothing to start
        start_action = next(action for action in self.queue_menu.actions() if action.text() == "Start Queue")
        self.queue_menu.aboutToShow.connect(
            lambda: start_action.setVisible(not self.queue_actions.is_shared()))

        # Help menu
        help_menu = menubar.addMenu("Help")
        help_actions = [
            ("Help", self.show_help),
            ("Shortcut Keys", self.show_hotkeys_help),
            (None, None),  # Separator
            ("Open Sammie-Roto Folder", self.open_folder),
            ("Check for Updates", self.check_for_updates_manually),
            (None, None),  # Separator
            ("Changelog", self.show_changelog),
            ("About", self.show_about)
        ]
        
        self._add_menu_actions(help_menu, help_actions)
    
    def _add_menu_actions(self, menu, actions):
        """Helper to add actions to a menu"""
        for name, handler in actions:
            if name is None:
                menu.addSeparator()
            else:
                action = QAction(name, self)

                shortcut_map = {
                    self.open_file: "Ctrl+O",
                    self.load_points: "Ctrl+L",
                    self.load_project: "Ctrl+Shift+L",
                    self.save_points: "Ctrl+S",
                    self.save_project: "Ctrl+Shift+S",
                    self.export_video: "Ctrl+E",
                    self.export_image: "Ctrl+Shift+E",
                    self.fit_to_screen: "Ctrl+Backspace",
                    self.zoom_100: "Backspace",
                    self.reset_interface: "Ctrl+Shift+R",
                    self.show_help: "F1",
                    self.show_hotkeys_help: "Ctrl+F1",
                }
                if handler in shortcut_map:
                    action.setShortcut(shortcut_map[handler])

                action.triggered.connect(handler)
                menu.addAction(action)
    
    def _create_main_layout(self):
        """Create the main window layout with splitters"""
        # Main horizontal splitter between viewer and sidebar
        self.main_splitter = QSplitter(Qt.Horizontal)
        
        # vertical splitter between viewer and bottom panels
        self.vertical_splitter = QSplitter(Qt.Vertical)
        
        # Center panel with image viewer and controls
        center_panel = self._create_center_panel()
        
        # Bottom panel
        bottom_panel = self._create_bottom_panel()
        
        # Setup vertical splitter
        self.vertical_splitter.addWidget(center_panel)
        self.vertical_splitter.addWidget(bottom_panel)
        self.vertical_splitter.setSizes(self.settings_mgr.app_settings.vertical_splitter_sizes)
        self.vertical_splitter.setCollapsible(0, False)
        self.vertical_splitter.setCollapsible(1, True)
        self.vertical_splitter.setStretchFactor(0, 1)  # viewer
        self.vertical_splitter.setStretchFactor(1, 0)  # bottom panel
        
        # Setup horizontal splitter
        self.sidebar = Sidebar()
        self.sidebar.segmentation_tab.parent_window = self
        self.main_splitter.addWidget(self.vertical_splitter)
        self.main_splitter.addWidget(self.sidebar)
        self.main_splitter.setSizes(self.settings_mgr.app_settings.main_splitter_sizes)
        self.main_splitter.setCollapsible(0, False)
        self.main_splitter.setCollapsible(1, True)
        self.main_splitter.setStretchFactor(0, 1)  # main area
        self.main_splitter.setStretchFactor(1, 0)  # sidebar
        
        # The update banner sits above everything else and stays hidden until an update is found
        self.update_banner = UpdateBanner()
        self.update_banner.details_requested.connect(self.show_update_dialog)
        self.update_banner.ignore_requested.connect(self.ignore_update)

        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.update_banner)
        central_layout.addWidget(self.main_splitter)
        self.setCentralWidget(central_widget)
    
    def _create_center_panel(self):
        """Create the center panel with image viewer and controls"""
        center_panel = QWidget()
        layout = QVBoxLayout(center_panel)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Image viewer
        self.viewer = ImageViewer(status_callback=self.update_status_bar, parent_window=self)
        layout.addWidget(self.viewer)
        
        # Frame controls
        self._create_frame_controls(layout)
        
        # Playback controls
        self._create_playback_controls(layout)
        
        return center_panel

    def _toggle_show_all_points(self, checked):
        """Toggle show_all_points setting and refresh table"""
        self.settings_mgr.set_session_setting("show_all_points", checked)
        self.settings_mgr.save_session_settings()
        self._update_show_all_points_button_text()
        self._refresh_table()
    
    def _update_show_all_points_button_text(self):
        """Update the button text based on current state"""
        if hasattr(self, 'show_all_points_btn'):
            if self.show_all_points_btn.isChecked():
                self.show_all_points_btn.setText("List All Frame Points")
                self.settings_mgr.set_session_setting("show_all_points", True)
            else:
                self.show_all_points_btn.setText("List Current Frame Points")
                self.settings_mgr.set_session_setting("show_all_points", False)

    def _reset_show_all_points_button_state(self):
        """Update the show_all_points button state from settings"""
        if hasattr(self, 'show_all_points_btn'):
            show_all_points = self.settings_mgr.get_app_setting("default_show_all_points", True)
            self.show_all_points_btn.setChecked(show_all_points)
            self._update_show_all_points_button_text()


    def _create_bottom_panel(self):
        """Create the bottom panel with side-by-side layout"""
        # Create a horizontal splitter for side-by-side layout
        self.bottom_splitter = QSplitter(Qt.Horizontal)
        self.bottom_splitter.setMinimumHeight(100)
        
        # Create containers for each panel
        point_container = QWidget()
        point_layout = QVBoxLayout(point_container)
        point_layout.setContentsMargins(2, 2, 2, 2)
        
        console_container = QWidget()
        console_layout = QVBoxLayout(console_container)
        console_layout.setContentsMargins(2, 2, 2, 2)
        
        # Add labels to identify each panel
        point_header_layout = QHBoxLayout()
        point_label = QLabel("Segmentation Point List")
        point_label.setStyleSheet("font-weight: bold; padding: 3px;")
        point_header_layout.addWidget(point_label)
        
        console_label = QLabel("Console")
        console_label.setStyleSheet("font-weight: bold; padding: 3px;")
        console_layout.addWidget(console_label)

        # Add show_all_points toggle button
        self.show_all_points_btn = QPushButton("Show All Frames")
        self.show_all_points_btn.setCheckable(True)
        # Specific styling to overwrite the default blue check toggle
        self.show_all_points_btn.setStyleSheet("""
            QPushButton:checked {
                background-color: palette(button);
            }
        """)
        self.show_all_points_btn.setToolTip("Toggle to show all points for all frames or just the points for the currently displayed frame")
        self.show_all_points_btn.setFixedWidth(150)
        
        # Load initial state from settings
        show_all_points = self.settings_mgr.get_session_setting("show_all_points", True)
        self.show_all_points_btn.setChecked(show_all_points)
        self._update_show_all_points_button_text()
        self.show_all_points_btn.clicked.connect(self._toggle_show_all_points)
        point_header_layout.addStretch()  # Push button to the right
        point_header_layout.addWidget(self.show_all_points_btn)
        point_layout.addLayout(point_header_layout)
        
        # Point table
        self.point_table = PointTable()
        self.point_table.parent_window = self
        # Initialize current_frame in point table
        self.point_table.set_current_frame(self.frame_slider.value())
        point_layout.addWidget(self.point_table)
        self.point_table.point_selected.connect(self._on_point_selected)
        
        # Console
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        console_layout.addWidget(self.console)
        
        console_font = QFont("Consolas")  # Try Consolas first
        console_font.setStyleHint(QFont.Monospace)  # Fallback to system monospace
        self.console.setFont(console_font)
        
        # Add containers to splitter
        self.bottom_splitter.addWidget(point_container)
        self.bottom_splitter.addWidget(console_container)
        
        self.bottom_splitter.setSizes(self.settings_mgr.app_settings.bottom_splitter_sizes)
        
        # Allow both panels to be resized but not collapsed
        self.bottom_splitter.setCollapsible(0, True)
        self.bottom_splitter.setCollapsible(1, True)
        
        return self.bottom_splitter
    
    def _create_frame_controls(self, layout):
        """Create frame navigation controls"""
        slider_layout = QHBoxLayout()
        slider_layout.addWidget(QLabel("Frame:"))
        
        self.frame_slider = FrameSlider(Qt.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setValue(0)
        slider_layout.addWidget(self.frame_slider)
        
        self.frame_value = QLabel("0")
        self.frame_value.setMinimumWidth(50)
        self.frame_value.setAlignment(Qt.AlignCenter)
        slider_layout.addWidget(self.frame_value)
        
        self.frame_slider.valueChanged.connect(self.on_frame_change)
        layout.addLayout(slider_layout)
    
    def _create_playback_controls(self, layout):
        """Create playback control buttons"""
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(0) # reduce space between buttons, there is still some space from padding
        
        # Button Icons
        self.icon_play = QIcon(":/icons/control-play.png")
        self.icon_pause = QIcon(":/icons/control-pause.png")
        icon_prev = QIcon(":/icons/control-step-left.png")
        icon_next = QIcon(":/icons/control-step-right.png")
        icon_prev_keyframe = QIcon(":/icons/key-arrow-left.png")
        icon_next_keyframe = QIcon(":/icons/key-arrow-right.png")
        icon_marker_in = QIcon(":/icons/marker-in.png")
        icon_marker_out = QIcon(":/icons/marker-out.png")
        icon_marker_clear = QIcon(":/icons/marker-clear.png")

        # Playback buttons
        button_configs = [
            (icon_prev_keyframe, 40, self.prev_keyframe, "prev_keyframe", "Previous Keyframe"),
            (icon_prev, 40, self.prev_frame, "prev_frame", "Previous Frame"),
            (self.icon_play, 40, self.toggle_play_pause, "play_pause", "Play/Pause"),
            (icon_next, 40, self.next_frame, "next_frame", "Next Frame"),
            (icon_next_keyframe, 40, self.next_keyframe, "next_keyframe", "Next Keyframe")
        ]
        
        for icon, width, handler, button_id, tooltip in button_configs:
            btn = QPushButton()
            btn.setIcon(icon)
            btn.setMaximumWidth(width)
            btn.setToolTip(tooltip)
            btn.clicked.connect(handler)
            controls_layout.addWidget(btn)
            
            if button_id == "play_pause":
                self.play_pause_btn = btn

        # Add spacing between playback controls and marker buttons
        controls_layout.addSpacing(15)
        
        # In/Out marker buttons
        marker_button_configs = [
            (icon_marker_in, self.set_in_marker, "Set In Point"),
            (icon_marker_out, self.set_out_marker, "Set Out Point"),
            (icon_marker_clear, self.clear_markers, "Clear In/Out Points")
        ]
        
        for icon, handler, tooltip in marker_button_configs:
            btn = QPushButton()
            btn.setIcon(icon)
            btn.setMaximumWidth(30)
            btn.setToolTip(tooltip)
            btn.clicked.connect(handler)
            controls_layout.addWidget(btn)
        
        controls_layout.addStretch()
        
        # Container for view controls (checkboxes + combobox)
        view_controls_layout = QHBoxLayout()
        
        # Dynamic widgets container
        self.dynamic_widgets_container = QWidget()
        self.dynamic_widgets_layout = QHBoxLayout(self.dynamic_widgets_container)
        self.dynamic_widgets_layout.setContentsMargins(0, 0, 5, 0)
        view_controls_layout.addWidget(self.dynamic_widgets_container)
        
        # Initialize dynamic widget references
        self.show_masks_checkbox = None
        self.show_outlines_checkbox = None
        self.antialias_checkbox = None
        self.color_picker = None
        self.show_removal_mask_checkbox = None

        # View selector
        view_controls_layout.addWidget(QLabel("View:"))
        self.view_combo = QComboBox()
        self.view_combo.addItems([
            "Segmentation-Edit", "Segmentation-Matte", "Segmentation-BGcolor", "Matting-Matte", "Matting-BGcolor", "ObjectRemoval"
        ])

        # Always reset the view to "Segmentation-Edit"
        self.view_combo.setCurrentIndex(0)
        self.settings_mgr.set_session_setting("current_view_mode", self.view_combo.currentText())

        self.view_combo.currentTextChanged.connect(self.on_view_combo_changed)
        view_controls_layout.addWidget(self.view_combo)
        
        controls_layout.addLayout(view_controls_layout)
        layout.addLayout(controls_layout)
        
        # Initialize dynamic widgets for the default selection
        self._update_dynamic_widgets()
    
    def _on_bgcolor_changed(self, color_rgb):
        """Handle bgcolor selection"""
        self.settings_mgr.set_session_setting("bgcolor", color_rgb)
        self._update_current_frame_display()
        
    def _update_dynamic_widgets(self):
        """Update dynamic widgets (checkboxes and color picker) based on current view mode"""
        # Clear existing widgets
        self._clear_dynamic_widgets()
        
        current_view = self.view_combo.currentText()
        settings_mgr = self.settings_mgr
        
        if current_view == "Segmentation-Edit":
            # Add checkboxes for edit mode
            self.show_masks_checkbox = QCheckBox("Show masks")
            show_masks = settings_mgr.get_session_setting("show_masks", settings_mgr.app_settings.default_show_masks)
            self.show_masks_checkbox.setChecked(show_masks)
            self.show_masks_checkbox.stateChanged.connect(self.on_checkbox_changed)
            self.dynamic_widgets_layout.addWidget(self.show_masks_checkbox)
            
            self.show_outlines_checkbox = QCheckBox("Show outlines")
            show_outlines = settings_mgr.get_session_setting("show_outlines", settings_mgr.app_settings.default_show_outlines)
            self.show_outlines_checkbox.setChecked(show_outlines)
            self.show_outlines_checkbox.stateChanged.connect(self.on_checkbox_changed)
            self.dynamic_widgets_layout.addWidget(self.show_outlines_checkbox)
            
        elif current_view == "Segmentation-Matte":
            # Add antialias checkbox for matte modes
            self.antialias_checkbox = QCheckBox("Antialias")
            antialias = settings_mgr.get_session_setting("antialias", settings_mgr.app_settings.default_antialias)
            self.antialias_checkbox.setChecked(antialias)
            self.antialias_checkbox.stateChanged.connect(self.on_checkbox_changed)
            self.dynamic_widgets_layout.addWidget(self.antialias_checkbox)
            
        elif current_view == "Segmentation-BGcolor":
            # Add antialias checkbox
            self.antialias_checkbox = QCheckBox("Antialias")
            antialias = settings_mgr.get_session_setting("antialias", settings_mgr.app_settings.default_antialias)
            self.antialias_checkbox.setChecked(antialias)
            self.antialias_checkbox.stateChanged.connect(self.on_checkbox_changed)
            self.dynamic_widgets_layout.addWidget(self.antialias_checkbox)
            
            # Add color picker
            default_color = getattr(settings_mgr.app_settings, 'default_bgcolor', (0, 255, 0))
            bgcolor = settings_mgr.get_session_setting("bgcolor", default_color)
            self.color_picker = ColorPickerWidget(bgcolor)
            self.color_picker.color_changed.connect(self._on_bgcolor_changed)
            self.dynamic_widgets_layout.addWidget(self.color_picker)
            
        elif current_view == "Matting-BGcolor":
            # Add color picker
            default_color = getattr(settings_mgr.app_settings, 'default_bgcolor', (0, 255, 0))
            bgcolor = settings_mgr.get_session_setting("bgcolor", default_color)
            self.color_picker = ColorPickerWidget(bgcolor)
            self.color_picker.color_changed.connect(self._on_bgcolor_changed)
            self.dynamic_widgets_layout.addWidget(self.color_picker)

        elif current_view == "ObjectRemoval":
            # add mask overlay
            self.show_removal_mask_checkbox = QCheckBox("Show mask outline")
            show_removal_mask = settings_mgr.get_session_setting("show_removal_mask", settings_mgr.app_settings.default_show_removal_mask)
            self.show_removal_mask_checkbox.setChecked(show_removal_mask)
            self.show_removal_mask_checkbox.stateChanged.connect(self.on_checkbox_changed)
            self.dynamic_widgets_layout.addWidget(self.show_removal_mask_checkbox)

    def _clear_dynamic_widgets(self):
        """Remove all dynamic widgets from the container"""
        # Remove all widgets from the layout
        while self.dynamic_widgets_layout.count():
            child = self.dynamic_widgets_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        # Clear references
        self.show_masks_checkbox = None
        self.show_outlines_checkbox = None
        self.antialias_checkbox = None
        self.color_picker = None
        self.show_removal_mask_checkbox = None
    
    def _setup_status_bar(self):
        """Setup the status bar"""
        self.status = QLabel("Ready")
        self.statusBar = QStatusBar()
        self.statusBar.addWidget(self.status)
        self.setStatusBar(self.statusBar)

    def _setup_console_redirect(self):
        """Setup console redirection to the console tab"""
        self.console_redirect = ConsoleRedirect()
        self.console_redirect.text_written.connect(self.append_to_console)
        sys.stdout = self.console_redirect
        sys.stderr = self.console_redirect
        sys.excepthook = log_exception

    # ==================== EVENT HANDLERS AND CALLBACKS ====================
    
    def append_to_console(self, text, is_carriage_return=False):
        cursor = self.console.textCursor()

        if is_carriage_return:
            cursor.movePosition(QTextCursor.End)
            cursor.movePosition(QTextCursor.StartOfBlock, QTextCursor.MoveAnchor)
            cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            cursor.insertText(text.strip())
        else:
            cursor.movePosition(QTextCursor.End)
            cursor.insertText(text)

        self.console.setTextCursor(cursor)
        self.console.ensureCursorVisible()
    
    def update_status_bar(self, text):
        """Update the status bar text"""
        self.status.setText(text)
    
    def on_frame_change(self, value):
        """Handle frame slider changes"""
        self.frame_value.setText(str(value))
        current_frame = value
        
        # Update current_frame in point table and refresh if show_all_points is disabled
        settings_mgr = self.settings_mgr
        show_all_points = settings_mgr.get_session_setting("show_all_points", True)
        if not show_all_points:
            self.point_table.set_current_frame(current_frame)
            self._refresh_table()
        
        view_options = self.get_view_options()
        updated_image = sammie.update_image(current_frame, view_options, self.point_manager.points)
        if updated_image:
            self.viewer.update_image(updated_image)
    
    def on_tab_changed(self, index):
        """Handle tab changes and automatically switch views"""
        # Get the tab widget to determine which tab is selected
        tab_widget = self.sidebar.tab_widget
        current_tab = tab_widget.widget(index)
        
        # Determine the appropriate view based on the current tab
        if current_tab == self.sidebar.segmentation_tab:
            # Switch to Segmentation-Edit view
            target_view = "Segmentation-Edit"
        elif current_tab == self.sidebar.matting_tab:
            # Switch to Matting-Matte view
            target_view = "Matting-Matte"
        elif current_tab == self.sidebar.removal_tab:
            # Switch to ObjectRemoval view
            target_view = "ObjectRemoval"
        else:
            # Fallback to current selection if unknown tab
            return
        
        # Only change if it's different from current selection
        current_view = self.view_combo.currentText()
        if current_view != target_view:
            # Find the index of the target view
            target_index = self.view_combo.findText(target_view)
            if target_index >= 0:
                # Change the combo box selection - this will trigger on_view_combo_changed automatically
                self.view_combo.setCurrentIndex(target_index)

    def on_view_combo_changed(self, text):
        """Handle view combobox selection changes"""
        # Save to session settings
        self.settings_mgr.set_session_setting("current_view_mode", text)
        self._update_dynamic_widgets()
        self._update_point_editing_state()
        self._update_current_frame_display()

    def on_checkbox_changed(self):
        """Handle checkbox state changes"""
        settings_mgr = self.settings_mgr
        
        # Update session settings
        if self.show_masks_checkbox:
            settings_mgr.set_session_setting("show_masks", self.show_masks_checkbox.isChecked())
        if self.show_outlines_checkbox:
            settings_mgr.set_session_setting("show_outlines", self.show_outlines_checkbox.isChecked())
        if self.antialias_checkbox:
            settings_mgr.set_session_setting("antialias", self.antialias_checkbox.isChecked())
        if self.show_removal_mask_checkbox:
            settings_mgr.set_session_setting("show_removal_mask", self.show_removal_mask_checkbox.isChecked())
        
        # Update the display
        self._update_current_frame_display()

    def _on_points_changed(self, action, **kwargs):
        """Update GUI when point data changes"""
        replay_points = False
        if action == 'add':
            point = kwargs['point']
            # Ensure current_frame is up to date before adding point
            self.point_table.set_current_frame(self.frame_slider.value())
            self.point_table.add_point(point['frame'], point['object_id'], point['positive'], point['x'], point['y'])
            # Mark tracking as stale (remove checkmarks) but don't clear data
            self.sam_manager.propagated = False
            self._invalidate_deduplication()
            self.matany_manager.propagated = False
            self.removal_manager.propagated = False
            # No image update here - wait for segmentation to complete
            
        elif action == 'remove_last':
            point = kwargs.get('point')
            if point:
                self._refresh_table()  # its last row may be another point if only one frame is listed
                replay_points = True  # don't clear tracking - just replay points
                # Mark tracking as stale (remove checkmarks) but don't clear data
                self.sam_manager.propagated = False
                self._invalidate_deduplication()
                self.matany_manager.propagated = False
                self.removal_manager.propagated = False
                # No image update here - wait for segmentation to complete
        
        elif action == 'clear_frame':
            replay_points = True  # don't clear tracking - just replay points
            # Mark tracking as stale (remove checkmarks) but don't clear data
            self.sam_manager.propagated = False
            self._invalidate_deduplication()
            self.matany_manager.propagated = False
            self.removal_manager.propagated = False
            # No image update here - wait for segmentation to complete
            self._refresh_table()
            
        elif action == 'clear_all':
            self.sam_manager.clear_tracking()
            self._invalidate_deduplication()
            self.matany_manager.propagated = False
            self.removal_manager.propagated = False
            # Rebuild the entire table and update display
            self._refresh_table()
            self._update_current_frame_display()
        
        elif action == 'clear_object':
            object_id = kwargs.get('object_id')
            if object_id is not None:
                # Call predictor remove_object
                if self.sam_manager.ready:
                    self.sam_manager.predictor.remove_object(self.sam_manager.inference_state, object_id)
                self._invalidate_deduplication()
            if len(self.point_manager.points) == 0:
                # Reset predictor when no points remain
                if self.sam_manager.ready:
                    self.sam_manager.predictor.reset_state(self.sam_manager.inference_state)
                self.sam_manager.propagated = False
                self.matany_manager.propagated = False
                self.removal_manager.propagated = False
            # Rebuild the entire table and update display
            self._refresh_table()
            self._update_current_frame_display()
            
        elif action == 'load_all':
            # Rebuild the entire table and update display
            self._refresh_table()
            self._update_current_frame_display()
        self.update_tracking_status()
        self.update_matting_status()
        self.update_removal_status()

        if replay_points:  # last, as it fails if the masks can't be written
            self.sam_manager.replay_points(self.point_manager.get_all_points())
    
    def _on_point_selected(self, point_data):
        """Handle point selection from table"""
        if point_data:
            # Store the highlighted point
            self.highlighted_point = point_data
            # Navigate to the frame (incase of multiple points, the frame of the last point in the list)
            target_frame = point_data[-1]['frame']
            # Only update if frame is different to avoid unnecessary updates
            if self.frame_slider.value() != target_frame:
                self.frame_slider.setValue(target_frame)
            else:
                self._update_current_frame_display()
                
        else:
            # Clear highlight
            self.highlighted_point = None
            self._update_current_frame_display()

    def _on_object_name_changed(self):
        """Refresh point table when object names change"""
        # Store current scroll position
        if hasattr(self, 'point_table'):
            scroll_value = self.point_table.verticalScrollBar().value()
            
            # Rebuild table to show updated names
            self._refresh_table()

            # Resize the Object ID column (column 1)
            self.point_table.resizeColumnToContents(1)
            
            # Restore scroll position
            self.point_table.verticalScrollBar().setValue(scroll_value)
            
    def _on_segmentation_changed(self, action, **kwargs):
        """Handle segmentation events and update display"""
        if action == 'segmentation_complete':
            frame = kwargs.get('frame')
            current_frame = self.frame_slider.value()
            
            # Only update display if this segmentation is for the current frame
            if frame == current_frame:
                self._update_current_frame_display()
                
        elif action == 'replay_complete':
            # Update display after replay is complete
            self._update_current_frame_display()

    def _update_current_frame_display(self, preview_mask=None):
        """Update the current frame display with masks and points"""
        if core.VideoInfo.total_frames == 0:
            return  # Don't try to update before video is loaded
        current_frame = self.frame_slider.value()
        view_options = self.get_view_options()
        preview_object_id = self.sidebar.segmentation_tab.get_selected_object_id() if preview_mask is not None else None
        updated_image = sammie.update_image(current_frame, view_options, self.point_manager.points, preview_mask=preview_mask, preview_object_id=preview_object_id)
        if updated_image:
            self.viewer.update_image(updated_image)
            
    def _refresh_table(self):
        """Rebuild table from point manager data"""
        settings_mgr = self.settings_mgr
        show_all_points = settings_mgr.get_session_setting("show_all_points", True)
        current_frame = self.frame_slider.value()
        
        # Update current_frame in point table
        self.point_table.set_current_frame(current_frame)
        
        self.point_table.clear_points()
        for point in self.point_manager.points:
            # If show_all_points is disabled, only add points for current frame
            if not show_all_points and point['frame'] == current_frame:
                self.point_table.add_point(point['frame'], point['object_id'], point['positive'], point['x'], point['y'])
            elif show_all_points:
                self.point_table.add_point(point['frame'], point['object_id'], point['positive'], point['x'], point['y'])

    def closeEvent(self, event):
        """Clean up on close"""
        # Save current session state
        self._save_current_ui_state()
        self.settings_mgr.save_points(self.point_manager.get_all_points())
        self.settings_mgr.save_session_settings()
        
        self._save_window_and_splitter_settings()

        # Clean up console redirect
        if hasattr(self, 'console_redirect'):
            self.console_redirect.close()
        event.accept()

    # ==================== POINT OPERATIONS ====================
    
    def add_point_from_click(self, x, y, is_positive):
        """Add point when user clicks image"""
        if not self._ensure_segmentation_model():
            return
        current_frame = self.frame_slider.value()
        seg_tab = self.sidebar.segmentation_tab
        
        object_id = seg_tab.get_selected_object_id()
        
        # Determine point type from the click
        point_type = "positive" if is_positive else "negative"
        
        # Add point to table
        self._add_point_and_segment(current_frame, object_id, is_positive, x, y, point_type)

        # If preview is active, refresh it at the same position to reflect the new point
        if self.viewer._preview_active:
            self.viewer._preview_pending_pos = (x, y)
            self.viewer._preview_timer.start()

    def _add_point_and_segment(self, frame, object_id, is_positive, x, y, point_type, box=None):
        """Helper method to add point and trigger segmentation"""
        # Add the point (this will trigger point callback but not update image yet)
        self.point_manager.add_point(frame, object_id, is_positive, x, y, box)
        print(f"Added point: Frame {frame}, Object {object_id}, "
              f"Type: {point_type}, Position: ({x}, {y})")
        
        # Get points for segmentation
        coordinates, labels = self.point_manager.get_sam2_points(frame, object_id)
        
        # Run segmentation (this will trigger segmentation callback and update image)
        box = self.point_manager.get_box(frame, object_id)
        self.sam_manager.segment_image(frame, object_id, coordinates, labels, box)
    
    def on_preview_requested(self, x, y, is_positive):
        frame = self.frame_slider.value()
        object_id = self.sidebar.segmentation_tab.get_selected_object_id()
        preview_mask = self.sam_manager.preview_point(frame, object_id, self.point_manager.get_all_points(), x, y, is_positive)
        if preview_mask is not None:
            self._update_current_frame_display(preview_mask=preview_mask)

    def on_preview_cancelled(self):
        """Clear the preview and restore the real mask display"""
        self._update_current_frame_display()
        
    def delete_selected_point(self):
        """Delete the currently selected point in the table"""
        if hasattr(self, 'point_table'):
            row = self.point_table.selectionModel().currentIndex().row()
            self.point_table.delete_selected_row(single_row=row)

    def replay_all_points(self):
        """Replay all points to rebuild masks"""
        if not self.point_manager.points:
            print("No points to replay")
            return
        
        print(f"Replaying {len(self.point_manager.points)} points...")
        self._invalidate_deduplication()
        self.sam_manager.replay_points(self.point_manager.get_all_points())
        
        # Update display after replay
        self._update_current_frame_display()
    
    def undo_last_point(self):
        """Remove last point"""
        removed_point = self.point_manager.remove_last()
        if removed_point:
            point_type = "positive" if removed_point['positive'] else "negative"
            print(f"Deleted point: Frame {removed_point['frame']}, Object {removed_point['object_id']}, "
              f"Type: {point_type}, Position: ({removed_point['x']}, {removed_point['y']})")
        else:
            print("No points to remove")

    def clear_object_points(self):
        """Clear points for selected object"""
        seg_tab = self.sidebar.segmentation_tab
        object_id = seg_tab.get_selected_object_id()
        
        # Confirmation dialog
        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Are you sure you want to delete all points for object {object_id}?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return  # Exit early if canceled

        removed_count = self.point_manager.clear_object(object_id)
        if removed_count > 0:
            print(f"Cleared {removed_count} points for object {object_id}")
        else:
            print(f"No points found for object {object_id}")

    def clear_frame_points(self):
        """Clear points for current frame"""
        current_frame = self.frame_slider.value()

        # Confirmation dialog
        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Are you sure you want to delete all points on this frame?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return  # Exit early if canceled
        
        removed_count = self.point_manager.clear_frame(current_frame)
        if removed_count > 0:
            print(f"Cleared {removed_count} points for frame {current_frame}")
        else:
            print(f"No points found for frame {current_frame}")
    
    def clear_all_points(self):
        """Clear all points"""
        count = len(self.point_manager.points)

        # Confirmation dialog
        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Are you sure you want to delete ALL points in this project?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return  # Exit early if canceled
        
        self.point_manager.clear_all()
        if count > 0:
            print(f"Cleared all {count} points")
        else:
            print("No points to clear")

    def get_sam2_points(self, object_id=None):
        """Get points for current frame in SAM2 format"""
        current_frame = self.frame_slider.value()
        return self.point_manager.get_sam2_points(current_frame, object_id)
    
    def get_frame_points(self, frame=None):
        """Get points for a specific frame (or current frame)"""
        if frame is None:
            frame = self.frame_slider.value()
        return self.point_manager.get_points_for_frame(frame)

    # ==================== PROCESSING OPERATIONS ====================
    
    def load_segmentation_model(self):
        """Load a new SAM model"""
        model = self.segmentation_tab.sam_model_combo.currentText()
        previous_model = self.sam_manager.loaded_model_name
        if model == previous_model:
            print("Model is already loaded")
            return

        # Download it before the current model is unloaded, so cancelling keeps that one
        if not ensure_models(model, parent=self):
            print(f"The {model} model was not downloaded")
            if previous_model is not None:
                self.segmentation_tab.sam_model_combo.setCurrentText(previous_model)
            return

        progress = QProgressDialog("Loading...", None, 0, 0, self)
        progress.setWindowTitle("Please Wait")
        progress.setModal(True)
        progress.show()
        QApplication.processEvents()

        try:
            self._replace_segmentation_model(model)
            settings_mgr = get_settings_manager()
            settings_mgr.set_session_setting("sam_model", model)
            settings_mgr.set_app_setting("default_sam_model", model)
        except Exception as e:
            self._report_model_error(e)
            if previous_model is not None:
                self._replace_segmentation_model(previous_model)
                self.segmentation_tab.sam_model_combo.setCurrentText(previous_model)
        finally:
            progress.close()

    def _replace_segmentation_model(self, model):
        """Unload the current SAM model, then load another and prepare it for the current video"""
        self.sam_manager.unload_segmentation_model()
        QApplication.processEvents()
        if self.sam_manager.load_segmentation_model(model, parent_window=self) and core.VideoInfo.total_frames > 0:
            self.sam_manager.initialize_predictor()

    def _ensure_segmentation_model(self):
        """Load the selected SAM model if there is none, e.g. because its download was
        cancelled. Returns True if the model is ready to use."""
        if self.sam_manager.predictor is None:
            self.load_segmentation_model()
        return self.sam_manager.ready

    def _report_model_error(self, error):
        """Tell the user that the segmentation model could not be loaded"""
        print(f"Error loading segmentation model: {error}")
        show_message_dialog(self, title="Error", type="warning",
                            message=f"The segmentation model could not be loaded:\n\n{error}")

    def find_objects_by_text(self):
        """Find objects in the current frame from a description and add the chosen ones"""
        text = self.segmentation_tab.text_search_input.text().strip()
        if not text or core.VideoInfo.total_frames == 0:
            return

        # New objects start at the selected ID and skip the ones already in use
        used = {p['object_id'] for p in self.point_manager.points}
        spinbox = self.segmentation_tab.object_spinbox
        ids = list(range(spinbox.value(), spinbox.maximum() + 1)) + list(range(spinbox.minimum(), spinbox.value()))
        free_ids = [i for i in ids if i not in used]
        if not free_ids:
            show_message_dialog(self, title="No Free Objects", message="All object IDs are in use. Clear an object first.", type="warning")
            return

        frame = self.frame_slider.value()
        image = core.load_base_frame(frame)
        if image is None or not self._ensure_segmentation_model():
            return
        if not self.sam_manager.ensure_text_search_available(parent_window=self):
            return

        progress = QProgressDialog(f'Looking for "{text}"...', None, 0, 0, self)
        progress.setWindowTitle("Please Wait")
        progress.setModal(True)
        progress.show()
        QApplication.processEvents()
        try:
            detections = self.sam_manager.find_by_text(frame, image, text, unused_object_id=free_ids[0])
        except Exception as e:
            print(f"Text search error: {e}")
            show_message_dialog(self, title="Search Failed", message=f"The search could not be completed:\n\n{e}", type="error")
            return
        finally:
            progress.close()
            core.DeviceManager.clear_cache()

        if not detections:
            show_message_dialog(self, title="Nothing Found", message=f'No "{text}" was found in this frame.', type="info")
            return

        dialog = TextSearchDialog(self, text, image, detections, max_objects=len(free_ids))
        if dialog.exec() != QDialog.Accepted:
            return
        chosen = [detections[i] for i in dialog.selected_indices()]
        for object_id, detection in zip(free_ids, chosen):
            x, y = detection["point"]
            self._add_point_and_segment(frame, object_id, True, x, y, "text search", box=detection["box"])

    @contextmanager
    def _tracking_errors(self):
        """Tell the user why tracking stopped (out of memory, full disk or another error)"""
        try:
            yield
            return
        except OSError as e:
            traceback.print_exc()
            self.sam_manager.propagated = False
            report_io_error(e, self)
        except Exception as e:
            traceback.print_exc()
            self.sam_manager.propagated = False
            self._report_processing_error(e)
        core.DeviceManager.clear_cache()

    def track_objects(self):
        """Run object tracking using current points"""
        self.settings_mgr.save_session_settings()
        count = len(self.point_manager.points)
        if count > 0 and self._ensure_segmentation_model():
            self._invalidate_deduplication()  # tracking rewrites the masks
            with self._tracking_errors():
                self.sam_manager.replay_points(self.point_manager.get_all_points())
                if self.sam_manager.track_objects(parent_window=self) == 0: # if cancelled
                    self.sam_manager.replay_points(self.point_manager.get_all_points())
            self.update_tracking_status()
            self._update_current_frame_display()
            self.settings_mgr.save_session_settings()
        else:
            # If no points, just update display
            print("Points must be added before tracking" if count == 0 else "Tracking needs a segmentation model")
            self._update_current_frame_display()
    
    def track_forward(self):
        """Track objects forward from the current frame to the out point (or end of video)"""
        self.settings_mgr.save_session_settings()
        count = len(self.point_manager.points)
        if count > 0 and self._ensure_segmentation_model():
            self._invalidate_deduplication()  # tracking rewrites the masks
            with self._tracking_errors():
                self.sam_manager.replay_points(self.point_manager.get_all_points())
                current_frame = self.frame_slider.value()
                if self.sam_manager.track_forward(parent_window=self, current_frame=current_frame) == 0: # if cancelled
                    self.sam_manager.replay_points(self.point_manager.get_all_points())
            self.update_tracking_status()
            self._update_current_frame_display()
            self.settings_mgr.save_session_settings()
        else:
            print("Points must be added before tracking" if count == 0 else "Tracking needs a segmentation model")
            self._update_current_frame_display()

    def track_backward(self):
        """Track objects backward from the current frame to the in point (or start of video)"""
        self.settings_mgr.save_session_settings()
        count = len(self.point_manager.points)
        if count > 0 and self._ensure_segmentation_model():
            self._invalidate_deduplication()  # tracking rewrites the masks
            with self._tracking_errors():
                self.sam_manager.replay_points(self.point_manager.get_all_points())
                current_frame = self.frame_slider.value()
                if self.sam_manager.track_backward(parent_window=self, current_frame=current_frame) == 0: # if cancelled
                    self.sam_manager.replay_points(self.point_manager.get_all_points())
            self.update_tracking_status()
            self._update_current_frame_display()
            self.settings_mgr.save_session_settings()
        else:
            print("Points must be added before tracking" if count == 0 else "Tracking needs a segmentation model")
            self._update_current_frame_display()

    def track_one_frame_forward(self):
        """Track objects one frame forward from the current frame"""
        count = len(self.point_manager.points)
        if count > 0 and self._ensure_segmentation_model():
            self._invalidate_deduplication()  # tracking rewrites the masks
            current_frame = new_frame = self.frame_slider.value()
            with self._tracking_errors():
                self.sam_manager.replay_points_if_needed(self.point_manager.get_all_points())
                new_frame = self.sam_manager.track_one_frame_forward(parent_window=self, current_frame=current_frame)
            self.update_tracking_status()
            if new_frame != current_frame:
                self.frame_slider.setValue(new_frame)  # also refreshes the display
            else:
                self._update_current_frame_display()
        else:
            print("Points must be added before tracking" if count == 0 else "Tracking needs a segmentation model")
            self._update_current_frame_display()

    def track_one_frame_backward(self):
        """Track objects one frame backward from the current frame"""
        count = len(self.point_manager.points)
        if count > 0 and self._ensure_segmentation_model():
            self._invalidate_deduplication()  # tracking rewrites the masks
            current_frame = new_frame = self.frame_slider.value()
            with self._tracking_errors():
                self.sam_manager.replay_points_if_needed(self.point_manager.get_all_points())
                new_frame = self.sam_manager.track_one_frame_backward(parent_window=self, current_frame=current_frame)
            self.update_tracking_status()
            if new_frame != current_frame:
                self.frame_slider.setValue(new_frame)  # also refreshes the display
            else:
                self._update_current_frame_display()
        else:
            print("Points must be added before tracking" if count == 0 else "Tracking needs a segmentation model")
            self._update_current_frame_display()

    def clear_tracking_data(self):
        """Clear tracking data"""
        self.sam_manager.clear_tracking()  # This already handles the clearing both propagated and deduplicated
        self.matany_manager.propagated = False # Clear matting flag
        self._invalidate_deduplication() # Clear deduplication flag and its backup
        self.update_tracking_status()
        self.update_matting_status()
        self.update_removal_status()
        # Replay points to rebuild masks if there are any points
        if self.point_manager.points:
            self.sam_manager.replay_points(self.point_manager.get_all_points())
        else:
            # If no points, just update display
            self._update_current_frame_display()
    
    def clear_matting(self):
        """Clear matting data"""
        self.matany_manager.clear_matting()
        self.matany_manager.propagated = False
        self.update_matting_status()
        self._update_current_frame_display()

    def clear_object_removal(self):
        """Clear object removal data"""
        self.removal_manager.clear_removal()
        self.removal_manager.propagated = False
        self.update_removal_status()
        self._update_current_frame_display()

    def deduplicate_similar_masks(self):
        """Toggle: deduplicate similar masks, or undo it if already deduplicated"""
        if self.sam_manager.deduplicated:
            sammie.undo_deduplicate_masks()  # restore the originals from the backup
            self._invalidate_deduplication()  # flag off, backup deleted, button reset
        else:
            self._invalidate_deduplication()  # make sure no stale backup exists
            if sammie.deduplicate_masks(parent_window=self):
                self.sam_manager.deduplicated = True
                self.update_deduplicate_status()

        self._update_current_frame_display()
        self.settings_mgr.save_session_settings()

    def _report_processing_error(self, error):
        """Tell the user why matting / object removal stopped (out of memory or another error)."""
        print(f"An error occurred: {error}")
        if "out of memory" in str(error).lower():
            message = "An out of memory error occurred. Please try again with lower settings."
        else:
            message = f"Processing stopped because of an error:\n\n{error}"
        show_message_dialog(self, title="Error", message=message, type="warning")

    def run_matting(self):
        """Run matting process"""
        self.settings_mgr.save_session_settings()
        count = len(self.point_manager.points)
        matting_model = self.settings_mgr.get_session_setting("matany_model", "MatAnyone2")
        combined=self.settings_mgr.get_session_setting("matany_combined", False)

        # Don't allow VideoMama on CPU
        if core.DeviceManager.get_device().type == 'cpu' and matting_model == 'VideoMaMa':
            show_message_dialog(self, title="Error" , message="VideoMaMa is not supported on CPU. Please use MatAnyone instead.", type="warning")
            return

        if count > 0 and not self.matany_manager.confirm_replacing_mattes(self.point_manager.points, combined, self):
            print("Matting cancelled")
            return

        # Save current matting settings as the new defaults
        self.settings_mgr.set_app_setting("default_matany_model", matting_model)
        self.settings_mgr.set_app_setting("default_matany_combined", combined)
        self.settings_mgr.set_app_setting("default_matany_res", self.settings_mgr.get_session_setting("matany_res", 1080))
        self.settings_mgr.set_app_setting("default_matany_overlap", self.settings_mgr.get_session_setting("matany_overlap", 2))
        self.settings_mgr.set_app_setting("default_matany_chunk", self.settings_mgr.get_session_setting("matany_chunk", 16))

        if count > 0:  
            #load models
            print(f"Loading {matting_model} model...")
            progress = QProgressDialog("Loading...", None, 0, 0, self)
            progress.setWindowTitle("Please Wait")
            progress.setModal(True)
            progress.show()
            QApplication.processEvents()
            self.sam_manager.offload_model_to_cpu()
            QApplication.processEvents()
            try:
                if self.matany_manager.BACKEND != matting_model: # if the existing matting manager backend is wrong, create a new one
                    self.matany_manager = matting.create_matting_manager()
                if not self.matany_manager.load_matting_model(parent_window=self): # load matting model
                    print(f"Failed to load { matting_model} model")
                    show_message_dialog(self, title="Error", message=f"The {matting_model} model could not be loaded. See the console for details.", type="warning")
                    return
                QApplication.processEvents()
                progress.close()
                self.matany_manager.run_matting(self.point_manager.points, parent_window=self, combined=combined)
            except OSError as e:
                report_io_error(e, self)
            except Exception as e:
                self._report_processing_error(e)
            finally:
                progress.close()  # still open if loading the model failed
                self.update_matting_status()
                self._update_current_frame_display()
                progress = QProgressDialog("Loading...", None, 0, 0, self)
                progress.setWindowTitle("Please Wait")
                progress.setModal(True)
                progress.show()
                QApplication.processEvents()
                self.settings_mgr.save_session_settings()
                self.matany_manager.unload_matting_model()
                QApplication.processEvents()
                self.sam_manager.load_model_to_device()
                progress.close()
        else:
            print("Points must be added on the Segmentation tab before matting")

    def run_object_removal(self):
        """Run object removal process"""
        if not self.point_manager.points:
            print("Points must be added on the Segmentation tab before object removal")
            show_message_dialog(self, title="Object Removal",
                                message="Add points on the Segmentation tab to select the objects to remove first.",
                                type="info")
            return

        # Don't allow minimax-remover on CPU
        if core.DeviceManager.get_device().type == 'cpu' and self.removal_tab.method_combo.currentText() == 'MiniMax-Remover':
            show_message_dialog(self, title="Error" , message="MiniMax-Remover is not supported on CPU. Please use ProPainterX instead.", type="warning")
            return
        self.settings_mgr.save_session_settings()

        # Save current object removal settings as the new defaults
        self.settings_mgr.set_app_setting("default_removal_method", self.removal_tab.method_combo.currentText())
        self.settings_mgr.set_app_setting("default_removal_crop", self.settings_mgr.get_session_setting("removal_crop", True))
        self.settings_mgr.set_app_setting("default_propainterx_resolution", self.settings_mgr.get_session_setting("propainterx_resolution", 480))
        self.settings_mgr.set_app_setting("default_minimax_resolution", self.settings_mgr.get_session_setting("minimax_resolution", 480))
        self.settings_mgr.set_app_setting("default_minimax_vae_tiling", self.settings_mgr.get_session_setting("minimax_vae_tiling", False))
        self.settings_mgr.set_app_setting("default_minimax_steps", self.settings_mgr.get_session_setting("minimax_steps", 6))
        self.settings_mgr.set_app_setting("default_minimax_chunk", self.settings_mgr.get_session_setting("minimax_chunk", 81))
        self.settings_mgr.set_app_setting("default_minimax_overlap", self.settings_mgr.get_session_setting("minimax_overlap", 9))
        
        if self.removal_tab.method_combo.currentText() == 'MiniMax-Remover':
            try:
                # offload sam model
                self.sam_manager.offload_model_to_cpu()
                QApplication.processEvents()
                self.removal_manager.run_object_removal_minimax(self.point_manager.points, parent_window=self)
            except OSError as e:
                report_io_error(e, self)
            except Exception as e:
                self._report_processing_error(e)
            finally:
                progress = QProgressDialog("Loading...", None, 0, 0, self)
                progress.setWindowTitle("Please Wait")
                progress.setModal(True)
                progress.show()
                QApplication.processEvents()
                self.removal_manager.unload_minimax_model()
                QApplication.processEvents()
                self.sam_manager.load_model_to_device()
                progress.close()
        else:  # ProPainterX
            try:
                # offload sam model
                self.sam_manager.offload_model_to_cpu()
                QApplication.processEvents()
                self.removal_manager.run_object_removal_propainterx(self.point_manager.points, parent_window=self)
            except OSError as e:
                report_io_error(e, self)
            except Exception as e:
                self._report_processing_error(e)
            finally:
                progress = QProgressDialog("Loading...", None, 0, 0, self)
                progress.setWindowTitle("Please Wait")
                progress.setModal(True)
                progress.show()
                QApplication.processEvents()
                self.removal_manager.unload_propainterx_model()
                QApplication.processEvents()
                self.sam_manager.load_model_to_device()
                progress.close()

        self.update_removal_status()
        self._update_current_frame_display()
        self.settings_mgr.save_session_settings()
        

    def update_tracking_status(self):
        """Update the tracking status display"""
        # Update the button status
        if hasattr(self, 'segmentation_tab'):
            self.segmentation_tab.update_tracking_status_helper(self.sam_manager.propagated)
            # Clear deduplication, matting, and dedupe status when tracking is cleared
            if not self.sam_manager.propagated:
                self._invalidate_deduplication()
                self.matany_manager.propagated = False
                self.removal_manager.propagated = False
            self.update_deduplicate_status()

    def _invalidate_deduplication(self):
        """The original masks are changing (or gone): the deduplicated flag and its
        backup are no longer valid. Clear both so a stale backup can never be restored."""
        self.sam_manager.deduplicated = False
        sammie.remove_backup_mattes()
        if hasattr(self, 'segmentation_tab'):
            self.update_deduplicate_status()

    def update_deduplicate_status(self):
        """Update the Deduplicate button text based on deduplication status"""
        self.segmentation_tab.update_deduplicate_status_helper(self.sam_manager.deduplicated)

    def update_matting_status(self):
        """Update the matting status display"""
        if hasattr(self, 'matting_tab'):
            self.matting_tab.update_matting_status(self.matany_manager.propagated)

    def update_removal_status(self):
        """Update the removal status display"""
        if hasattr(self, 'removal_tab'):
            self.removal_tab.update_removal_status(self.removal_manager.propagated)
            if self.show_removal_mask_checkbox is not None:
                self.show_removal_mask_checkbox.setChecked(not self.removal_manager.propagated)

    # ==================== PLAYBACK CONTROLS ====================
    
    def toggle_play_pause(self):
        """Toggle between play and pause states"""
        if not self.is_playing:
            # If we are on the last frame, go to the beginning
            if self.frame_slider.value() == self.frame_slider.maximum():
                self.frame_slider.setValue(0)
            # Start playback
            self.is_playing = True
            self.play_pause_btn.setIcon(self.icon_pause)
            # Adjust interval to your desired FPS (e.g. ~33 ms for 30fps, 40 ms for 25fps)
            self.play_timer.start(40)

        else:
            # Pause playback
            self.is_playing = False
            self.play_pause_btn.setIcon(self.icon_play)
            self.play_timer.stop()
    
    def play_next_frame(self):
        """Advance to the next frame during playback"""
        current_value = self.frame_slider.value()
        if current_value < self.frame_slider.maximum():
            self.frame_slider.setValue(current_value + 1)
        else:
            # Stop at the end
            self.toggle_play_pause()
        
    def prev_frame(self):
        """Go to previous frame"""
        current_value = self.frame_slider.value()
        if current_value > 0:
            self.frame_slider.setValue(current_value - 1)
    
    def next_frame(self):
        """Go to next frame"""
        current_value = self.frame_slider.value()
        if current_value < self.frame_slider.maximum():
            self.frame_slider.setValue(current_value + 1)
    
    def prev_keyframe(self):
        """Go to previous frame that contains points"""
        current_frame = self.frame_slider.value()
        in_point = self.frame_slider.get_in_point()
        out_point = self.frame_slider.get_out_point()
        
        # Get all frames that have points, sorted in descending order
        frames_with_points = set(point['frame'] for point in self.point_manager.points)
        
        # Add in/out points if present
        if in_point is not None:
            frames_with_points.add(in_point)
        if out_point is not None:
            frames_with_points.add(out_point)
        
        # Sort frames
        frames_with_points = sorted(frames_with_points, reverse=True)

        # Find the previous frame with points
        prev_frame = None
        for frame in frames_with_points:
            if frame < current_frame:
                prev_frame = frame
                break
        
        if prev_frame is not None:
            self.frame_slider.setValue(prev_frame)
            # print(f"Previous point frame: {prev_frame}")
        else:
            self.goto_first_frame()
    
    def next_keyframe(self):
        """Go to next frame that contains points"""
        current_frame = self.frame_slider.value()
        in_point = self.frame_slider.get_in_point()
        out_point = self.frame_slider.get_out_point()

        # Get all frames that have points, sorted in ascending order
        frames_with_points = set(point['frame'] for point in self.point_manager.points)
        
        # Add in/out points if present
        if in_point is not None:
            frames_with_points.add(in_point)
        if out_point is not None:
            frames_with_points.add(out_point)
        
        # Sort frames
        frames_with_points = sorted(frames_with_points)

        # Find the next frame with points
        next_frame = None
        for frame in frames_with_points:
            if frame > current_frame:
                next_frame = frame
                break
        
        if next_frame is not None:
            self.frame_slider.setValue(next_frame)
            #print(f"Next point frame: {next_frame}")
        else:
            self.goto_last_frame()

    
    def set_in_marker(self):
        """Set the in marker to the current frame"""
        out_point = self.frame_slider.get_out_point()
        if out_point is None or out_point < self.frame_slider.value():
            self.frame_slider.set_out_point(self.frame_slider.maximum())
            self.settings_mgr.set_session_setting("out_point", self.frame_slider.maximum())
        self.frame_slider.set_in_point(self.frame_slider.value())
        self.settings_mgr.set_session_setting("in_point", self.frame_slider.value())
        self.settings_mgr.save_session_settings()
    
    def set_out_marker(self):
        """Set the out marker to the current frame"""
        in_point = self.frame_slider.get_in_point()
        if in_point is None or in_point > self.frame_slider.value():
            self.frame_slider.set_in_point(0)
            self.settings_mgr.set_session_setting("in_point", 0)
        self.frame_slider.set_out_point(self.frame_slider.value())
        self.settings_mgr.set_session_setting("out_point", self.frame_slider.value())
        self.settings_mgr.save_session_settings()

    def clear_markers(self):
        """Clear the in and out markers"""
        self.frame_slider.clear_in_out_points()
        self.settings_mgr.set_session_setting("in_point", None)
        self.settings_mgr.set_session_setting("out_point", None)
        self.settings_mgr.save_session_settings()

    def goto_first_frame(self):
        """Go to the first frame"""
        self.frame_slider.setValue(0)
    
    def goto_last_frame(self):
        """Go to the last frame"""
        self.frame_slider.setValue(self.frame_slider.maximum())

    # ==================== VIEW CONTROLS ====================
    
    def set_view_mode(self, mode):
        """Set the view mode, used for hotkeys"""
        index = self.view_combo.findText(mode)
        if index >= 0:
            self.view_combo.setCurrentIndex(index)
            print(f"Switched to {mode}")

    def _update_point_editing_state(self):
        """Enable/disable point editing based on current view"""
        is_edit_view = self.view_combo.currentText() == "Segmentation-Edit"
        
        # Enable/disable point clicks in image viewer (but keep zoom/pan)
        self.viewer.point_editing_enabled = is_edit_view
    
    def set_object_id(self, object_id):
        """Set the selected object ID in the segmentation tab"""
        if hasattr(self.sidebar, 'segmentation_tab'):
            # Clamp to valid range
            max_id = self.sidebar.segmentation_tab.object_spinbox.maximum()
            object_id = min(object_id, max_id)
            self.sidebar.segmentation_tab.object_spinbox.setValue(object_id)
            print(f"Selected object {object_id}")
    
    def get_view_options(self):
        """Get current view options from settings"""
        view_options = self.settings_mgr.get_view_options()
        # Add the currently highlighted point (transient UI state, not saved)
        view_options['highlighted_point'] = getattr(self, 'highlighted_point', None)
        return view_options
    
    def reset_interface(self):
        """Reset the interface to default panel sizes"""
        # Use the original default values from ApplicationSettings dataclass
        defaults = ApplicationSettings()
        
        self.main_splitter.setSizes(defaults.main_splitter_sizes)
        self.vertical_splitter.setSizes(defaults.vertical_splitter_sizes)
        self.bottom_splitter.setSizes(defaults.bottom_splitter_sizes)
        print("Interface reset to default layout")
    
    def fit_to_screen(self):
        """Fit image to screen"""
        if self.viewer:
            self.viewer.zoom_to_fit()
    
    def zoom_100(self):
        """Set zoom to 100%"""
        if self.viewer:
            self.viewer.zoom_to_100()
    
    def zoom_200(self):
        """Set zoom to 200%"""
        if self.viewer:
            self.viewer.set_zoom(2.0)
    
    def zoom_400(self):
        """Set zoom to 400%"""
        if self.viewer:
            self.viewer.set_zoom(4.0)
    
    def zoom_in(self):
        """Zoom in by 1.5x"""
        if self.viewer:
            current_scale = self.viewer.current_scale
            self.viewer.set_zoom(current_scale * 1.5)
    
    def zoom_out(self):
        """Zoom out by 1/1.5x"""
        if self.viewer:
            current_scale = self.viewer.current_scale
            self.viewer.set_zoom(current_scale / 1.5)

    # ==================== KEYBOARD SHORTCUTS ====================

    def _setup_hotkeys(self):
        """Setup keyboard shortcuts for common actions"""
        # DONT create shortcuts for items that don't appear in the menu
        
        # File operations
        self._create_shortcut("Ctrl+O", self.open_file, "Load Video", create_shortcut=False)
        self._create_shortcut("Ctrl+L", self.load_points, "Load Points", create_shortcut=False)
        self._create_shortcut("Ctrl+Shift+L", self.load_project, "Load Project", create_shortcut=False)
        self._create_shortcut("Ctrl+S", self.save_points, "Save Points", create_shortcut=False)
        self._create_shortcut("Ctrl+Shift+S", self.save_project, "Save Project", create_shortcut=False)
        self._create_shortcut("Ctrl+E", self.export_video, "Export Video", create_shortcut=False)
        self._create_shortcut("Ctrl+Shift+E", self.export_image, "Export Image", create_shortcut=False)
        
        # View/Zoom controls
        self._create_shortcut("Backspace", self.zoom_100, "100% Zoom", create_shortcut=False)
        self._create_shortcut("Ctrl+Backspace", self.fit_to_screen, "Fit to Screen", create_shortcut=False)
        self._create_shortcut("=", self.zoom_in, "Zoom In")
        self._create_shortcut("-", self.zoom_out, "Zoom Out")
        self._create_shortcut("Ctrl+Shift+R", self.reset_interface, "Reset Interface", create_shortcut=False)
        
        # Frame navigation
        self._create_shortcut(",", self.prev_frame, "Previous Frame")
        self._create_shortcut(".", self.next_frame, "Next Frame")
        self._create_shortcut("PgUp", self.prev_keyframe, "Previous Keyframe")
        self._create_shortcut("PgDown", self.next_keyframe, "Next Keyframe")
        self._create_shortcut("Home", self.goto_first_frame, "Go to First Frame")
        self._create_shortcut("End", self.goto_last_frame, "Go to Last Frame")
        self._create_shortcut("Space", self.toggle_play_pause, "Play/Pause")
        self._create_shortcut("[", self.set_in_marker, "Set In Marker")
        self._create_shortcut("]", self.set_out_marker, "Set Out Marker")
        self._create_shortcut("Ctrl+Shift+X", self.clear_markers, "Clear In/Out Markers")
        
        # Point operations
        self._create_shortcut("Ctrl+Z", self.undo_last_point, "Remove Last Point")
        self._create_shortcut("Delete", self.delete_selected_point, "Delete Selected Point")
        self._create_shortcut("Ctrl+Delete", self.clear_frame_points, "Clear Frame Points")
        self._create_shortcut("Shift+Delete", self.clear_object_points, "Clear Object Points")
        self._create_shortcut("Ctrl+Shift+Delete", self.clear_all_points, "Clear All Points")
        
        # Processing operations
        self._create_shortcut("Ctrl+T", self.track_objects, "Track Objects")
        self._create_shortcut("Ctrl+M", self.run_matting, "Run Matting")
        self._create_shortcut("Ctrl+D", self.deduplicate_similar_masks, "Deduplicate Masks")
        self._create_shortcut("Ctrl+R", self.clear_tracking_data, "Clear Tracking Data")

        # Object selection (number keys 0-9 for quick object switching)
        for i in range(10):
            self._create_shortcut(str(i), lambda obj_id=i: self.set_object_id(obj_id), f"Select Object {i}")
        
        # View mode switching
        self._create_shortcut("F2", lambda: self.set_view_mode("Segmentation-Edit"), "Segmentation Edit View")
        self._create_shortcut("F3", lambda: self.set_view_mode("Segmentation-Matte"), "Segmentation Matte View")
        self._create_shortcut("F4", lambda: self.set_view_mode("Segmentation-BGcolor"), "Segmentation BGcolor View")
        self._create_shortcut("F5", lambda: self.set_view_mode("Matting-Matte"), "Matting Matte View")
        self._create_shortcut("F6", lambda: self.set_view_mode("Matting-BGcolor"), "Matting BGcolor View")
        self._create_shortcut("F7", lambda: self.set_view_mode("ObjectRemoval"), "Object Removal Edit View")
        
        # Help
        self._create_shortcut("F1", self.show_help, "Show Help", create_shortcut=False)
        self._create_shortcut("Ctrl+F1", self.show_hotkeys_help, "Show Keyboard Shortcuts", create_shortcut=False)

    def _create_shortcut(self, key, action, description, create_shortcut=True):
        """Helper method to create keyboard shortcuts"""
        if create_shortcut:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
        
        # Always add to the list for help display
        if not hasattr(self, "_shortcuts_list"):
            self._shortcuts_list = []
        self._shortcuts_list.append((key, description))

    def show_hotkeys_help(self):
        if hasattr(self, "_shortcuts_list"):
            dlg = HotkeysHelpDialog(self._shortcuts_list, self)
            dlg.exec()

    # ==================== FILE OPERATIONS ====================
    
    def open_file(self):
        """Open an image file"""
        patterns = "*.mp4 *.m4v *.mkv *.mov *.avi *.webm *.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.webp *.exr"
        if sys.platform not in ("win32", "darwin"):
            patterns += " " + patterns.upper()  # filters are case-sensitive on Linux
        file_name, _ = QFileDialog.getOpenFileName(self, "Open File", "", f"Videos and Images ({patterns})")
        
        if file_name:
            if not self.load_file(file_name):
                print("Failed to load file or loading was cancelled.")

    def handle_dropped_file(self, file_path):
        """Handle file dropped onto the viewer"""
        if not file_path or not os.path.exists(file_path):
            print(f"Invalid file path: {file_path}")
            return
        
        # Check if file type is supported
        supported_extensions = [
            '.mp4', '.m4v', '.mkv', '.mov', '.avi', '.webm',
            '.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.gif', '.webp', '.exr'
        ]
        
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext not in supported_extensions:
            print(f"Unsupported file type: {file_ext}")
            file_error_text = f"File type '{file_ext}' is not supported.\n\n Supported formats: {', '.join(supported_extensions)}"
            show_message_dialog(self, title="Unsupported File", message=file_error_text, type="warning")
            return

        # Warn the user if there are existing points or masks that will be discarded
        if len(self.point_manager.points) > 0 or self.sam_manager.propagated or self.matany_manager.propagated:
            reply = QMessageBox.question(
                self,
                "Load New File",
                "Loading a new file will discard your current points and masks.\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self.load_file(file_path)
        
    def _start_new_session(self, file_path):
        """Clear everything that belongs to the current session. Called by the loaders
        once the new footage is ready, just before it replaces the current session."""
        self.sam_manager.close_frame_loader()

        # Clear all points and propagation data
        self.point_manager.clear_all()
        self.sam_manager.propagated = False
        self._invalidate_deduplication()
        self.matany_manager.propagated = False
        self.removal_manager.propagated = False

        # Create new session
        self.settings_mgr.create_new_session(file_path)
        
        # Reset UI
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._reset_show_all_points_button_state()
        self.viewer.clear_image()
        self.sidebar.load_values_from_settings()
        self.sidebar.tab_widget.setCurrentIndex(0)
        self.clear_markers()
        self._update_dynamic_widgets()

    def load_file(self, file_path):
        """Load a file (consolidated method for both menu and command line usage).
        If it can't be loaded or the user cancels, the current session is kept."""
        file_ext = os.path.splitext(file_path)[1].lower()
        before_replace = lambda: self._start_new_session(file_path)

        try:
            if file_ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.gif', '.webp', '.exr']:
                framecount = sammie.load_image_sequence(file_path, parent_window=self, before_replace=before_replace)
            else:
                framecount = sammie.load_video(file_path, parent_window=self, before_replace=before_replace)
                
            if framecount and framecount > 0:
                # Save video info to session
                video_info = core.VideoInfo
                video_path_for_session = self.settings_mgr.get_session_setting("video_file_path", file_path) or file_path
                self.settings_mgr.update_video_info(
                    video_info.width, video_info.height, video_info.fps, video_info.total_frames, 
                    video_info.color_space, video_path_for_session
                )
                
                # If png or jpg was loaded, set the frame format to override the app setting
                if file_ext in ['.png', '.jpg', '.jpeg']:
                    frame_format = file_ext.lstrip('.')
                    if frame_format == 'jpeg':
                        frame_format = 'jpg'  # Normalize jpeg to jpg
                    self.settings_mgr.set_session_setting("frame_format", frame_format)
                    
                self.settings_mgr.save_session_settings()
                
                print(f"Loaded {framecount} frames")
                
                # Initialize the predictor
                self.sam_manager.initialize_predictor()

                # Enable load model button
                self.sidebar.segmentation_tab.sam_model_btn.setEnabled(True)
                
                # Update frame slider range
                self.frame_slider.setRange(0, framecount-1)
                
                # Load and display the first frame - reset zoom for new video
                current_frame = 0
                view_options = self.get_view_options()
                updated_image = sammie.update_image(current_frame, view_options, self.point_manager.points)
                if updated_image:
                    self.viewer.load_image_reset_zoom(updated_image)  # Reset zoom for new content
                    self.fit_to_screen()
                self.frame_slider.setValue(0)
                return True
            else:
                print(f"Failed to load file: {file_path}")
                return False
                
        except OSError as e:
            report_io_error(e, self)
        except Exception as e:
            print(f"Error loading file {file_path}: {e}")
            show_message_dialog(self, title="Could Not Load File",
                                message=f"{os.path.basename(file_path)} could not be loaded:\n\n{e}",
                                type="critical")
            return False

    def resume_prev_session(self):
        """Resume previous session"""
        # Session settings loaded earlier in __init__, just check if session exists
        session_loaded = self.settings_mgr.session_exists() 
        framecount = sammie.resume_session()
        if framecount is not None and framecount > 0:
            print(f"Loaded {framecount} frames")
            # initialize the predictor
            self.sam_manager.initialize_predictor()
            # Enable load model button
            self.sidebar.segmentation_tab.sam_model_btn.setEnabled(True)
            # Update frame slider range
            self.frame_slider.setRange(0, framecount-1)
            # Points of the session. Always set them, so none are left over from the
            # previous session when a project without points is loaded.
            self.point_manager.points = (self.settings_mgr.load_points() if session_loaded else None) or []
            self._refresh_table()
            if session_loaded:
                # Load UI state from session
                self._load_session_ui_state()

                # Load markers
                in_point = self.settings_mgr.get_session_setting("in_point")
                out_point = self.settings_mgr.get_session_setting("out_point")
                self.frame_slider.set_in_point(in_point)
                self.frame_slider.set_out_point(out_point)

            # Load and display the first frame - reset zoom for resumed session
            current_frame = 0
            view_options = self.get_view_options()
            updated_image = sammie.update_image(current_frame, view_options, self.point_manager.points)
            if updated_image:
                self.viewer.load_image_reset_zoom(updated_image)  # Reset zoom for resumed session
            self.frame_slider.setValue(0)
    
    def save_points(self):
        """Save points to file"""
        self.settings_mgr.save_session_settings()

        save_dialog = QFileDialog(self, "Save Points", "")
        save_dialog.setAcceptMode(QFileDialog.AcceptSave)
        save_dialog.setNameFilter("JSON Files (*.json)")
        save_dialog.setDefaultSuffix("json")

        # Wait for the user to execute the save before continuing.
        if save_dialog.exec_() == QDialog.Accepted:
            file_name = save_dialog.selectedFiles()[0]
            if file_name:
                points = self.point_manager.get_all_points()
                with open(file_name, 'w') as f:
                    json.dump(points, f, indent=2)
                print(f"Saved {len(points)} points to {file_name}")

    def load_points(self):
        """Load points from file"""
        file_name, _ = QFileDialog.getOpenFileName(self, "Load Points", "", "JSON Files (*.json)")
        if file_name:
            try:
                with open(file_name, 'r') as f:
                    points = [
                        {'frame': int(p['frame']), 'object_id': int(p['object_id']), 'positive': bool(p['positive']),
                         'x': int(p['x']), 'y': int(p['y']),
                         **({'box': [float(value) for value in p['box']]} if p.get('box') else {})}
                        for p in json.load(f)
                    ]
                if any(len(p.get('box', range(4))) != 4 for p in points):
                    raise ValueError("a box needs 4 numbers")
            except (OSError, ValueError, TypeError, KeyError) as e:
                print(f"Error loading points: {e!r}")
                show_message_dialog(self, title="Could Not Load Points", type="warning",
                                    message=f"{os.path.basename(file_name)} is not a valid points file.")
                return

            self.point_manager.points = points
            self.settings_mgr.save_points(points)
            self.point_manager._notify('load_all')
            print(f"Loaded {len(points)} points from {file_name}")
            self.clear_tracking_data() #clear tracking and replay points

    def save_project(self):
        """Save project to file"""
        self._save_current_ui_state()  # includes the tracking / matting / removal status
        self.settings_mgr.save_session_settings()

        save_dialog = QFileDialog(self, "Save Project", "")
        save_dialog.setAcceptMode(QFileDialog.AcceptSave)
        save_dialog.setNameFilter("Sammie Files (*.sammie)")
        save_dialog.setDefaultSuffix("sammie")

        # Wait for the user to execute the save before continuing.
        if save_dialog.exec_() == QDialog.Accepted:
            file_name = save_dialog.selectedFiles()[0]
            if file_name:
                try:
                    success = sammie.save_project(file_name, parent_window=self)
                except OSError as e:
                    report_io_error(e, self)
                    success = False
                if success:
                    print(f"Saved project to {file_name}")
                else:
                    print("Failed to save project")
    
    def load_project(self):
        """Load project from file"""
        file_name, _ = QFileDialog.getOpenFileName(self, "Load Project", "", "Sammie Files (*.sammie)")
        if file_name:
            try:
                success = sammie.load_project(file_name, parent_window=self,
                                              before_replace=self.sam_manager.close_frame_loader)
            except Exception as e:
                print(f"Error loading project {file_name}: {e}")
                show_message_dialog(self, title="Could Not Load Project",
                                    message=f"{os.path.basename(file_name)} could not be loaded:\n\n{e}",
                                    type="critical")
                success = False
            if success: 
                print(f"Loaded project from {file_name}")
                self.settings_mgr.load_session_settings()
                self.resume_prev_session()
                return
            else:
                print("Failed to load project")
                return

    def export_video(self):
        """Open export dialog"""
        self.settings_mgr.save_session_settings()
        self.settings_mgr.save_points(self.point_manager.get_all_points())
        if core.VideoInfo.total_frames == 0:
            show_message_dialog(self, title="Export Error", message="No video data available. Please load a video first.", type="warning")
            return
        
        dialog = ExportDialog(self)
        dialog.exec()
    
    def export_image(self):
        """Open export image dialog"""
        self.settings_mgr.save_session_settings()
        self.settings_mgr.save_points(self.point_manager.get_all_points())
        if core.VideoInfo.total_frames == 0:
            show_message_dialog(self, title="Export Error", message="No video data available. Please load a video first.", type="warning")
            return
        frame = self.frame_slider.value()
        dialog = ImageExportDialog(self, frame)
        dialog.exec()

    # ==================== SETTINGS AND STATE ====================

    def _load_session_ui_state(self, reset_view=True):
        """Load UI state from session settings"""
        settings_mgr = self.settings_mgr
        
        # Load view mode
        if reset_view:
            # Always reset the view to "Segmentation-Edit"
            self.view_combo.setCurrentIndex(0)
            self.settings_mgr.set_session_setting("current_view_mode", self.view_combo.currentText())

        # Load sidebar values
        self.sidebar.load_values_from_settings()
        
        # Update checkboxes
        self._update_dynamic_widgets()
        
        # Load tracking state
        self.sam_manager.propagated = settings_mgr.get_session_setting("is_propagated", False)
        self.sam_manager.deduplicated = settings_mgr.get_session_setting("is_deduplicated", False)
        self.matany_manager.propagated = settings_mgr.get_session_setting("is_matted", False)
        self.removal_manager.propagated = settings_mgr.get_session_setting("is_removed", False)
        # Not update_tracking_status(): it deletes the deduplication backup and clears the
        # matting status when tracking is incomplete, but here they were just restored
        self.segmentation_tab.update_tracking_status_helper(self.sam_manager.propagated)
        self.update_deduplicate_status()
        self.update_matting_status()
        self.update_removal_status()
        # Update display
        self._update_current_frame_display()

    def _save_window_and_splitter_settings(self):
        """Save current window size, state, and all splitter sizes to application settings"""
        # Save window size (only if not maximized, to preserve restored size)
        if not self.isMaximized():
            size = self.size()
            self.settings_mgr.set_app_setting("window_width", size.width())
            self.settings_mgr.set_app_setting("window_height", size.height())
        
        # Save maximized state
        self.settings_mgr.set_app_setting("window_maximized", self.isMaximized())
        
        # Save all splitter sizes
        self.settings_mgr.set_app_setting("main_splitter_sizes", self.main_splitter.sizes())
        self.settings_mgr.set_app_setting("vertical_splitter_sizes", self.vertical_splitter.sizes())
        self.settings_mgr.set_app_setting("bottom_splitter_sizes", self.bottom_splitter.sizes())
        
        # Save to disk
        self.settings_mgr.save_app_settings()

    def show_settings(self):
        """Show settings dialog"""
        self.settings_mgr.save_app_settings()
        self.settings_mgr.save_session_settings()
        # get model settings
        cpu = self.settings_mgr.get_app_setting("force_cpu", 0)
        segmentation = self.settings_mgr.get_app_setting("sam_model", "None")
        dialog = SettingsDialog(self.settings_mgr, self)
        if dialog.exec():
            print("Application settings saved.")

            # Prompt to restart if needed
            if cpu != self.settings_mgr.get_app_setting("force_cpu", 0):
                show_message_dialog(self, title="Restart Required", message="You must restart the application for device changes to take effect.", type="info")

    # ==================== UPDATE CHECKER ====================

    def check_for_updates_manually(self):
        """Help menu: check now and always report the result"""
        self.update_status_bar("Checking for updates...")
        self.update_checker.check_for_updates(__version__, silent=False)

    def _on_update_checked(self, info, silent):
        """Handle the result of an update check (runs on the main thread)"""
        if not silent:
            self.update_status_bar("Ready")

        if info.get("update_available"):
            self.update_info = info
            latest = info["latest_version"]
            ignored = silent and latest == self.settings_mgr.get_app_setting("ignored_update_version", "")
            if not ignored:
                print(f"A new version of Sammie-Roto is available ({latest}).")
                self.update_banner.show_update(latest)
            if not silent:
                self.show_update_dialog()
        elif info.get("error"):
            if silent:
                print(f"Update check failed: {info['error']}")
            else:
                QMessageBox.warning(self, "Update Check Failed", f"Could not check for updates:\n{info['error']}")
        elif not silent:
            QMessageBox.information(self, "No Updates Found", f"You are up to date.\n\nCurrent version: {__version__}")

    def ignore_update(self):
        """Banner button: stop showing the banner for this version (it returns for a newer one)"""
        if self.update_info:
            self.settings_mgr.set_app_setting("ignored_update_version", self.update_info["latest_version"])
            self.settings_mgr.save_app_settings()
            print(f"Ignoring update {self.update_info['latest_version']}. ")

    def show_update_dialog(self):
        """Show the release notes; if the user agrees, run the updater and exit"""
        if self.update_info and UpdateDialog(self, self.update_info).exec() == QDialog.Accepted:
            self.run_install_script()

    def run_install_script(self):
        """Launch the installer in "--update" mode in its own window, then close the application"""
        script_dir = Path(__file__).resolve().parent
        script = script_dir / ("install.bat" if sys.platform == "win32" else "install.sh")
        if not script.exists():
            QMessageBox.critical(self, "Update Error", f"Install script not found:\n{script}")
            return

        try:
            if sys.platform == "win32":
                subprocess.Popen(
                    ["cmd", "/c", "start", "", str(script), "--update"],
                    cwd=str(script_dir),
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                # Run through bash so it works even if the script lost its executable bit
                command = f"bash {shlex.quote(str(script))} --update"
                if sys.platform == "darwin":
                    self._launch_mac_terminal(command)
                elif not self._launch_linux_terminal(script, script_dir):
                    # No terminal we know how to drive. Stay open and let the user do it.
                    QApplication.clipboard().setText(command)
                    QMessageBox.information(
                        self,
                        "Manual Update Required",
                        "Sammie-Roto could not open a terminal automatically.\n\n"
                        "Close Sammie-Roto, then run this command in a terminal "
                        "(it has also been copied to your clipboard):\n\n" + command,
                    )
                    return
        except Exception as e:
            QMessageBox.critical(self, "Update Error", f"Failed to launch the updater:\n{e}")
            return

        # Close through the normal path so the session is saved and the lock file is released
        self.close()

    def _launch_mac_terminal(self, command):
        """Run a shell command in a new Terminal.app window"""
        escaped = command.replace("\\", "\\\\").replace('"', '\\"')  # for an AppleScript string
        subprocess.Popen([
            "osascript",
            "-e", 'tell application "Terminal"',
            "-e", "activate",
            "-e", f'do script "{escaped}"',
            "-e", "end tell",
        ])

    def _launch_linux_terminal(self, script, script_dir):
        """Run the updater in a new terminal window. Returns False if no known terminal was found."""
        # (executable, arguments that must come before the command to run)
        terminals = [
            ("gnome-terminal", ["--"]),
            ("konsole", ["-e"]),
            ("xfce4-terminal", ["-x"]),
            ("x-terminal-emulator", ["-e"]),
            ("alacritty", ["-e"]),
            ("kitty", []),
            ("xterm", ["-e"]),
        ]
        # Try the terminal that belongs to the user's desktop first
        desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
        preferred = "konsole" if "kde" in desktop else "xfce4-terminal" if "xfce" in desktop else None
        terminals.sort(key=lambda t: t[0] != preferred)

        for name, prefix in terminals:
            path = shutil.which(name)
            if path:
                subprocess.Popen(
                    [path, *prefix, "bash", str(script), "--update"],
                    cwd=str(script_dir),
                    start_new_session=True,  # keep running after Sammie-Roto exits
                )
                return True
        return False

    def show_help(self):
        """Open the GitHub wiki page"""
        url = "https://github.com/Zarxrax/Sammie-Roto-2/wiki"
        webbrowser.open(url)

    def show_changelog(self):
        """Open the GitHub changelog page"""
        url = "https://github.com/Zarxrax/Sammie-Roto-2/releases"
        webbrowser.open(url)

    def open_folder(self):
        """Open the sammie-roto folder in the file explorer"""
        script_dir = Path(__file__).resolve().parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(script_dir)))

    def show_about(self):
        """Show about dialog"""
        msg = QMessageBox(self)
        msg.setWindowTitle("About Sammie-Roto")
        msg.setText(f"Sammie-Roto Version {__version__}")
        
        # Use rich text to make the URL clickable
        info_text = (
            "Video Segmentation and Matting tool<br><br>"
            '<a href="https://github.com/Zarxrax/Sammie-Roto-2">https://github.com/Zarxrax/Sammie-Roto-2</a>'
        )
        msg.setInformativeText(info_text)
        msg.setTextFormat(Qt.RichText)
        msg.setTextInteractionFlags(Qt.TextBrowserInteraction)
        msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        
        msg.setStandardButtons(QMessageBox.Ok)
        msg.exec()

# ==================== APPLICATION ENTRY POINT ====================

def main():
    """Main application entry point"""
    # Parse command line arguments when called directly
    parser = argparse.ArgumentParser(
        description="Sammie-Roto: Video Segmentation and Matting Tool",
        add_help=False  # We'll add help manually to avoid conflicts
    )
    parser.add_argument('file', nargs='?', help='Path to video or image file to load')
    parser.add_argument('--file', '-f', dest='file_flag', help='Path to video or image file to load')
    parser.add_argument('--help', '-h', action='store_true', help='Show this help message')
    
    args = parser.parse_args()
    
    if args.help:
        parser.print_help()
        print("""
Examples:
  python sammie_main.py                       # Start with GUI file picker
  python sammie_main.py video.mp4            # Load specific video file
  python sammie_main.py image.jpg            # Load specific image file
  python sammie_main.py --file video.mp4     # Load using --file flag
        """)
        return
    
    # Use either positional argument or --file flag
    file_to_load = args.file or args.file_flag
    
    # Validate file exists if provided
    if file_to_load:
        if not os.path.exists(file_to_load):
            print(f"Error: File not found: {file_to_load}")
            return
        file_to_load = os.path.abspath(file_to_load)

    # Make relative paths (temp/, checkpoints/, settings, logs) resolve against the app folder
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    app = QApplication(sys.argv)
    app.setWindowIcon(get_icon())

    window = MainWindow(initial_file=file_to_load)
    #window.show() is now called inside __init__
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
