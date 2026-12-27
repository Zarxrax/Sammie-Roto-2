# sammie/export_dialog.py
"""
Export dialog for video and sequence exports.
Refactored for clarity and extensibility.
"""
import os
import datetime
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QPushButton, QLabel, QLineEdit, QComboBox, QSpinBox, QCheckBox,
    QFileDialog, QProgressDialog, QMessageBox
)
from PySide6.QtCore import Qt
from sammie.core import (VideoInfo, COMBINED_OBJECT_ID, matte_stem, matted_frame_numbers,
                         list_matte_ids, frames_missing_split_masks)
from sammie.gui_widgets import show_message_dialog
from sammie.export_formats import FormatRegistry, ExportSettings
from sammie.export_workers import VideoExportWorker, SequenceExportWorker, get_sequence_offset, sequence_frame_filename


class ExportPathManager:
    """Manages path generation and template resolution"""
    
    def __init__(self, settings_mgr):
        self.settings_mgr = settings_mgr
    
    def resolve_template(self, template: str, format_id: str, output_type: str, 
                        object_id: int = None) -> str:
        """Resolve template tags to actual values"""
        # Get input file info
        input_file = self.settings_mgr.get_session_setting("video_file_path", "")
        base_name = os.path.splitext(os.path.basename(input_file))[0] if input_file else "video"
        
        # Get in/out points
        total_frames = VideoInfo.total_frames
        in_point = self.settings_mgr.get_session_setting("in_point", None)
        out_point = self.settings_mgr.get_session_setting("out_point", None)
        if in_point is None:
            in_point = 0
        if out_point is None:
            out_point = total_frames - 1
        
        # Get timestamp
        now = datetime.datetime.now()
        
        # Handle object name/ID
        if object_id == COMBINED_OBJECT_ID:
            sanitized_object_name = obj_id_str = matte_stem(object_id)
        elif object_id is not None and object_id != -1:
            object_names = self.settings_mgr.get_session_setting("object_names", {})
            raw_object_name = object_names.get(str(object_id), "")
            if not raw_object_name.strip():
                raw_object_name = f"object_{object_id}"
            sanitized_object_name = self._sanitize_name(raw_object_name)
            obj_id_str = str(object_id)
        else:
            sanitized_object_name = "all"
            obj_id_str = "all"
        
        # Tag replacement dictionary
        tag_values = {
            "input_name": base_name,
            "output_type": output_type,
            "codec": format_id,
            "object_id": obj_id_str,
            "object_name": sanitized_object_name,
            "in_point": str(in_point),
            "out_point": str(out_point),
            "date": now.strftime("%Y%m%d"),
            "time": now.strftime("%H%M%S"),
            "datetime": now.strftime("%Y%m%d_%H%M%S"),
        }
        
        result = template
        for tag, value in tag_values.items():
            result = result.replace(f"{{{tag}}}", str(value))
        
        return result
    
    def generate_output_path(self, output_dir: str, template: str, format_id: str,
                           output_type: str, object_id: int = None) -> str:
        """Generate full output path with extension"""
        resolved_name = self.resolve_template(template, format_id, output_type, object_id)
        format_obj = FormatRegistry.get_format(format_id)
        ext = format_obj.file_extension
        
        # For sequences, don't add extension here (will be added per frame)
        if format_obj.is_sequence:
            return os.path.join(output_dir, resolved_name)
        else:
            return os.path.join(output_dir, resolved_name + ext)
    
    def check_existing_files(self, paths: list) -> list:
        """Check which files already exist"""
        return [p for p in paths if os.path.exists(p)]
    
    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Sanitize name for use in filenames"""
        import re
        if not name:
            return "unnamed"
        sanitized = re.sub(r'[^\w]', '_', name)
        sanitized = re.sub(r'_+', '_', sanitized)
        sanitized = sanitized.strip('_')
        return sanitized[:20] if len(sanitized) > 20 else sanitized or "unnamed"


MATTING_OUTPUT_TYPES = ('Matting-Matte', 'Matting-Alpha', 'Matting-BGcolor')


class ExportDialog(QDialog):
    """Main export dialog"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.export_worker = None
        self.progress_dialog = None
        self.path_manager = ExportPathManager(parent.settings_mgr) if parent else None
        self.current_format = None
        self._available_object_ids = []
        
        self.setWindowTitle("Export Video")
        self.setModal(True)
        self.resize(500, 520)
        
        self._init_ui()
        self._load_saved_settings()
    
    def _init_ui(self):
        """Initialize dialog UI"""
        layout = QVBoxLayout(self)
        
        self._create_output_section(layout)
        self._create_settings_section(layout)
        self._create_buttons(layout)
        
        # Set initial format
        if self.format_combo.count() > 0:
            self._on_format_changed(0)
    
    def _create_output_section(self, layout):
        """Create output file selection section"""
        output_group = QGroupBox("Output")
        output_layout = QFormLayout(output_group)
        
        # Output folder
        folder_layout = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Select output folder...")
        self.folder_edit.textChanged.connect(self._update_filename_preview)
        folder_layout.addWidget(self.folder_edit)
        
        self.browse_btn = QPushButton("Browse...")
        self.browse_btn.clicked.connect(self._browse_output_folder)
        folder_layout.addWidget(self.browse_btn)
        
        output_layout.addRow("Output Folder:", folder_layout)
        
        # Use input folder checkbox
        self.use_input_folder_checkbox = QCheckBox("Use same folder as input file")
        self.use_input_folder_checkbox.stateChanged.connect(self._on_use_input_folder_changed)
        output_layout.addRow("", self.use_input_folder_checkbox)
        
        # Filename template
        template_layout = QHBoxLayout()
        self.filename_template_edit = QLineEdit()
        self.filename_template_edit.setPlaceholderText("{input_name}-{output_type}")
        self.filename_template_edit.textChanged.connect(self._update_filename_preview)
        template_layout.addWidget(self.filename_template_edit)
        
        self.tag_dropdown = QComboBox()
        self.tag_dropdown.addItem("Insert tag...")
        self.tag_dropdown.addItems([
            "{input_name}", "{output_type}", "{object_id}", "{object_name}",
            "{codec}", "{in_point}", "{out_point}", "{date}", "{time}", "{datetime}"
        ])
        self.tag_dropdown.currentIndexChanged.connect(self._insert_tag)
        template_layout.addWidget(self.tag_dropdown)
        
        output_layout.addRow("Filename:", template_layout)
        
        # Preview
        self.filename_preview_label = QLabel()
        self.filename_preview_label.setStyleSheet("color: gray; font-style: italic;")
        self.filename_preview_label.setWordWrap(True)
        output_layout.addRow("Preview:", self.filename_preview_label)
        
        layout.addWidget(output_group)
    
    def _create_settings_section(self, layout):
        """Create export settings section"""
        settings_group = QGroupBox("Format & Settings")
        settings_layout = QFormLayout(settings_group)
        
        # Format selection
        self.format_combo = QComboBox()
        for fmt in FormatRegistry.get_all_formats():
            self.format_combo.addItem(fmt.display_name, fmt.format_id)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        settings_layout.addRow("Export Format:", self.format_combo)
        
        # Output type
        self.output_type_combo = QComboBox()
        self.output_type_combo.currentTextChanged.connect(self._on_output_type_changed)
        settings_layout.addRow("Output Type:", self.output_type_combo)
        
        # Object selection
        self.object_id_combo = QComboBox()
        self.object_id_combo.addItem("All Objects", -1)
        self.object_id_combo.setToolTip(
            "For Matting output types, selecting one object while only a combined "
            "matte exists extracts that object using its segmentation mask."
        )
        self.object_id_combo.currentIndexChanged.connect(self._update_filename_preview)
        settings_layout.addRow("Export Object:", self.object_id_combo)

        # Note about objects split out of a combined matte (hidden when not relevant)
        self.split_note_label = QLabel()
        self.split_note_label.setWordWrap(True)
        self.split_note_label.setVisible(False)
        settings_layout.addRow("", self.split_note_label)
        
        # Export multiple objects checkbox
        self.export_multiple_checkbox = QCheckBox("Export separate file for each object")
        self.export_multiple_checkbox.stateChanged.connect(self._on_export_multiple_changed)
        settings_layout.addRow("", self.export_multiple_checkbox)
        
        # Quality setting
        self.quantizer_spin = QSpinBox()
        self.quantizer_spin.setRange(0, 51)
        self.quantizer_spin.setValue(14)
        self.quantizer_spin.setToolTip("Lower values = higher quality, larger file size")
        settings_layout.addRow("Quality (CRF):", self.quantizer_spin)
        self.quantizer_label = settings_layout.labelForField(self.quantizer_spin)
        
        # Antialiasing
        self.antialias_checkbox = QCheckBox("Antialiasing")
        self.antialias_checkbox.setChecked(False)
        settings_layout.addRow("", self.antialias_checkbox)
        
        # Include original (EXR only)
        self.include_original_checkbox = QCheckBox("Include original frame as layer")
        self.include_original_checkbox.setVisible(False)
        settings_layout.addRow("", self.include_original_checkbox)
        
        # In/Out points
        self.use_inout_checkbox = QCheckBox("Export only between in/out markers")
        self.use_inout_checkbox.setChecked(True)
        self.use_inout_checkbox.toggled.connect(self._repopulate_object_combo)
        settings_layout.addRow("", self.use_inout_checkbox)
        
        layout.addWidget(settings_group)
    
    def _create_buttons(self, layout):
        """Create dialog buttons"""
        button_layout = QHBoxLayout()
        
        self.save_settings_btn = QPushButton("Save Settings")
        self.save_settings_btn.clicked.connect(self._save_current_settings)
        button_layout.addWidget(self.save_settings_btn)
        
        button_layout.addStretch()
        
        self.export_btn = QPushButton("Export")
        self.export_btn.clicked.connect(self._start_export)
        
        self.cancel_btn = QPushButton("Close")
        self.cancel_btn.clicked.connect(self.reject)
        
        button_layout.addWidget(self.export_btn)
        button_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(button_layout)
    
    # === UI Event Handlers ===
    
    def _browse_output_folder(self):
        """Browse for output folder"""
        folder = QFileDialog.getExistingDirectory(self, "Select Export Folder")
        if folder:
            self.folder_edit.setText(folder)
    
    def _on_use_input_folder_changed(self, state):
        """Handle use input folder checkbox change"""
        use_input = self.use_input_folder_checkbox.isChecked()
        self.folder_edit.setEnabled(not use_input)
        self.browse_btn.setEnabled(not use_input)
        self._update_filename_preview()
    
    def _insert_tag(self, index):
        """Insert template tag at cursor position"""
        if index <= 0:
            return
        
        tag = self.tag_dropdown.itemText(index)
        cursor_pos = self.filename_template_edit.cursorPosition()
        text = self.filename_template_edit.text()
        new_text = text[:cursor_pos] + tag + text[cursor_pos:]
        self.filename_template_edit.setText(new_text)
        self.filename_template_edit.setCursorPosition(cursor_pos + len(tag))
        self.tag_dropdown.setCurrentIndex(0)
    
    def _on_format_changed(self, index):
        """Handle format selection change"""
        format_id = self.format_combo.itemData(index)
        self.current_format = FormatRegistry.get_format(format_id)
        
        if not self.current_format:
            return
        
        # Update output type combo
        current_output = self.output_type_combo.currentText()
        self.output_type_combo.clear()
        self.output_type_combo.addItems(self.current_format.get_available_output_types())
        
        # Restore selection if valid
        new_index = self.output_type_combo.findText(current_output)
        if new_index >= 0:
            self.output_type_combo.setCurrentIndex(new_index)
        
        # Update UI visibility based on format capabilities
        self._update_ui_for_format()
        self._update_filename_preview()
    
    def _on_output_type_changed(self):
        """Handle output type change"""
        output_type = self.output_type_combo.currentText()
        is_object_removal = output_type == 'ObjectRemoval'
        
        # Repopulate the object combo to reflect the correct source for this output type
        self._repopulate_object_combo()

        # ObjectRemoval always uses all objects
        if is_object_removal:
            self.object_id_combo.setCurrentIndex(0)  # Set to "All Objects"
            self.object_id_combo.setEnabled(False)
            self.export_multiple_checkbox.setVisible(False)
            self.export_multiple_checkbox.setChecked(False)
        else:
            # Re-enable based on format capabilities
            if self.current_format and self.current_format.is_sequence and self.current_format.format_id == 'exr':
                # EXR sequences always export all objects as layers
                self.object_id_combo.setEnabled(False)
            else:
                self.object_id_combo.setEnabled(not self.export_multiple_checkbox.isChecked())
            
            # Show multiple export checkbox if format supports it
            if self.current_format and self.current_format.supports_multiple_export:
                self.export_multiple_checkbox.setVisible(True)
        
        self._update_antialias_visibility()
        self._update_filename_preview()
    
    def _repopulate_object_combo(self):
        """
        Repopulate the object selection combo based on the current output type.

        The first entry (-1) exports the union of everything. When a combined matte
        exists, that union *is* the combined matte, so the entry is labelled
        "Combined"; the individual objects are listed after it and are split out of
        the combined matte on export.
        """
        # Cached for the filename preview, which runs on every keystroke; scanning
        # the matting folders is too slow for that.
        object_ids = self._get_available_object_ids()
        self._available_object_ids = object_ids

        self.object_id_combo.clear()
        self.object_id_combo.addItem("Combined" if COMBINED_OBJECT_ID in object_ids else "All Objects", -1)
        for obj_id in object_ids:
            if obj_id != COMBINED_OBJECT_ID:
                self.object_id_combo.addItem(f"Object {obj_id}", obj_id)

        self._update_split_note(object_ids)

    def _update_split_note(self, object_ids):
        """Show a note under the object combo when objects are split out of a combined matte."""
        show = COMBINED_OBJECT_ID in object_ids and any(i != COMBINED_OBJECT_ID for i in object_ids)
        self.split_note_label.setText(
            "Objects without their own matte are split out of the combined matte "
            "using their segmentation masks, so the result is approximate."
        )
        self.split_note_label.setVisible(show)

    def _update_ui_for_format(self):
        """Update UI controls based on current format"""
        if not self.current_format:
            return
        
        # Quality setting
        show_quality = self.current_format.supports_quality_setting
        self.quantizer_spin.setVisible(show_quality)
        self.quantizer_label.setVisible(show_quality)
        
        if show_quality:
            min_q, max_q = self.current_format.get_quality_range()
            self.quantizer_spin.setRange(min_q, max_q)
            self.quantizer_spin.setValue(self.current_format.get_default_quality())
            self.quantizer_label.setText(self.current_format.get_quality_label())
        
        # Multiple export
        show_multiple = self.current_format.supports_multiple_export
        self.export_multiple_checkbox.setVisible(show_multiple)
        if not show_multiple:
            self.export_multiple_checkbox.setChecked(False)
        
        # Include original
        show_include_original = self.current_format.supports_include_original
        self.include_original_checkbox.setVisible(show_include_original)
        
        # Object selection - check output type as well
        output_type = self.output_type_combo.currentText()
        is_object_removal = output_type == 'ObjectRemoval'
        is_sequence = self.current_format.is_sequence
        
        if is_object_removal or (is_sequence and self.current_format.format_id == 'exr'):
            # ObjectRemoval and EXR always use all objects
            self.object_id_combo.setCurrentIndex(0)
            self.object_id_combo.setEnabled(False)
        else:
            self.object_id_combo.setEnabled(not self.export_multiple_checkbox.isChecked())
        
        # Hide multiple export for ObjectRemoval
        if is_object_removal:
            self.export_multiple_checkbox.setVisible(False)
            self.export_multiple_checkbox.setChecked(False)
        
        # Antialiasing (only for segmentation modes)
        self._update_antialias_visibility()
    
    def _update_antialias_visibility(self):
        """Update antialiasing checkbox visibility"""
        output_type = self.output_type_combo.currentText()
        is_segmentation = output_type.startswith('Segmentation-')
        self.antialias_checkbox.setVisible(is_segmentation)
    
    def _on_export_multiple_changed(self, state):
        """Handle export multiple checkbox change"""
        export_multiple = self.export_multiple_checkbox.isChecked()
        self.object_id_combo.setEnabled(not export_multiple)
        self._update_filename_preview()
    
    def _update_filename_preview(self):
        """Update filename preview label"""
        if not self.current_format or not self.path_manager:
            return
        
        template = self.filename_template_edit.text().strip() or "{input_name}-{output_type}"
        output_type = self.output_type_combo.currentText()
        
        # Get output directory
        if self.use_input_folder_checkbox.isChecked():
            input_file = self.parent_window.settings_mgr.get_session_setting("video_file_path", "")
            folder = os.path.dirname(input_file) if input_file else os.getcwd()
        else:
            folder = self.folder_edit.text() or os.getcwd()
        
        # Generate preview
        if self.current_format.is_sequence:
            # Sequence preview
            base_path = self.path_manager.generate_output_path(
                folder, template, self.current_format.format_id, output_type
            )
            preview = f"{base_path}{self.current_format.file_extension}"
            self.filename_preview_label.setText(preview)
        elif self.export_multiple_checkbox.isChecked():
            # Multiple file preview
            object_ids = self._available_object_ids
            if object_ids:
                preview_files = []
                for i, obj_id in enumerate(object_ids[:3]):
                    path = self.path_manager.generate_output_path(
                        folder, template, self.current_format.format_id, output_type, obj_id
                    )
                    preview_files.append(os.path.basename(path))
                
                preview_text = "\n".join(preview_files)
                if len(object_ids) > 3:
                    preview_text += f"\n... and {len(object_ids) - 3} more files"
                self.filename_preview_label.setText(preview_text)
            else:
                self.filename_preview_label.setText("No objects found")
        else:
            # Single file preview
            object_id = self.object_id_combo.currentData()
            path = self.path_manager.generate_output_path(
                folder, template, self.current_format.format_id, output_type, object_id
            )
            self.filename_preview_label.setText(path)
    
    # === Export Logic ===
    
    def _start_export(self):
        """Start the export process"""
        if not self._validate_settings():
            return
        
        # Build export settings
        settings = self._build_export_settings()
        
        # Get points
        points = self.parent_window.point_manager.get_all_points()
        total_frames = VideoInfo.total_frames
        
        # Generate output paths
        output_paths, object_ids = self._generate_output_paths(settings)
        
        # Create appropriate worker
        if self.current_format.is_sequence:
            base_filename = os.path.basename(output_paths[0])
            self.export_worker = SequenceExportWorker(
                settings, points, total_frames, base_filename, self.parent_window
            )
        else:
            self.export_worker = VideoExportWorker(
                settings, points, total_frames, output_paths, object_ids, self.parent_window
            )
        
        # Connect signals
        self.export_worker.progress_updated.connect(self._update_progress)
        self.export_worker.status_updated.connect(self._update_status)
        self.export_worker.finished.connect(self._export_finished)
        
        # Create progress dialog
        initial_text = self._get_initial_progress_text(settings, output_paths)
        self.progress_dialog = QProgressDialog(initial_text, "Cancel", 0, 100, self)
        self.progress_dialog.setWindowTitle("Exporting")
        self.progress_dialog.setWindowModality(Qt.WindowModal)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.canceled.connect(self._cancel_export)
        self.progress_dialog.show()
        
        # Disable export button
        self.export_btn.setEnabled(False)
        
        # Start export
        self.export_worker.start()
    
    def _build_export_settings(self) -> ExportSettings:
        """Build export settings from UI"""
        # Get in/out points
        use_inout = self.use_inout_checkbox.isChecked()
        in_point = None
        out_point = None
        
        if use_inout and self.parent_window:
            settings_mgr = self.parent_window.settings_mgr
            in_point = settings_mgr.get_session_setting("in_point", None)
            out_point = settings_mgr.get_session_setting("out_point", None)
        
        # Get output directory
        if self.use_input_folder_checkbox.isChecked():
            input_file = self.parent_window.settings_mgr.get_session_setting("video_file_path", "")
            output_dir = os.path.dirname(input_file) if input_file else os.getcwd()
        else:
            output_dir = self.folder_edit.text() or os.getcwd()
        
        return ExportSettings(
            format_id=self.current_format.format_id,
            output_dir=output_dir,
            filename_template=self.filename_template_edit.text().strip() or "{input_name}-{output_type}",
            output_type=self.output_type_combo.currentText(),
            object_id=self.object_id_combo.currentData(),
            antialias=self.antialias_checkbox.isChecked(),
            quality=self.quantizer_spin.value(),
            use_inout=use_inout,
            in_point=in_point,
            out_point=out_point,
            include_original=self.include_original_checkbox.isChecked(),
            export_multiple=self.export_multiple_checkbox.isChecked()
        )
    
    def _generate_output_paths(self, settings: ExportSettings) -> tuple:
        """Generate output paths and corresponding object IDs"""
        output_paths = []
        object_ids = []
        
        if settings.export_multiple:
            # Multiple files for different objects
            all_object_ids = self._get_available_object_ids()
            for obj_id in all_object_ids:
                path = self.path_manager.generate_output_path(
                    settings.output_dir, settings.filename_template,
                    settings.format_id, settings.output_type, obj_id
                )
                output_paths.append(path)
                object_ids.append(obj_id)
        else:
            # Single file
            path = self.path_manager.generate_output_path(
                settings.output_dir, settings.filename_template,
                settings.format_id, settings.output_type, settings.object_id
            )
            output_paths.append(path)
            object_ids.append(settings.object_id)
        
        return output_paths, object_ids
    
    def _validate_settings(self) -> bool:
        """Validate export settings"""
        # Validate output directory
        if not self._validate_output_directory():
            return False
        
        # Validate template for multiple export
        if self.export_multiple_checkbox.isChecked():
            template = self.filename_template_edit.text().strip() or "{input_name}-{output_type}"
            if "{object_id}" not in template and "{object_name}" not in template:
                show_message_dialog(
                    self, title="Invalid Settings",
                    message="When exporting separate files for each object, filename must include either {object_id} or {object_name} tag.",
                    type='warning'
                )
                return False
        
        # Check for existing files
        settings = self._build_export_settings()
        output_paths, _ = self._generate_output_paths(settings)

        if not output_paths:
            show_message_dialog(self, title="Export Error", message="No objects found to export.", type="warning")
            return False

        # Objects with the same name would overwrite each other's file. Case is ignored
        # because Windows and macOS don't tell "Arm" and "arm" apart.
        if len({path.lower() for path in output_paths}) < len(output_paths):
            show_message_dialog(
                self, title="Invalid Settings",
                message="Some objects have the same name, so their files would overwrite each other. "
                        "Add the {object_id} tag to the filename, or rename the objects.",
                type="warning"
            )
            return False
        
        if self.current_format.is_sequence:
            # For sequences, check if any frame files exist
            existing = self._check_sequence_files_exist(output_paths[0], settings)
            if existing:
                return self._confirm_overwrite_sequence(existing, settings)
        else:
            # For video, check file existence
            existing = self.path_manager.check_existing_files(output_paths)
            if existing:
                return self._confirm_overwrite_files(existing)
        
        return True
    
    def _validate_output_directory(self) -> bool:
        """Validate and create output directory if needed"""
        if self.use_input_folder_checkbox.isChecked():
            input_file = self.parent_window.settings_mgr.get_session_setting("video_file_path", "")
            folder = os.path.dirname(input_file) if input_file else ""
            if not folder or not os.path.exists(folder):
                show_message_dialog(
                    self, title="Invalid Settings",
                    message="Input file directory is not available. Please select an output folder manually.",
                    type="warning"
                )
                return False
        else:
            folder = self.folder_edit.text().strip()
            if not folder:
                show_message_dialog(
                    self, title="Invalid Settings",
                    message="Please select an output folder.",
                    type="warning"
                )
                return False
            
            if not os.path.exists(folder):
                reply = QMessageBox.question(
                    self, "Create Folder?",
                    f"The output folder does not exist:\n\n{folder}\n\nDo you want to create it?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes
                )
                if reply != QMessageBox.Yes:
                    return False
                
                try:
                    os.makedirs(folder, exist_ok=True)
                except OSError as e:
                    show_message_dialog(
                        self, title="Error",
                        message=f"Could not create output directory:\n{e}",
                        type="critical"
                    )
                    return False
        
        return True
    
    def _check_sequence_files_exist(self, base_path: str, settings: ExportSettings) -> list:
        """Check if sequence files exist"""
        existing_files = []
        total_frames = VideoInfo.total_frames
        
        # Determine frame range
        if settings.use_inout and settings.in_point is not None and settings.out_point is not None:
            start_frame = max(0, settings.in_point)
            end_frame = min(total_frames - 1, settings.out_point)
        else:
            start_frame = 0
            end_frame = total_frames - 1
        
        # Check every frame in the range, named exactly as the worker will name them
        # (including the imported sequence's start-frame offset and single-frame naming)
        settings_mgr = getattr(self.parent_window, 'settings_mgr', None)
        offset = get_sequence_offset(settings_mgr)
        ext = self.current_format.file_extension.rsplit('.', 1)[-1]
        base_filename = os.path.basename(base_path)
        for frame_num in range(start_frame, end_frame + 1):
            frame_name = sequence_frame_filename(base_filename, frame_num, ext, total_frames, offset)
            if os.path.exists(os.path.join(settings.output_dir, frame_name)):
                existing_files.append(frame_name)
        
        return existing_files
    
    def _confirm_overwrite_sequence(self, existing_files: list, settings: ExportSettings) -> bool:
        """Confirm overwriting sequence files"""
        # The check now scans the whole range, so the list is exact; just show the first few
        shown = existing_files[:5]
        files_text = "\n".join(shown)
        if len(existing_files) > len(shown):
            files_text += f"\n... and {len(existing_files) - len(shown)} more files"
        
        reply = QMessageBox.question(
            self, "Files Exist",
            f"Sequence files already exist:\n\n{files_text}\n\nDo you want to overwrite them?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        return reply == QMessageBox.Yes
    
    def _confirm_overwrite_files(self, existing_files: list) -> bool:
        """Confirm overwriting video files"""
        if len(existing_files) == 1:
            message = f"The file '{os.path.basename(existing_files[0])}' already exists.\n\nDo you want to overwrite it?"
        else:
            files_text = "\n".join([os.path.basename(f) for f in existing_files[:5]])
            if len(existing_files) > 5:
                files_text += f"\n... and {len(existing_files) - 5} more files"
            message = f"The following files already exist:\n\n{files_text}\n\nDo you want to overwrite them?"
        
        reply = QMessageBox.question(
            self, "Files Exist", message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        return reply == QMessageBox.Yes
    
    def _get_initial_progress_text(self, settings: ExportSettings, output_paths: list) -> str:
        """Get initial progress dialog text"""
        if self.current_format.is_sequence:
            total_frames = VideoInfo.total_frames
            if settings.use_inout and settings.in_point is not None and settings.out_point is not None:
                frame_count = settings.out_point - settings.in_point + 1
            else:
                frame_count = total_frames
            return f"Exporting {frame_count} {self.current_format.display_name} frames..."
        elif len(output_paths) > 1:
            return f"Exporting {len(output_paths)} videos..."
        else:
            return "Exporting video..."
    
    # === Progress Handling ===
    
    def _update_progress(self, value):
        """Update progress dialog"""
        if self.progress_dialog:
            self.progress_dialog.setValue(value)
    
    def _update_status(self, message):
        """Update status message"""
        if self.progress_dialog:
            self.progress_dialog.setLabelText(message)
    
    def _cancel_export(self):
        """Cancel the export process"""
        if self.export_worker:
            self.export_worker.cancel()
    
    def _export_finished(self, success, message):
        """Handle export completion"""
        # Check this first: closing the progress dialog also emits its canceled signal
        cancelled = bool(self.export_worker and self.export_worker.should_cancel)

        if self.progress_dialog:
            self.progress_dialog.close()
            self.progress_dialog = None
        
        self.export_btn.setEnabled(True)
        
        # Show completion message
        if success:
            show_message_dialog(self, title="Export Complete", message=message, type="info")
        elif cancelled:
            show_message_dialog(self, title="Export Cancelled", message=message, type="info")
        else:
            show_message_dialog(self, title="Export Failed", message=message, type="critical")
        
        # Clean up worker
        if self.export_worker:
            self.export_worker.quit()
            self.export_worker.wait()
            self.export_worker = None
    
    # === Settings Persistence ===
    
    def _save_current_settings(self):
        """Save current dialog settings to application settings"""
        if not self.parent_window or not hasattr(self.parent_window, 'settings_mgr'):
            return
        
        settings_mgr = self.parent_window.settings_mgr
        
        # Save current UI values
        settings_mgr.set_app_setting('export_codec', self.current_format.format_id)
        settings_mgr.set_app_setting('export_output_type', self.output_type_combo.currentText())
        settings_mgr.set_app_setting('export_use_input_folder', self.use_input_folder_checkbox.isChecked())
        settings_mgr.set_app_setting('export_filename_template', self.filename_template_edit.text())
        settings_mgr.set_app_setting('export_antialias', self.antialias_checkbox.isChecked())
        settings_mgr.set_app_setting('export_quantizer', self.quantizer_spin.value())
        settings_mgr.set_app_setting('export_include_original', self.include_original_checkbox.isChecked())
        settings_mgr.set_app_setting('export_multiple', self.export_multiple_checkbox.isChecked())
        settings_mgr.set_app_setting('export_folder_path', self.folder_edit.text())
        settings_mgr.set_app_setting('export_use_inout', self.use_inout_checkbox.isChecked())
        
        settings_mgr.save_app_settings()
        QMessageBox.information(self, "Settings Saved", "Export settings have been saved as defaults.")
    
    def _load_saved_settings(self):
        """Load previously saved settings"""
        if not self.parent_window or not hasattr(self.parent_window, 'settings_mgr'):
            return
        
        settings_mgr = self.parent_window.settings_mgr
        
        # Load format
        format_id = settings_mgr.get_app_setting('export_codec', 'prores')
        for i in range(self.format_combo.count()):
            if self.format_combo.itemData(i) == format_id:
                self.format_combo.setCurrentIndex(i)
                break

        # Load output type
        output_type = settings_mgr.get_app_setting('export_output_type', 'Segmentation-Matte')
        output_index = self.output_type_combo.findText(output_type)
        if output_index >= 0:
            self.output_type_combo.setCurrentIndex(output_index)

        # Load other settings
        self.use_input_folder_checkbox.setChecked(
            settings_mgr.get_app_setting('export_use_input_folder', True)
        )
        self.filename_template_edit.setText(
            settings_mgr.get_app_setting('export_filename_template', '{input_name}-{output_type}')
        )
        self.antialias_checkbox.setChecked(
            settings_mgr.get_app_setting('export_antialias', False)
        )
        self.quantizer_spin.setValue(
            settings_mgr.get_app_setting('export_quantizer', 14)
        )
        self.include_original_checkbox.setChecked(
            settings_mgr.get_app_setting('export_include_original', False)
        )
        self.export_multiple_checkbox.setChecked(
            settings_mgr.get_app_setting('export_multiple', False)
        )
        self.use_inout_checkbox.setChecked(
            settings_mgr.get_app_setting('export_use_inout', True)
        )
        
        folder_path = settings_mgr.get_app_setting('export_folder_path', '')
        if folder_path and os.path.exists(folder_path):
            self.folder_edit.setText(folder_path)
    
    # === Helper Methods ===
    
    def _get_point_object_ids(self) -> list:
        """Object IDs currently present in the point manager."""
        if self.parent_window and hasattr(self.parent_window, 'point_manager'):
            points = self.parent_window.point_manager.get_all_points()
            return sorted(set(point['object_id'] for point in points))
        return []

    def _get_export_range(self) -> tuple:
        """(start_frame, end_frame) that an export would cover, mirroring the export workers."""
        total_frames = VideoInfo.total_frames
        if self.use_inout_checkbox.isChecked() and self.parent_window:
            settings_mgr = self.parent_window.settings_mgr
            in_point = settings_mgr.get_session_setting("in_point", None)
            out_point = settings_mgr.get_session_setting("out_point", None)
            if in_point is not None and out_point is not None:
                return max(0, in_point), min(total_frames - 1, out_point)
        return 0, total_frames - 1

    def _get_available_object_ids(self) -> list:
        """
        Object IDs that can be exported for the current output type.

        For matting output types, reads from the matting directory on disk so the list
        reflects what was actually matted. Mattes left over from objects that no longer
        have points are not listed, as they can't be rendered. A combined matte shows up as the pseudo object
        COMBINED_OBJECT_ID; since individual objects can be split out of it, the point
        objects are listed as well, except those that can't be split because their
        segmentation mask is missing on some frame of the export range.
        For all other output types, reads from point_manager as usual.
        """
        point_ids = self._get_point_object_ids()
        if self.output_type_combo.currentText() not in MATTING_OUTPUT_TYPES:
            return point_ids

        if not point_ids:
            return []
        matte_ids = [i for i in self._get_matting_object_ids() if i in point_ids or i == COMBINED_OBJECT_ID]
        if COMBINED_OBJECT_ID not in matte_ids:
            return matte_ids

        start_frame, end_frame = self._get_export_range()
        unavailable = frames_missing_split_masks(point_ids, start_frame, end_frame)
        return sorted((set(matte_ids) | set(point_ids)) - set(unavailable))

    def _get_matting_object_ids(self) -> list:
        """
        Get object IDs that have matting output on disk.

        Every matted frame in the export range is scanned, not just the first one:
        objects can be matted over different frame ranges, so the first frame may
        only hold a subset. With in/out markers enabled, only frames between them
        are considered.
        """
        in_point = out_point = None
        if self.use_inout_checkbox.isChecked() and self.parent_window:
            settings_mgr = self.parent_window.settings_mgr
            in_point = settings_mgr.get_session_setting("in_point", None)
            out_point = settings_mgr.get_session_setting("out_point", None)

        ids = set()
        for frame_num in matted_frame_numbers():
            if in_point is not None and out_point is not None and not in_point <= frame_num <= out_point:
                continue
            ids.update(list_matte_ids(frame_num))
        return sorted(ids)
