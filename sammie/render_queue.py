# sammie/render_queue.py
"""
Queue menu: sends the current project to RotoRenderQueue (https://github.com/c4p0/RotoRenderQueue),
a separate program that renders a folder of projects with sammie/headless.py.

The queue runs in its own process, so it goes on if this application is closed. All that is known
about it comes from its --status option. It can also run in other computers, which take the projects
from a shared folder: that part is in shared_queue.py.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from PySide6.QtCore import QProcess, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QHeaderView, QInputDialog, QLabel, QLineEdit, QMessageBox, QProgressDialog, QPushButton, QRadioButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget
)

from sammie import core, sammie
from sammie.gui_widgets import show_message_dialog
from sammie.job_folder import JobFolder, JobFolderError
from sammie.shared_queue import SharedQueueDialog

QUEUE_SCRIPT = os.path.join("roto_render_queue", "main.py")
STATUS_TIMEOUT = 30  # seconds
START_TIMEOUT = 30
REFRESH_INTERVAL = 2000  # milliseconds
STATUS_TEXT = {
    "pending": "Waiting",
    "running": "Rendering",
    "completed": "Finished",
    "review": "Needs review",
    "failed": "Failed",
    "interrupted": "Stopped, will start again",
    "changed": "Changed, will be rendered again",
}


def can_render_here():
    """The queue only renders on Linux. The other systems can send projects to a shared folder."""
    return sys.platform.startswith("linux")


class QueueError(Exception):
    """The queue cannot be used. The message is shown to the user."""


class QueueClient:
    def __init__(self, folder, config):
        self.folder = os.path.abspath(os.path.expanduser(folder))
        self.config = os.path.abspath(os.path.expanduser(config))
        self.script = os.path.join(self.folder, QUEUE_SCRIPT)
        if not folder or not os.path.isfile(self.script):
            raise QueueError(f"This is not a RotoRenderQueue folder:\n{self.folder if folder else '(empty)'}")
        if not config or not os.path.isfile(self.config):
            raise QueueError(f"The configuration of the queue does not exist:\n{self.config if config else '(empty)'}")

    def command(self, *options):
        python = os.path.join(self.folder, ".venv", "bin", "python")
        if not os.access(python, os.X_OK):
            python = sys.executable  # it has everything that the queue needs
        return [python, self.script, "--config", self.config, *options]

    @staticmethod
    def parse_status(code, output, errors):
        if code == 0:
            try:
                return json.loads(output)
            except ValueError:
                pass
        if "unrecognized arguments" in errors:
            raise QueueError("This version of RotoRenderQueue is too old. Update it first.")
        lines = errors.strip().splitlines()
        raise QueueError(f"The queue answered with an error:\n{lines[-1] if lines else f'exit code {code}'}")

    def status(self):
        try:
            done = subprocess.run(
                self.command("--status"), cwd=self.folder, stdin=subprocess.DEVNULL, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=STATUS_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise QueueError(f"The queue could not be run:\n{e}") from e
        return self.parse_status(done.returncode, done.stdout, done.stderr)

    def start(self, wait=lambda: None):
        """Start rendering and return once it is running. wait() is called often meanwhile."""
        # A file instead of a pipe, because the queue goes on writing after this application is closed
        with tempfile.TemporaryFile() as errors:
            try:
                process = subprocess.Popen(
                    self.command("--redo-changed"), cwd=self.folder, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=errors, start_new_session=True)
            except OSError as e:
                raise QueueError(f"The queue could not be started:\n{e}") from e
            deadline = time.monotonic() + START_TIMEOUT
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    if process.returncode == 0:
                        return process  # there was very little to do
                    errors.seek(0)
                    lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                    raise QueueError("The queue stopped right after starting:\n"
                                     + (lines[-1] if lines else f"exit code {process.returncode}"))
                status = self.status()
                if status["running"] and status["pid"] == process.pid:
                    return process
                for _ in range(10):
                    wait()
                    time.sleep(0.05)
        raise QueueError("The queue is taking too long to start. Look at its log.")

    def stop(self):
        """Ask the queue to stop. Returns False if it was not running."""
        status = self.status()
        if not status["running"]:
            return False
        try:
            os.kill(status["pid"], signal.SIGTERM)
        except ProcessLookupError:
            return False
        except OSError as e:
            raise QueueError(f"The queue could not be stopped:\n{e}") from e
        return True


def project_name(video_path):
    """File name for the project of a video, without the extension."""
    name = os.path.splitext(os.path.basename(video_path.replace("\\", "/")))[0]
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ") or "project"


def free_name(folder, name):
    number = 2
    while os.path.lexists(os.path.join(folder, f"{name}-{number}.sammie")):
        number += 1
    return f"{name}-{number}"


def uses_shared_folder(settings_mgr):
    return not can_render_here() or settings_mgr.get_app_setting("queue_mode", "local") == "shared"


class QueueSettingsDialog(QDialog):
    """Asks where the projects are rendered."""

    def __init__(self, settings_mgr, parent=None):
        super().__init__(parent)
        self.settings_mgr = settings_mgr
        self.setWindowTitle("Queue Settings")
        self.setMinimumWidth(600)
        layout = QVBoxLayout(self)
        label = QLabel('Projects are rendered by <a href="https://github.com/c4p0/RotoRenderQueue">RotoRenderQueue</a>, '
                       "a separate program.")
        label.setWordWrap(True)
        label.setOpenExternalLinks(True)
        layout.addWidget(label)

        self.local_button = QRadioButton("Render on this computer")
        self.local_panel = QWidget()
        form = QFormLayout(self.local_panel)
        self.folder_edit = self._add_path(form, "RotoRenderQueue folder:", "queue_folder", self._browse_folder)
        self.config_edit = self._add_path(form, "Configuration file:", "queue_config", self._browse_config)
        self.shared_button = QRadioButton("Send to the render machines of a shared folder")
        self.shared_panel = QWidget()
        form = QFormLayout(self.shared_panel)
        self.shared_edit = self._add_path(form, "Shared folder:", "queue_shared_folder", self._browse_shared)
        for button, panel in ((self.local_button, self.local_panel), (self.shared_button, self.shared_panel)):
            button.toggled.connect(panel.setEnabled)
            panel.setEnabled(False)
            layout.addWidget(button)
            layout.addWidget(panel)
        if not can_render_here():
            self.local_button.hide()
            self.local_panel.hide()
        shared = uses_shared_folder(settings_mgr)
        (self.shared_button if shared else self.local_button).setChecked(True)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_path(self, form, text, key, browse):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(self.settings_mgr.get_app_setting(key, ""))
        button = QPushButton("Browse...")
        button.setAutoDefault(False)
        button.clicked.connect(browse)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        form.addRow(text, row)
        return edit

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "RotoRenderQueue Folder", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)
            config = os.path.join(folder, "config.yaml")
            if not self.config_edit.text() and os.path.isfile(config):
                self.config_edit.setText(config)

    def _browse_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Configuration File", self.config_edit.text() or self.folder_edit.text(), "YAML Files (*.yaml *.yml)")
        if path:
            self.config_edit.setText(path)

    def _browse_shared(self):
        folder = QFileDialog.getExistingDirectory(self, "Shared Folder", self.shared_edit.text())
        if folder:
            self.shared_edit.setText(folder)

    def accept(self):
        if self.shared_button.isChecked():
            self._accept_shared()
        else:
            self._accept_local()

    def _accept_shared(self):
        path = self.shared_edit.text().strip()
        try:
            if not os.path.isabs(path):
                raise JobFolderError("Choose the shared folder.")
            # An empty folder may also be a network folder that is not connected, so it is asked
            create = os.path.isdir(path) and not os.listdir(path)
            if create and QMessageBox.question(
                    self, "Queue Settings", f"This folder is empty:\n{path}\n\nPrepare it to receive render jobs? "
                    "If the queue was already in use, the network folder may not be connected.") != QMessageBox.Yes:
                return
            JobFolder(path, create=create)
        except (JobFolderError, OSError) as e:
            show_message_dialog(self, title="Queue Settings", message=str(e), type="warning")
            return
        self.settings_mgr.set_app_setting("queue_mode", "shared")
        self.settings_mgr.set_app_setting("queue_shared_folder", path)
        self.settings_mgr.save_app_settings()
        super().accept()

    def _accept_local(self):
        folder, config = self.folder_edit.text().strip(), self.config_edit.text().strip()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            QueueClient(folder, config).status()
        except QueueError as e:
            error = str(e)
        else:
            error = None
        finally:
            QApplication.restoreOverrideCursor()
        if error:
            show_message_dialog(self, title="Queue Settings", message=error, type="warning")
            return
        self.settings_mgr.set_app_setting("queue_mode", "local")
        self.settings_mgr.set_app_setting("queue_folder", folder)
        self.settings_mgr.set_app_setting("queue_config", config)
        self.settings_mgr.save_app_settings()
        super().accept()


class QueueStatusDialog(QDialog):
    """Shows the clips of the queue while the rest of the application can be used."""

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.client = client
        self.last_status = None
        self.setWindowTitle("Render Queue")
        self.resize(750, 400)
        layout = QVBoxLayout(self)
        self.summary = QLabel("Loading...")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Clip", "Status", "Details"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        layout.addWidget(self.table)
        row = QHBoxLayout()
        self.stop_button = QPushButton("Stop Queue")
        self.stop_button.clicked.connect(self.stop_queue)
        self.output_button = QPushButton("Open Output Folder")
        self.output_button.clicked.connect(self.open_output)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        close_button.setDefault(True)  # so that Enter does not stop the queue
        for button in (self.stop_button, self.output_button):
            button.setAutoDefault(False)
            button.setEnabled(False)
            row.addWidget(button)
        row.addStretch(1)
        row.addWidget(close_button)
        layout.addLayout(row)

        self.process = QProcess(self)
        self.process.finished.connect(self._on_finished)
        self.process.errorOccurred.connect(self._on_error)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        self.timer.stop()
        if self.process.state() != QProcess.NotRunning:
            return
        command = self.client.command("--status")
        self.process.setWorkingDirectory(self.client.folder)
        self.process.start(command[0], command[1:])

    def _on_error(self, error):
        if error == QProcess.FailedToStart:  # the other errors also end in _on_finished
            self._show_error(f"The queue could not be run: {self.process.errorString()}")

    def _on_finished(self, code, exit_status):
        output, errors = (bytes(data).decode("utf-8", "replace") for data in (
            self.process.readAllStandardOutput(), self.process.readAllStandardError()))
        try:
            status = QueueClient.parse_status(code if exit_status == QProcess.NormalExit else -1, output, errors)
        except QueueError as e:
            self._show_error(str(e))
            return
        self.show_status(status)
        self._refresh_later()

    def _refresh_later(self):
        if self.isVisible():
            self.timer.start(REFRESH_INTERVAL)

    def _show_error(self, text):
        self.summary.setText(text)
        self.stop_button.setEnabled(False)
        self._refresh_later()

    def show_status(self, status):
        self.last_status = status
        clips = status["clips"]
        finished = sum(clip["status"] == "completed" for clip in clips)
        text = f"{'Rendering' if status['running'] else 'Not running'}: {finished} of {len(clips)} clips finished."
        if not status["running"] and status["state"] in ("failed", "interrupted") and status["message"]:
            text += f"\n{status['message']}"
        self.summary.setText(text)
        self.table.setRowCount(len(clips))
        for row, clip in enumerate(clips):
            details = clip["error"] or "; ".join(clip["warnings"])
            if clip["status"] == "running" and clip["stage"]:
                details = clip["stage"].replace("_", " ") + (f" {clip['percent']}%" if clip["percent"] is not None else "")
            for column, value in enumerate((
                clip["name"], STATUS_TEXT.get(clip["status"], clip["status"]), details
            )):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, column, item)
                item.setText(value)
                item.setToolTip(value)
        self.stop_button.setEnabled(status["running"])
        self.output_button.setEnabled(os.path.isdir(status["output_dir"]))

    def stop_queue(self):
        reply = QMessageBox.question(
            self, "Stop Queue", "Stop the queue? The clip that is being rendered will start from the beginning "
            "the next time. The finished ones are kept.")
        if reply != QMessageBox.Yes:
            return
        try:
            self.client.stop()
        except QueueError as e:
            show_message_dialog(self, title="Stop Queue", message=str(e), type="error")
        self.refresh()

    def open_output(self):
        if self.last_status:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last_status["output_dir"]))


class QueueActions:
    """What the entries of the Queue menu do. The window is a MainWindow."""

    def __init__(self, window):
        self.window = window
        self.dialog = None
        self.shared_dialog = None
        self.process = None  # kept only so that Python collects it when it ends

    # ---- Menu entries ----

    def add_project(self):
        window = self.window
        if core.VideoInfo.total_frames == 0:
            self._message("Add to Queue", "Load a video first.", "warning")
            return
        if not any(point["positive"] for point in window.point_manager.get_all_points()):
            self._message("Add to Queue", "Add points on the Segmentation tab to select the objects first.", "warning")
            return
        if not self._is_configured():
            return
        if self.is_shared():
            self._send_project()
            return
        client, status = self._connect("Add to Queue")
        if client is None:
            return
        if status["mode"] == "auto":
            self._message("Add to Queue", "The configuration of the queue uses mode: auto, which ignores the projects. "
                          "Change it to projects or mixed.", "warning")
            return
        path = self._choose_path(status["input_dir"])
        if path is None:
            return

        if not self._save(path):
            return
        name = os.path.basename(path)
        print(f"Added {name} to the queue")
        try:
            status = client.status()
        except QueueError as e:
            self._message("Add to Queue", f"{name} was saved, but now {str(e)[0].lower()}{str(e)[1:]}", "warning")
            return
        if name not in (clip["name"] for clip in status["clips"]):
            self._message("Add to Queue", f"{name} was saved in\n{status['input_dir']}\nbut the queue ignores it. "
                          "Look at exclude in its configuration.", "warning")
            return
        self._message("Add to Queue", f"{name} was added." + (
            " It will be rendered after the current clips." if status["running"]
            else " Use Start Queue to render it."), "info")
        self._refresh_dialog()

    def _send_project(self):
        """Leave the project in the shared folder."""
        folder = self._open_shared("Add to Queue")
        if folder is None:
            return
        settings = self.window.settings_mgr
        proposed = project_name(settings.get_session_setting("video_file_path", ""))
        text, accepted = QInputDialog.getText(self.window, "Add to Queue", "Name of the clip:", text=proposed)
        if not accepted:
            return
        name = project_name(f"{text.strip()}.sammie")
        side = min(core.VideoInfo.width, core.VideoInfo.height)
        job = None
        try:
            job = folder.begin(name)
            if not self._save_project(str(job / f"{name}.sammie")):
                return
            limit = settings.get_session_setting("matany_res", 1080)
            folder.submit(job, name, f"{name}.sammie", needs={
                "model": settings.get_session_setting("matany_model", ""),
                "resolution": min(side, limit) if limit > 0 else side,
            })
        except OSError as e:
            self._message("Add to Queue", f"The project could not be sent:\n{e}", "error")
            return
        finally:
            if job is not None:
                folder.discard(job)  # it does nothing once it is sent
        print(f"Sent {name} to the render queue")
        self.show_status()

    def start(self):
        if not self._is_configured():
            return
        if self.is_shared():
            self.show_status()
            return
        client, status = self._connect("Start Queue")
        if client is None:
            return
        if status["running"]:
            self.show_status()
            return
        waiting = [clip for clip in status["clips"] if clip["status"] not in ("completed", "review")]
        if not waiting:
            review = any(clip["status"] == "review" for clip in status["clips"])
            self._message("Start Queue", "There is nothing to render." + (
                " Some clips need a review: see Queue Status." if review else ""), "info")
            return
        reply = QMessageBox.question(
            self.window, "Start Queue",
            f"Clips to render: {len(waiting)}\n\n"
            "The queue goes on if you close Sammie-Roto. You can keep working meanwhile, but both programs share "
            "the video memory: tracking, matting or removing objects here may fail or make the queue fail.\n\nStart?")
        if reply != QMessageBox.Yes:
            return
        self.window.sam_manager.release_memory_until_used()
        progress = QProgressDialog("Starting the queue...", None, 0, 0, self.window)
        progress.setWindowTitle("Please Wait")
        progress.setModal(True)
        progress.show()
        try:
            self.process = client.start(wait=QApplication.processEvents)
        except QueueError as e:
            progress.close()
            self._message("Start Queue", str(e), "error")
            return
        finally:
            progress.close()
        print("The render queue has started")
        self.show_status()

    def show_status(self):
        if not self._is_configured():
            return
        if self.is_shared():
            folder = self._open_shared("Queue Status")
            if folder is not None:
                if self.shared_dialog is not None and self.shared_dialog.folder.root != folder.root:
                    self.shared_dialog.close()
                    self.shared_dialog = None
                if self.shared_dialog is None:
                    self.shared_dialog = SharedQueueDialog(folder, self.window)
                self._raise(self.shared_dialog)
            return
        client, status = self._connect("Queue Status")
        if client is None:
            return
        if self.dialog is None:
            self.dialog = QueueStatusDialog(client, self.window)
        self.dialog.client = client
        self.dialog.show_status(status)
        self._raise(self.dialog)

    def show_settings(self):
        return QueueSettingsDialog(self.window.settings_mgr, self.window).exec() == QDialog.Accepted

    # ---- Helpers ----

    def is_shared(self):
        return uses_shared_folder(self.window.settings_mgr)

    def _is_configured(self):
        """Asks for the settings the first time. Returns False if they were not given."""
        key = "queue_shared_folder" if self.is_shared() else "queue_folder"
        return bool(self.window.settings_mgr.get_app_setting(key, "")) or self.show_settings()

    @staticmethod
    def _raise(dialog):
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.refresh()

    def _open_shared(self, title):
        """The shared folder, or None if it cannot be used."""
        settings = self.window.settings_mgr
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return JobFolder(settings.get_app_setting("queue_shared_folder", ""))
        except JobFolderError as e:
            error = str(e)
        finally:
            QApplication.restoreOverrideCursor()
        self._message(title, f"{error}\n\nIs the network folder connected? It is chosen in Queue Settings.", "error")
        return None

    def _message(self, title, text, kind):
        show_message_dialog(self.window, title=title, message=text, type=kind)

    def _connect(self, title):
        """Returns the client and its status, or (None, None) if the queue cannot be used."""
        settings = self.window.settings_mgr
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            client = QueueClient(settings.get_app_setting("queue_folder", ""), settings.get_app_setting("queue_config", ""))
            status = client.status()
        except QueueError as e:
            error = str(e)
        else:
            return client, status
        finally:
            QApplication.restoreOverrideCursor()
        self._message(title, f"{error}\n\nThe folder and the configuration are chosen in Queue Settings.", "error")
        return None, None

    def _refresh_dialog(self):
        if self.dialog is not None and self.dialog.isVisible():
            self.dialog.refresh()

    def _choose_path(self, folder):
        name = project_name(self.window.settings_mgr.get_session_setting("video_file_path", ""))
        while True:
            path = os.path.join(folder, f"{name}.sammie")
            if not os.path.lexists(path):
                return path
            box = QMessageBox(self.window)
            box.setWindowTitle("Add to Queue")
            box.setIcon(QMessageBox.Question)
            box.setText(f"{name}.sammie is already in the queue.")
            box.setInformativeText("If you replace it and it was already rendered, it will be rendered again. "
                                   "The previous output is kept in the replaced folder.")
            replace = box.addButton("Replace", QMessageBox.AcceptRole)
            rename = box.addButton("Use Another Name...", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            if box.clickedButton() is replace:
                return path
            if box.clickedButton() is not rename:
                return None
            text, accepted = QInputDialog.getText(
                self.window, "Add to Queue", "Name of the project:", text=free_name(folder, name))
            if not accepted:
                return None
            text = text.strip()
            name = project_name(text if text.lower().endswith(".sammie") else f"{text}.sammie")

    def _save(self, path):
        folder, name = os.path.split(path)
        # The queue ignores this name, so it never finds a project that is not complete
        partial = os.path.join(folder, f".{name}.partial")
        try:
            if not self._save_project(partial):
                return False
            os.replace(partial, path)
            return True
        except OSError as e:
            self._message("Add to Queue", f"The project could not be saved:\n{e}", "error")
            return False
        finally:
            if os.path.lexists(partial):
                os.remove(partial)

    def _save_project(self, path):
        """Save the current project as it is now. Returns False if it was cancelled or does not fit."""
        window = self.window
        window._save_current_ui_state()
        window.settings_mgr.save_points(window.point_manager.get_all_points())
        window.settings_mgr.save_session_settings()
        folder = os.path.dirname(path)
        needed = sum(os.path.getsize(os.path.join(root, file))
                     for root, _, files in os.walk(core.temp_dir) for file in files)
        free = shutil.disk_usage(folder).free
        if needed > free:
            self._message("Add to Queue", f"There is not enough space in\n{folder}\n\n"
                          f"The project needs {needed / 1e9:.1f} GB and there are {free / 1e9:.1f} GB free.", "error")
            return False
        return bool(sammie.save_project(path, parent_window=window))
