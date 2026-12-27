# sammie/shared_queue.py
"""
The Queue menu when the projects are rendered by other computers: this one only leaves them in a
shared folder (see job_folder.py) and shows what the render machines write there.
"""
import os
import threading
import time
from datetime import datetime

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout
)

from sammie import job_folder
from sammie.gui_widgets import show_message_dialog

REFRESH_INTERVAL = 3000  # milliseconds
SLOW_SECONDS = 10  # Without an answer of the shared folder
QUIET_SECONDS = 60  # Without news of a machine
STATE_ORDER = ("running", "waiting", "review", "failed", "cancelled", "completed")
STATE_TEXT = {
    "waiting": "Waiting",
    "running": "Rendering",
    "completed": "Finished",
    "review": "Needs review",
    "failed": "Failed",
    "cancelled": "Cancelled",
}


class FolderReader(QObject):
    """Reads the shared folder in another thread, since a network folder may take long to answer."""
    done = Signal(object)  # (jobs, workers, paused), or the exception

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.started = None  # time, while it is reading

    def start(self):
        if self.started is None:
            self.started = time.monotonic()
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            result = self.folder.jobs(), self.folder.workers(), self.folder.paused
        except OSError as e:
            result = e
        self.started = None
        try:
            self.done.emit(result)
        except RuntimeError:
            pass  # the application was closed meanwhile


class SharedQueueDialog(QDialog):
    """Shows the jobs of everybody and the render machines."""

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.beats = job_folder.Beats()
        self.jobs = []
        self.paused = False
        self.setWindowTitle("Render Queue")
        self.resize(950, 480)
        layout = QVBoxLayout(self)
        self.summary = QLabel("Loading...")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Clip", "Sent By", "Status", "Machine", "Details"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        for column in range(4):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table)
        row = QHBoxLayout()
        self.first_button = self._add_button(row, "Render First", self.render_first)
        self.cancel_button = self._add_button(row, "Cancel Job", self.cancel_jobs)
        self.retry_button = self._add_button(row, "Render Again", self.retry_jobs)
        self.delete_button = self._add_button(row, "Delete...", self.delete_jobs)
        self.output_button = self._add_button(row, "Open Output Folder", self.open_output)
        row.addStretch(1)
        self.pause_button = self._add_button(row, "Pause Queue", self.toggle_pause)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        close_button.setDefault(True)
        row.addWidget(close_button)
        layout.addLayout(row)

        self.reader = FolderReader(folder, self)
        self.reader.done.connect(self._on_read)
        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_INTERVAL)
        self.timer.timeout.connect(self.refresh)

    @staticmethod
    def _add_button(row, text, handler):
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.setEnabled(False)
        button.clicked.connect(handler)
        row.addWidget(button)
        return button

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        started = self.reader.started
        if started is not None and time.monotonic() - started > SLOW_SECONDS:
            self._show_error("The shared folder is not answering.")
        self.reader.start()

    def _on_read(self, result):
        if isinstance(result, Exception):
            self._show_error(f"The shared folder cannot be read: {result}")
        else:
            self.show_jobs(*result)

    def _show_error(self, text):
        self.summary.setText(text)
        self.pause_button.setEnabled(False)

    # ---- Contents ----

    def _is_quiet(self, key, beat):
        return self.beats.silence(key, beat) > QUIET_SECONDS

    def show_jobs(self, jobs, workers, paused):
        selected = {job.id for job in self._selected()}
        order = {state: number for number, state in enumerate(STATE_ORDER)}
        self.jobs = sorted(jobs, key=lambda job: order[job.state])  # the order of each state is kept
        self.paused = paused
        working = [w for w in workers if w.get("state") != "stopped" and not self._is_quiet(w["id"], w.get("beat"))]
        self._show_summary(workers, working)

        self.table.blockSignals(True)
        self.table.setRowCount(len(self.jobs))
        self.table.clearSelection()
        self.table.setSelectionMode(QAbstractItemView.MultiSelection)
        for row, job in enumerate(self.jobs):
            machine = str(job.status.get("worker_name") or "") if job.state != "waiting" else ""
            state = "Cancelling" if job.state == "running" and job.cancel else STATE_TEXT[job.state]
            for column, value in enumerate((
                    job.name, self._sender(job), state, machine, self._details(job, working))):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(row, column, item)
                if item.text() != value:
                    item.setText(value)
                    item.setToolTip(value)
            if job.id in selected:
                self.table.selectRow(row)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.blockSignals(False)
        self._update_buttons()

    @staticmethod
    def _sender(job):
        """Who, where and when, to tell apart the clips with the same name."""
        text = " @ ".join(str(job.info[key]) for key in ("user", "station") if job.info.get(key))
        try:
            sent = datetime.fromisoformat(str(job.info.get("submitted_at"))).astimezone()
        except ValueError:
            return text
        return f"{text}, {sent:%Y-%m-%d %H:%M}"

    def _show_summary(self, workers, working):
        finished = sum(job.state == "completed" for job in self.jobs)
        lines = [f"{finished} of {len(self.jobs)} clips finished."]
        if self.paused:
            lines[0] += " The queue is paused: the machines finish what they are rendering, and take nothing else."
        rendering = {job.status.get("worker") for job in self.jobs if job.state == "running"}
        if working:
            lines.append("Render machines: " + ", ".join(
                f"{w.get('name')} ({'rendering' if w['id'] in rendering else 'free'})" for w in working))
        else:
            lines.append("No render machine is running. The clips will wait for one.")
        quiet = [str(w.get("name")) for w in workers if w.get("state") != "stopped" and w not in working]
        if quiet:
            lines.append("Not answering: " + ", ".join(quiet))
        self.summary.setText("\n".join(lines))

    def _details(self, job, working):
        status = job.status
        if job.state == "running":
            if self._is_quiet(f"{job.id}/{job.claim}", status.get("beat")):
                return "The machine is not answering. Another one will take the clip, if there is any."
            stage, percent = str(status.get("stage") or "starting").replace("_", " "), status.get("percent")
            return f"{stage} {percent}%" if percent is not None else stage
        if job.state == "waiting":
            if working and not any(job_folder.accepts(worker, job.needs) for worker in working):
                model, resolution = job.needs.get("model"), job.needs.get("resolution")
                return f"No running machine can render {model} at {resolution}."
            return "First in the queue" if job.priority > 0 else ""
        if job.state in ("failed", "review"):
            return str(status.get("error") or "")
        return "; ".join(status.get("warnings") or []) if job.state == "completed" else ""

    def _selected(self):
        rows = {index.row() for index in self.table.selectedIndexes()}
        return [self.jobs[row] for row in sorted(rows) if row < len(self.jobs)]

    def _update_buttons(self):
        jobs = self._selected()
        states = {job.state for job in jobs}
        self.first_button.setEnabled(states == {"waiting"})
        self.cancel_button.setEnabled(bool(jobs) and states <= {"waiting", "running"})
        self.retry_button.setEnabled(bool(jobs) and not states & {"waiting", "running"})
        self.delete_button.setEnabled(bool(jobs) and "running" not in states)
        self.output_button.setEnabled(len(jobs) == 1 and jobs[0].output is not None)
        self.pause_button.setEnabled(True)
        self.pause_button.setText("Resume Queue" if self.paused else "Pause Queue")

    # ---- Requests ----

    def _ask(self, action, jobs):
        """Do something with some jobs, as they are now and not as they were shown."""
        try:
            for shown in jobs:
                job = self.folder.read(shown.id)
                if job is not None:
                    action(job)
        except OSError as e:
            show_message_dialog(self, title="Render Queue", message=f"The shared folder cannot be used:\n{e}", type="error")
        self.refresh()

    def render_first(self):
        highest = max((job.priority for job in self.jobs if job.state == "waiting"), default=0)
        self._ask(lambda job: self.folder.set_priority(job, highest + 1), self._selected())

    def cancel_jobs(self):
        jobs = self._selected()
        if any(job.state == "running" for job in jobs) and not self._confirm(
                "Cancel Job", "What is already rendered of these clips will be lost. Cancel them?"):
            return
        self._ask(self.folder.cancel, jobs)

    def retry_jobs(self):
        self._ask(self.folder.retry, self._selected())

    def delete_jobs(self):
        jobs = self._selected()
        names = "\n".join(f"{job.name} ({job.info.get('user')})" for job in jobs[:10])
        if len(jobs) > 10:
            names += f"\nand {len(jobs) - 10} more"
        if not self._confirm("Delete", "Delete these clips from the shared folder, with their projects and the mattes "
                             f"that are next to them? This cannot be undone.\n\n{names}"):
            return

        def delete(job):
            if job.state != "running":  # somebody may have taken it while the question was open
                self.folder.delete(job)
        self._ask(delete, jobs)

    def _confirm(self, title, text):
        return QMessageBox.question(self, title, text) == QMessageBox.Yes

    def toggle_pause(self):
        try:
            self.folder.pause(not self.paused)
        except OSError as e:
            show_message_dialog(self, title="Render Queue", message=f"The shared folder cannot be used:\n{e}", type="error")
        self.refresh()

    def open_output(self):
        jobs = self._selected()
        path = jobs[0].output if len(jobs) == 1 else None
        if path is None:
            return
        if not os.path.isdir(path):
            show_message_dialog(self, title="Render Queue", type="info",
                                message=f"The mattes are not in a folder that this computer can open:\n{path}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
