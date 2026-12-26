# sammie/select_points.py
"""
Opens the interface to select the objects of several clips by hand, one after another.

    python -m sammie.select_points job.json|-

It works in its own session folder, so the session that the user has in the app is not touched,
and it never writes next to the clips. The job is a JSON file, or one line of standard input:

    session_dir   Folder for the temporary files. It must not exist, and it is deleted at the end.
    language      Language of the bar with the buttons: "en" (default) or "es".
    clips         List of clips:
                      input      Video, or .sammie project
                      name       Text to show
                      reason     Optional text to show: why this clip needs to be looked at
                      points     Optional points to start with (see sammie/headless.py)
                      settings   Optional session settings, as in sammie/headless.py

Standard output only has JSON messages, one per line, as soon as each thing happens:

    {"event": "saved", "index": 0, "points": [...]}
    {"event": "skipped", "index": 1}
    {"event": "failed", "index": 2, "reason": "..."}
    {"event": "result", "status": "complete"}     or "error", with a "reason"

With - the window closes if standard input is closed.
"""
import argparse
import json
import os
import shutil
import signal
import sys
import threading
import traceback

from sammie.headless import JobError, check_points, check_settings

SPANISH = {
    "Clip {number} of {total}: {name}": "Plano {number} de {total}: {name}",
    "Save and next": "Guardar y seguir",
    "Skip": "Omitir",
    "Finish": "Terminar",
    "Keep these points and go to the next clip": "Conserva estos puntos y pasa al plano siguiente",
    "Go to the next clip without saving": "Pasa al plano siguiente sin guardar",
    "Close and leave the rest of the clips for later": "Cierra y deja el resto de los planos para después",
    "No Points": "Sin puntos",
    "Add at least one positive point first, or skip the clip.":
        "Añada antes al menos un punto positivo, u omita el plano.",
    "Unsaved Points": "Puntos sin guardar",
    "Do you want to save the points of this clip?": "¿Quiere guardar los puntos de este plano?",
}

_stop = threading.Event()
_events = None  # the real standard output


def _emit(event, **values):
    _events.write(json.dumps({"event": event, **values}, ensure_ascii=False) + "\n")
    _events.flush()


def check_job(job):
    if not isinstance(job, dict) or set(job) - {"session_dir", "language", "clips"}:
        raise JobError("The job can only have session_dir, language and clips")
    folder = job.get("session_dir")
    if not isinstance(folder, str) or not os.path.isabs(folder):
        raise JobError("session_dir must be an absolute path")
    if os.path.lexists(folder):  # it will be deleted, so never take one that exists
        raise JobError(f"session_dir already exists: {folder}")
    if not isinstance(job.get("clips"), list) or not job["clips"]:
        raise JobError("The job needs clips")
    for clip in job["clips"]:
        if not isinstance(clip, dict) or set(clip) - {"input", "name", "reason", "points", "settings"}:
            raise JobError("Each clip can only have input, name, reason, points and settings")
        if not isinstance(clip.get("input"), str) or not os.path.isabs(clip["input"]):
            raise JobError("The input of each clip must be an absolute path")
        if clip.get("points"):
            check_points(clip["points"])
        check_settings(clip.get("settings") or {})


def make_window(job):
    """Create the window. Everything is imported here, after setting the session folder."""
    from sammie import core
    core.set_temp_dir(job["session_dir"])
    import sammie_main
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton
    from sammie import sammie

    spanish = job.get("language") == "es"

    def tr(text, **values):
        return (SPANISH[text] if spanish else text).format(**values)

    class SelectionWindow(sammie_main.MainWindow):
        def __init__(self):
            self.clips = job["clips"]
            self.index = -1
            self.first_points = []
            self.loading = True
            super().__init__()
            self._create_selection_bar()
            # Opening other files would mix up the clips. The rest of the tabs are not needed.
            for action in self.file_menu.actions():
                action.setEnabled(False)
            if self.queue_menu is not None:
                self.queue_menu.menuAction().setVisible(False)
            for tab in (self.sidebar.matting_tab, self.sidebar.removal_tab):
                self.sidebar.tab_widget.setTabEnabled(self.sidebar.tab_widget.indexOf(tab), False)
            self.stop_timer = QTimer(self)
            self.stop_timer.timeout.connect(lambda: _stop.is_set() and self.close())
            self.stop_timer.start(200)

        def _create_selection_bar(self):
            bar = QFrame()
            bar.setStyleSheet("QFrame { background-color: #22405c; } QLabel { color: white; }")
            layout = QHBoxLayout(bar)
            self.clip_label = QLabel()
            self.clip_label.setWordWrap(True)
            layout.addWidget(self.clip_label, 1)
            self.bar_buttons = []
            for text, tooltip, handler in (
                ("Save and next", "Keep these points and go to the next clip", self.save_and_next),
                ("Skip", "Go to the next clip without saving", self.skip),
                ("Finish", "Close and leave the rest of the clips for later", self.close),
            ):
                button = QPushButton(tr(text))
                button.setToolTip(tr(tooltip))
                button.setEnabled(False)
                button.clicked.connect(lambda _=False, handler=handler: handler())
                layout.addWidget(button)
                self.bar_buttons.append(button)
            self.centralWidget().layout().insertWidget(0, bar)

        # ---- Replaced parts of the main window ----

        def _deferred_init(self):
            core.DeviceManager.setup_device()
            self._apply_settings(self.clips[0])
            if not self.sam_manager.load_segmentation_model(parent_window=self):
                raise JobError("The segmentation model could not be loaded")
            self.next_clip()

        def _on_update_checked(self, info, silent):
            if not silent:
                super()._on_update_checked(info, silent)

        def handle_dropped_file(self, file_path):
            print("Files cannot be opened while selecting the objects of the clips")

        def closeEvent(self, event):
            if not _stop.is_set():
                if self.loading:
                    event.ignore()
                    return
                if self.index < len(self.clips) and self.point_manager.get_all_points() != self.first_points:
                    reply = QMessageBox.question(
                        self, tr("Unsaved Points"), tr("Do you want to save the points of this clip?"),
                        QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
                    if reply == QMessageBox.Cancel or (reply == QMessageBox.Save and not self.save()):
                        event.ignore()
                        return
            self.stop_timer.stop()
            self.console_redirect.close()
            event.accept()

        # ---- Clips ----

        def _apply_settings(self, clip):
            for key, value in (clip.get("settings") or {}).items():
                self.settings_mgr.set_session_setting(key, value)

        def _load_clip(self, clip):
            """Returns True if the clip was loaded."""
            if clip["input"].lower().endswith(".sammie"):
                self.point_manager.clear_all()
                self.sam_manager.close_frame_loader()
                sammie.load_project(clip["input"], parent_window=self)
                self.settings_mgr.load_session_settings()
                self.resume_prev_session()
            elif not self.load_file(clip["input"]):
                return False
            self._apply_settings(clip)
            self.settings_mgr.save_session_settings()
            self.sidebar.load_values_from_settings()
            model = self.settings_mgr.get_session_setting("sam_model")
            if model != self.sam_manager.loaded_model_name:
                self.segmentation_tab.sam_model_combo.setCurrentText(model)
                self.load_segmentation_model()
            points = [p for p in clip.get("points") or [] if p["frame"] < core.VideoInfo.total_frames]
            if points:
                self.point_manager.points = points
                self.settings_mgr.save_points(points)
                self.sam_manager.replay_points(points)
                self.point_manager._notify("load_all")
            points = self.point_manager.get_all_points()
            if points:
                self.frame_slider.setValue(min(p["frame"] for p in points))
            self._update_current_frame_display()
            self.first_points = points
            return core.VideoInfo.total_frames > 0

        def next_clip(self):
            self._set_loading(True)
            while True:
                self.index += 1
                if self.index >= len(self.clips) or _stop.is_set():
                    self.loading = False
                    self.first_points = self.point_manager.get_all_points()
                    self.close()
                    return
                clip = self.clips[self.index]
                text = tr("Clip {number} of {total}: {name}", number=self.index + 1, total=len(self.clips),
                          name=clip.get("name") or os.path.basename(clip["input"]))
                self.clip_label.setText(text + (f"\n{clip['reason']}" if clip.get("reason") else ""))
                try:
                    if self._load_clip(clip):
                        break
                    reason = "The clip could not be loaded"
                except Exception as e:
                    traceback.print_exc()
                    reason = str(e) or type(e).__name__
                _emit("failed", index=self.index, reason=reason)
            self._set_loading(False)

        def _set_loading(self, loading):
            self.loading = loading
            for button in self.bar_buttons:
                button.setEnabled(not loading)

        def save(self):
            points = self.point_manager.get_all_points()
            if not any(p["positive"] for p in points):
                sammie_main.show_message_dialog(
                    self, title=tr("No Points"),
                    message=tr("Add at least one positive point first, or skip the clip."), type="warning")
                return False
            _emit("saved", index=self.index, points=points)
            self.first_points = points
            return True

        def save_and_next(self):
            if self.save():
                self.next_clip()

        def skip(self):
            _emit("skipped", index=self.index)
            self.next_clip()

    return SelectionWindow()


def _stop_on_eof():
    while sys.stdin.buffer.read(1024):
        pass
    _stop.set()


def main():
    global _events
    parser = argparse.ArgumentParser(
        prog="python -m sammie.select_points",
        description="Select the objects of several clips by hand. See the start of this file.")
    parser.add_argument("job", help="JSON file with the job, or - to read it as one line of standard input")
    args = parser.parse_args()

    # Keep the messages apart from what the app and its libraries print
    _events = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: _stop.set())

    session_dir = None
    window = None
    try:
        if args.job == "-":
            job = json.loads(sys.stdin.buffer.readline())
            threading.Thread(target=_stop_on_eof, daemon=True).start()
        else:
            with open(args.job, encoding="utf-8") as f:
                job = json.load(f)
        check_job(job)
        # The models and the settings of the app are looked for in its folder
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.chdir(app_dir)
        session_dir = job["session_dir"]
        os.makedirs(session_dir)

        from PySide6.QtWidgets import QApplication
        app = QApplication(sys.argv[:1])
        errors = []
        window = make_window(job)
        logged = sys.excepthook

        def on_error(kind, error, trace):
            logged(kind, error, trace)
            if window.loading:  # there is no clip to go on with
                errors.append(str(error) or kind.__name__)
                _stop.set()

        sys.excepthook = on_error
        app.exec()
        result = {"status": "error", "reason": errors[0]} if errors else {"status": "complete"}
    except (JobError, OSError, ValueError) as e:
        result = {"status": "error", "reason": str(e)}
    except Exception as e:
        traceback.print_exc()
        result = {"status": "error", "reason": str(e) or type(e).__name__}
    if session_dir:
        if window is not None:
            window.sam_manager.close_frame_loader()  # it still reads from the folder
        for folder in (session_dir, session_dir + ".loading"):
            shutil.rmtree(folder, ignore_errors=True)
    _emit("result", **result)
    sys.stderr.flush()
    os._exit(0 if result["status"] == "complete" else 1)  # do not wait for the threads of the libraries


if __name__ == "__main__":
    main()
