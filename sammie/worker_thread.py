# sammie/worker_thread.py
"""
Run a slow, cancellable task (such as model inference) without blocking the GUI.

    job = BackgroundJob(parent_window, title="Matting Progress")
    try:
        result = job.run(lambda: do_work(job))  # do_work runs on a worker thread
    except CancelledError:
        ...

The task reports progress through the job, which has the QProgressDialog methods
(setLabelText, setRange, setValue, ...). It must not touch widgets directly: use
job.call_on_gui() for that. Ask for anything that needs the user, such as a model
download, before calling run().

Cancel is checked before every torch layer the task runs, so models need no changes.
Code that isn't a torch layer can call job.check_cancelled(). A single long call,
such as loading a model from disk, can't be interrupted.
"""
import contextlib
import threading

import torch
from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import QProgressDialog

from sammie import core

# The GPU runs behind Python, which can queue a lot of work in advance. Waiting for it
# at these layers keeps the queue short, so there's little left to finish after Cancel.
# For a new model, add the class names of its large repeated blocks.
SYNC_MODULES = {"TransformerBlock", "TemporalSparseTransformerBlock", "WanResidualBlock",
                "BasicTransformerBlock", "TemporalBasicTransformerBlock"}


class CancelledError(Exception):
    """The user cancelled the task."""


class BackgroundJob(QObject):
    """One task and its progress dialog. Create on the GUI thread, and use it once."""
    _call = Signal(object, object)

    def __init__(self, parent_window=None, title="Progress", label="Working...",
                 sync_modules=SYNC_MODULES):
        super().__init__()
        self.parent_window = parent_window
        self._sync_modules = sync_modules
        self._cancel = threading.Event()
        self._maximum = 0

        self.dialog = QProgressDialog(label, "Cancel", 0, 0, parent_window)
        self.dialog.setWindowTitle(title)
        self.dialog.setWindowModality(Qt.ApplicationModal)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.dialog.setMinimumDuration(0)
        self.dialog.canceled.connect(self._on_cancel)
        # Emitted by the worker, delivered on the GUI thread
        self._call.connect(self._on_call)

    # ---- for the task, on the worker thread ----

    def call_on_gui(self, function, *args):
        """Run function(*args) on the GUI thread. Doesn't wait for it to finish."""
        self._call.emit(function, args)

    def setLabelText(self, text):
        self._update_dialog(self.dialog.setLabelText, text)

    def setWindowTitle(self, text):
        self._update_dialog(self.dialog.setWindowTitle, text)

    def setRange(self, minimum, maximum):
        self._maximum = maximum
        self._update_dialog(self.dialog.setRange, minimum, maximum)

    def setValue(self, value):
        self._update_dialog(self.dialog.setValue, value)

    def maximum(self):
        return self._maximum

    def wasCanceled(self):
        return self._cancel.is_set()

    def check_cancelled(self):
        if self._cancel.is_set():
            raise CancelledError("cancelled by user")

    def show(self):
        pass  # run() shows and closes the dialog

    close = show

    # ---- GUI thread ----

    def run(self, function):
        """
        Call function() on a worker thread and wait for it, processing GUI events.

        Returns what function() returns. Raises CancelledError if it was stopped by
        Cancel, or whatever else it raised.
        """
        outcome = {"result": None, "error": None}
        loop = QEventLoop()
        thread = _Worker(lambda: self._work(function, outcome))
        # The default for secondary threads is too small for torch on some platforms
        thread.setStackSize(16 * 1024 * 1024)
        thread.finished.connect(loop.quit)

        self.dialog.show()
        try:
            thread.start()
            loop.exec()
        finally:
            if thread.isRunning():  # the application is quitting
                self._cancel.set()
            thread.wait()
            self.dialog.canceled.disconnect(self._on_cancel)  # close() would emit it
            self.dialog.close()

        if outcome["error"] is not None:
            raise outcome["error"]
        return outcome["result"]

    def _update_dialog(self, method, *args):
        self.call_on_gui(self._unless_cancelled, method, *args)

    def _unless_cancelled(self, method, *args):
        if not self._cancel.is_set():
            method(*args)

    @Slot(object, object)
    def _on_call(self, function, args):
        function(*args)

    @Slot()
    def _on_cancel(self):
        self._cancel.set()
        # Stay up (and keep the main window blocked) until the worker has stopped
        self.dialog.setLabelText("Cancelling...")
        self.dialog.show()

    # ---- worker thread ----

    def _work(self, function, outcome):
        worker = threading.get_ident()
        device = core.DeviceManager.get_device()

        def before_layer(module, args):
            # The hook is global, so ignore anything running on other threads
            if threading.get_ident() != worker:
                return
            if type(module).__name__ in self._sync_modules:
                _synchronize(device)
            self.check_cancelled()

        hook = torch.nn.modules.module.register_module_forward_pre_hook(before_layer)
        try:
            # Autocast is per thread: repeat what DeviceManager does on the main thread
            autocast = (contextlib.nullcontext() if device.type == "cpu" else
                        torch.autocast(device.type, dtype=core.DeviceManager.get_dtype()))
            with autocast:
                outcome["result"] = function()
        except BaseException as e:
            if self._cancel.is_set():
                outcome["error"] = CancelledError("cancelled by user")
            else:
                # Drop the traceback, or its frames keep tensors alive in VRAM
                e.__context__ = None
                outcome["error"] = e.with_traceback(None)
        finally:
            hook.remove()


class _Worker(QThread):
    def __init__(self, target):
        super().__init__()
        self._target = target

    def run(self):
        self._target()


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
