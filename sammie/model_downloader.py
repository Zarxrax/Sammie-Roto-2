"""
model_downloader.py

A reusable dialog for downloading model files with:
- Progress bar per file + overall progress
- MD5 checksum verification
- .part extension during download, renamed on success
- On-demand or batch usage via a central MODEL_REGISTRY

All models are registered once in MODEL_REGISTRY at the bottom of this file.

Usage (on-demand, single model by key):
    from model_downloader import ensure_models

    if not ensure_models("matanyone", parent=self):
        return  # user cancelled or download failed

Usage (multiple models by key):
    if not ensure_models(["sam2_large", "sam2_base_plus"], parent=self):
        return

Usage (all models at once, e.g. on first install):
    if not ensure_models("all", parent=self, title="Downloading Models"):
        return

Usage (ad-hoc spec, bypassing the registry):
    from model_downloader import ensure_models, DownloadSpec

    if not ensure_models(DownloadSpec(url=..., md5=..., dest_dir=...), parent=self):
        return
"""

from __future__ import annotations

import hashlib
import os
import sys
from tqdm import tqdm
from dataclasses import dataclass
from pathlib import Path
from typing import List

import requests
from PySide6.QtCore import (
    QObject, QThread, Signal, Slot
)
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QLabel, QProgressBar, QVBoxLayout, QWidget
)


# ---------------------------------------------------------------------------
# Public data class
# ---------------------------------------------------------------------------

@dataclass
class DownloadSpec:
    """Describes a single file to download."""
    url: str
    md5: str
    dest_dir: str

    @property
    def filename(self) -> str:
        return self.url.split("/")[-1]

    @property
    def final_path(self) -> Path:
        return Path(self.dest_dir) / self.filename

    @property
    def part_path(self) -> Path:
        return Path(self.dest_dir) / (self.filename + ".part")

    def already_downloaded(self) -> bool:
        return self.final_path.exists()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Worker (runs in a background QThread)
# ---------------------------------------------------------------------------

class _DownloadWorker(QObject):
    # file-level signals
    file_started = Signal(int, str)                 # (index, filename)
    file_progress = Signal(int, float, float, int)  # (index, mb_done, mb_total, percent)
    file_done = Signal(int)                         # (index,)
    file_skipped = Signal(int, str)                 # (index, filename)
    file_error = Signal(int, str)                   # (index, error_message)

    # overall
    overall_progress = Signal(int, int)      # (files_done, files_total)
    all_done = Signal()
    cancelled = Signal()

    def __init__(self, specs: List[DownloadSpec], parent: QObject | None = None):
        super().__init__(parent)
        self._specs = specs
        self._abort = False
        self._current_response = None  # set during active download
    
        self._session = requests.Session()
        self._session.headers.update({
            "Accept-Encoding": "identity"
        })

    @Slot()
    def run(self) -> None:
        total = len(self._specs)
        done = 0

        for idx, spec in enumerate(self._specs):
            if self._abort:
                self.cancelled.emit()
                return

            # Already on disk with correct checksum?
            if spec.already_downloaded():
                self.file_skipped.emit(idx, spec.filename)
                done += 1
                self.overall_progress.emit(done, total)
                continue

            self.file_started.emit(idx, spec.filename)

            try:
                # Ensure destination directory exists
                try:
                    Path(spec.dest_dir).mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    # e.g. no permission, or a link to a drive that is not connected
                    raise RuntimeError(f"Could not create the folder '{spec.dest_dir}': {exc}") from exc
                self._download_one(idx, spec)
            except Exception as exc:
                # Clean up partial file. If that fails too, still report the first error:
                # the dialog can't be closed until one of the signals below arrives.
                try:
                    spec.part_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if self._abort:
                    self.cancelled.emit()
                else:
                    self.file_error.emit(idx, str(exc))
                return  # stop processing further files on error

            done += 1
            self.overall_progress.emit(done, total)
            self.file_done.emit(idx)

        self.all_done.emit()

    def _download_one(self, idx: int, spec: DownloadSpec) -> None:
        self._current_response = self._session.get(spec.url, stream=True, timeout=30)
        response = self._current_response
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024
        last_emit = 0
        emit_interval = 1 * 1024 * 1024  # emit every 1 MB

        with open(spec.part_path, "wb") as f:
            for chunk in response.iter_content(chunk_size):
                if self._abort:
                    raise RuntimeError("Download cancelled by user.")
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

                    if downloaded - last_emit >= emit_interval or downloaded == total_size:
                        mb_done = downloaded / 1_048_576
                        mb_total = total_size / 1_048_576 if total_size else 0
                        pct = int(downloaded / total_size * 100) if total_size else 0

                        self.file_progress.emit(idx, mb_done, mb_total, pct)
                        last_emit = downloaded

        # download finished — no active network socket anymore
        self._current_response = None

        # Verify checksum
        actual_md5 = _md5(spec.part_path)
        if actual_md5 != spec.md5:
            spec.part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {spec.filename}.\n"
                f"  Expected : {spec.md5}\n"
                f"  Got      : {actual_md5}"
            )

        # Atomic rename
        spec.part_path.rename(spec.final_path)

    def abort(self) -> None:
        self._abort = True
        # Close the socket so iter_content() unblocks immediately
        if self._current_response is not None:
            try:
                self._current_response.raw.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------

class ModelDownloadDialog(QDialog):
    """
    Modal dialog that downloads one or more model files in the background.

    Parameters
    ----------
    specs : list of DownloadSpec
        Files to download (already-present files are silently skipped).
    parent : QWidget, optional
    title : str
        Window title.
    """

    def __init__(
        self,
        specs: List[DownloadSpec],
        parent: QWidget | None = None,
        title: str = "Downloading Models",
    ):
        super().__init__(parent)
        self._specs = specs
        self._worker: _DownloadWorker | None = None
        self._thread: QThread | None = None
        self._success = False
        self._downloading = False

        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        self.setModal(True)

        self._build_ui()
        self._start_downloads()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        # Status label (current file name)
        self._status_label = QLabel("Preparing…")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        # Per-file progress bar
        self._file_bar = QProgressBar()
        self._file_bar.setRange(0, 100)
        self._file_bar.setValue(0)
        self._file_bar.setTextVisible(True)
        layout.addWidget(self._file_bar)

        # Overall label + bar (only shown for multi-file downloads)
        self._overall_label = QLabel("Overall progress:")
        self._overall_bar = QProgressBar()
        self._overall_bar.setRange(0, len(self._specs))
        self._overall_bar.setValue(0)
        self._overall_bar.setFormat("%v / %m files")

        if len(self._specs) > 1:
            layout.addWidget(self._overall_label)
            layout.addWidget(self._overall_bar)
        else:
            self._overall_label.hide()
            self._overall_bar.hide()

        # Error label (hidden until needed)
        self._error_label = QLabel()
        self._error_label.setWordWrap(True)
        self._error_label.setStyleSheet("color: red;")
        self._error_label.hide()
        layout.addWidget(self._error_label)

        # Button box: Cancel only while downloading; Close after
        self._button_box = QDialogButtonBox()
        self._cancel_btn = self._button_box.addButton(QDialogButtonBox.Cancel)
        self._cancel_btn.clicked.connect(self._on_cancel)
        layout.addWidget(self._button_box)

    # ------------------------------------------------------------------
    # Download orchestration
    # ------------------------------------------------------------------

    def _start_downloads(self) -> None:
        self._worker = _DownloadWorker(self._specs)
        self._thread = QThread(self)

        self._worker.moveToThread(self._thread)

        # Wire signals
        self._thread.started.connect(self._worker.run)

        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_progress.connect(self._on_file_progress)
        self._worker.file_skipped.connect(self._on_file_skipped)
        self._worker.file_done.connect(self._on_file_done)
        self._worker.file_error.connect(self._on_file_error)
        self._worker.overall_progress.connect(self._on_overall_progress)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.cancelled.connect(self._on_cancelled)

        self._downloading = True
        self._thread.start()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    @Slot(int, str)
    def _on_file_started(self, idx: int, filename: str) -> None:
        self._status_label.setText(f"Downloading  {filename}…")
        self._file_bar.setValue(0)
        self._file_bar.setFormat("%p%")

    @Slot(int, float, float, int)
    def _on_file_progress(self, idx: int, mb_done: float, mb_total: float, pct: int) -> None:
        if mb_total > 0:
            self._file_bar.setValue(pct)
            self._file_bar.setFormat(f"{pct}%  ({mb_done:.1f} / {mb_total:.1f} MB)")
        else:
            self._file_bar.setRange(0, 0)

    @Slot(int, str)
    def _on_file_skipped(self, idx: int, filename: str) -> None:
        self._status_label.setText(f"✓  {filename}  (already downloaded)")
        self._file_bar.setRange(0, 100)
        self._file_bar.setValue(100)
        self._file_bar.setFormat("Already downloaded")

    @Slot(int)
    def _on_file_done(self, idx: int) -> None:
        self._file_bar.setRange(0, 100)
        self._file_bar.setValue(100)
        self._file_bar.setFormat("Verified ✓")

    @Slot(int, str)
    def _on_file_error(self, idx: int, message: str) -> None:
        self._downloading = False
        spec = self._specs[idx]
        self._status_label.setText(f"Failed to download  {spec.filename}")
        self._error_label.setText(f"Error: {message}")
        self._error_label.show()
        self._cancel_btn.setText("Close")
        self._cancel_btn.clicked.disconnect()
        self._cancel_btn.clicked.connect(self.reject)

    @Slot(int, int)
    def _on_overall_progress(self, done: int, total: int) -> None:
        self._overall_bar.setValue(done)

    @Slot()
    def _on_all_done(self) -> None:
        self._downloading = False
        self._success = True
        self.accept() # auto-close
        #self._status_label.setText("All models downloaded successfully.")
        #self._cancel_btn.setText("Close")
        #self._cancel_btn.clicked.disconnect()
        #self._cancel_btn.clicked.connect(self.accept)

    @Slot()
    def _on_cancelled(self) -> None:
        self._downloading = False
        self.reject()

    def _on_cancel(self) -> None:
        if self._worker:
            self._worker.abort()
        # Dialog will close when the worker emits cancelled
        self._cancel_btn.setEnabled(False)
        self._status_label.setText("Cancelling…")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def reject(self) -> None:
        # Also called for Esc and the window's close button. While a file is downloading,
        # only cancel: the dialog closes once the worker reports that it has stopped.
        if self._downloading:
            self._on_cancel()
        else:
            super().reject()

    def done(self, result: int) -> None:
        # Every way of closing ends here. The worker has finished by now, but Qt aborts
        # the application if the thread is still running when the dialog is deleted.
        self._thread.quit()
        self._thread.wait()
        super().done(result)

    @property
    def succeeded(self) -> bool:
        """True if all downloads completed successfully."""
        return self._success


# ---------------------------------------------------------------------------
# Convenience helper
# ---------------------------------------------------------------------------

def ensure_models(
    models: "str | DownloadSpec | List[str | DownloadSpec]",
    parent: "QWidget | None" = None,
    title: str = "Downloading Models",
) -> bool:
    """
    Ensure one or more models are present, downloading any that are missing.

    ``models`` can be:
    - A registry key string:           "matanyone"
    - The special string "all":        downloads every entry in MODEL_REGISTRY
    - A list of registry key strings:  ["sam2_large", "matanyone"]
    - A DownloadSpec instance:         for ad-hoc specs not in the registry
    - A list mixing keys and specs

    Returns True if all models are present (or were successfully downloaded),
    False if the user cancelled or a download failed.
    """
    # Normalise to a flat list of DownloadSpec
    if isinstance(models, str) and models == "all":
        specs = list(MODEL_REGISTRY.values())
    else:
        if not isinstance(models, list):
            models = [models]
        specs = []
        for item in models:
            if isinstance(item, str):
                if item not in MODEL_REGISTRY:
                    raise KeyError(
                        f"Unknown model key {item!r}. "
                        f"Available keys: {list(MODEL_REGISTRY)}"
                    )
                specs.append(MODEL_REGISTRY[item])
            elif isinstance(item, DownloadSpec):
                specs.append(item)
            else:
                raise TypeError(f"Expected str or DownloadSpec, got {type(item)}")

    needed = [s for s in specs if not s.already_downloaded()]
    if not needed:
        return True

    dlg = ModelDownloadDialog(needed, parent=parent, title=title)
    accepted = dlg.exec() == QDialog.Accepted
    return accepted and dlg.succeeded


# ---------------------------------------------------------------------------
# Model registry  ← edit this to add / remove models
# ---------------------------------------------------------------------------

MODEL_REGISTRY: "dict[str, DownloadSpec]" = {
    "Large": DownloadSpec(
        url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        md5="2b30654b6112c42a115563c638d238d9",
        dest_dir="checkpoints",
    ),
    "Base": DownloadSpec(
        url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        md5="ec7bd7d23d280d5e3cfa45984c02eda5",
        dest_dir="checkpoints",
    ),
    "Efficient": DownloadSpec(
        url="https://huggingface.co/yunyangx/efficient-track-anything/resolve/main/efficienttam_s_512x512.pt",
        md5="962e151a9dca3b75d8228a16e5264010",
        dest_dir="checkpoints",
    ),
    "Anime": DownloadSpec(
        url="https://huggingface.co/Zarxrax/SAM2Anime/resolve/main/sam2.1_anime_v1.pt",
        md5="ff092cd76b19e127ec021d3e28e08170",
        dest_dir="checkpoints",
    ),
    "matanyone": DownloadSpec(
        url="https://github.com/pq-yang/MatAnyone/releases/download/v1.0.0/matanyone.pth",
        md5="a50eeaa149a37509feb45e3d6b06f41d",
        dest_dir="checkpoints",
    ),
    "matanyone2": DownloadSpec(
        url="https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth",
        md5="b1d3cfbb7596ecf3b88391198427ca95",
        dest_dir="checkpoints",
    ),
    "matanyone_e": DownloadSpec(
        url="https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth",
        md5="0ec142a84f0b7f2ebc3dc15d383cd7f6",
        dest_dir="checkpoints",
    ),
    "minimax_transformer": DownloadSpec(
        url="https://huggingface.co/zibojia/minimax-remover/resolve/main/transformer/diffusion_pytorch_model.safetensors",
        md5="183c7a631e831f73f8da64c5c4d83e2f",
        dest_dir="checkpoints/minimax/transformer",
    ),
    "minimax_vae": DownloadSpec(
        url="https://huggingface.co/zibojia/minimax-remover/resolve/main/vae/diffusion_pytorch_model.safetensors",
        md5="3f80444947443d8f36c0ed2497c20c8d",
        dest_dir="checkpoints/minimax/vae",
    ),
    "videomama": DownloadSpec(
        url="https://huggingface.co/SammyLim/VideoMaMa/resolve/main/unet/diffusion_pytorch_model.safetensors",
        md5="c8d457d4d5eb90f274bd441df60c8e47",
        dest_dir="checkpoints/videomama/unet",
    ),
    "svd_vae": DownloadSpec(
        url="https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/resolve/main/vae/diffusion_pytorch_model.fp16.safetensors",
        md5="46a0af9a794fb405221988a7e2b1396b",
        dest_dir="checkpoints/videomama/vae",
    ),
    "propainter": DownloadSpec(
        url="https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth",
        md5="83e3941395917f6c1943dcf2f7655454",
        dest_dir="checkpoints/propainterx",
    ),
    "flow_completion": DownloadSpec(
        url="https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth",
        md5="2879dbdd08fa50c656ff3ff1659dd660",
        dest_dir="checkpoints/propainterx",
    ),
    "memfof": DownloadSpec(
        url="https://huggingface.co/egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH/resolve/main/model.safetensors",
        md5="17ca039b45c73b392ab77e3053fde7db",
        dest_dir="checkpoints/propainterx/memfof",
    ),
}

# Finds objects by text (sammie/text_search.py). Fixed revision, so the files cannot change
GROUNDING_DINO_FILES = []
for _name, _file_md5 in {
    "config.json": "9009c57787416b4d63885f933097ae04",
    "preprocessor_config.json": "65d0dd40d7baa90f75662b64c7b4cf4b",
    "tokenizer.json": "653b717dc3bce8f7eaf587008bf1f150",
    "tokenizer_config.json": "b071685a354889b17a760784f07ecc45",
    "special_tokens_map.json": "29ba428df177361130afa82cf0883098",
    "vocab.txt": "64800d5d8528ce344256daf115d4965e",
    "model.safetensors": "ec9209b38f372abe698b516d752cfda1",
}.items():
    MODEL_REGISTRY[f"grounding_dino/{_name}"] = DownloadSpec(
        url="https://huggingface.co/IDEA-Research/grounding-dino-base/resolve/"
            f"12bdfa3120f3e7ec7b434d90674b3396eccf88eb/{_name}",
        md5=_file_md5,
        dest_dir="checkpoints/grounding_dino",
    )
    GROUNDING_DINO_FILES.append(f"grounding_dino/{_name}")

# ---------------------------------------------------------------------------
# CLI entrypoint  —  python model_downloader.py [KEY …]
# ---------------------------------------------------------------------------
 
if __name__ == "__main__":

    # dest_dir values are relative to the app folder (the parent of this script's folder),
    # so make that the working directory no matter where the script was run from.
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    keys = sys.argv[1:]
    if keys:
        unknown = [k for k in keys if k not in MODEL_REGISTRY]
        if unknown:
            print(f"Unknown model key(s): {unknown}", file=sys.stderr)
            print(f"Available: {list(MODEL_REGISTRY)}", file=sys.stderr)
            sys.exit(1)
        specs = [MODEL_REGISTRY[k] for k in keys]
    else:
        specs = list(MODEL_REGISTRY.values())  # all models
 
    for spec in specs:
        if spec.already_downloaded():
            print(f"{spec.filename} already downloaded.")
            continue
 
        os.makedirs(spec.dest_dir, exist_ok=True)
        print(f"Downloading {spec.filename} to {spec.dest_dir}...")
 
        try:
            r = requests.get(spec.url, stream=True, timeout=(10, 60))
            r.raise_for_status()
        except requests.RequestException as exc:
            sys.exit(f"Error while downloading {spec.filename}: {exc}")
        total_size = int(r.headers.get("content-length", 0))
        t = tqdm(total=total_size, unit="iB", unit_scale=True)
        with open(spec.part_path, "wb") as f:
            try:
                for data in r.iter_content(1024 * 1024):
                    t.update(len(data))
                    f.write(data)
            except requests.RequestException as exc:
                t.close()
                f.close()
                spec.part_path.unlink(missing_ok=True)
                sys.exit(f"Error while downloading {spec.filename}: {exc}")
        t.close()
        if total_size != 0 and t.n != total_size:
            spec.part_path.unlink(missing_ok=True)
            sys.exit(f"Error while downloading {spec.filename}")
 
        actual_md5 = _md5(spec.part_path)
        if actual_md5 != spec.md5:
            spec.part_path.unlink(missing_ok=True)
            sys.exit(
                f"Checksum mismatch for {spec.filename}.\n"
                f"  Expected : {spec.md5}\n"
                f"  Got      : {actual_md5}"
            )
 
        spec.part_path.rename(spec.final_path)
 