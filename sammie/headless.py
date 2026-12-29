# sammie/headless.py
"""
Runs one clip without the interface: load, select, track, matte and export.

    python -m sammie.headless job.json

The job is a JSON file:

    input         Video, or .sammie project. Only read.
    session_dir   Folder for the temporary files. It must not exist, and it is deleted at the end.
    output_dir    Existing folder for the mattes, white over black.
    output_name   Base name of the mattes: <output_name>.0000.png and so on.
    outputs       One or more of these, each in its own folder. By default ["combined"]:
                      combined   8-bit RGB PNG with all objects together, in combined/
                      separate   The same for each object, in object_0/, object_1/...
                      exr        16-bit float EXR in exr/, with all objects together in RGB and
                                 a layer for each one, Object_0.Y, Object_1.Y...
    selection     What to select when the input has no saved points (null if it always has them):
                      text       "person, red car". Or a list of texts: each one is only searched if the
                                 selection with the previous ones was not clear.
                      objects    "all", "largest", or a number for that many of the best matches
                      expected   How many objects there should be, or null for any number
                      threshold  Minimum score, 0 to 1
    points        Points to use instead of the saved ones or the text, as in the "points" of a
                  result: {"frame", "object_id", "positive", "x", "y", "box" (optional)}
    settings      Session settings to change, such as {"sam_model": "Large", "grow": 18}.
    preview_path  Optional .jpg that shows the selection.
    detect_only   true to only make the selection and its preview, which takes seconds.

With --check the job is only checked, which is instant, and the status is complete or error.

Standard output only has JSON messages, one per line: "progress" ones, and a last "result" with
a status. The usual text output goes to standard error. When a text was searched, the "points" of
the result are the ones that were found, also if they need a review. Status and exit code:

    complete   0
    error      1
    review     3    The selection is not clear, so nothing was rendered. See "reason".
    cancelled  130  By SIGINT or SIGTERM or, with --cancel-on-eof, by closing standard input.
"""
import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

EXIT_CODES = {"complete": 0, "error": 1, "review": 3, "cancelled": 130}
SAMPLED_FRAMES = 5   # frames searched in each clip
SCORE_MARGIN = 0.1   # a later frame is only preferred if its average score is this much better
OUTPUTS = ("combined", "separate", "exr")
MAX_OBJECTS = 21     # object IDs are 0 to 20
PREVIEW_WIDTH = 960
NUMBER = (int, float)

# Session settings that a job can change: allowed values, or (type, minimum, maximum)
SETTINGS = {
    "sam_model": {"Base", "Large", "Efficient", "Anime"},
    "holes": (int, 0, 100000), "dots": (int, 0, 100000), "border_fix": (int, 0, 1000),
    "close_gaps": (int, 0, 1000), "grow": (int, -1000, 1000),
    "matany_model": {"MatAnyone", "MatAnyone2", "MatAnyone-E", "VideoMaMa"},
    "matany_grow": (int, -1000, 1000), "matany_gamma": (NUMBER, 0.01, 100),
    "matany_res": (int, 0, 16384), "matany_overlap": (int, 0, 64), "matany_chunk": (int, 1, 256),
    "matany_combined": {True, False},
}

_cancel = threading.Event()
_events = None  # the real standard output


class JobError(Exception):
    """The job cannot be done. The message is for the user."""


class Cancelled(Exception):
    pass


class NeedsReview(Exception):
    """The selection is not clear enough to render."""


def _emit(event, **values):
    _events.write(json.dumps({"event": event, **values}, ensure_ascii=False) + "\n")
    _events.flush()


def _check_cancelled():
    if _cancel.is_set():
        raise Cancelled()


# ---------------------------------------------------------------------------
# Replacements for the interface
# ---------------------------------------------------------------------------

class _Progress:
    """Stands in for QProgressDialog: reports the progress of the current stage and cancels it."""
    stage = "loading"
    _last = None

    def __init__(self, text="", cancel_text="", minimum=0, maximum=100, parent=None):
        self.minimum, self.total = minimum, max(1, maximum - minimum)

    def setValue(self, value):
        value = (value - self.minimum) * 100 // self.total
        if (_Progress.stage, value) != _Progress._last:
            _Progress._last = (_Progress.stage, value)
            _emit("progress", stage=_Progress.stage, percent=max(0, min(int(value), 100)))

    def wasCanceled(self):
        return _cancel.is_set()

    def _ignore(self, *args, **kwargs):
        pass

    setWindowTitle = setWindowModality = setAutoClose = setMinimumDuration = _ignore
    setCancelButton = setLabelText = show = close = _ignore


class _Window:
    """Stands in for the main window, which is told the current frame."""

    class frame_slider:
        @staticmethod
        def setValue(value):
            pass


def _stage(name):
    _check_cancelled()
    _Progress.stage = name
    _emit("progress", stage=name, percent=0)


def _show_message(parent_widget, title, message, type):
    raise JobError(f"{title}: {message}")


def _ensure_models(models, parent=None, title=None):
    """Download missing models with the command line downloader."""
    from sammie.model_downloader import MODEL_REGISTRY
    keys = [models] if isinstance(models, str) else list(models)
    missing = [key for key in keys if not MODEL_REGISTRY[key].already_downloaded()]
    if missing:
        _emit("progress", stage="downloading", percent=0)
        process = subprocess.Popen([sys.executable, "-m", "sammie.model_downloader", *missing],
                                   stdin=subprocess.DEVNULL)
        try:
            while process.poll() is None:
                _check_cancelled()
                _cancel.wait(0.2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise JobError(f"Could not download the models: {', '.join(missing)}. See the log.")
    return True


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------

def _is(value, kind):
    return isinstance(value, kind) and not isinstance(value, bool)


def check_job(job):
    """Raise JobError if the job is not valid."""
    if not isinstance(job, dict):
        raise JobError("The job must be a JSON object")
    unknown = set(job) - {"input", "session_dir", "output_dir", "output_name", "outputs", "selection",
                          "points", "settings", "preview_path", "detect_only"}
    if unknown:
        raise JobError(f"Unknown keys in the job: {', '.join(sorted(unknown))}")

    required = ["input", "session_dir"] + ([] if job.get("detect_only") else ["output_dir", "output_name"])
    for key in required:
        if not isinstance(job.get(key), str) or not job[key]:
            raise JobError(f"The job needs {key}")
    for key in ("input", "session_dir", "output_dir", "preview_path"):
        if job.get(key) and not os.path.isabs(job[key]):
            raise JobError(f"{key} must be an absolute path")
    if not os.path.isfile(job["input"]):
        raise JobError(f"File not found: {job['input']}")
    if os.path.lexists(job["session_dir"]):  # it will be deleted, so never take one that exists
        raise JobError(f"session_dir already exists: {job['session_dir']}")
    if not job.get("detect_only"):
        if not os.path.isdir(job["output_dir"]):
            raise JobError(f"output_dir does not exist: {job['output_dir']}")
        if os.path.basename(job["output_name"]) != job["output_name"]:
            raise JobError("output_name must not have folders")

    outputs = job.get("outputs", ["combined"])
    if not isinstance(outputs, list) or not outputs or any(name not in OUTPUTS for name in outputs):
        raise JobError(f"outputs must be a list with one or more of: {', '.join(OUTPUTS)}")

    selection = job.get("selection")
    if selection is not None:
        if not isinstance(selection, dict) or set(selection) - {"text", "objects", "expected", "threshold"}:
            raise JobError("selection can only have text, objects, expected and threshold")
        texts = selection_texts(selection)
        if not texts or not all(isinstance(text, str) and text.strip(" .,") for text in texts):
            raise JobError("selection needs a text, or a list of them")
        objects = selection.get("objects", "all")
        if objects not in ("all", "largest") and not (_is(objects, int) and 1 <= objects <= MAX_OBJECTS):
            raise JobError(f"selection.objects must be all, largest or a number from 1 to {MAX_OBJECTS}")
        expected = selection.get("expected")
        if expected is not None and not (_is(expected, int) and expected >= 1):
            raise JobError("selection.expected must be a whole number from 1, or null")
        threshold = selection.get("threshold", 0.35)
        if not (_is(threshold, NUMBER) and 0 < threshold < 1):
            raise JobError("selection.threshold must be between 0 and 1")

    if job.get("points") is not None:
        check_points(job["points"])

    check_settings(job.get("settings") or {})


def check_settings(settings):
    """Raise JobError if a setting does not exist or its value is not valid."""
    if not isinstance(settings, dict):
        raise JobError("settings must be a JSON object")
    for key, value in settings.items():
        rule = SETTINGS.get(key)
        if rule is None:
            raise JobError(f"Unknown setting: {key}. Available: {', '.join(SETTINGS)}")
        if isinstance(rule, set):
            valid = isinstance(value, type(next(iter(rule)))) and value in rule
        else:
            valid = _is(value, rule[0]) and rule[1] <= value <= rule[2]
        if not valid:
            raise JobError(f"Invalid value for {key}: {value!r}")


def selection_texts(selection):
    text = selection.get("text")
    return text if isinstance(text, list) else [text]


def check_points(points):
    """Raise JobError if a list of points is not valid."""
    if not isinstance(points, list) or not points:
        raise JobError("points must be a list with at least one point")
    for p in points:
        if not isinstance(p, dict) or set(p) - {"box"} != {"frame", "object_id", "positive", "x", "y"}:
            raise JobError("Each point needs frame, object_id, positive, x and y, and it can have a box")
        box = p.get("box", [0, 0, 0, 0])
        if not (_is(p["frame"], int) and p["frame"] >= 0 and _is(p["object_id"], int)
                and 0 <= p["object_id"] < MAX_OBJECTS and isinstance(p["positive"], bool)
                and all(_is(p[key], NUMBER) for key in "xy")
                and isinstance(box, list) and len(box) == 4 and all(_is(value, NUMBER) for value in box)):
            raise JobError(f"Invalid point: {p}")


def sample_frames(first, last, count=SAMPLED_FRAMES):
    """Frame numbers spread over a clip, starting with the first one."""
    if count < 2 or last <= first:
        return [first]
    return sorted({first + round(i * (last - first) / (count - 1)) for i in range(count)})


def choose_objects(found, objects):
    """Apply selection.objects to the detections of a frame, which come best first."""
    if objects == "all":
        return found
    if objects == "largest":
        return sorted(found, key=lambda d: -int(d["mask"].sum()))[:1]
    return found[:objects]


def choose_frame(found_per_frame, expected):
    """
    Choose the frame to select on, from a list of (frame, detections) in order: the first one,
    unless others are clearly better. Something is often "found" in black or blurry frames, with
    a low score, before the real objects appear.
    Returns the index in the list and a list of warnings, or raises NeedsReview.
    """
    counts = ", ".join(f"frame {frame}: {len(found)}" for frame, found in found_per_frame)
    if not any(found for _, found in found_per_frame):
        raise NeedsReview(f"Nothing was found ({counts})")
    scores = {i: sum(d["score"] for d in found) / len(found) for i, (_, found) in enumerate(found_per_frame)
              if found and expected in (None, len(found))}
    if not scores:
        raise NeedsReview(f"Expected {expected} object(s) but found another number ({counts})")
    index = next(i for i in scores if scores[i] >= max(scores.values()) - SCORE_MARGIN)
    if len(found_per_frame[index][1]) > MAX_OBJECTS:
        raise NeedsReview(f"More than {MAX_OBJECTS} objects were found ({counts})")
    warnings = []
    if len({len(found) for _, found in found_per_frame}) > 1:
        warnings.append(f"The number of objects changes along the clip ({counts}). "
                        f"Only the ones in frame {found_per_frame[index][0]} are selected")
    return index, warnings


class Job:
    def __init__(self, job):
        self.job = job
        self.selection = job.get("selection")
        self.is_project = job["input"].lower().endswith(".sammie")
        self.window = _Window()
        self.result = {"warnings": []}

        # These have to be set before importing the modules that use them
        from sammie import core, settings_manager
        core.set_temp_dir(job["session_dir"])
        self.settings = settings_manager.initialize_settings(job["session_dir"])
        # The defaults that the user has in the app must not change the result of a job
        force_cpu = self.settings.get_app_setting("force_cpu", False)
        self.settings.app_settings = settings_manager.ApplicationSettings(force_cpu=force_cpu)
        self.settings.create_new_session(job["input"])

        from sammie import matting, sammie
        for module in (sammie, matting):
            module.QProgressDialog = _Progress
            module.ensure_models = _ensure_models
            module.show_message_dialog = _show_message
        self.core, self.sammie, self.matting = core, sammie, matting
        self.points = core.PointManager()
        self.sam = None

    # ---- Steps ----

    def run(self):
        self.apply_settings()  # fails early if a setting is wrong, and gives new sessions their values
        if self.job.get("detect_only"):
            self.detect_only()
        else:
            self.render()
        return self.result

    def used_settings(self):
        return {key: self.settings.get_session_setting(key) for key in SETTINGS}

    def apply_settings(self):
        for key, value in (self.job.get("settings") or {}).items():
            if not self.settings.set_session_setting(key, value):
                raise JobError(f"This version of Sammie does not have the setting {key}")

    def detect_only(self):
        _stage("loading")
        if self.job.get("points"):
            self.detect_job_points()
            return
        if self.is_project:
            first, points = self.extract_project_sample()
        else:
            points, frames, (width, height) = [], self.extract_video_sample(), self.video_size
            self.result.update(total_frames=self.video_frames, width=width, height=height)
        if points:
            self.result["source"] = "points"
            self.result["objects"] = [{"id": i} for i in sorted({p["object_id"] for p in points})]
            self.preview_points(first, points)
            return
        if self.is_project:
            frames = first
        self.check_selection()
        self.load_segmentation()
        self.select(frames)

    def detect_job_points(self):
        """Preview the points of the job on the first frame that has them."""
        points = self.job["points"]
        first = min(p["frame"] for p in points)
        if self.is_project:
            self.extract_project_sample([first])
        else:
            self.extract_video_sample([first])
            width, height = self.video_size
            self.result.update(total_frames=self.video_frames, width=width, height=height)
        self.use_points(points)
        self.load_segmentation()
        self.core.VideoInfo.total_frames = 1  # only that frame was extracted
        self.sam.initialize_predictor()
        self.sam.replay_points([{**p, "frame": 0} for p in points if p["frame"] == first])
        self.preview_points(first, points)

    def use_points(self, points):
        self.points.points = list(points)
        self.result["source"] = "points"
        self.result["objects"] = [{"id": i} for i in sorted({p["object_id"] for p in points})]

    def check_selection(self):
        if self.selection is None:
            raise NeedsReview("The input has no saved points and the job has no text to search for")

    def render(self):
        _stage("loading")
        core, sammie = self.core, self.sammie
        if self.is_project:
            try:
                sammie.load_project(self.job["input"], self.window)
            except (zipfile.BadZipFile, OSError) as e:
                raise JobError(f"The project could not be opened: {e}") from e
            self.settings.load_session_settings()
            self.apply_settings()  # over the ones in the project
            os.makedirs(core.frames_dir, exist_ok=True)
            os.makedirs(core.mask_dir, exist_ok=True)
            sammie.restore_video_info()
            self.points.points = self.settings.load_points() or []
        else:
            try:
                frame_count = sammie.load_video(self.job["input"], self.window)
            except Exception as e:
                raise JobError(f"The video could not be read: {e}") from e
            _check_cancelled()
            if frame_count:
                info = core.VideoInfo
                self.settings.update_video_info(info.width, info.height, info.fps, info.total_frames,
                                                info.color_space, self.job["input"], info.pixel_aspect)
        total = core.VideoInfo.total_frames
        if not total:
            raise JobError("The input has no frames")
        self.settings.save_session_settings()
        self.result.update(total_frames=total, width=core.VideoInfo.width, height=core.VideoInfo.height)

        points = self.job.get("points") or self.points.points
        if points:
            if max(p["frame"] for p in points) >= total:
                raise JobError(f"There are points after the last frame ({total - 1})")
            self.use_points(points)
        else:
            self.check_selection()
        self.load_segmentation()
        self.sam.initialize_predictor()
        start, end, _ = core.get_frame_range()
        select_frame = None
        if not points:
            select_frame = self.select([(n, n) for n in sample_frames(start, end)], initialized=True)
        self.track(select_frame, start, end)
        if self.points_from_project():
            frame = min(p["frame"] for p in self.points.points)
            self.write_preview(core.load_base_frame(frame), self.saved_masks(frame))
        self.sam.unload_segmentation_model()
        self.matte()
        self.export(start, end)

    def points_from_project(self):
        return self.result.get("source") == "points"

    def load_segmentation(self):
        _stage("loading_models")
        self.core.DeviceManager.setup_device()
        self.sam = self.sammie.SamManager()
        if not self.sam.load_segmentation_model(parent_window=self.window):
            raise JobError("The segmentation model could not be loaded")

    def select(self, frames, initialized=False):
        """
        Search the frames, a list of (frame number in the session, frame number in the clip),
        and add the points of the chosen one. Returns its number in the clip.
        """
        self.sam.ensure_text_search_available(self.window)
        _stage("selecting")
        core = self.core
        if not initialized:
            self.sam.initialize_predictor()

        self.result["source"] = "text"
        images = [core.load_base_frame(number) for number, _ in frames]
        for (_, clip_frame), image in zip(frames, images):
            if image is None:
                raise JobError(f"Frame {clip_frame} is missing")
        texts = selection_texts(self.selection)
        unclear = []  # (frame, detections) with most objects for each text that did not work, and why
        for t, text in enumerate(texts):
            found_per_frame = []
            for i, (number, clip_frame) in enumerate(frames):
                _check_cancelled()
                found = self.sam.find_by_text(number, images[i], text, unused_object_id=0,
                                              threshold=self.selection.get("threshold", 0.35))
                found_per_frame.append((clip_frame, found))
                _Progress().setValue((t * len(frames) + i + 1) * 100 // (len(frames) * len(texts)))
            try:
                index, warnings = choose_frame(found_per_frame, self.selection.get("expected"))
            except NeedsReview as e:
                best = max(range(len(frames)), key=lambda i: len(found_per_frame[i][1]))
                unclear.append((best, found_per_frame[best][1], f"{text}: {e}" if len(texts) > 1 else str(e)))
            else:
                self.result["text"] = text
                break
        core.DeviceManager.clear_cache()
        if len(unclear) == len(texts):
            # Show the frame with most objects, to help to see what happened
            best, found, _ = max(unclear, key=lambda item: len(item[1]))
            self.write_preview(images[best], [d["mask"] for d in found])
            self.result["points"] = [
                {"frame": frames[best][1], "object_id": i, "positive": True, "x": d["point"][0],
                 "y": d["point"][1], "box": list(d["box"])} for i, d in enumerate(found[:MAX_OBJECTS])]
            raise NeedsReview(". ".join(reason for _, _, reason in unclear))
        frame, found = found_per_frame[index]
        chosen = choose_objects(found, self.selection.get("objects", "all"))
        self.write_preview(images[index], [d["mask"] for d in chosen])
        self.result["warnings"] += warnings
        self.result["selected_frame"] = frame
        self.result["objects"] = [
            {"id": i, "label": d["label"], "score": round(d["score"], 3), "box": d["box"],
             "area": round(float(d["mask"].mean()), 4)} for i, d in enumerate(chosen)]
        for object_id, d in enumerate(chosen):
            self.points.add_point(frame, object_id, True, *d["point"], box=d["box"])
        self.result["points"] = self.points.get_all_points()
        return frame

    def track(self, select_frame, start, end):
        _stage("tracking")
        points = self.points.get_all_points()
        self.sam.replay_points(points)
        # Errors in replay_points are only printed
        for frame, object_id in {(p["frame"], p["object_id"]) for p in points if start <= p["frame"] <= end}:
            path = os.path.join(self.core.mask_dir, f"{frame:05d}", f"{object_id}.png")
            if not os.path.exists(path):
                raise JobError(f"Object {object_id} could not be segmented in frame {frame}. See the log.")
        if select_frame is None:  # as the Track Objects button does
            self.sam.track_objects(self.window)
        else:
            if select_frame > start:
                self.sam.track_backward(self.window, select_frame)
                _check_cancelled()
            self.sam.track_forward(self.window, select_frame)
        _check_cancelled()

    def matte(self):
        self.result["settings"] = self.used_settings()
        _stage("loading_models")
        manager = self.matting.create_matting_manager()
        if manager.BACKEND == "videomama" and self.core.DeviceManager.get_device().type == "cpu":
            raise JobError("VideoMaMa is not supported on CPU")
        if not manager.load_matting_model(parent_window=self.window):
            raise JobError("The matting model could not be loaded. See the log.")
        manager._confirm_start_frames = self.accept_start_frames
        _stage("matting")
        combined = self.settings.get_session_setting("matany_combined", False)
        done = manager.run_matting(self.points.points, parent_window=self.window, combined=combined)
        _check_cancelled()
        if not done:
            raise JobError("Matting failed. See the log.")

    def accept_start_frames(self, object_ids, start_frames, left_out, start, end, combined_keyframes, window):
        """Stands in for the question about the objects without points in the range: go on, with a warning."""
        used = [i for i in object_ids if i not in left_out and (combined_keyframes is not None or i in start_frames)]
        missing = sorted({*object_ids, *left_out} - set(used))
        if used:
            self.result["warnings"].append(f"No points between frames {start} and {end}, so matting starts "
                                           f"from the tracked mask, for object(s) {', '.join(map(str, used))}")
        if missing:
            self.result["warnings"].append(f"Not matted, because they have no usable mask between frames {start} "
                                           f"and {end}: object(s) {', '.join(map(str, missing))}")
        return True

    def export(self, start, end):
        import cv2
        import numpy as np
        _stage("exporting")
        core = self.core
        info = core.VideoInfo
        points = self.points.get_all_points()
        object_ids = {p["object_id"] for p in points if start <= p["frame"] <= end}
        view = {"view_mode": "Matting-Matte"}
        all_ids = sorted({p["object_id"] for p in points})
        wanted = self.job.get("outputs", ["combined"])
        split = "separate" in wanted or "exr" in wanted
        name = self.job["output_name"]
        folders = (["combined"] if "combined" in wanted else []) + (
            [f"object_{i}" for i in all_ids] if "separate" in wanted else []) + (
            ["exr"] if "exr" in wanted else [])
        for folder in folders:
            os.mkdir(os.path.join(self.job["output_dir"], folder))
        finished, empty = [], []

        def matte(frame, object_id=None):
            image = self.sammie.update_image(frame, view, points, return_numpy=True, object_id_filter=object_id)
            if image is None:
                what = "The matte" if object_id is None else f"The matte of object {object_id}"
                raise JobError(f"{what} in frame {frame} could not be made")
            return image

        def write_png(folder, base, frame, image):
            path = os.path.join(self.job["output_dir"], folder, f"{base}.{frame:04d}.png")
            core.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 4])

        def write(frame):
            _check_cancelled()
            if start <= frame <= end:
                names = set(core.list_matte_ids(frame))
                if core.COMBINED_OBJECT_ID not in names and not object_ids <= names:
                    raise JobError(f"Frame {frame} has no matte. See the log.")
                image = matte(frame)
                objects = {i: matte(frame, i) for i in all_ids} if split else {}
                if not image.any():
                    empty.append(frame)
            else:  # outside the in and out points
                image = np.zeros((info.height, info.width, 3), np.uint8)
                objects = dict.fromkeys(all_ids, image)
            if "combined" in wanted:
                write_png("combined", name, frame, image)
            if "separate" in wanted:
                for i, object_image in objects.items():
                    write_png(f"object_{i}", f"{name}_object_{i}", frame, object_image)
            if "exr" in wanted:
                channels = dict.fromkeys("RGB", image[:, :, 0])
                channels.update({f"Object_{i}.Y": o[:, :, 0] for i, o in objects.items()})
                self.write_exr(os.path.join(self.job["output_dir"], "exr", f"{name}.{frame:04d}.exr"), channels,
                               core.VideoInfo.pixel_aspect)
            finished.append(frame)

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            futures = [pool.submit(write, frame) for frame in range(info.total_frames)]
            try:
                for i, future in enumerate(futures):
                    future.result()
                    _Progress().setValue((i + 1) * 100 // len(futures))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        self.result["outputs"] = folders
        self.result["frames_written"] = len(finished)
        self.result["empty_frames"] = sorted(empty)
        if len(empty) == end - start + 1:
            raise NeedsReview("All the mattes are empty")
        if empty:
            self.result["warnings"].append(f"{len(empty)} frame(s) have an empty matte, from frame {min(empty)}")

    @staticmethod
    def write_exr(path, channels, pixel_aspect="1"):
        """Write 8-bit channels as 16-bit float, 0 to 1."""
        import Imath
        import numpy as np
        import OpenEXR
        height, width = channels["R"].shape
        header = OpenEXR.Header(width, height)
        header["channels"] = dict.fromkeys(channels, Imath.Channel(Imath.PixelType(Imath.PixelType.HALF)))
        header["compression"] = Imath.Compression(Imath.Compression.ZIPS_COMPRESSION)
        header["pixelAspectRatio"] = float(Fraction(pixel_aspect))
        output = OpenEXR.OutputFile(path, header)
        try:
            output.writePixels({k: (v.astype(np.float32) / 255).astype(np.float16).tobytes()
                                for k, v in channels.items()})
        finally:
            output.close()

    # ---- Samples for detect_only ----

    def extract_video_sample(self, wanted_frames=None):
        """Save some frames of the video as the frames of the session. Returns the list for select()."""
        import av
        core = self.core
        os.makedirs(core.frames_dir)
        os.makedirs(core.mask_dir)
        frames = []
        try:
            with av.open(self.job["input"]) as container:
                if not container.streams.video:
                    raise JobError("The file has no video")
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                self.video_size = (stream.width, stream.height)
                rate = stream.average_rate or stream.guessed_rate or stream.base_rate
                duration = stream.duration * stream.time_base if stream.duration else (
                    container.duration / av.time_base if container.duration else 0)
                self.video_frames = stream.frames or (round(float(duration) * float(rate)) if rate else 0)
                origin = stream.start_time or 0
                for target in wanted_frames or sample_frames(0, max(0, self.video_frames - 1)):
                    _check_cancelled()
                    wanted = origin
                    if target:
                        wanted += round(target / rate / stream.time_base)
                        container.seek(wanted, stream=stream)
                    image = None
                    for frame in container.decode(stream):
                        image = frame
                        if frame.pts is None or frame.pts >= wanted:
                            break
                    if image is None:
                        continue  # some files report more frames than they have
                    image = self.sammie.video_frame_to_bgr(image, stream)
                    self.video_size = (image.shape[1], image.shape[0])  # it may be rotated
                    core.imwrite(os.path.join(core.frames_dir, f"{len(frames):05d}.png"), image)
                    frames.append((len(frames), target))
        except (av.error.FFmpegError, OSError) as e:
            raise JobError(f"The video could not be read: {e}") from e
        if not frames:
            raise JobError("The input has no frames")
        return frames

    def extract_project_sample(self, wanted_frames=None):
        """
        Extract only what is needed from a project. Returns (first frame with points, points)
        if it has points, or (the list for select(), []) if not or for the wanted frames.
        """
        core = self.core
        os.makedirs(core.frames_dir)
        os.makedirs(core.mask_dir)
        try:
            with zipfile.ZipFile(self.job["input"]) as archive:
                names = {name.replace("\\", "/"): name for name in archive.namelist()}

                def extract(name, path):
                    with archive.open(names[name]) as source, open(path, "wb") as target:
                        shutil.copyfileobj(source, target)

                for name in ("session_settings.conf", "session_settings.json"):
                    if name in names:
                        extract(name, self.settings.session_settings_file)
                        self.settings.load_session_settings()
                        self.apply_settings()
                        break
                images = sorted(name for name in names if name.startswith("frames/") and not name.endswith("/"))
                if not images:
                    raise JobError("The project has no frames")
                points = [] if wanted_frames or "points.json" not in names else json.loads(
                    archive.read(names["points.json"]))
                core.VideoInfo.total_frames = len(images)
                start, end, _ = core.get_frame_range()
                self.result.update(total_frames=len(images),
                                   width=self.settings.get_session_setting("video_width"),
                                   height=self.settings.get_session_setting("video_height"))
                wanted = wanted_frames or (
                    [min(p["frame"] for p in points)] if points else sample_frames(start, end))
                frames = []
                for frame in wanted:
                    name = images[frame]
                    extract(name, os.path.join(core.frames_dir, f"{len(frames):05d}{os.path.splitext(name)[1]}"))
                    frames.append((len(frames), frame))
                if not points:
                    return frames, []
                folder = os.path.join(core.mask_dir, "00000")
                os.makedirs(folder)
                for name in names:
                    if name.startswith(f"masks/{wanted[0]:05d}/") and name.endswith(".png"):
                        extract(name, os.path.join(folder, os.path.basename(name)))
                return wanted[0], points
        except (zipfile.BadZipFile, OSError, KeyError, IndexError, ValueError, TypeError) as e:
            raise JobError(f"The project could not be opened: {e}") from e

    # ---- Previews ----

    def saved_masks(self, number):
        """Masks of the objects in a frame of the session."""
        import cv2
        folder = os.path.join(self.core.mask_dir, f"{number:05d}")
        names = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
        masks = [cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE) for name in names]
        return [mask > 0 for mask in masks if mask is not None]

    def preview_points(self, frame, points):
        self.result["selected_frame"] = frame
        self.write_preview(self.core.load_base_frame(0), self.saved_masks(0),
                           [p for p in points if p["frame"] == frame])

    def write_preview(self, image, masks, points=()):
        """Write a small image with the masks in color, and the points if any."""
        path = self.job.get("preview_path")
        if not path or image is None:
            return
        import cv2
        import numpy as np
        scale = min(1.0, PREVIEW_WIDTH / image.shape[1])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        canvas = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        for i, mask in enumerate(masks):
            mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
            color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[i * 67 % 180, 230, 255]]]), cv2.COLOR_HSV2RGB)[0, 0])
            canvas[mask > 0] = (canvas[mask > 0] * 0.5 + np.array(color) * 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 2)
        for p in points:
            color = (0, 255, 0) if p["positive"] else (255, 0, 0)
            cv2.circle(canvas, (round(p["x"] * scale), round(p["y"] * scale)), 5, color, -1, cv2.LINE_AA)
        self.core.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def run_job(job):
    """Returns the result, with its status."""
    created_session = False
    runner = None
    try:
        check_job(job)
        created_session = True
        os.makedirs(os.path.dirname(job["session_dir"]), exist_ok=True)
        runner = Job(job)
        return {"status": "complete", **runner.run()}
    except (Cancelled, KeyboardInterrupt):
        return {"status": "cancelled"}
    except NeedsReview as e:
        return {"status": "review", **(runner.result if runner else {}), "reason": str(e)}
    except Exception as e:
        if _cancel.is_set():
            return {"status": "cancelled"}
        traceback.print_exc()
        return {"status": "error", "reason": str(e) or type(e).__name__}
    finally:
        if created_session:
            if runner is not None and runner.sam is not None:
                runner.sam.close_frame_loader()  # it still reads from the folder
            for folder in (job["session_dir"], job["session_dir"] + ".loading"):
                shutil.rmtree(folder, ignore_errors=True)


def check_only(job):
    try:
        check_job(job)
        # A project may have its own points and not need this
        if not job["input"].lower().endswith(".sammie") and not job.get("points"):
            if job.get("selection") is None:
                raise JobError("A video needs a selection or points")
            if importlib.util.find_spec("transformers") is None:
                raise JobError("Text search is not installed. Run the installer again, choose "
                               "Reinstall/Repair and answer yes to text search.")
        return {"status": "complete"}
    except JobError as e:
        return {"status": "error", "reason": str(e)}


def _cancel_on_eof():
    while sys.stdin.buffer.read(1024):
        pass
    _cancel.set()


def main():
    global _events
    parser = argparse.ArgumentParser(prog="python -m sammie.headless",
                                     description="Run one clip without the interface. See the start of this file.")
    parser.add_argument("job", help="JSON file with the job, or - to read it as one line of standard input")
    parser.add_argument("--check", action="store_true", help="Only check that the job is valid")
    parser.add_argument("--cancel-on-eof", action="store_true", help="Cancel when standard input is closed")
    args = parser.parse_args()

    # Keep the messages apart from what the app and its libraries print
    _events = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: _cancel.set())

    try:
        if args.job == "-":
            job = json.loads(sys.stdin.buffer.readline())
        else:
            with open(args.job, encoding="utf-8") as f:
                job = json.load(f)
    except (OSError, ValueError) as e:
        result = {"status": "error", "reason": f"The job could not be read: {e}"}
    else:
        if args.cancel_on_eof and not args.check:
            threading.Thread(target=_cancel_on_eof, daemon=True).start()
        # The models are looked for in the application folder
        os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        result = check_only(job) if args.check else run_job(job)

    _emit("result", **result)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(EXIT_CODES[result["status"]])  # do not wait for the threads of the libraries


if __name__ == "__main__":
    main()
