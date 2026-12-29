# sammie/sammie.py
import cv2
import os
import numpy as np
import shutil
import re
import zipfile
import threading
import queue
import multiprocessing
import av
from fractions import Fraction
from tqdm import tqdm
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt, QEventLoop
from PySide6.QtWidgets import QProgressDialog, QApplication, QMessageBox
from sam2.build_sam import build_sam2_video_predictor
from sammie import core, text_search
from sammie.smooth import run_smoothing_model, prepare_smoothing_model
from sammie.duplicate_frame_handler import replace_similar_matte_frames, restore_backup_mattes
from sammie.settings_manager import get_settings_manager
from sammie.gui_widgets import show_message_dialog
from sammie.model_downloader import ensure_models, GROUNDING_DINO_FILES

smoothing_model = None  # global variable needed to avoid complexity of passing the model around

# .........................................................................................
# SAM2 / EfficientTAM segmentation
# .........................................................................................

class SamManager(core.CallbackMixin):
    def __init__(self):
        super().__init__()
        self.model = None
        self.loaded_model_name = None
        self._released = False  # whether the model waits outside the VRAM until it is used
        self.predictor = None
        self.inference_state = None
        self.propagated = False  # whether we have propagated the masks
        self.deduplicated = False  # whether we have deduplicated the masks

    @property
    def predictor(self):
        if self._released:
            self._released = False
            print("Loading the segmentation model again")
            self.load_model_to_device()
        return self._predictor

    @predictor.setter
    def predictor(self, predictor):
        self._released = False
        self._predictor = predictor

    def release_memory_until_used(self):
        """Free the VRAM for another program. The model comes back by itself when it is needed."""
        self.offload_model_to_cpu()
        self._released = self._predictor is not None and core.DeviceManager.get_device().type != 'cpu'

    def ensure_text_search_available(self, parent_window=None):
        """Check that find_by_text() can run, downloading the detector if it is missing"""
        if not text_search.is_installed():
            show_message_dialog(parent_window, title="Not Installed", message=text_search.INSTALL_HINT, type="warning")
            return False
        return ensure_models(GROUNDING_DINO_FILES, parent=parent_window)

    def find_by_text(self, frame_number, image, text, unused_object_id, **kwargs):
        """Find objects in a frame from a description, without changing any tracking data.
        See text_search.find_with_grounding_dino() for the result."""
        return text_search.find_with_grounding_dino(
            image, text, core.DeviceManager.get_device(),
            mask_from_box=lambda box: self._preview_prompts(frame_number, unused_object_id, None, None, box),
            **kwargs)

    @property
    def ready(self):
        """True if a model is loaded and prepared for the current video"""
        return self._predictor is not None and self.inference_state is not None

    def load_segmentation_model(self, model=None, parent_window=None):
        if model is None:
            settings_mgr = get_settings_manager()
            sam_model = settings_mgr.get_session_setting("sam_model", "Base")
        else:
            sam_model = model
        core.DeviceManager.clear_cache()
        device = core.DeviceManager.get_device()
        if sam_model == "Large":
            print("Loaded SAM2 Large model")
            checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
            model_cfg = "./configs/sam2.1/sam2.1_hiera_l.yaml"
        elif sam_model == "Base":
            print("Loaded SAM2 Base model")
            checkpoint = "./checkpoints/sam2.1_hiera_base_plus.pt"
            model_cfg = "./configs/sam2.1/sam2.1_hiera_b+.yaml"
        elif sam_model == "Efficient":
            print("Loaded EfficientTAM 512x512 model")
            checkpoint = "./checkpoints/efficienttam_s_512x512.pt"
            model_cfg = "./configs/sam2.1/efficienttam_s_512x512.yaml"
        elif sam_model == "Anime":
            print("Loaded SAM2 Anime model")
            checkpoint = "./checkpoints/sam2.1_anime_v1.pt"
            model_cfg = "./configs/sam2.1/sam2.1_hiera_b+.yaml"

        # Check if files exist
        if not ensure_models(sam_model, parent=parent_window):
            return False

        self.predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
        self.loaded_model_name = sam_model
        return True  # model loaded successfully

    def unload_segmentation_model(self):
        """Unload the SAM model and clear cache"""
        self.close_frame_loader()
        self.predictor = None
        self.loaded_model_name = None
        self.inference_state = None
        core.DeviceManager.clear_cache()
        print("Unloaded Segmentation model")

    def offload_model_to_cpu(self):
        """Offload SAM2 model to CPU to free VRAM"""
        device = core.DeviceManager.get_device()
        if device.type == 'cpu':
            return  # Already on CPU, nothing to do

        self._released = False
        if self._predictor is not None:
            self._predictor.to('cpu')
            core.DeviceManager.clear_cache()

    def load_model_to_device(self):
        """Load SAM2 model back to the active device"""
        device = core.DeviceManager.get_device()
        if device.type == 'cpu':
            return  # Already on CPU, nothing to do

        self._released = False
        if self._predictor is not None:
            self._predictor.to(device)

    def close_frame_loader(self):
        """Stop background frame reads. Call before frame files are replaced."""
        if self.inference_state is not None:
            close = getattr(self.inference_state["images"], "close", None)
            if close is not None:
                close()

    def initialize_predictor(self):
        self.close_frame_loader()
        self.inference_state = None
        if self.predictor is None:
            return  # no model, e.g. its download was cancelled; loading one calls this again
        self.inference_state = self.predictor.init_state(
            video_path=core.frames_dir, async_loading_frames=True, offload_video_to_cpu=True
        )

    def _clear_frame_if_tracked(self, object_id, frame_number):
        """Reset frame_number to a blank slate if it is been tracked,
        so new points generate a segment without using any memory from other frames
        """
        obj_idx = self.inference_state["obj_id_to_idx"].get(object_id)
        if obj_idx is None:
            return
        tracked = self.inference_state["frames_tracked_per_obj"][obj_idx]
        if frame_number not in tracked:
            return
        self.predictor.clear_all_prompts_in_frame(
            self.inference_state, frame_number, object_id, need_output=False
        )
        tracked.pop(frame_number, None)
        for d in (self.inference_state["output_dict_per_obj"][obj_idx],
                  self.inference_state["temp_output_dict_per_obj"][obj_idx]):
            d["non_cond_frame_outputs"].pop(frame_number, None)

    def _snapshot_frame_state(self, object_id, frame_number):
        """Capture everything _clear_frame_if_tracked (and add_new_points_or_box) could
        touch for this frame/object, so a preview can be undone without a trace.
        """
        obj_idx = self.inference_state["obj_id_to_idx"].get(object_id)
        if obj_idx is None:
            # Object doesn't exist yet - add_new_points_or_box() will auto-register it
            # as a side effect of running the preview (obj_id_to_idx/obj_idx_to_id/
            # obj_ids, plus empty entries in every per-object dict below). Remember
            # that so _restore_frame_state can undo the registration afterward,
            # instead of leaving a brand-new, populated object behind permanently.
            return {"object_id": object_id, "obj_idx": None, "was_registered": False}

        tracked = self.inference_state["frames_tracked_per_obj"][obj_idx]
        output_dict = self.inference_state["output_dict_per_obj"][obj_idx]
        temp_dict = self.inference_state["temp_output_dict_per_obj"][obj_idx]
        point_inputs = self.inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs = self.inference_state["mask_inputs_per_obj"][obj_idx]
        return {
            "object_id": object_id,
            "obj_idx": obj_idx,
            "was_registered": True,
            "was_tracked": frame_number in tracked,
            "tracked_entry": tracked.get(frame_number),
            "output_cond": output_dict["cond_frame_outputs"].get(frame_number),
            "output_noncond": output_dict["non_cond_frame_outputs"].get(frame_number),
            "temp_cond": temp_dict["cond_frame_outputs"].get(frame_number),
            "temp_noncond": temp_dict["non_cond_frame_outputs"].get(frame_number),
            "had_point_inputs": frame_number in point_inputs,
            "point_inputs": point_inputs.get(frame_number),
            "had_mask_inputs": frame_number in mask_inputs,
            "mask_inputs": mask_inputs.get(frame_number),
        }

    def _restore_frame_state(self, frame_number, snapshot):
        """Undo _snapshot_frame_state - restores frames_tracked_per_obj plus every
        cond/non-cond entry exactly as it was, regardless of what happened in between."""
        if snapshot is None:
            return

        object_id = snapshot["object_id"]

        if not snapshot["was_registered"]:
            # The object didn't exist before the preview ran - undo whatever
            # auto-registration add_new_points_or_box() performed as a side effect,
            # rather than leaving a phantom object (with real prompt/output data for
            # this frame) sitting in inference_state for the rest of the session.
            obj_idx = self.inference_state["obj_id_to_idx"].pop(object_id, None)
            if obj_idx is not None:
                self.inference_state["obj_idx_to_id"].pop(obj_idx, None)
                obj_ids = self.inference_state.get("obj_ids")
                if obj_ids is not None and object_id in obj_ids:
                    obj_ids.remove(object_id)
                for dict_name in (
                    "output_dict_per_obj", "temp_output_dict_per_obj",
                    "frames_tracked_per_obj", "point_inputs_per_obj", "mask_inputs_per_obj",
                ):
                    d = self.inference_state.get(dict_name)
                    if d is not None:
                        d.pop(obj_idx, None)
            return

        obj_idx = snapshot["obj_idx"]
        tracked = self.inference_state["frames_tracked_per_obj"][obj_idx]
        output_dict = self.inference_state["output_dict_per_obj"][obj_idx]
        temp_dict = self.inference_state["temp_output_dict_per_obj"][obj_idx]
        point_inputs = self.inference_state["point_inputs_per_obj"][obj_idx]
        mask_inputs = self.inference_state["mask_inputs_per_obj"][obj_idx]

        if snapshot["was_tracked"]:
            tracked[frame_number] = snapshot["tracked_entry"]
        else:
            tracked.pop(frame_number, None)

        for d, cond_key, noncond_key in (
            (output_dict, "output_cond", "output_noncond"),
            (temp_dict, "temp_cond", "temp_noncond"),
        ):
            for storage_key, snap_key in (("cond_frame_outputs", cond_key), ("non_cond_frame_outputs", noncond_key)):
                val = snapshot[snap_key]
                if val is not None:
                    d[storage_key][frame_number] = val
                else:
                    d[storage_key].pop(frame_number, None)

        if snapshot["had_point_inputs"]:
            point_inputs[frame_number] = snapshot["point_inputs"]
        else:
            point_inputs.pop(frame_number, None)

        if snapshot["had_mask_inputs"]:
            mask_inputs[frame_number] = snapshot["mask_inputs"]
        else:
            mask_inputs.pop(frame_number, None)

    def segment_image(self, frame_number, object_id, input_points, input_labels, input_box=None):
        extension = core.get_frame_extension()
        frame_filename = os.path.join(core.frames_dir, f"{frame_number:05d}.{extension}")
        if os.path.exists(frame_filename):
            self._clear_frame_if_tracked(object_id, frame_number)

            # Run segmentation function
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=frame_number,
                obj_id=object_id,
                points=input_points,
                labels=input_labels,
                clear_old_points=True,
                box=input_box,
            )
            # Save the segmentation mask for the object we actually edited.
            for i, out_obj_id in enumerate(out_obj_ids):
                if out_obj_id != object_id:
                    continue
                mask_filename = os.path.join(core.mask_dir, f"{frame_number:05d}", f"{out_obj_id}.png")
                mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                mask = (mask * 255).astype(np.uint8)
                os.makedirs(os.path.dirname(mask_filename), exist_ok=True)
                core.imwrite(mask_filename, mask)

            # Notify that segmentation is complete
            self._notify('segmentation_complete', frame=frame_number, object_id=object_id, out_obj_ids=out_obj_ids)

    def preview_point(self, frame_number, object_id, all_points, preview_x, preview_y, is_positive):
        """Run a preview using the video predictor, then revert the state."""
        existing = [p for p in all_points
                    if p['frame'] == frame_number and p['object_id'] == object_id]

        # Build preview point set
        preview_points = np.array([[p['x'], p['y']] for p in existing] + [[preview_x, preview_y]], dtype=np.float32)
        preview_labels = np.array([1 if p['positive'] else 0 for p in existing] + [1 if is_positive else 0], dtype=np.int32)
        return self._preview_prompts(frame_number, object_id, preview_points, preview_labels, core.points_box(existing))

    def _preview_prompts(self, frame_number, object_id, points, labels, box):
        """Mask for these prompts, or None. The state is left as it was."""
        if self._predictor is None or self.inference_state is None:
            return None

        snapshot = self._snapshot_frame_state(object_id, frame_number)

        try:
            self._clear_frame_if_tracked(object_id, frame_number)

            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=frame_number,
                obj_id=object_id,
                points=points,
                labels=labels,
                clear_old_points=True,
                box=box,
            )

            # Capture the preview mask
            preview_mask = None
            for i, oid in enumerate(out_obj_ids):
                if oid == object_id:
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    preview_mask = (mask * 255).astype(np.uint8)
                    break

            return preview_mask

        except Exception as e:
            print(f"Preview error: {e}")
            return None

        finally:
            self._restore_frame_state(frame_number, snapshot)

    def replay_points(self, points_list):
        """Replay all points incrementally to rebuild masks."""
        if not self.ready:
            print("The masks can't be rebuilt because no segmentation model is loaded")
            self._notify('replay_complete')
            return
        frame_count = core.VideoInfo.total_frames
        self.predictor.reset_state(self.inference_state)

        for frame_number in range(frame_count):
            frame_points = [p for p in points_list if p['frame'] == frame_number]
            if not frame_points:
                continue

            frame_object_ids = {p['object_id'] for p in frame_points}
            for object_id in frame_object_ids:
                object_points = [p for p in frame_points if p['object_id'] == object_id]
                filtered_points = [(p['x'], p['y'], p['positive']) for p in object_points]
                out_obj_ids, out_mask_logits = [], []  # guards the save loop below if every add fails
                for i in range(1, len(filtered_points) + 1):
                    # Replay one click at a time, in the order they were made - matches
                    # how segment_image() was actually called during live editing
                    # (each click resubmits the full point set so far as its own
                    # separate call). This matters for fidelity: e.g. undoing the
                    # last point needs to reproduce the mask state that existed right
                    # before that point was added, not the mask a single batched call
                    # with the remaining points would produce - those aren't the same.
                    subset = filtered_points[:i]
                    input_points = np.array([(x, y) for x, y, _ in subset], dtype=np.float32)
                    input_labels = np.array([1 if pos else 0 for _, _, pos in subset], dtype=np.int32)
                    try:
                        _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
                            inference_state=self.inference_state,
                            frame_idx=frame_number,
                            obj_id=object_id,
                            points=input_points,
                            labels=input_labels,
                            clear_old_points=True,
                            box=core.points_box(object_points[:i]),
                        )
                    except Exception as e:
                        print(f"Error during prediction for frame {frame_number}, object {object_id}, point {i}: {e}")
                        continue

                # Save the mask for the object we just replayed only
                for j, out_obj_id in enumerate(out_obj_ids):
                    if out_obj_id != object_id:
                        continue
                    mask_filename = os.path.join(core.mask_dir, f"{frame_number:05d}", f"{out_obj_id}.png")
                    mask = (out_mask_logits[j] > 0.0).cpu().numpy().squeeze()
                    mask = (mask * 255).astype(np.uint8)
                    try:
                        os.makedirs(os.path.dirname(mask_filename), exist_ok=True)
                        core.imwrite(mask_filename, mask)
                    except OSError:
                        raise  # disk/permission problem: surface it, don't leave stale masks silently
                    except Exception as e:
                        print(f"Error saving mask for frame {frame_number}, object {out_obj_id}: {e}")

        self._notify('replay_complete')

    def replay_points_if_needed(self, points_list):
        """Replay the points if the predictor doesn't know all of them, which is the case
        after resuming a session, loading a project or changing the model."""
        obj_id_to_idx = self.inference_state["obj_id_to_idx"]
        point_inputs = self.inference_state["point_inputs_per_obj"]
        for point in points_list:
            obj_idx = obj_id_to_idx.get(point['object_id'])
            if obj_idx is None or point['frame'] not in point_inputs[obj_idx]:
                self.replay_points(points_list)
                return

    def _propagate(self, parent_window, start_frame_idx, max_frame_num_to_track, reverse=False,
                    show_progress=True):
        """Core propagation loop shared by all tracking functions.

        Args:
            parent_window: Used for the progress dialog and to nudge the frame slider as we go.
            start_frame_idx: Frame to start propagating from.
            max_frame_num_to_track: How many additional frames to propagate beyond the start
                frame, or None to propagate to the end (or beginning, if reverse=True) of the video.
            reverse: If True, propagate backward toward frame 0 instead of forward.
            show_progress: If False, skips the progress dialog - intended for single-frame steps
                where a modal dialog would just be visual noise.

        Returns:
            (last_frame_idx, cancelled) - last_frame_idx is the last frame actually processed
            (None if nothing was processed), cancelled is True if the user hit Cancel.
        """
        settings_mgr = get_settings_manager()
        display_update_frequency = settings_mgr.get_app_setting("display_update_frequency", 5)
        total_frames = (max_frame_num_to_track + 1) if max_frame_num_to_track is not None else core.VideoInfo.total_frames

        progress_dialog = None
        if show_progress:
            progress_dialog = QProgressDialog("Tracking...", "Cancel", 0, 100, parent_window)
            progress_dialog.setWindowTitle("Progress")
            progress_dialog.setWindowModality(Qt.WindowModal)
            progress_dialog.setAutoClose(True)
            progress_dialog.show()

        last_frame_idx = None
        cancelled = False

        try:
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                    self.inference_state, start_frame_idx=start_frame_idx,
                    max_frame_num_to_track=max_frame_num_to_track, reverse=reverse):
                for i, out_obj_id in enumerate(out_obj_ids):
                    mask_filename = os.path.join(core.mask_dir, f"{out_frame_idx:05d}", f"{out_obj_id}.png")
                    mask = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                    mask = (mask * 255).astype(np.uint8)
                    os.makedirs(os.path.dirname(mask_filename), exist_ok=True)
                    core.imwrite(mask_filename, mask)

                last_frame_idx = out_frame_idx

                if progress_dialog is not None:
                    frames_processed = abs(out_frame_idx - start_frame_idx) + 1
                    progress_dialog.setValue(int(frames_processed * 100 / total_frames))

                # Update display at the specified frequency (always update for quick, dialog-less steps)
                if not show_progress or out_frame_idx % display_update_frequency == 0:
                    try:
                        parent_window.frame_slider.setValue(out_frame_idx)
                    except Exception as e:
                        print(f"Error updating display: {e}")

                # Without a dialog to block the window, a click handled here would start another
                # step inside this one. Leave it in the queue until this step is finished.
                QApplication.processEvents(QEventLoop.AllEvents if show_progress
                                           else QEventLoop.ExcludeUserInputEvents)
                if progress_dialog is not None and progress_dialog.wasCanceled():
                    cancelled = True
                    break
        except BaseException:
            if progress_dialog is not None:
                progress_dialog.close()  # it is modal, so it would block the main window
            raise

        if progress_dialog is not None:
            if cancelled:
                progress_dialog.close()
            else:
                progress_dialog.setValue(100)

        # Always leave the slider showing the last frame actually processed
        if last_frame_idx is not None:
            try:
                parent_window.frame_slider.setValue(last_frame_idx)
                QApplication.processEvents(QEventLoop.AllEvents if show_progress
                                           else QEventLoop.ExcludeUserInputEvents)
            except Exception as e:
                print(f"Error updating display: {e}")

        return last_frame_idx, cancelled

    def track_objects(self, parent_window):
        """Track all objects across the full in/out point range (or the entire video)."""
        frame_count = core.VideoInfo.total_frames
        settings_mgr = get_settings_manager()
        in_point = settings_mgr.get_session_setting("in_point", None)
        out_point = settings_mgr.get_session_setting("out_point", None)
        if in_point is None:
            in_point = 0
        frames_to_track = None
        total_frames = frame_count
        if out_point is not None:
            frames_to_track = out_point - in_point
            total_frames = frames_to_track + 1

        last_frame_idx, cancelled = self._propagate(
            parent_window, start_frame_idx=in_point, max_frame_num_to_track=frames_to_track, reverse=False)

        if not cancelled:
            self.propagated = (total_frames == frame_count)
            print("Tracking completed")
            return 1
        else:
            self.propagated = False
            print("Tracking cancelled")
            return 0

    def track_forward(self, parent_window, current_frame):
        """Track all objects forward from current_frame to the out point (or end of video)."""
        settings_mgr = get_settings_manager()
        out_point = settings_mgr.get_session_setting("out_point", None)
        last_frame = out_point if out_point is not None else core.VideoInfo.total_frames - 1
        if current_frame >= last_frame:
            print("Already at the last frame")
            return 1

        max_frame_num_to_track = max(last_frame - current_frame, 0)

        last_frame_idx, cancelled = self._propagate(
            parent_window, start_frame_idx=current_frame, max_frame_num_to_track=max_frame_num_to_track,
            reverse=False)

        if cancelled:
            print("Forward tracking cancelled")
            return 0
        print(f"Forward tracking completed up to frame {last_frame_idx}")
        return 1

    def track_backward(self, parent_window, current_frame):
        """Track all objects backward from current_frame to the in point (or start of video)."""
        settings_mgr = get_settings_manager()
        in_point = settings_mgr.get_session_setting("in_point", None)
        if in_point is None:
            in_point = 0
        if current_frame <= in_point:
            print("Already at the first frame")
            return 1

        max_frame_num_to_track = max(current_frame - in_point, 0)

        last_frame_idx, cancelled = self._propagate(
            parent_window, start_frame_idx=current_frame, max_frame_num_to_track=max_frame_num_to_track,
            reverse=True)

        if cancelled:
            print("Backward tracking cancelled")
            return 0
        print(f"Backward tracking completed back to frame {last_frame_idx}")
        return 1

    def track_one_frame_forward(self, parent_window, current_frame):
        """Track all objects one frame forward from current_frame. Returns the new frame index."""
        last_frame = core.VideoInfo.total_frames - 1
        if current_frame >= last_frame:
            print("Already at the last frame")
            return current_frame

        last_frame_idx, _ = self._propagate(
            parent_window, start_frame_idx=current_frame, max_frame_num_to_track=1,
            reverse=False, show_progress=False)

        return last_frame_idx if last_frame_idx is not None else current_frame

    def track_one_frame_backward(self, parent_window, current_frame):
        """Track all objects one frame backward from current_frame. Returns the new frame index."""
        if current_frame <= 0:
            print("Already at the first frame")
            return current_frame

        last_frame_idx, _ = self._propagate(
            parent_window, start_frame_idx=current_frame, max_frame_num_to_track=1,
            reverse=True, show_progress=False)

        return last_frame_idx if last_frame_idx is not None else current_frame

    def clear_tracking(self):
        """Clear tracking data by deleting all masks, this needs to be followed up by replay_points"""
        if os.path.exists(core.mask_dir):
            shutil.rmtree(core.mask_dir)
        os.makedirs(core.mask_dir)
        if self.ready:
            self.predictor.reset_state(self.inference_state)
        core.DeviceManager.clear_cache()
        if self.propagated:
            print("Tracking data cleared")
        self.propagated = False
        self.deduplicated = False


# .........................................................................................
# Smoothing model
# .........................................................................................

def load_smoothing_model():
    global smoothing_model
    if smoothing_model is None:
        device = core.DeviceManager.get_device()
        try:
            smoothing_model = prepare_smoothing_model("./checkpoints/1x_binary_mask_smooth.pth", device)
        except Exception as e:
            print(f"Warning: Could not load antialiasing model: {e}")
            smoothing_model = None


# .........................................................................................
# View / display handlers
# .........................................................................................

def update_image(slider_value, view_options, points, return_numpy=False, object_id_filter=None, preview_mask=None, preview_object_id=None):
    """Main image update function - delegates to specific view handlers

    Args:
        slider_value: Frame number
        view_options: Dictionary of view options
        points: List of point dictionaries
        return_numpy: If True, return numpy array; if False, return QPixmap
        object_id_filter: If specified, only process masks for this object ID
        preview_mask: If specified, a live (uncommitted) mask to substitute
            for preview_object_id's normal saved mask
        preview_object_id: Which object preview_mask belongs to - every
            other object's normal saved mask is still loaded and shown as
            usual, unaffected by the preview

    Returns:
        QPixmap or numpy array depending on return_numpy parameter
    """
    view_mode = view_options.get("view_mode", "Segmentation-Edit")

    if view_mode == "Segmentation-Edit":
        return _handle_segmentation_edit_view(slider_value, view_options, points, return_numpy, object_id_filter, preview_mask, preview_object_id)
    elif view_mode == "Segmentation-Matte":
        return _handle_segmentation_matte_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "Segmentation-BGcolor":
        return _handle_segmentation_bgcolor_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "Segmentation-Alpha":
        return _handle_segmentation_alpha_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "Matting-Matte":
        return _handle_matting_matte_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "Matting-BGcolor":
        return _handle_matting_bgcolor_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "Matting-Alpha":
        return _handle_matting_alpha_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "ObjectRemoval":
        return _handle_object_removal_view(slider_value, view_options, points, return_numpy, object_id_filter)
    elif view_mode == "None":
        return _handle_none_view(slider_value, return_numpy)
    else:
        print(f"Unknown view mode: {view_mode}")
        return None


def load_removal_frame(frame_number):
    """
    Load the object removal frame image from disk.
    If the frame does not exist, load the base frame instead.
    """
    # Removal results are written with the session's frame extension (see removal.py)
    frame_filename = os.path.join(core.removal_dir, f"{frame_number:05d}.{core.get_frame_extension()}")
    if os.path.exists(frame_filename):
        image = cv2.imread(frame_filename)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        return core.load_base_frame(frame_number)


def _convert_to_qpixmap(image):
    """Convert NumPy array to QPixmap"""
    if image is None:
        return QPixmap.fromImage(QImage())
    image = image.copy()
    height, width = image.shape[:2]

    if len(image.shape) == 2:  # Grayscale
        bytes_per_line = width
        q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
    elif image.shape[2] == 3:  # RGB
        bytes_per_line = 3 * width
        q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
    else:  # RGBA
        bytes_per_line = 4 * width
        q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGBA8888)

    return QPixmap.fromImage(q_image)


def _get_display_mask(frame_number, points, object_id_filter, folder, postprocess_fn):
    """
    Load the combined mask for a view and postprocess it. Returns None (without
    calling postprocess_fn) if no mask exists for this frame/object filter —
    callers are responsible for deciding what to do in that case.
    """
    mask = core.load_masks_for_frame(frame_number, points, return_combined=True,
                                      object_id_filter=object_id_filter, folder=folder)
    if mask is None:
        return None
    return postprocess_fn(mask)


def _split_combined_matte(
    alpha,
    target,
    others,
    seam_feather=2.0,
    max_radius_ratio=0.025,
    min_radius=20.0,
    radius_falloff=6.0,
):
    """
    Carve one object's matte out of a combined matte.

    alpha:  combined matte (uint8, already postprocessed)
    target: segmentation mask of the object to extract
    others: segmentation masks of every other object

    The matte is multiplied by a gate that (1) fades out beyond a bounded reach
    around the target, so hair and motion blur just outside the mask survive,
    and (2) follows a soft Voronoi seam against the other objects, so every pixel
    of the matte goes to the nearest object, including detached islands.

    seam_feather and radius_falloff are in pixels of a 1920-wide frame and are
    scaled to the actual frame size, so results look the same at any resolution.
    """
    if not target.any():
        return np.zeros_like(alpha)

    h, w = alpha.shape[:2]
    scale = max(h, w) / 1920.0
    seam_feather *= scale
    radius_falloff *= scale

    # Distance maps are smooth, so on frames larger than 1920 px they are computed
    # at reduced size and scaled back up, which is several times faster at 4K.
    shrink = max(1.0, scale)

    def distance_to(mask):
        if shrink > 1.0:
            small = cv2.resize(mask, (round(w / shrink), round(h / shrink)), interpolation=cv2.INTER_AREA)
            dist = cv2.distanceTransform((small == 0).astype(np.uint8), cv2.DIST_L2, 5) * shrink
            return cv2.resize(dist, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)

    dist_target = distance_to(target)
    max_radius = max(min_radius, max_radius_ratio * max(h, w))
    gate = np.clip((max_radius - dist_target) / radius_falloff, 0.0, 1.0)

    others = [m for m in others if m.any()]
    if others:
        other_union = np.maximum.reduce(others)
        gate *= np.clip((distance_to(other_union) - dist_target) / seam_feather + 0.5, 0.0, 1.0)
        # Feathering must not bleed into the interior of a neighbour...
        gate[(other_union > 0) & (target == 0)] = 0.0
        # ...but where masks overlap, the pixel belongs to the target in full.
        gate[target > 0] = 1.0

    return (alpha * gate).astype(np.uint8)


def _get_matting_display_mask(frame_number, points, object_id_filter):
    """
    Like _get_display_mask for the matting folder, with one addition: if a real
    object is requested but only a combined matte exists for the frame
    ("Combine All Objects"), the object's matte is split out of the combined one
    using the segmentation masks. The matting model is not re-run.
    """
    frame_dir = os.path.join(core.matting_dir, f"{frame_number:05d}")
    needs_split = (
        object_id_filter is not None and object_id_filter >= 0
        and not os.path.exists(os.path.join(frame_dir, core.matte_filename(object_id_filter)))
        and core.has_combined_matte(frame_number)
    )
    if not needs_split:
        return _get_display_mask(frame_number, points, object_id_filter,
                                 core.matting_dir, core.apply_matany_postprocessing)

    # The object's own segmentation mask is required. load_masks_for_frame() would
    # substitute a blank mask for a missing file and the split would silently come out
    # empty, so check the target's file directly and give up if it is missing.
    # (The export dialog hides objects that fail this check; see
    # core.frames_missing_split_masks.) Missing masks of *other* objects only mean
    # there is nothing to exclude for them (they load as blank masks).
    combined = cv2.imread(core.combined_matte_path(frame_number), cv2.IMREAD_GRAYSCALE)
    target_path = os.path.join(core.mask_dir, f"{frame_number:05d}", core.matte_filename(object_id_filter))
    if combined is None or not os.path.exists(target_path):
        return None

    # Postprocess the objects the same way the segmentation views do (including gap closing)
    object_ids = {p['object_id'] for p in points if 'object_id' in p} | {object_id_filter}
    masks = core.load_postprocessed_masks_for_frame(frame_number, object_ids, return_combined=False)
    others = [mask for object_id, mask in masks.items() if object_id != object_id_filter]
    return _split_combined_matte(
        core.apply_matany_postprocessing(combined),
        masks[object_id_filter],
        others,
    )


def _maybe_antialias_mask(mask_3channel, view_options):
    """
    Apply the smoothing model to a 3-channel mask if antialiasing is enabled
    in view_options (default True) and the model is available. Used only by
    segmentation views — matting views have never applied antialiasing.
    """
    if not view_options.get("antialias", True):
        return mask_3channel
    global smoothing_model
    if smoothing_model is None:
        load_smoothing_model()
    if smoothing_model is not None:
        device = core.DeviceManager.get_device()
        mask_3channel = run_smoothing_model(mask_3channel, smoothing_model, device)
    return mask_3channel


def _composite_bgcolor(image, mask, bgcolor):
    """Blend `image` with a solid `bgcolor` background using `mask` (single-channel, 0-255) as alpha."""
    bg = np.full_like(image, bgcolor)
    alpha = mask.astype(np.float32) / 255.0
    return cv2.blendLinear(image, bg, alpha, 1.0 - alpha)


def _composite_alpha(image, mask):
    """Merge `image` (RGB) and `mask` (single-channel, 0-255) into an RGBA image."""
    return cv2.merge([image[:, :, 0], image[:, :, 1], image[:, :, 2], mask])


def _empty_matte(return_numpy):
    """Matte views without any mask: nothing to export, but show a black image,
    or the viewer would keep the previous one"""
    if return_numpy:
        return None
    return _convert_to_qpixmap(np.zeros((core.VideoInfo.height, core.VideoInfo.width), np.uint8))


def _handle_none_view(frame_number, return_numpy=False):
    """Handle None view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None
    if return_numpy:
        return image
    else:
        return _convert_to_qpixmap(image)


def _handle_segmentation_edit_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None, preview_mask=None, preview_object_id=None):
    """Handle Segmentation-Edit view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None

    image = apply_postprocessing_to_display(image, frame_number, points, view_options, object_id_filter, preview_mask, preview_object_id)

    highlighted_points = view_options.get('highlighted_point', None)

    if highlighted_points is None:
        highlighted_points = None
    elif isinstance(highlighted_points, list):
        highlighted_points = highlighted_points.copy()
    else:
        highlighted_points = [highlighted_points]

    image = draw_points(image, frame_number, points, highlighted_points)

    if return_numpy:
        return image
    else:
        return _convert_to_qpixmap(image)


def _get_segmentation_display_mask(frame_number, points, object_id_filter):
    """Load and postprocess segmentation masks (including inter-object gap closing)."""
    object_ids = list(dict.fromkeys(p['object_id'] for p in points if 'object_id' in p))
    if not object_ids:
        return None
    return core.load_postprocessed_masks_for_frame(
        frame_number, object_ids, return_combined=True, object_id_filter=object_id_filter
    )


def _handle_segmentation_matte_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Segmentation-Matte view"""
    mask = _get_segmentation_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _empty_matte(return_numpy)

    mask_3channel = np.stack([mask] * 3, axis=-1)
    mask_3channel = _maybe_antialias_mask(mask_3channel, view_options)

    if return_numpy:
        return mask_3channel
    else:
        return _convert_to_qpixmap(mask_3channel)


def _handle_segmentation_bgcolor_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Segmentation-BGcolor view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None

    mask = _get_segmentation_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _convert_to_qpixmap(image) if not return_numpy else image

    mask_3channel = np.stack([mask] * 3, axis=-1)
    mask_3channel = _maybe_antialias_mask(mask_3channel, view_options)

    bgcolor = view_options.get("bgcolor", (0, 255, 0))
    image = _composite_bgcolor(image, mask_3channel[:, :, 0], bgcolor)

    if return_numpy:
        return image
    else:
        return _convert_to_qpixmap(image)


def _handle_segmentation_alpha_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Segmentation-Alpha view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None

    mask = _get_segmentation_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _convert_to_qpixmap(image) if not return_numpy else image

    mask_3channel = np.stack([mask] * 3, axis=-1)
    mask_3channel = _maybe_antialias_mask(mask_3channel, view_options)
    mask = mask_3channel[:, :, 0]

    image_rgba = _composite_alpha(image, mask)

    if return_numpy:
        return image_rgba
    else:
        return _convert_to_qpixmap(image_rgba)


def _handle_matting_matte_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Matting-Matte view"""
    mask = _get_matting_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _empty_matte(return_numpy)

    mask_3channel = np.stack([mask] * 3, axis=-1)

    if return_numpy:
        return mask_3channel
    else:
        return _convert_to_qpixmap(mask_3channel)


def _handle_matting_bgcolor_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Matting-BGcolor view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None

    mask = _get_matting_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _convert_to_qpixmap(image) if not return_numpy else image

    bgcolor = view_options.get("bgcolor", (0, 255, 0))
    image = _composite_bgcolor(image, mask, bgcolor)

    if return_numpy:
        return image
    else:
        return _convert_to_qpixmap(image)


def _handle_matting_alpha_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Matting-Alpha view"""
    image = core.load_base_frame(frame_number)
    if image is None:
        return None

    mask = _get_matting_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _convert_to_qpixmap(image) if not return_numpy else image

    image_rgba = _composite_alpha(image, mask)

    if return_numpy:
        return image_rgba
    else:
        return _convert_to_qpixmap(image_rgba)


def _handle_object_removal_view(frame_number, view_options, points, return_numpy=False, object_id_filter=None):
    """Handle Object Removal view"""
    image = load_removal_frame(frame_number)
    if image is None:
        return None

    mask = _get_segmentation_display_mask(frame_number, points, object_id_filter)
    if mask is None:
        return _convert_to_qpixmap(image) if not return_numpy else None

    settings_mgr = get_settings_manager()
    grow = settings_mgr.get_session_setting("inpaint_grow", 0)
    mask = core.grow_shrink(mask, grow)

    if view_options.get("show_removal_mask", True):
        image = draw_removal_overlay(image, mask)

    if return_numpy:
        return image
    else:
        return _convert_to_qpixmap(image)


def draw_masks(image, processed_masks):
    """Draw masks on the current frame (expects preprocessed masks)"""
    if not processed_masks:
        return image

    # One label per pixel (later objects win, as before), coloured through per-channel
    # lookup tables. Much faster than boolean-indexing the frame once per object.
    label = np.zeros(image.shape[:2], dtype=np.uint8)
    luts = np.zeros((3, 256), dtype=np.uint8)
    for index, (object_id, mask) in enumerate(processed_masks.items(), 1):
        label[mask > 0] = index
        luts[:, index] = core.PALETTE[object_id % len(core.PALETTE)]

    union = (label > 0).view(np.uint8)
    if not union.any():
        return image

    colored = cv2.merge([cv2.LUT(label, luts[channel]) for channel in range(3)])
    blended = cv2.addWeighted(image, 0.5, colored, 0.5, 0)
    overlay = image.copy()
    cv2.copyTo(blended, union, overlay)
    return overlay
    

def draw_removal_overlay(image, mask):
    """Draw an outline (no fill) around the removal mask, using object 0's color"""
    return draw_contours(image, {0: mask})


def draw_contours(image, processed_masks):
    """Draw colored contours on the current frame (expects preprocessed masks)"""
    if not processed_masks:
        return image

    overlay = image.copy()
    kernel = np.ones((3, 3), np.uint8)

    for object_id, mask in processed_masks.items():
        edges = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel)
        border_color = core.PALETTE[object_id % len(core.PALETTE)]
        overlay[edges > 0] = border_color

    return overlay


def draw_points(image, frame_number, points, highlighted_points=None):
    """Draw points on image"""
    frame_points = [p for p in points if p['frame'] == frame_number]
    if not frame_points:
        return image

    highlighted_set = set()
    if highlighted_points:
        highlighted_set = {(p['frame'], p['x'], p['y']) for p in highlighted_points}

    for point in frame_points:
        is_highlighted = (point['frame'], point['x'], point['y']) in highlighted_set
        center = (point['x'], point['y'])
        point_color = (0, 255, 0) if point['positive'] else (255, 0, 0)
        if is_highlighted:
            cv2.circle(image, center, 9, (0, 128, 255), 3)
        cv2.circle(image, center, 5, (255, 255, 0), 2)
        cv2.circle(image, center, 4, point_color, -1)

    return image

def apply_postprocessing_to_display(image, frame_number, points, view_options, object_id_filter=None, preview_mask=None, preview_object_id=None):
    """Apply postprocessing to masks and draw them on the image for display"""
    settings_mgr = get_settings_manager()
    close_gaps = settings_mgr.get_session_setting("close_gaps", 0)
    load_filter = None if (close_gaps > 0 and object_id_filter is not None) else object_id_filter
    raw_masks = core.load_masks_for_frame(
        frame_number, points, return_combined=False, object_id_filter=load_filter
    )

    if preview_mask is not None and preview_object_id is not None:
        if load_filter is None or load_filter == preview_object_id:
            raw_masks[preview_object_id] = preview_mask

    processed_masks = core.apply_multi_mask_postprocessing(raw_masks) if raw_masks else {}
    if object_id_filter is not None:
        processed_masks = (
            {object_id_filter: processed_masks[object_id_filter]}
            if object_id_filter in processed_masks
            else {}
        )

    if view_options.get("show_masks", True):
        image = draw_masks(image, processed_masks)
    if view_options.get("show_outlines", True):
        image = draw_contours(image, processed_masks)

    return image


# .........................................................................................
# Mask / session utilities
# .........................................................................................

def deduplicate_masks(parent_window):
    """Deduplicate similar masks. Backs up the originals first."""
    return replace_similar_matte_frames(parent_window)


def undo_deduplicate_masks():
    """Restore the original masks from the backup."""
    return restore_backup_mattes(core.mask_dir, core.backup_dir)


def remove_backup_mattes():
    if os.path.exists(core.backup_dir):
        shutil.rmtree(core.backup_dir)


# .........................................................................................
# Video / image I/O
# .........................................................................................

# cv2.rotate codes by number of counterclockwise quarter turns
ROTATE_CODES = {1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}


def guess_color_space(width, height):
    """Color space of a video that doesn't specify it. Like most players do, assume BT.709
    for HD and BT.601 for SD (5 = PAL, 6 = NTSC; both have the same color matrix)."""
    if width >= 1280 or height > 576:
        return 1
    return 5 if height == 576 else 6


def get_color_space(stream):
    """Color space number of a video stream (1=BT.709, 5=BT.601 etc.), guessed if unspecified"""
    color_space = int(stream.codec_context.colorspace)
    return guess_color_space(stream.width, stream.height) if color_space == 2 else color_space


def video_frame_to_bgr(frame, stream):
    """Decoded PyAV frame as an upright, full range BT.709 BGR image, for cv2.imwrite"""
    frame_rgb = frame.reformat(
        format="rgb24",
        src_colorspace=get_color_space(stream),
        dst_colorspace=1,   # always output BT.709
        src_color_range=int(stream.codec_context.color_range),  # 1=limited, 2=full
        dst_color_range=2,  # always output full range for PNG
    ).to_ndarray()

    # Phones store upright videos sideways, with the rotation as metadata
    quarter_turns = round(frame.rotation / 90) % 4
    if quarter_turns:
        frame_rgb = cv2.rotate(frame_rgb, ROTATE_CODES[quarter_turns])
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)


def _create_staging_dir():
    """Create an empty folder next to temp_dir where a new session is prepared.
    The current session stays untouched until _replace_session() is called."""
    staging_dir = core.temp_dir + ".loading"
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir)
    os.makedirs(staging_dir)
    return staging_dir


def _replace_session(staging_dir, before_replace=None):
    """Replace the current session with the one prepared in staging_dir.
    before_replace is called first, while the current session still exists."""
    if before_replace is not None:
        before_replace()
    if os.path.exists(core.temp_dir):
        shutil.rmtree(core.temp_dir)
    os.replace(staging_dir, core.temp_dir)


def load_video(video_file, parent_window, before_replace=None):
    """
    Load video and save frames as images using multi-threaded writers.
    The current session is only replaced once every frame has been written, so a
    cancelled or failed import leaves it as it was. before_replace is called just
    before that. Returns the number of frames, or 0 if the user cancelled.
    """
    staging_dir = _create_staging_dir()
    try:
        return _load_video(video_file, parent_window, staging_dir, before_replace)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)  # already gone if the import succeeded


def _load_video(video_file, parent_window, staging_dir, before_replace):
    staging_frames = os.path.join(staging_dir, "frames")
    for folder in ("frames", "masks", "matting"):
        os.makedirs(os.path.join(staging_dir, folder))
    print(f"Loading video: {video_file}")

    progress_dialog = QProgressDialog("Loading video...", "Cancel", 0, 100, parent_window)
    progress_dialog.setWindowTitle("Progress")
    progress_dialog.setWindowModality(Qt.WindowModal)
    progress_dialog.setAutoClose(True)
    progress_dialog.show()

    try:
        container = av.open(video_file)
    except Exception:
        progress_dialog.close()
        raise
    if not container.streams.video:
        container.close()
        progress_dialog.close()
        raise ValueError(f"No video stream found in {os.path.basename(video_file)}")
    stream = container.streams.video[0]

    # Enable threading in the decoder itself for faster demuxing
    stream.thread_type = "AUTO"

    width, height = stream.width, stream.height
    rate = stream.average_rate or stream.guessed_rate or stream.base_rate
    if rate:
        fps = float(rate)
    else:
        fps = 24.0
        print("Warning: the video does not report a frame rate, using 24 fps")
    # frames may be None for some containers (e.g. MKV), fall back to counting
    total_frames = stream.frames or 0
    src_cs = int(stream.codec_context.colorspace)  # 1=BT.709, 5=BT.601 etc.
    if src_cs == 2:  # unspecified
        src_cs = get_color_space(stream)
        print(f"The video does not specify its color space, using {'BT.709' if src_cs == 1 else 'BT.601'}")
    pixel_aspect = Fraction(stream.sample_aspect_ratio or 1)  # None or 0 if unspecified

    frame_count = 0
    settings_mgr = get_settings_manager()
    frame_format = settings_mgr.get_app_setting("frame_format", "png")

    # --- Threaded frame writing setup ---
    save_q = queue.Queue(maxsize=100)
    num_workers = max(2, multiprocessing.cpu_count() // 2)

    def save_worker():
        while True:
            item = save_q.get()
            if item is None:
                save_q.task_done()
                break
            path, frame = item
            try:
                core.imwrite(path, frame)
            except Exception as e:
                print(f"Error writing {path}: {e}")
                write_errors.append(str(e))
            save_q.task_done()

    write_errors = []  # filled by writer threads; list.append is thread-safe
    writers = []
    for _ in range(num_workers):
        t = threading.Thread(target=save_worker, daemon=True)
        t.start()
        writers.append(t)

    cancelled = False
    decode_error = None

    try:
        with tqdm(total=total_frames or None) as progress:
            for frame in container.decode(stream):
                frame_bgr = video_frame_to_bgr(frame, stream)
                if frame_count == 0:
                    height, width = frame_bgr.shape[:2]
                    if round(frame.rotation / 90) % 2:  # turned upright by video_frame_to_bgr
                        pixel_aspect = 1 / pixel_aspect

                frame_filename = os.path.join(staging_frames, f"{frame_count:05d}.{frame_format}")
                save_q.put((frame_filename, frame_bgr))
                frame_count += 1
                progress.update(1)

                if total_frames:
                    progress_dialog.setValue(frame_count * 100 // total_frames)
                QApplication.processEvents()

                if progress_dialog.wasCanceled() or write_errors:
                    cancelled = True
                    break
    except Exception as e:
        # Corrupt data or a failing decoder: shut the writers down below and clean up
        decode_error = e
        cancelled = True
    finally:
        container.close()

    if cancelled:
        # Drain the queue without processing so workers can be shut down cleanly
        while not save_q.empty():
            try:
                save_q.get_nowait()
                save_q.task_done()
            except queue.Empty:
                break
        for _ in writers:
            save_q.put(None)
        for t in writers:
            t.join()
        progress_dialog.close()
        if decode_error is not None:
            raise decode_error
        if write_errors:
            raise IOError(f"Video import aborted, failed to write frames: {write_errors[0]}")
        print("Operation cancelled by user.")
        return 0

    save_q.join()
    for _ in writers:
        save_q.put(None)
    for t in writers:
        t.join()

    if write_errors:
        progress_dialog.close()
        raise IOError(f"Video import failed, {len(write_errors)} frame(s) not written: {write_errors[0]}")

    progress_dialog.setValue(100)
    progress_dialog.close()

    if frame_count == 0:
        raise ValueError(f"No frames could be read from {os.path.basename(video_file)}")

    _replace_session(staging_dir, before_replace)
    core.VideoInfo.width = width
    core.VideoInfo.height = height
    core.VideoInfo.fps = fps
    core.VideoInfo.total_frames = frame_count
    core.VideoInfo.color_space = src_cs
    core.VideoInfo.pixel_aspect = str(pixel_aspect)
    settings_mgr.set_session_setting("sequence_start_frame", 0)  # not an image sequence
    return frame_count

def detect_image_sequence(image_path):
    """
    Detect if an image is part of a numbered sequence: files in the same folder with the
    same extension and the same name apart from the frame number at the end.
    The name may be just the number ("0001.png"), and the number may be unpadded
    ("shot.8", "shot.10") or outgrow its padding ("shot_999", "shot_1000").
    Returns (is_sequence, sequence_files, base_name) or (False, [], None).
    base_name is the filename prefix with the trailing frame number removed
    """
    def split_name(filename):
        name, ext = os.path.splitext(filename)
        match = re.match(r'^(.*?)([0-9]+)$', name)
        # normcase: file names are case-insensitive on Windows
        return (os.path.normcase(match.group(1)), match.group(2), os.path.normcase(ext)) if match else None

    directory, filename = os.path.split(image_path)
    selected = split_name(filename)
    if selected is None:
        return False, [], None
    prefix, number, ext = selected

    candidates = []  # (digits, filename) of every file that only differs in the number
    for other in os.listdir(directory or "."):
        parts = split_name(other)
        if parts and parts[0] == prefix and parts[2] == ext:
            candidates.append((parts[1], other))

    # Find the padding, so "shot_1" and "shot_0001" are not mixed. Only a number with
    # leading zeros shows it; without any, the numbers are unpadded.
    def is_padded(digits):
        return len(digits) > 1 and digits[0] == "0"

    if is_padded(number):
        padding = len(number)
    else:
        padding = max((len(d) for d, _ in candidates if is_padded(d) and len(d) <= len(number)), default=1)

    sequence = [(int(d), name) for d, name in candidates
                if len(d) == padding or (len(d) > padding and d[0] != "0")]
    if len(sequence) < 2:
        return False, [], None

    base_name = os.path.splitext(filename)[0][:-len(number)]
    return True, [os.path.join(directory, name) for _, name in sorted(sequence)], base_name


def get_sequence_start_frame(files):
    """
    Return the frame number of the first file if the files form a consecutively
    numbered sequence (each frame number is exactly one more than the previous).
    Returns 0 for single images, sequences with gaps/duplicates, or files without
    a trailing frame number.
    """
    if len(files) < 2:
        return 0

    numbers = []
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        match = re.search(r'(\d+)$', stem)
        if not match:
            return 0
        numbers.append(int(match.group(1)))

    first = numbers[0]
    if all(n == first + i for i, n in enumerate(numbers)):
        return first
    return 0


# Primaries as (rx, ry, gx, gy, bx, by, wx, wy), used to recognise ACES files
_ACES_PRIMARIES = {
    "ACES2065-1": [0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.0770, 0.32168, 0.33767],  # AP0
    "ACEScg":     [0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767],   # AP1
}

# Linear ACES -> linear Rec.709/sRGB (includes D60 -> D65 adaptation)
_ACES_TO_709 = {
    "ACES2065-1": np.array([[ 2.52169, -1.13413, -0.38756],
                            [-0.27648,  1.37272, -0.09624],
                            [-0.01538, -0.15298,  1.16835]], dtype=np.float32),
    "ACEScg":     np.array([[ 1.70505, -0.62179, -0.08326],
                            [-0.13026,  1.14080, -0.01055],
                            [-0.02400, -0.12897,  1.15297]], dtype=np.float32),
}


def detect_exr_aces(header):
    """Return 'ACES2065-1', 'ACEScg', or None (treat as plain linear Rec.709)."""
    try:
        if header.get("acesImageContainerFlag"):
            return "ACES2065-1"
        c = np.array(header.get("chromaticities"), dtype=float).flatten()
        if c.size == 8:
            for name, ref in _ACES_PRIMARIES.items():
                if np.abs(c - ref).max() < 0.01:
                    return name
    except Exception:
        pass  # missing or unexpected header format: assume not ACES
    return None


def fit_exr_to_display_window(img, header):
    """
    Place EXR pixels in the display window (the full frame). Files often store only the
    area that has content (the data window), which can be smaller than the frame and
    change on every frame, or extend beyond it (overscan). Missing areas become black.
    """
    (data_x, data_y), _ = header["dataWindow"]
    (min_x, min_y), (max_x, max_y) = header["displayWindow"]
    width, height = int(max_x - min_x + 1), int(max_y - min_y + 1)
    x, y = int(data_x - min_x), int(data_y - min_y)
    h, w = img.shape[:2]
    if (x, y, w, h) == (0, 0, width, height):
        return img

    frame = np.zeros((height, width, 3), dtype=img.dtype)
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = img[y1 - y:y2 - y, x1 - x:x2 - x]
    return frame


def read_image(path):
    """
    Read an image as 8-bit BGR, like cv2.imread. EXR files are treated as linear
    and converted to sRGB; ACES files (detected from the header) also get a
    tone curve. Returns None on failure.
    """
    if not path.lower().endswith(".exr"):
        return cv2.imread(path)

    try:
        import OpenEXR
        with OpenEXR.File(path) as f:
            header = f.header()
            aces = detect_exr_aces(header)
            ch = f.channels()
            if "RGB" in ch or "RGBA" in ch:
                img = np.asarray(ch["RGB" if "RGB" in ch else "RGBA"].pixels, dtype=np.float32)[..., :3]
            else:
                # Grayscale or unusual file: use the Y channel, or the first channel
                key = "Y" if "Y" in ch else next(iter(ch))
                gray = np.asarray(ch[key].pixels, dtype=np.float32)
                img = np.stack([gray, gray, gray], axis=-1)
            img = fit_exr_to_display_window(img, header)
    except Exception as e:
        print(f"Could not read EXR {path}: {e}")
        return None

    img = np.nan_to_num(img)
    if aces:
        img = np.clip(img @ _ACES_TO_709[aces].T, 0.0, None)
        # Narkowicz fit of the ACES filmic curve (approximation of the real view transform)
        img = (img * (2.51 * img + 0.03)) / (img * (2.43 * img + 0.59) + 0.14)

    # Linear -> sRGB, clipping anything outside 0-1
    img = np.clip(img, 0.0, 1.0)
    img = np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(img, 1 / 2.4) - 0.055)
    img = (img * 255.0 + 0.5).astype(np.uint8)
    return img[..., ::-1].copy()  # RGB -> BGR


def load_image_sequence(image_path, parent_window, before_replace=None):
    """
    Load an image or image sequence. Detects sequences automatically and prompts user.
    The current session is only replaced once every image has been imported, so a
    cancelled or failed import leaves it as it was. before_replace is called just
    before that. Returns the number of frames, or 0 if cancelled or failed.
    """
    is_sequence, sequence_files, sequence_base_name = detect_image_sequence(image_path)
    files_to_load = [image_path]

    if is_sequence:
        msg_box = QMessageBox(parent_window)
        msg_box.setWindowTitle("Image Sequence Detected")
        msg_box.setText(f"The selected image appears to be part of a sequence with {len(sequence_files)} images.")
        msg_box.setInformativeText("Would you like to load the entire sequence or just the single image?")

        sequence_button = msg_box.addButton("Load Sequence", QMessageBox.AcceptRole)
        single_button = msg_box.addButton("Load Single Image", QMessageBox.RejectRole)
        cancel_button = msg_box.addButton("Cancel", QMessageBox.RejectRole)

        msg_box.exec()

        if msg_box.clickedButton() == sequence_button:
            files_to_load = sequence_files
        elif msg_box.clickedButton() == single_button:
            files_to_load = [image_path]
        else:
            return 0

    staging_dir = _create_staging_dir()
    try:
        return _load_images(files_to_load, sequence_base_name, parent_window, staging_dir, before_replace)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)  # already gone if the import succeeded


def _load_images(files_to_load, sequence_base_name, parent_window, staging_dir, before_replace):
    staging_frames = os.path.join(staging_dir, "frames")
    for folder in ("frames", "masks", "matting"):
        os.makedirs(os.path.join(staging_dir, folder))

    print(f"Loading {'image sequence' if len(files_to_load) > 1 else 'image'}: {len(files_to_load)} file(s)")

    progress_dialog = QProgressDialog("Loading images...", "Cancel", 0, 100, parent_window)
    progress_dialog.setWindowTitle("Progress")
    progress_dialog.setWindowModality(Qt.WindowModal)
    progress_dialog.setAutoClose(True)
    progress_dialog.show()

    settings_mgr = get_settings_manager()
    app_frame_format = settings_mgr.get_app_setting("frame_format", "png")

    first_image = read_image(files_to_load[0])
    if first_image is None:
        progress_dialog.close()
        show_message_dialog(parent_window, title="Error",
                            message=f"Could not load image: {files_to_load[0]}", type="critical")
        return 0

    def abort(message):
        progress_dialog.close()
        show_message_dialog(parent_window, title="Error", message=message, type="critical")
        return 0

    for frame_count, source_path in enumerate(files_to_load):
        image = read_image(source_path)
        # Every frame number must exist and share one size: the models and the
        # exporters index frames 0..N-1 and assume a fixed frame size.
        if image is None:
            return abort(f"Could not load image: {source_path}")
        if image.shape[:2] != first_image.shape[:2]:
            return abort(
                f"Image size differs from the first image of the sequence: {source_path} "
                f"({image.shape[1]}x{image.shape[0]} instead of {first_image.shape[1]}x{first_image.shape[0]})")

        source_ext = os.path.splitext(source_path)[1].lower()
        if source_ext in ['.png', '.jpg', '.jpeg']:
            output_ext = 'jpg' if source_ext == '.jpeg' else source_ext.lstrip('.')
            frame_filename = os.path.join(staging_frames, f"{frame_count:05d}.{output_ext}")
            shutil.copy(source_path, frame_filename)
        else:
            frame_filename = os.path.join(staging_frames, f"{frame_count:05d}.{app_frame_format}")
            core.imwrite(frame_filename, image)

        progress_dialog.setValue((frame_count + 1) * 100 // len(files_to_load))
        QApplication.processEvents()

        if progress_dialog.wasCanceled():
            progress_dialog.close()
            return 0

    progress_dialog.setValue(100)

    _replace_session(staging_dir, before_replace)
    core.VideoInfo.height, core.VideoInfo.width = first_image.shape[:2]
    core.VideoInfo.fps = 24.0
    core.VideoInfo.color_space = 1  # don't keep the one of a previous video
    core.VideoInfo.pixel_aspect = "1"
    core.VideoInfo.total_frames = len(files_to_load)

    # Remember the source numbering so sequence exports can start from the same frame number
    settings_mgr.set_session_setting("sequence_start_frame", get_sequence_start_frame(files_to_load))

    # For an actual multi-file sequence, store a "clean" path (frame number stripped)
    # as video_file_path, so the {input_name} export filename tag doesn't end up
    # with one source frame's number baked into it.
    # Files named with just a number ("0001.png") take the name of their folder.
    clean_base_name = (sequence_base_name or "").rstrip('_-.')
    if not clean_base_name:
        clean_base_name = os.path.basename(os.path.dirname(os.path.abspath(files_to_load[0])))
    if len(files_to_load) > 1 and clean_base_name:
        clean_ext = os.path.splitext(files_to_load[0])[1]
        clean_dir = os.path.dirname(files_to_load[0])
        settings_mgr.set_session_setting("video_file_path", os.path.join(clean_dir, f"{clean_base_name}{clean_ext}"))

    return core.VideoInfo.total_frames


def resume_session():
    if os.path.exists(core.temp_dir):
        if os.path.exists(core.frames_dir) and os.listdir(core.frames_dir):
            print("Resuming previous session...")
            QApplication.processEvents()
            restore_video_info()
            return core.VideoInfo.total_frames


def restore_video_info():
    if not os.path.exists(core.frames_dir):
        return 0
    image = core.load_base_frame(0)
    if image is not None:
        height, width, channels = image.shape
        core.VideoInfo.width = width
        core.VideoInfo.height = height
        core.VideoInfo.fps = 24
        core.VideoInfo.color_space = 1
        core.VideoInfo.pixel_aspect = "1"
        extension = core.get_frame_extension()
        core.VideoInfo.total_frames = len([f for f in os.listdir(core.frames_dir) if f.endswith(f".{extension}")])

        settings_mgr = get_settings_manager()
        if settings_mgr.session_exists():
            session_width = settings_mgr.get_session_setting("video_width", 0)
            session_height = settings_mgr.get_session_setting("video_height", 0)
            session_fps = settings_mgr.get_session_setting("video_fps", 0)
            session_frames = settings_mgr.get_session_setting("total_frames", 0)
            core.VideoInfo.color_space = settings_mgr.get_session_setting("color_space", 1)
            core.VideoInfo.pixel_aspect = settings_mgr.get_session_setting("pixel_aspect", "1")

            if session_width > 0 and session_height > 0:
                core.VideoInfo.width = session_width
                core.VideoInfo.height = session_height
            if session_fps > 0:
                core.VideoInfo.fps = session_fps
            if session_frames > 0:
                core.VideoInfo.total_frames = session_frames


def load_project(file_name, parent_window, before_replace=None):
    """Load a .sammie project.

    The archive is validated and extracted into a staging folder first; the
    current session in temp_dir is only replaced once extraction succeeded,
    so a corrupt or unreadable project never destroys unsaved work.
    before_replace is called just before that.
    """
    staging_dir = None
    progress = None

    try:
        with zipfile.ZipFile(file_name, 'r') as zipf:
            bad_member = zipf.testzip()
            if bad_member is not None:
                raise zipfile.BadZipFile(f"Corrupt entry in project file: {bad_member}")
            file_list = zipf.namelist()
            if not any(name.startswith("frames/") and not name.endswith("/") for name in file_list):
                raise ValueError("This is not a Sammie-Roto project, or it contains no frames.")
            total_files = len(file_list)

            staging_dir = _create_staging_dir()

            if total_files > 0:
                progress = QProgressDialog("Extracting files...", "", 0, total_files, parent_window)
                progress.setWindowTitle("Extracting Backup")
                progress.setCancelButton(None)
                progress.setWindowModality(Qt.WindowModal)
                progress.setMinimumDuration(0)
                progress.show()
                QApplication.processEvents()

                for i, member in enumerate(file_list):
                    progress.setValue(i)
                    progress.setLabelText(f"Extracting: {os.path.basename(member)}")
                    QApplication.processEvents()
                    zipf.extract(member, staging_dir)

                progress.setValue(total_files)
                progress.setLabelText("Extraction completed!")
                QApplication.processEvents()

        # Extraction succeeded: swap the staged project in for the current session
        _replace_session(staging_dir, before_replace)
        return True

    except Exception:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    finally:
        if progress:
            progress.close()


def save_project(file_name, parent_window):
    """Save the session as a .sammie project. Returns 1, or 0 if the user cancelled.

    The archive is written under a temporary name and only takes the final name once
    it is complete, so cancelling or an error never damages an existing project.
    """
    part_file = file_name + ".part"
    total_files = 0
    all_files = []

    for root, dirs, files in os.walk(core.temp_dir):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, core.temp_dir)
            all_files.append((file_path, arcname))
            total_files += 1

    progress = QProgressDialog("Backing up files...", "Cancel", 0, total_files, parent_window)
    progress.setWindowTitle("Creating Backup")
    progress.setWindowModality(Qt.WindowModal)
    progress.setMinimumDuration(0)
    progress.show()
    QApplication.processEvents()

    try:
        with zipfile.ZipFile(part_file, 'w', zipfile.ZIP_STORED) as zipf:
            for i, (file_path, arcname) in enumerate(all_files):
                if progress.wasCanceled():
                    return 0

                progress.setValue(i)
                progress.setLabelText(f"Adding: {os.path.basename(file_path)}")
                QApplication.processEvents()
                zipf.write(file_path, arcname)

        os.replace(part_file, file_name)
        progress.setValue(total_files)
        QApplication.processEvents()

    finally:
        progress.close()
        try:
            os.remove(part_file)  # only still there if cancelled or failed
        except OSError:
            pass

    return 1
