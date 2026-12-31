# sammie/matting.py
import cv2
import os
import numpy as np
import torch
import gc
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from sammie.worker_thread import BackgroundJob, CancelledError
from PySide6.QtWidgets import QProgressDialog, QApplication, QMessageBox
from PySide6.QtCore import Qt
from sammie import core
from sammie.settings_manager import get_settings_manager
from sammie.model_downloader import ensure_models
from sammie.gui_widgets import show_message_dialog

class MattingManager(core.CallbackMixin):
    """
    Shared base class for matting managers.
    Provides common infrastructure: callbacks, image resize/restore, mask loading,
    progress dialog helpers, and matting directory management.
    Subclasses must implement load_matting_model() and run_matting().
    """

    def __init__(self):
        super().__init__()
        self.processor = None
        self.propagated = False  # whether we have propagated the mattes

    def _notify(self, action, **kwargs):
        """Notify callbacks of changes"""
        for callback in self.callbacks:
            try:
                callback(action, **kwargs)
            except RuntimeError as e:
                # Allow cancellation to propagate
                if str(e) == "USER_CANCELLED":
                    raise
                print(f"Callback error: {e}")
            except Exception as e:
                print(f"Callback error: {e}")

    def _prepare_device(self, load_to_cpu=False):
        """Return the appropriate torch device and clear cache"""
        core.DeviceManager.clear_cache()
        if load_to_cpu:
            return torch.device('cpu')
        return core.DeviceManager.get_device()

    def unload_matting_model(self):
        """Unload the matting model and clear cache"""
        self.processor = None
        self._network = None  # MatAnyone network kept for fresh processors
        gc.collect()
        core.DeviceManager.clear_cache()
        print("Unloaded Matting model")

    def _resize_image(self, image, mask=False):
            """
            Resize image and ensure dimensions are multiples of 8 for the model.
            Pass mask=True for mask arrays so they stay binary (INTER_NEAREST)
            """
            settings_mgr = get_settings_manager()
            max_size = settings_mgr.get_session_setting("matany_res", 0)
            # matany_res == 0 means "no size limit" — only the multiple-of-8
            # alignment is applied. Always resizes (even at scale 1.0) so the
            # output dimensions are guaranteed multiples of 8.
            interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
            return core.resize_to_limit(image, max_size, multiple=8, interpolation=interpolation,
                                        always_resize=True, zero_means_unlimited=True)
    
    def _restore_image_size(self, image, original_size):
        """Restore image to original size. original_size must be (w, h) as expected by cv2."""
        original_w, original_h = original_size
        restored_image = cv2.resize(image, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        return restored_image

    def _load_mask_for_matting(self, object_id, frame_number, device, combine_ids=None):
        """
        Load and validate a mask for matting processing.

        If combine_ids is provided, masks for all IDs in that list are unioned
        in memory and returned as a single mask, without touching any files on disk.
        object_id is used only as the label for error messages in that case.

        Args:
            object_id: ID of the object (or output label when combining)
            frame_number: Frame number
            device: Processing device
            combine_ids: Optional list of object IDs to union into a single mask

        Returns:
            tuple: (mask_tensor, original_size) or (None, None) if failed
        """
        if combine_ids:
            union_mask = core.load_postprocessed_masks_for_frame(
                frame_number, combine_ids, return_combined=True
            )
            if union_mask is None or not np.any(union_mask):
                print(f"Combined mask is blank or missing for frame {frame_number}")
                return None, None
            original_size = union_mask.shape[1::-1]
            mask = self._resize_image(union_mask, mask=True)
            mask = torch.tensor(mask, dtype=torch.float32, device=device)
            return mask, original_size

        mask = core.load_postprocessed_masks_for_frame(
            frame_number, self._all_object_ids, return_combined=True, object_id_filter=object_id
        )
        if mask is None or not np.any(mask):
            print(f"Mask is blank, missing, or invalid for object {object_id} at frame {frame_number}")
            return None, None

        original_size = mask.shape[1::-1]
        mask = self._resize_image(mask, mask=True)
        mask = torch.tensor(mask, dtype=torch.float32, device=device)

        return mask, original_size

    def _make_progress_dialog(self, parent_window, total_operations, unit="frame"):
        """Create and show the Qt progress dialog and tqdm bar"""
        progress_dialog = QProgressDialog("Running matting...", "Cancel", 0, 100, parent_window)
        progress_dialog.setWindowTitle("Matting Progress")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setAutoClose(True)
        progress_dialog.show()
        pbar = tqdm(total=total_operations, desc="Matting Progress", unit=unit)
        return progress_dialog, pbar

    def _force_display_update(self, parent_window, frame_number):
        """
        Force the frame slider to reflect `frame_number`, bypassing the periodic
        display_update_frequency throttle. Called when a processing run finishes,
        is cancelled, or errors out.
        """
        if frame_number is None:
            return
        try:
            parent_window.frame_slider.setValue(frame_number)
            QApplication.processEvents()
        except Exception as e:
            print(f"Error updating display: {e}")

    def _get_frame_range(self):
        """
        Read in/out points from settings and return (start_frame, end_frame, frames_to_process).
        """
        return core.get_frame_range()

    def _collect_image_paths(self, start_frame, end_frame):
        """
        Frame image paths for [start_frame, end_frame]. Missing files stay in the list,
        because frames are found by position: reading one raises an error.
        """
        extension = core.get_frame_extension()
        return [os.path.join(core.frames_dir, f"{frame_number:05d}.{extension}")
                for frame_number in range(start_frame, end_frame + 1)]

    def clear_matting(self):
        """Clear matting data"""
        import shutil
        if os.path.exists(core.matting_dir):
            shutil.rmtree(core.matting_dir)
        os.makedirs(core.matting_dir)
        self.propagated = False
        print("Matting data cleared")

    @staticmethod
    def _uses_combined(points_list, combined):
        """True if a run with these options makes a combined matte (it needs several objects)"""
        return combined and len({point['object_id'] for point in points_list if 'object_id' in point}) > 1

    @staticmethod
    def _find_mattes_to_replace(use_combined):
        """
        Find the mattes that a run would delete: a project has either per-object mattes or a
        combined one, so a combined run replaces the per-object mattes of every frame, and a
        per-object run the combined ones.
        """
        if not os.path.isdir(core.matting_dir):
            return []
        combined_name = core.matte_filename(core.COMBINED_OBJECT_ID)
        return [
            os.path.join(folder, name)
            for folder, _, names in os.walk(core.matting_dir)
            for name in names if (name != combined_name) == use_combined
        ]

    def confirm_replacing_mattes(self, points_list, combined, parent_window):
        """
        Ask before a run that would delete the mattes of the other kind (see
        _find_mattes_to_replace). Returns True to go on, which includes having none.
        """
        use_combined = self._uses_combined(points_list, combined)
        if not self._find_mattes_to_replace(use_combined):
            return True

        old, new = ("mattes of the individual objects", "combined matte") if use_combined else \
                   ("combined matte", "mattes of the individual objects")
        msg_box = QMessageBox(parent_window)
        msg_box.setIcon(QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("Replace Mattes")
        msg_box.setText(f"This project already has the {old}. The new {new} will replace "
                        f"{'them' if use_combined else 'it'} on all frames, including the ones outside "
                        "the in and out markers.\n\nTo keep the current result, cancel and export it first.")
        continue_button = msg_box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        cancel_button = msg_box.addButton(QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(cancel_button)
        msg_box.exec()
        return msg_box.clickedButton() is continue_button

    def _prepare_matte_output(self, use_combined):
        """Create the matting directory and delete the mattes that this run replaces"""
        os.makedirs(core.matting_dir, exist_ok=True)
        for path in self._find_mattes_to_replace(use_combined):
            os.remove(path)

    def load_matting_model(self, load_to_cpu=False, parent_window=None):
        raise NotImplementedError("Subclasses must implement load_matting_model()")

    def run_matting(self, points_list, parent_window, combined=False):
        raise NotImplementedError("Subclasses must implement run_matting()")


# ---------------------------------------------------------------------------
# MatAnyone backend
# ---------------------------------------------------------------------------

class MatAnyManager(MattingManager):
    """Matting manager that uses the MatAnyone / MatAnyone2 / MatAnyone-E model."""

    BACKEND = "matanyone"

    def load_matting_model(self, load_to_cpu=False, parent_window=None):
        """Load the MatAnyone model and return processor"""
        from matanyone.utils.get_default_model import get_matanyone_model

        device = self._prepare_device(load_to_cpu)
        settings_mgr = get_settings_manager()
        matting_model = settings_mgr.get_session_setting("matany_model", "MatAnyone2")
        max_size = settings_mgr.get_session_setting("matany_res", 0)
        combined = settings_mgr.get_session_setting("matany_combined", False)

        if matting_model == "MatAnyone-E":
            checkpoint = "./checkpoints/matanyone_e.pth"
            if not ensure_models("matanyone_e", parent=parent_window):
                return False  # user cancelled or download failed
        elif matting_model == "MatAnyone2":
            checkpoint = "./checkpoints/matanyone2.pth"
            if not ensure_models("matanyone2", parent=parent_window):
                return False  # user cancelled or download failed
        else:
            checkpoint = "./checkpoints/matanyone.pth"
            if not ensure_models("matanyone", parent=parent_window):
                return False  # user cancelled or download failed

        matanyone = get_matanyone_model(checkpoint, device=device)
        print(f"Loaded {matting_model} model to {device} with max size {max_size} and combined={combined}")

        # Initialize inference processor
        self._network, self._device = matanyone, device
        self.processor = self._new_processor()
        return self.processor

    def _read_frame(self, frame_path):
        """Frame as RGB uint8, resized for the model."""
        return self._resize_image(core.read_frame(frame_path))

    _to_unit_lut = {}

    @classmethod
    def _frame_to_tensor(cls, img, device):
        """
        uint8 HWC -> float32 CHW in 0..1, converted on the device instead of the CPU.
        A lookup table gives exactly the values of the CPU division (GPU division by
        255 may round differently), so results do not change.
        """
        lut = cls._to_unit_lut.get(device)
        if lut is None:
            lut = cls._to_unit_lut[device] = torch.tensor(np.arange(256) / 255., dtype=torch.float32, device=device)
        return lut[torch.from_numpy(img).to(device).int()].permute(2, 0, 1)

    def _frames_in_order(self, images, frame_numbers, start_frame_offset, pbar):
        """
        Yield (frame_number, resized RGB frame) for the frame numbers in order, reading
        the next frame in a background thread while the current one is on the GPU.
        Frame numbers outside `images` are skipped with a warning.
        """
        items = []
        for frame_number in frame_numbers:
            array_idx = frame_number - start_frame_offset
            if 0 <= array_idx < len(images):
                items.append((frame_number, images[array_idx]))
            else:
                pbar.write(f"Warning: Frame {frame_number} out of range for images array")
        if not items:
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self._read_frame, items[0][1])
            for i, (frame_number, _) in enumerate(items):
                img = pending.result()
                if i + 1 < len(items):
                    pending = pool.submit(self._read_frame, items[i + 1][1])
                yield frame_number, img

    def _new_processor(self):
        """A MatAnyone processor with empty memory."""
        from matanyone.inference.inference_core import InferenceCore
        return InferenceCore(self._network, cfg=self._network.cfg, device=self._device)

    @torch.inference_mode()
    def run_matting(self, points_list, parent_window, combined=False):
        """
        Run matting on all frames, using multiple keyframes for each object.

        Args:
            points_list (list): List of point dictionaries containing object_id and frame information
            parent_window: Parent window for progress dialog

        Returns:
            int: 1 if successful, 0 if cancelled/failed
        """
        if self.processor is None:
            print("Matting model not loaded")
            return 0

        core.DeviceManager.clear_cache()
        device = core.DeviceManager.get_device()
        frame_count = core.VideoInfo.total_frames

        start_frame, end_frame, frames_to_process = self._get_frame_range()
        print(f"Processing matting from frame {start_frame} to {end_frame} ({frames_to_process} frames)")

        # Get unique object IDs from points list
        object_ids = sorted(list(set(point['object_id'] for point in points_list if 'object_id' in point)))
        if not object_ids:
            print("No objects found for matting")
            return 0
        self._all_object_ids = object_ids  # neighbours for inter-object gap closing

        # Find all keyframes for each object (within processing range)
        object_keyframes = {}
        for object_id in object_ids:
            keyframes = sorted(list(set(
                point['frame'] for point in points_list
                if point.get('object_id') == object_id and start_frame <= point['frame'] <= end_frame
            )))
            if keyframes:
                object_keyframes[object_id] = keyframes

        # When combined mode is requested, run a single pass using the union of all
        # object masks loaded in memory — no files are written to disk.
        use_combined = self._uses_combined(points_list, combined)

        # The combined matte is planned around the objects with points in the range
        combined_keyframes, left_out = [], {}
        if use_combined:
            combined_keyframes, left_out = self._get_combined_keyframes(object_ids, object_keyframes)

        # Objects without points in the range start from one of their tracked masks
        without_points = [object_id for object_id in object_ids if object_id not in object_keyframes]
        start_frames = {}
        if without_points:
            areas = self._measure_masks(start_frame, end_frame, parent_window)
            if areas is None:
                print("Matting cancelled")
                return 0
            if use_combined:
                self._add_objects_without_points(without_points, areas, combined_keyframes, left_out)
            else:
                start_frames = self._find_start_frames(without_points, areas)
                object_keyframes.update({object_id: [frame] for object_id, frame in start_frames.items()})
            if not object_keyframes and not combined_keyframes:
                print("No points or masks found for any objects in the specified range")
                show_message_dialog(parent_window, title="No Masks in Range", type="warning",
                                    message=f"No object has a point or a mask between frames {start_frame} and "
                                            f"{end_frame}.\n\nAdd points in this range, or track the objects first.")
                return 0

        if use_combined:
            combine_ids = object_ids
            object_ids = [core.COMBINED_OBJECT_ID]
            object_keyframes = {core.COMBINED_OBJECT_ID: combined_keyframes}
        else:
            combine_ids = None

        if without_points and not self._confirm_start_frames(
                without_points, start_frames, left_out, start_frame, end_frame,
                combined_keyframes if use_combined else None, parent_window):
            print("Matting cancelled")
            return 0

        # Calculate total operations for progress tracking
        total_operations = 0
        for object_id, keyframes in object_keyframes.items():
            first_keyframe = keyframes[0]

            # Operations before first keyframe (backward propagation to start_frame)
            total_operations += first_keyframe - start_frame

            # Operations between keyframes and after last keyframe to end_frame
            for i in range(len(keyframes)):
                if i == len(keyframes) - 1:
                    total_operations += end_frame - keyframes[i] + 1
                else:
                    total_operations += keyframes[i + 1] - keyframes[i]

        # Create the matting directory and delete the mattes this run replaces
        self._prepare_matte_output(use_combined)

        progress_dialog, pbar = self._make_progress_dialog(parent_window, total_operations)

        images = self._collect_image_paths(start_frame, end_frame)

        operations_completed = 0

        # Process each object with its keyframes
        for object_id, keyframes in object_keyframes.items():
            if progress_dialog.wasCanceled():
                break

            pbar.set_description(core.object_label(object_id).capitalize())

            # Process segments for this object
            try:
                success = self._process_object_with_keyframes(
                    images, object_id, keyframes, end_frame + 1, device,
                    progress_dialog, operations_completed, total_operations, pbar, parent_window,
                    start_frame=start_frame, combine_ids=combine_ids
                )
            except Exception:
                # e.g. out of memory, or a matte could not be written: close progress UI and let the caller report it
                pbar.close()
                progress_dialog.close()
                self.propagated = False
                raise
            finally:
                # Between frames the cache is kept, because emptying it costs time
                core.DeviceManager.clear_cache()

            if not success:  # cancelled
                break

            # Update operations completed for this object
            first_keyframe = keyframes[0]
            operations_completed += first_keyframe - start_frame  # backward from first keyframe

            for i in range(len(keyframes)):
                if i == len(keyframes) - 1:
                    operations_completed += end_frame - keyframes[i] + 1  # last keyframe to end
                else:
                    operations_completed += keyframes[i + 1] - keyframes[i]  # between keyframes

        # Close tqdm progress bar
        pbar.close()

        # Final cleanup
        core.DeviceManager.clear_cache()

        if progress_dialog.wasCanceled():
            print("Matting cancelled")
            self.propagated = False
            progress_dialog.close()
            return 0
        else:
            progress_dialog.setValue(100)
            if frame_count == frames_to_process:
                self.propagated = True  # only set propagated to True if the entire video was processed
            else:
                self.propagated = False
            print("Matting completed")
            self._notify('matting_complete')
            return 1

    def _measure_masks(self, start_frame, end_frame, parent_window):
        """
        Measure the masks of every object in the range, after postprocessing, since that is
        what the model gets.

        Returns {frame: {object_id: area}}, or None if the user cancelled.
        """
        areas = {}
        progress = QProgressDialog("Looking for masks in the range...", "Cancel", start_frame, end_frame + 1, parent_window)
        progress.setWindowTitle("Please Wait")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()  # right away, so that the main window can't be used meanwhile
        try:
            for frame in range(start_frame, end_frame + 1):
                progress.setValue(frame)
                QApplication.processEvents()
                if progress.wasCanceled():
                    return None
                masks = core.load_postprocessed_masks_for_frame(frame, self._all_object_ids, return_combined=False)
                areas[frame] = {object_id: np.count_nonzero(mask) for object_id, mask in masks.items()}
        finally:
            progress.close()
        return areas

    def _find_start_frames(self, object_ids, areas):
        """
        Pick the frame with the largest mask of each object, for per-object mattes.
        Returns {object_id: frame} without the objects that have no mask in the range.
        """
        start_frames = {}
        for object_id in object_ids:
            best = max(areas, key=lambda frame: areas[frame].get(object_id, 0))
            if areas[best].get(object_id):
                start_frames[object_id] = best
        return start_frames

    @staticmethod
    def _is_tracked(object_id, frame):
        """True if the object has a mask file on the frame, even if it is not visible there."""
        return os.path.exists(os.path.join(core.mask_dir, f"{frame:05d}", core.matte_filename(object_id)))

    def _get_combined_keyframes(self, object_ids, object_keyframes):
        """
        Keyframes for a combined matte: the earliest one, plus the first keyframe of every
        object that isn't visible yet on the ones before it. The union mask replaces the
        matte on each keyframe, so a keyframe is only used if no object would be lost there.

        Returns the keyframes and {object_id: reason} with the objects that are left out.
        """
        keyframes = []
        left_out = {}
        included = set()  # objects that are part of the matte so far
        for object_id, frames in sorted(object_keyframes.items(), key=lambda item: item[1][0]):
            frame = frames[0]
            if object_id in included or frame in keyframes:
                continue
            missing = [i for i in sorted(included) if not self._is_tracked(i, frame)]
            if missing:
                left_out[object_id] = f"object {missing[0]} has no mask on frame {frame}"
                print(f"Warning: Object {object_id} is not included in the combined matte, because "
                      f"{left_out[object_id]}. Track the objects before matting.")
                continue
            keyframes.append(frame)
            included.update(self._visible_objects(frame, object_ids))
        return keyframes, {i: reason for i, reason in left_out.items() if i not in included}

    def _visible_objects(self, frame, object_ids):
        masks = core.load_postprocessed_masks_for_frame(frame, object_ids, return_combined=False)
        return {object_id for object_id, mask in masks.items() if np.any(mask)}

    def _add_objects_without_points(self, object_ids, areas, keyframes, left_out):
        """
        Add keyframes to a combined matte for object_ids, which have no points in the range.

        An object is only added if that doesn't remove another one: the objects already in the
        matte need a mask on the new keyframe, and the new object needs one on the keyframes
        after it. Of the possible frames, the one with the most objects is used, then the one
        with the largest masks. Updates keyframes, and left_out with a reason (None if the
        object has no mask in the range).
        """
        included = {i for frame in keyframes for i, area in areas[frame].items() if area}
        # The objects left out because of the frame of their points get another chance
        remaining = [object_id for object_id in [*object_ids, *left_out] if object_id not in included]
        while remaining:
            best = None  # (score, frame, objects)
            for frame, frame_areas in areas.items():
                objects = [i for i in remaining if frame_areas.get(i)
                           and all(self._is_tracked(i, later) for later in keyframes if later > frame)]
                if not objects or not all(self._is_tracked(i, frame) for i in included):
                    continue
                score = (sum(area > 0 for area in frame_areas.values()), sum(frame_areas.values()))
                if best is None or score > best[0]:
                    best = (score, frame, objects)
            if best is None:
                break
            keyframes.append(best[1])
            keyframes.sort()
            included.update(best[2])
            remaining = [object_id for object_id in remaining if object_id not in included]
            for object_id in best[2]:
                left_out.pop(object_id, None)

        for object_id in remaining:
            frame = max(areas, key=lambda frame: areas[frame].get(object_id, 0))
            if not areas[frame].get(object_id):
                left_out[object_id] = None
                continue
            missing = [i for i in sorted(included) if not self._is_tracked(i, frame)]
            if missing:
                left_out[object_id] = f"object {missing[0]} has no mask on frame {frame}"
            else:
                later = next(k for k in keyframes if k > frame and not self._is_tracked(object_id, k))
                left_out[object_id] = f"it has no mask on frame {later}"
            print(f"Warning: Object {object_id} is not included in the combined matte, because "
                  f"{left_out[object_id]}. Track the objects before matting.")

    def _confirm_start_frames(self, object_ids, start_frames, left_out, start_frame, end_frame, combined_keyframes,
                              parent_window):
        """
        Warn that object_ids have no points in the range, and say which ones will be part of the
        matte and the frames it will start from. Returns True if the user wants to continue.
        """
        def left_out_text(object_id):
            return f"Object {object_id}: it will be left out, because {left_out[object_id]}"

        lines = []
        for object_id in object_ids:
            if left_out.get(object_id):
                lines.append(left_out_text(object_id))
            elif object_id in left_out or (combined_keyframes is None and object_id not in start_frames):
                lines.append(f"Object {object_id}: no mask in this range, it will be left out")
            elif combined_keyframes is None:
                lines.append(f"Object {object_id}: matting will start from its mask on frame {start_frames[object_id]}")
            else:
                lines.append(f"Object {object_id}: it will be included, using its mask")
        others = [object_id for object_id in left_out if object_id not in object_ids]
        if others:
            lines.append("\nThese objects have points in the range, but can't be combined with the others:\n")
            lines.extend(left_out_text(object_id) for object_id in others)
        if combined_keyframes is not None:
            frames = ", ".join(str(frame) for frame in combined_keyframes)
            lines.append(f"\nThe combined matte will use the masks on frame{'s' if len(combined_keyframes) > 1 else ''} {frames}.")

        advice = "For better results, cancel and add points on a frame where each object is clearly visible."
        if any(left_out.values()):
            advice = "To include every object, cancel and track all of them through the whole range first."

        msg_box = QMessageBox(parent_window)
        msg_box.setIcon(QMessageBox.Icon.Warning)
        msg_box.setWindowTitle("No Points in Range")
        msg_box.setText(f"These objects have no points between frames {start_frame} and {end_frame}:\n\n"
                        + "\n".join(lines) + "\n\n" + advice)
        continue_button = msg_box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        cancel_button = msg_box.addButton(QMessageBox.StandardButton.Cancel)
        msg_box.setDefaultButton(cancel_button)
        msg_box.exec()
        return msg_box.clickedButton() is continue_button

    def _process_object_with_keyframes(self, images, object_id, keyframes, frame_count, device, progress_dialog,
                                       operations_completed, total_operations, pbar, parent_window, start_frame=0,
                                       combine_ids=None):
        """
        Process a single object using multiple keyframes.

        Args:
            images: List of image paths
            object_id: ID of the object to process (also the output file label)
            keyframes: Sorted list of keyframe indices for this object
            frame_count: Total number of frames
            device: Processing device
            progress_dialog: Progress dialog for user feedback
            operations_completed: Number of operations completed so far
            total_operations: Total operations for all objects
            pbar: tqdm progress bar
            parent_window: Parent window
            start_frame: Starting frame for the processing range
            combine_ids: If set, union masks for these IDs in memory rather than
                         loading a single object mask from disk

        Returns:
            bool: True if successful, False if cancelled. Raises an exception on failure.
        """
        first_keyframe = keyframes[0]

        # Start every object with empty memory. Otherwise the previous object's frames
        # stay in MatAnyone's memory under the same label and pull this matte towards it.
        self.processor = self._new_processor()

        # A mask can be empty (the object left the shot), but it has to exist
        for keyframe in keyframes:
            if not any(self._is_tracked(i, keyframe) for i in combine_ids or [object_id]):
                raise RuntimeError(f"There is no mask for {core.object_label(object_id)} on frame {keyframe}.")

        # Special case for single frame
        if len(images) == 1:
            if self._write_blank_mattes(object_id, [start_frame], combine_ids, progress_dialog, pbar) is None:
                return not progress_dialog.wasCanceled()
            mask, original_size = self._load_mask_for_matting(object_id, start_frame, device, combine_ids=combine_ids)
            return self._process_single_frame(images[0], mask, object_id, original_size, device,
                                               frame_number=start_frame, pbar=pbar)

        current_operations = operations_completed

        # 1. Process backward from first keyframe to start_frame
        if first_keyframe > start_frame:
            # If the object isn't visible on the keyframe, start from the closest frame before it where it is
            first_visible = self._write_blank_mattes(object_id, range(first_keyframe, start_frame - 1, -1),
                                                     combine_ids, progress_dialog, pbar)
            if progress_dialog.wasCanceled():
                return False
            if first_visible is not None:
                mask, original_size = self._load_mask_for_matting(object_id, first_visible, device,
                                                                  combine_ids=combine_ids)
                success = self._process_backward(images, mask, object_id, first_visible,
                                                 original_size, device, progress_dialog,
                                                 current_operations + first_keyframe - first_visible,
                                                 total_operations, parent_window, pbar, start_frame_offset=start_frame)
                if not success:
                    return False
            current_operations += first_keyframe - start_frame

        # 2. Process forward segments between keyframes
        for i in range(len(keyframes)):
            if progress_dialog.wasCanceled():
                return False

            current_keyframe = keyframes[i]

            if combine_ids and i > 0:
                # A new object appears here. In the memory of the previous frames its area
                # is background, which would remove it from the matte again.
                self.processor = self._new_processor()

            # Determine end frame for this segment
            if i == len(keyframes) - 1:
                end_frame = frame_count  # Last keyframe - process to end of range
            else:
                end_frame = keyframes[i + 1]  # Process to next keyframe (exclusive)

            # Process this forward segment. If the object isn't visible on the keyframe,
            # start from the next frame where it is
            if end_frame > current_keyframe:
                first_visible = self._write_blank_mattes(object_id, range(current_keyframe, end_frame),
                                                         combine_ids, progress_dialog, pbar)
                if progress_dialog.wasCanceled():
                    return False
                if first_visible is not None:
                    # Refresh the mask for each segment
                    mask, original_size = self._load_mask_for_matting(object_id, first_visible, device,
                                                                      combine_ids=combine_ids)
                    success = self._process_forward(images, mask, object_id, first_visible, original_size,
                                                    device, progress_dialog,
                                                    current_operations + first_visible - current_keyframe,
                                                    total_operations, parent_window, end_frame, pbar,
                                                    start_frame_offset=start_frame)
                    if not success:
                        return False
                current_operations += end_frame - current_keyframe

        return True

    def _write_blank_mattes(self, object_id, frame_numbers, combine_ids, progress_dialog, pbar):
        """
        Write a black matte on each frame, in order, until one where the object is visible.
        Returns that frame, or None if there is none or the user cancelled.
        """
        for frame_number in frame_numbers:
            mask = core.load_postprocessed_masks_for_frame(
                frame_number, combine_ids or self._all_object_ids, return_combined=True,
                object_id_filter=None if combine_ids else object_id)
            if mask is not None and np.any(mask):
                return frame_number

            mat_filename = os.path.join(core.matting_dir, f"{frame_number:05d}", core.matte_filename(object_id))
            os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
            core.imwrite(mat_filename, np.zeros((core.VideoInfo.height, core.VideoInfo.width), dtype=np.uint8))
            pbar.update(1)
            QApplication.processEvents()
            if progress_dialog.wasCanceled():
                return None
        return None

    def _process_single_frame(self, frame_path, mask, object_id, original_size, device, frame_number=0, pbar=None):
        """Process a single frame for matting"""
        try:
            img = self._frame_to_tensor(self._read_frame(frame_path), device)

            output_prob = self.processor.step(img, mask, objects=[1])
            for i in range(10):  # Warmup iterations
                output_prob = self.processor.step(img, first_frame_pred=True)

            mat = self.processor.output_prob_to_mask(output_prob)
            mat = mat.detach().cpu().numpy()
            mat = (mat * 255).astype(np.uint8)
            mat = self._restore_image_size(mat, original_size)

            mat_filename = os.path.join(core.matting_dir, f"{frame_number:05d}", core.matte_filename(object_id))
            os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
            core.imwrite(mat_filename, mat)
            return True

        except Exception as e:
            pbar.write(f"Error processing single frame: {e}")
            raise

    def _process_forward(self, images, mask, object_id, start_frame, original_size, device, progress_dialog,
                         operations_completed, total_operations, parent_window, end_frame=None, pbar=None,
                         start_frame_offset=0):
        """
        Process frames forward from start_frame.

        Args:
            images: List of image paths
            mask: Initial mask tensor
            object_id: Object ID
            start_frame: Starting frame (inclusive)
            original_size: Original image size
            device: Processing device
            progress_dialog: Progress dialog
            operations_completed: Operations completed before this segment
            total_operations: Total operations
            parent_window: Parent window
            end_frame: Ending frame (exclusive). If None, process to end of images.
            pbar: tqdm progress bar
            start_frame_offset: Offset for mapping array indices to absolute frame numbers

        Returns:
            bool: True if successful, False if cancelled. Raises an exception on failure.
        """
        if end_frame is None:
            end_frame = start_frame + len(images)

        # Get display update frequency from settings
        settings_mgr = get_settings_manager()
        display_update_frequency = settings_mgr.get_app_setting("display_update_frequency", 5)

        frames = self._frames_in_order(images, range(start_frame, end_frame), start_frame_offset, pbar)
        try:
            last_frame_number = None
            for frame_number, img in frames:
                if progress_dialog.wasCanceled():
                    self._force_display_update(parent_window, last_frame_number)
                    return False

                img = self._frame_to_tensor(img, device)

                if frame_number == start_frame:
                    # First frame - initialize with mask
                    output_prob = self.processor.step(img, mask, objects=[1])
                    for i in range(10):  # Warmup iterations
                        output_prob = self.processor.step(img, first_frame_pred=True)
                else:
                    # Subsequent frames - propagate
                    output_prob = self.processor.step(img)

                # Convert to matte
                mat = self.processor.output_prob_to_mask(output_prob)
                mat = mat.detach().cpu().numpy()
                mat = (mat * 255).astype(np.uint8)
                mat = self._restore_image_size(mat, original_size)

                # Save matte
                mat_filename = os.path.join(core.matting_dir, f"{frame_number:05d}", core.matte_filename(object_id))
                os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
                core.imwrite(mat_filename, mat)

                # Update display at the specified frequency
                if frame_number % display_update_frequency == 0:
                    try:
                        parent_window.frame_slider.setValue(frame_number)
                    except Exception as e:
                        print(f"Error updating display: {e}")

                last_frame_number = frame_number

                # Update progress
                if pbar is not None:
                    pbar.update(1)
                current_progress = int(((operations_completed + (frame_number - start_frame) + 1) * 100) / total_operations)
                progress_dialog.setValue(current_progress)
                QApplication.processEvents()

            # Always leave the slider showing the last frame actually processed.
            self._force_display_update(parent_window, last_frame_number)
            return True

        except Exception as e:
            pbar.write(f"Error in forward processing: {e}")
            self._force_display_update(parent_window, last_frame_number)
            raise  # e.g. out of memory: the caller tells the user
        finally:
            frames.close()

    def _process_backward(self, images, mask, object_id, start_frame, original_size, device, progress_dialog,
                          operations_completed, total_operations, parent_window, pbar=None, start_frame_offset=0):
        """Process frames backward from start_frame"""

        # Get display update frequency from settings
        settings_mgr = get_settings_manager()
        display_update_frequency = settings_mgr.get_app_setting("display_update_frequency", 5)

        frames = self._frames_in_order(images, range(start_frame, start_frame_offset - 1, -1), start_frame_offset, pbar)
        try:
            last_frame_number = None
            for frame_number, img in frames:
                if progress_dialog.wasCanceled():
                    self._force_display_update(parent_window, last_frame_number)
                    return False

                img = self._frame_to_tensor(img, device)

                if frame_number == start_frame:
                    # First frame - initialize with mask
                    output_prob = self.processor.step(img, mask, objects=[1])
                    for i in range(10):  # Warmup iterations
                        output_prob = self.processor.step(img, first_frame_pred=True)
                else:
                    # Subsequent frames - propagate
                    output_prob = self.processor.step(img)

                # Convert to matte
                mat = self.processor.output_prob_to_mask(output_prob)
                mat = mat.detach().cpu().numpy()
                mat = (mat * 255).astype(np.uint8)
                mat = self._restore_image_size(mat, original_size)

                # Save matte
                mat_filename = os.path.join(core.matting_dir, f"{frame_number:05d}", core.matte_filename(object_id))
                os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
                core.imwrite(mat_filename, mat)

                # Update display at the specified frequency
                if frame_number % display_update_frequency == 0:
                    try:
                        parent_window.frame_slider.setValue(frame_number)
                    except Exception as e:
                        print(f"Error updating display: {e}")

                last_frame_number = frame_number

                # Update progress
                if pbar is not None:
                    pbar.update(1)
                operations_completed += 1
                progress_dialog.setValue(operations_completed * 100 // total_operations)
                QApplication.processEvents()

            # Always leave the slider showing the last frame actually processed.
            self._force_display_update(parent_window, last_frame_number)
            return True

        except Exception as e:
            pbar.write(f"Error in backward processing: {e}")
            self._force_display_update(parent_window, last_frame_number)
            raise  # e.g. out of memory: the caller tells the user
        finally:
            frames.close()


# ---------------------------------------------------------------------------
# VideoMaMa backend
# ---------------------------------------------------------------------------

class VideoMaMaManager(MattingManager):
    """
    Matting manager that uses the VideoMaMa model.

    """

    BACKEND = "videomama"
    
    def __init__(self):
        super().__init__()
        self.pipeline = None

    def unload_matting_model(self):
        """Unload the VideoMaMa pipeline and free VRAM"""
        if self.pipeline is not None:
            try:
                if hasattr(self.pipeline, 'unet'):
                    self.pipeline.unet = None
                if hasattr(self.pipeline, 'vae'):
                    self.pipeline.vae = None
            except Exception as e:
                print(f"Warning during pipeline teardown: {e}")
            self.pipeline = None
        gc.collect()
        core.DeviceManager.clear_cache()
        print("Unloaded VideoMaMa model")
        
    def load_matting_model(self, load_to_cpu=False, parent_window=None):
        """
        Download the VideoMaMa models if needed. run_matting() loads them
        on the worker thread.
        """
        self._load_device = self._prepare_device(load_to_cpu)
        return ensure_models(["videomama", "svd_vae"], parent=parent_window)  # False if cancelled or failed

    def _load_pipeline(self):
        """Load the VideoMaMa pipeline. Safe to run on a worker thread."""
        from videomama.pipeline_svd_mask_numpy import VideoInferencePipeline

        try:
            self.pipeline = VideoInferencePipeline(
                base_model_path=os.path.join("checkpoints", "videomama"),
                unet_checkpoint_path=os.path.join("checkpoints", "videomama"),
                weight_dtype=torch.float16,
                device=str(self._load_device),
                enable_model_cpu_offload=False,    # Not much benefit here, since the vae is a small model
                vae_encode_chunk_size=1,          # Process VAE in small chunks, increasing doesnt help anything
                attention_mode="auto",            # Use xformers if available, else SDPA
                enable_vae_tiling=False,        # Tiling VAE is not worth it
                enable_vae_slicing=True,          # Process VAE one image at a time
            )
        except Exception as e:
            # The pipeline raises IOError, which would be reported as a problem with the user's files
            raise RuntimeError(f"The VideoMaMa model could not be loaded: {e}") from e
        settings = get_settings_manager()
        print(f"Loaded VideoMaMa model to {self._load_device} with "
              f"max size {settings.get_session_setting('matany_res', 0)}, "
              f"overlap={settings.get_session_setting('matany_overlap', 2)}, "
              f"batch={settings.get_session_setting('matany_chunk', 16)}, "
              f"combined={settings.get_session_setting('matany_combined', False)}")

    def run_matting(self, points_list, parent_window, combined=False):
        """
        Run matting on all frames, using tracked segmentation data.

        Args:
            points_list (list): List of point dictionaries containing object_id and frame information
            parent_window: Parent window for progress dialog
            combined (bool): If True, union all object masks into a single combined mask
                and run matting in a single pass instead of once per object.

        Returns:
            int: 1 if successful, 0 if cancelled/failed
        """

        core.DeviceManager.clear_cache()
        frame_count = core.VideoInfo.total_frames
        extension = core.get_frame_extension()
        settings_mgr = get_settings_manager()
        
        # --- VideoMaMa batch settings ---
        batch_size = settings_mgr.get_session_setting("matany_chunk", 16)   # frames per chunk sent to the model
        overlap = settings_mgr.get_session_setting("matany_overlap", 2)     # frames re-processed at each boundary for continuity
        if overlap == 0: 
            enable_boundary_blend = False
        else: 
            enable_boundary_blend = True # blend overlap frames linearly at chunk boundaries

        start_frame, end_frame, frames_to_process = self._get_frame_range()
        print(f"Processing matting from frame {start_frame} to {end_frame} ({frames_to_process} frames)")

        # Get unique object IDs from points list
        object_ids = sorted(list(set(point['object_id'] for point in points_list if 'object_id' in point)))
        if not object_ids:
            print("No objects found for matting")
            return 0
        self._all_object_ids = object_ids  # neighbours for inter-object gap closing

        # When combined mode is requested, run a single pass using the union of all
        # object masks loaded in memory — no files are written to disk.
        use_combined = self._uses_combined(points_list, combined)
        if use_combined:
            combine_ids = object_ids
            object_ids = [core.COMBINED_OBJECT_ID]
        else:
            combine_ids = None

        # Calculate total operations for progress tracking
        total_operations = len(self._generate_windows(frames_to_process, batch_size, overlap)) * len(object_ids)

        job = BackgroundJob(parent_window, title="Matting Progress", label="Loading VideoMaMa model...")
        self._last_frame = None
        output_prepared = False

        @torch.inference_mode()  # per thread, so it must be applied to the function the worker runs
        def task():
            nonlocal output_prepared
            # Weights loaded in inference mode made the UNet run at about half speed
            with torch.inference_mode(False):
                self._load_pipeline()
            job.check_cancelled()

            # Create the matting directory and delete the mattes this run replaces
            output_prepared = True
            self._prepare_matte_output(use_combined)

            job.setLabelText("Running matting...")
            job.setRange(0, 100)
            operations_completed = 0
            with tqdm(total=total_operations, desc="Matting Progress", unit="batch") as pbar:
                # Process each object separately
                for object_id in object_ids:
                    job.check_cancelled()
                    pbar.set_description(core.object_label(object_id).capitalize())
                    operations_completed += self._process_object(
                        object_id, start_frame, end_frame, overlap, batch_size, extension,
                        job, pbar, operations_completed,
                        total_operations, parent_window, combine_ids=combine_ids,
                        enable_boundary_blend=enable_boundary_blend
                    )

        try:
            job.run(task)
        except CancelledError:
            print("Matting cancelled")
            if output_prepared:  # otherwise the previous mattes are untouched
                self.propagated = False
            return 0
        except Exception:
            if output_prepared:
                self.propagated = False
            raise
        finally:
            core.DeviceManager.clear_cache()
            # Always leave the slider showing the last frame actually processed
            self._force_display_update(parent_window, self._last_frame)

        # only set propagated to True if the entire video was processed
        self.propagated = frame_count == frames_to_process
        print("Matting completed")
        self._notify('matting_complete')
        return 1

    def _load_batch(self, abs_start, abs_end, object_id, extension,
                    combine_ids=None, crop_rect=None, process_size=None):
        """
        Load a single batch window of frames and masks from disk, resized using
        the same proportional downscaling as MatAnyone (matany_res setting).
 
        If combine_ids is provided, masks for all IDs in that list are unioned
        in memory per frame rather than loading a single object mask from disk.
 
        If crop_rect is provided, both frames and masks are cropped to that region
        before being passed through _resize_image, so the model only processes the
        relevant portion of the frame.

        Args:
            abs_start:   Absolute start frame (inclusive)
            abs_end:     Absolute end frame (exclusive)
            object_id:   Object ID for mask lookup (ignored when combine_ids is set)
            extension:   Frame file extension
            combine_ids: Optional list of object IDs to union into a single mask
            crop_rect:   Optional (x1, y1, x2, y2) from core.compute_matting_crop_rect.
                         When set, frames and masks are cropped before resizing.
            process_size: (width, height) to resize the crop to
 
        Returns:
            tuple: (cond_frames, mask_frames, valid)
                - cond_frames: list of np.ndarray RGB uint8 (H, W, 3)
                - mask_frames: list of np.ndarray grayscale uint8 (H, W), binarized
                - valid: False if any source frame is missing
        """
        cond_frames = []
        mask_frames = []
 
        for frame_num in range(abs_start, abs_end):
            frame_path = os.path.join(core.frames_dir, f"{frame_num:05d}.{extension}")
            if not os.path.exists(frame_path):
                print(f"Warning: Frame not found: {frame_path}")
                return [], [], False
 
            # Load and convert frame to RGB, then proportionally downscale via matany_res
            frame = core.read_frame(frame_path)
            if crop_rect is not None:
                frame = core.crop_and_resize(frame, crop_rect, process_size)
            else:
                frame = self._resize_image(frame)
            resized_h, resized_w = frame.shape[:2]
 
            # Load mask — union across all combine_ids in memory, or single object from disk
            if combine_ids:
                union_mask = core.load_postprocessed_masks_for_frame(
                    frame_num, combine_ids, return_combined=True
                )
                if union_mask is not None:
                    if crop_rect is not None:
                        union_mask = core.apply_crop(union_mask, crop_rect)
                    mask = cv2.resize(union_mask, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
                else:
                    mask = np.zeros((resized_h, resized_w), dtype=np.uint8)
            else:
                mask = core.load_postprocessed_masks_for_frame(
                    frame_num, self._all_object_ids, return_combined=True, object_id_filter=object_id
                )
                if mask is not None:
                    if crop_rect is not None:
                        mask = core.apply_crop(mask, crop_rect)
                    mask = cv2.resize(mask, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
                else:
                    mask = np.zeros((resized_h, resized_w), dtype=np.uint8)
 
            # Binarize mask
            mask = (mask > 127).astype(np.uint8) * 255
 
            cond_frames.append(frame)
            mask_frames.append(mask)
 
        return cond_frames, mask_frames, True

    def _generate_windows(self, total_frames, batch_size, overlap):
        """
        Generate sliding window (start, end) pairs covering total_frames.
        end is exclusive. Overlap must be less than batch_size.

        Args:
            total_frames: Total frames to cover
            batch_size: Frames per batch 
            overlap: Overlap frames between consecutive batches

        Returns:
            list of (start, end) tuples (relative indices, end exclusive)
        """
        step = batch_size - overlap
        if step <= 0:
            print(f"Warning: overlap ({overlap}) >= batch_size ({batch_size}), clamping to batch_size - 1")
            overlap = batch_size - 1
            step = 1

        if total_frames <= batch_size:
            return [(0, total_frames)]

        windows = []
        pos = 0
        while pos < total_frames:
            end = min(pos + batch_size, total_frames)
            windows.append((pos, end))
            if end >= total_frames:
                break
            pos += step

        return windows


    def _process_object(self, object_id, start_frame, end_frame, overlap, batch_size, extension,
                        job, pbar, operations_completed, total_operations, parent_window,
                        combine_ids=None, enable_boundary_blend=True):
        """
        Process a single object across all frames using windowed batching.
 
        Args:
            object_id: Object ID to process (also the output file label)
            start_frame: First frame (inclusive)
            end_frame: Last frame (inclusive)
            overlap: Overlap frames between batches
            batch_size: Number of frames per chunk sent to the model
            extension: Frame file extension
            job: BackgroundJob running this, used for progress and cancelling
            pbar: tqdm progress bar
            operations_completed: Batches completed before this object (for progress math)
            total_operations: Total batch count across all objects
            parent_window: Parent window for display updates
            combine_ids: If set, union masks for these IDs in memory rather than
                         loading a single object mask from disk
            enable_boundary_blend: Linearly blend overlap frames at chunk boundaries
 
        Returns:
            int: Number of batches completed (cancelling raises CancelledError)
        """
        frames_to_process = end_frame - start_frame + 1
        settings_mgr = get_settings_manager()
        display_update_frequency = settings_mgr.get_app_setting("display_update_frequency", 5)
 
        # Original frame dimensions for restoring output
        first_frame_path = os.path.join(core.frames_dir, f"{start_frame:05d}.{extension}")
        first_frame_img = cv2.imread(first_frame_path)
        if first_frame_img is not None:
            original_h, original_w = first_frame_img.shape[:2]
        else:
            original_w = core.VideoInfo.width
            original_h = core.VideoInfo.height

        # Compute a single crop rect covering all mask extents across the full frame range.
        # This is done once before any batch processing so every batch uses an identical
        # spatial region, keeping output consistent across chunk boundaries.
        job.setLabelText(f"{core.object_label(object_id).capitalize()}: Finding region of interest...")

        label = core.object_label(object_id).capitalize()

        def on_bbox_progress(done, total):
            job.setLabelText(f"{label}: Finding region of interest... ({done}/{total})")
            return not job.wasCanceled()

        bbox = core.find_mask_bbox(
            range(start_frame, end_frame + 1),
            combine_ids or self._all_object_ids,
            object_id_filter=None if combine_ids else object_id,
            on_progress=on_bbox_progress,
            stop_when=lambda box: core.compute_matting_crop_rect(box, (original_w, original_h)) is None,
        )
        job.check_cancelled()
        crop_rect = core.compute_matting_crop_rect(bbox, (original_w, original_h))
        process_size = None

        if crop_rect is not None:
            cx1, cy1, cx2, cy2 = crop_rect
            crop_w, crop_h = cx2 - cx1 + 1, cy2 - cy1 + 1
            # The crop may use as many pixels as the full frame would at this resolution
            budget_size = core.limited_size(
                original_w, original_h, settings_mgr.get_session_setting("matany_res", 0),
                multiple=8, zero_means_unlimited=True)
            process_size = core.fit_to_pixel_budget((crop_w, crop_h), budget_size, multiple=8)
            pbar.write(f"{label}: crop rect ({cx1}, {cy1}) -> ({cx2}, {cy2})  "
                  f"[{crop_w}x{crop_h} of {original_w}x{original_h}], "
                  f"processing at {process_size[0]}x{process_size[1]}")
        else:
            pbar.write(f"{label}: Processing full frame")
 
        windows = self._generate_windows(frames_to_process, batch_size, overlap)
        batches_completed = 0

        # Stores soft alpha mattes (model working resolution, grayscale uint8) for the
        # last `overlap` frames of each batch.  Fed back as mask_frames for the overlap
        # frames of the next batch, giving the model continuity across chunk boundaries.
        # Kept soft (not binarized) so the model sees graduated edge information.
        previous_overlap_masks = None

        # Stores the last `overlap` committed alpha mattes at original resolution,
        # used for linear blending across the boundary after each non-first batch.
        prev_boundary_alphas = None

        for batch_idx, (window_start, window_end) in enumerate(windows):
            job.check_cancelled()
 
            abs_start = start_frame + window_start
            abs_end = start_frame + window_end  # exclusive
 
            # For non-first batches, the leading overlap frames are warm-up context only —
            # their output is discarded in favour of the already-committed result from the
            # previous batch. Only the non-overlap tail is saved.
            is_first_batch = (batch_idx == 0)
            output_start_offset = 0 if is_first_batch else overlap
 
            cond_frames, mask_frames, valid = self._load_batch(
                abs_start, abs_end, object_id, extension,
                combine_ids=combine_ids, crop_rect=crop_rect,
                process_size=process_size
            )
 
            if not valid:
                pbar.write(f"Warning: Skipping batch {batch_idx} for {core.object_label(object_id)} "
                    f"(frames {abs_start}-{abs_end - 1}) — missing data")
                pbar.update(1)
                batches_completed += 1
                # Reset both carry-overs so stale data is never injected after a gap
                previous_overlap_masks = None
                prev_boundary_alphas = None
                continue
 
            # --- FEEDBACK LOOP INJECTION ---
            # Replace the SAM2 masks for the overlap frames with the soft alpha mattes
            # predicted by the previous batch.  The model sees its own prior output as
            # guidance, encouraging consistent alpha values across the chunk boundary.
            if not is_first_batch and previous_overlap_masks is not None:
                for i in range(min(overlap, len(mask_frames), len(previous_overlap_masks))):
                    mask_frames[i] = previous_overlap_masks[i]
            # -------------------------------

            def _on_pipeline_progress(step, total, desc):
                job.setLabelText(f"Batch {batch_idx + 1}/{len(windows)} — {desc}")
                job.check_cancelled()

            device_type = core.DeviceManager.get_device().type 
            try:
                with torch.amp.autocast(device_type=device_type, enabled=False):
                    output_frames = self.pipeline.run(
                        cond_frames=cond_frames,
                        mask_frames=mask_frames,
                        seed=42,
                        progress_callback=_on_pipeline_progress,
                    )
            except CancelledError:
                raise
            except Exception as e:
                pbar.write(f"Error in VideoMaMa inference for batch {batch_idx}: {e}")
                raise
 
            # --- CAPTURE SOFT MASKS FOR NEXT BATCH ---
            # Store the last `overlap` frames of the current output at model resolution
            # (before _restore_image_size) as soft grayscale — NOT binarized, so the
            # model receives graduated edge values rather than a hard binary boundary.
            previous_overlap_masks = []
            for frame_out in output_frames[-overlap:]:
                alpha_out = cv2.cvtColor(frame_out, cv2.COLOR_RGB2GRAY)
                previous_overlap_masks.append(alpha_out)
            # -----------------------------------------
 
            # Discard leading overlap output on non-first batches
            committed_output = output_frames[output_start_offset:]

            # --- LINEAR BLEND AT CHUNK BOUNDARIES ---
            # The overlap frames were re-processed by the new batch, giving us a second
            # prediction for those already-committed frames (output_frames[0:overlap]).
            # We linearly blend the original committed alpha (prev_boundary_alphas) with
            # the new prediction across the overlap window and re-write those frames.
            if enable_boundary_blend and not is_first_batch and prev_boundary_alphas is not None:
                for i in range(min(overlap, len(prev_boundary_alphas), len(output_frames))):
                    new_alpha = cv2.cvtColor(output_frames[i], cv2.COLOR_RGB2GRAY)
                    new_alpha = self._restore_image_size(new_alpha, (cx2 - cx1 + 1, cy2 - cy1 + 1) if crop_rect else (original_w, original_h))
                    if crop_rect is not None:
                        new_alpha = core.expand_to_full(new_alpha, crop_rect, original_w, original_h)
                    new_weight = (i + 1) / (overlap + 1)
                    blended = (
                        (1.0 - new_weight) * prev_boundary_alphas[i].astype(np.float32)
                        + new_weight * new_alpha.astype(np.float32)
                    ).clip(0, 255).astype(np.uint8)
                    abs_blend_frame = abs_start + i
                    mat_filename = os.path.join(core.matting_dir, f"{abs_blend_frame:05d}", core.matte_filename(object_id))
                    os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
                    core.imwrite(mat_filename, blended)
            # -----------------------------------------

            # Collect the last `overlap` committed alphas (original resolution) for the
            # next batch's boundary blend, then write all committed frames to disk.
            current_boundary_alphas = []
            for i, frame_out in enumerate(committed_output):
                abs_frame = abs_start + output_start_offset + i
                alpha = cv2.cvtColor(frame_out, cv2.COLOR_RGB2GRAY)

                # Restore to the cropped region's pixel dimensions first, then expand
                # back into the full frame canvas so the saved matte is always full-size.
                if crop_rect is not None:
                    crop_w = cx2 - cx1 + 1
                    crop_h = cy2 - cy1 + 1
                    alpha = self._restore_image_size(alpha, (crop_w, crop_h))
                    final_alpha = core.expand_to_full(alpha, crop_rect, original_w, original_h)
                else:
                    final_alpha = self._restore_image_size(alpha, (original_w, original_h))

                if i >= len(committed_output) - overlap:
                    current_boundary_alphas.append(final_alpha.copy())
 
                mat_filename = os.path.join(core.matting_dir, f"{abs_frame:05d}", core.matte_filename(object_id))
                os.makedirs(os.path.dirname(mat_filename), exist_ok=True)
                core.imwrite(mat_filename, final_alpha)
 
                if abs_frame % display_update_frequency == 0:
                    job.call_on_gui(parent_window.frame_slider.setValue, abs_frame)

                self._last_frame = abs_frame

            prev_boundary_alphas = current_boundary_alphas if len(current_boundary_alphas) == overlap else None
 
            # Update progress
            pbar.update(1)
            batches_completed += 1
            current_progress = int(((operations_completed + batches_completed) * 100) / max(total_operations, 1))
            job.setValue(min(current_progress, 99))
 
            core.DeviceManager.clear_cache()

        return batches_completed

# ---------------------------------------------------------------------------
# Manager Selection
# ---------------------------------------------------------------------------

def create_matting_manager() -> MattingManager:
    """
    Instantiate the correct matting manager based on the 'matting_model' session setting.
    """
    settings_mgr = get_settings_manager()
    matting_model = settings_mgr.get_session_setting("matany_model", "MatAnyone")
    if matting_model == "VideoMaMa":
        return VideoMaMaManager()
    return MatAnyManager()
