# sammie/removal.py
import cv2
import os
import numpy as np
import torch
import shutil
import gc
from tqdm import tqdm
from PySide6.QtWidgets import QProgressDialog, QApplication
from PySide6.QtCore import Qt
from sammie import core
from sammie.settings_manager import get_settings_manager
from sammie.model_downloader import ensure_models


class RemovalManager(core.CallbackMixin):
    """Manager for object removal operations"""

    def __init__(self):
        super().__init__()
        self.pipe = None
        self.propainterx_pipeline = None
        self.propagated = False  # whether removal has been completed

    def load_minimax_model(self, parent_window=None):
        from diffusers.models import AutoencoderKLWan
        from diffusers.schedulers import UniPCMultistepScheduler
        from minimax_remover.pipeline_minimax_remover import Minimax_Remover_Pipeline
        from minimax_remover.transformer_minimax_remover import Transformer3DModel

        settings_mgr = get_settings_manager()
        minimax_vae_tiling = True
        core.DeviceManager.clear_cache()
        device = core.DeviceManager.get_device()

        # Move the models into minimax folder (for better organization) if they aren't already there
        # This will be removed in a future version
        try:
            if os.path.exists("checkpoints/transformer"):
                shutil.copytree("checkpoints/transformer","checkpoints/minimax/transformer",dirs_exist_ok=True)
                shutil.rmtree("checkpoints/transformer")
            if os.path.exists("checkpoints/vae"):
                shutil.copytree("checkpoints/vae","checkpoints/minimax/vae",dirs_exist_ok=True)
                shutil.rmtree("checkpoints/vae")
            if os.path.exists("checkpoints/scheduler"):
                shutil.copytree("checkpoints/scheduler","checkpoints/minimax/scheduler",dirs_exist_ok=True)
                shutil.rmtree("checkpoints/scheduler")
        except Exception as e:
            print(f"Warning: Failed to move existing model files: {e}")


        # download models if they don't exist
        if not ensure_models(["minimax_transformer", "minimax_vae"], parent=parent_window):
            return False

        # Load the minimax remover models
        model_path = "./checkpoints/minimax/"
        vae = AutoencoderKLWan.from_pretrained(
            f"{model_path}/vae",
            torch_dtype=torch.float16,
            device=device
        )
        transformer = Transformer3DModel.from_pretrained(
            f"{model_path}/transformer",
            torch_dtype=torch.float16,
            device=device
        )
        scheduler = UniPCMultistepScheduler.from_pretrained(
            f"{model_path}/scheduler"
        )

        self.pipe = Minimax_Remover_Pipeline(
            transformer=transformer,
            vae=vae,
            scheduler=scheduler
        )

        self.pipe.enable_model_cpu_offload()
        self.pipe.enable_vae_slicing()
        if minimax_vae_tiling:
            self.pipe.enable_vae_tiling()
            print("VAE tiling enabled")

        return self.pipe

    def unload_minimax_model(self):
        if self.pipe is not None:
            try:
                self.pipe.maybe_free_model_hooks()
            except Exception as e:
                print(f"Warning: Could not free model hooks: {e}")

            self.pipe.transformer = None
            self.pipe.vae = None
            self.pipe.scheduler = None
            self.pipe = None

        gc.collect()
        core.DeviceManager.clear_cache()
        print("Unloaded MiniMax-Remover model")

    def _plan_crop(self, points, start_frame, end_frame, resize_fn, multiple,
                   inpaint_grow, progress_dialog):
        """
        Decide which region of the frames to inpaint, and at what size.

        One fixed rect covering the masks on every frame in the range is used, so the
        models see a stable picture over time.

        Args:
            resize_fn: resize_image_minimax or resize_image_propainterx

        Returns:
            (crop_rect, process_size). Both are None when the full frame should be
            processed as before. process_size is (width, height).
            Returns False if the user cancelled.
        """
        if not get_settings_manager().get_session_setting("removal_crop", True):
            return None, None

        object_ids = sorted(set(p['object_id'] for p in points if 'object_id' in p))
        progress_dialog.setLabelText("Finding region of interest...")

        frame_w, frame_h = core.VideoInfo.width, core.VideoInfo.height

        def on_progress(done, total):
            progress_dialog.setLabelText(f"Finding region of interest... ({done}/{total})")
            QApplication.processEvents()
            return not progress_dialog.wasCanceled()

        def too_large(box):
            return (box[2] - box[0] + 1) * (box[3] - box[1] + 1) >= 0.9 * frame_w * frame_h

        bbox = core.find_mask_bbox(range(start_frame, end_frame + 1), object_ids,
                                   on_progress=on_progress, stop_when=too_large)
        if bbox is False:
            return False
        if bbox is None:
            return None, None

        blank = np.zeros((frame_h, frame_w), dtype=np.uint8)
        full_h, full_w = resize_fn(blank, mask=True).shape[:2]

        # composite_removal_over_original grows and then feathers the mask.
        # The crop has to contain all of that.
        margin = max(0, inpaint_grow + self.COMPOSITE_GROW) + self.FEATHER_RADIUS

        crop_rect = core.compute_inpaint_crop_rect(
            bbox, (frame_w, frame_h), (full_w, full_h), margin, multiple=multiple
        )
        if crop_rect is None:
            tqdm.write("Crop to object: region is too large to benefit, processing full frame")
            return None, None

        crop_size = (crop_rect[2] - crop_rect[0] + 1, crop_rect[3] - crop_rect[1] + 1)
        process_size = core.fit_to_pixel_budget(crop_size, (full_w, full_h), multiple)
        tqdm.write(f"Crop to object: {crop_size[0]}x{crop_size[1]} region at ({crop_rect[0]}, {crop_rect[1]}) "
                   f"of {frame_w}x{frame_h}, processing at {process_size[0]}x{process_size[1]}")
        return crop_rect, process_size

    def _resize_for_model(self, image, resize_fn, crop_rect, process_size, mask=False):
        """Apply the crop (if any) and resize a frame or mask to the processing size."""
        if crop_rect is None:
            return resize_fn(image, mask=mask)
        return core.crop_and_resize(image, crop_rect, process_size, mask=mask)

    # The paste-back mask is grown by this much beyond the mask the model removed, then
    # blurred. One pixel more than the blur radius keeps the removed area fully filled.
    COMPOSITE_GROW = 11
    FEATHER_RADIUS = 10

    @staticmethod
    def _plan_minimax_chunks(total, chunk_length, overlap):
        """
        Split `total` frames into chunks as (start, new_start, end), end exclusive.
        Frames start..new_start-1 are already filled and serve as context.
        chunk_length 0 means everything in one pass.
        """
        if chunk_length <= 0 or total <= chunk_length:
            return [(0, 0, total)]
        chunks = [(0, 0, chunk_length)]
        done = chunk_length
        while done < total:
            end = min(total, done - overlap + chunk_length)
            # The last chunk keeps its full length by taking more context
            chunks.append((end - chunk_length, done, end))
            done = end
        return chunks

    def run_object_removal_minimax(self, points, parent_window=None):
        """
        Run MiniMax-Remover (inpainting) on all frames.
        Combines masks for all objects and loads all frames and masks into memory upfront.

        Args:
            points (list): List of point dictionaries containing object_id and frame information
            parent_window: Parent window for progress dialog

        Returns:
            int: 1 if successful, 0 if cancelled/failed
        """
        frame_count = core.VideoInfo.total_frames
        settings_mgr = get_settings_manager()
        device = core.DeviceManager.get_device()
        self.propagated = False

        # Determine frame range to process
        start_frame, end_frame, frames_to_process = core.get_frame_range()

        print(f"Processing removal from frame {start_frame} to {end_frame} ({frames_to_process} frames)")

        # Get settings
        minimax_steps = 6
        inpaint_grow = settings_mgr.get_session_setting("inpaint_grow", 0)

        # Create progress dialog
        progress_dialog = QProgressDialog("Loading MiniMax-Remover model...", "Cancel", 0, 0, parent_window)
        progress_dialog.setWindowTitle("Object Removal Progress")
        progress_dialog.setWindowModality(Qt.ApplicationModal)
        progress_dialog.show()
        print(f"Loading MiniMax-Remover model to {device}...")
        QApplication.processEvents()

        # Load model (close the application-modal dialog if loading raises)
        try:
            self.load_minimax_model(parent_window=parent_window)
        except Exception:
            progress_dialog.close()
            raise
        if self.pipe is None:
            print("Error loading MiniMax-Remover model")
            progress_dialog.close()
            return 0

        # Link progress dialog to pipeline
        self.pipe.progress_dialog = progress_dialog

        # The overall bar replaces the pipeline's own denoising-step bar
        self.pipe.set_progress_bar_config(disable=True)

        # Create output directory if it doesn't exist (don't clear existing frames)
        os.makedirs(core.removal_dir, exist_ok=True)

        # One bar for the whole run (after model load), so the elapsed time covers every stage
        with tqdm(total=frames_to_process, desc="Object Removal Progress", unit="frame") as pbar:
            self.pipe.status_callback = pbar.set_postfix_str

            # Load and prepare data
            pbar.set_postfix_str("Preparing")
            QApplication.processEvents()
            try:
                plan = self._plan_crop(points, start_frame, end_frame, self.resize_image_minimax, 16,
                                       inpaint_grow, progress_dialog)
                if plan is False:
                    progress_dialog.close()
                    return 0
                crop_rect, process_size = plan
            except Exception:
                progress_dialog.close()
                raise

            chunk_length = 81
            overlap = 9
            chunks = self._plan_minimax_chunks(frames_to_process, chunk_length, overlap)
            extension = core.get_frame_extension()
            device_type = device.type
            filled = {}  # frame index -> finished frame at model resolution, used as context

            def to_model_range(frame):
                return frame.astype(np.float32) / 127.5 - 1.0

            tqdm.write(f"Running inference in {len(chunks)} chunk(s)...")

            for chunk_number, (chunk_start, new_start, chunk_end) in enumerate(chunks):
                if progress_dialog.wasCanceled():
                    tqdm.write("User cancelled MiniMax processing.")
                    progress_dialog.close()
                    return 0

                if len(chunks) > 1:
                    progress_dialog.setWindowTitle(
                        f"Object Removal - chunk {chunk_number + 1} of {len(chunks)}")
                    tqdm.write(f"Chunk {chunk_number + 1}/{len(chunks)}: frames "
                          f"{start_frame + new_start} to {start_frame + chunk_end - 1}")

                # Frames before new_start were filled by an earlier chunk. They go in as
                # finished frames with nothing masked, so the model sees them as real background.
                context_count = new_start - chunk_start
                chunk_frames = [filled[i] for i in range(chunk_start, new_start)]
                # Only this chunk's new frames are loaded, so RAM use doesn't grow with clip length
                pbar.set_postfix_str("Loading frames and masks")
                try:
                    loaded = self._load_all_frames_and_masks(
                        points, self.resize_image_minimax, inpaint_grow,
                        start_frame + new_start, start_frame + chunk_end - 1, progress_dialog,
                        crop_rect=crop_rect, process_size=process_size)
                except Exception:
                    progress_dialog.close()
                    raise
                if loaded is None:
                    progress_dialog.close()
                    return 0
                frames, masks = loaded
                chunk_frames += [to_model_range(frame) for frame in frames]
                chunk_masks = [np.zeros_like(masks[0])] * context_count + masks

                # The model needs 4n+1 frames. Chunk lengths already are, so only a single pass is padded.
                if len(chunks) == 1:
                    pad_frames = (4 - (len(chunk_frames) % 4)) % 4 + 1
                else:
                    pad_frames = (1 - len(chunk_frames)) % 4
                chunk_frames += [chunk_frames[-1]] * pad_frames
                chunk_masks += [chunk_masks[-1]] * pad_frames

                frames_tensor = masks_tensor = None
                try:
                    frames_tensor = torch.from_numpy(np.stack(chunk_frames)).half().to(device)
                    masks_tensor = torch.from_numpy(np.stack(chunk_masks) > 127).half().to(device)[:, :, :, None]

                    QApplication.processEvents()
                    with torch.autocast(device_type=device_type, enabled=False), torch.no_grad():
                        output = self.pipe(
                            images=frames_tensor,
                            masks=masks_tensor,
                            num_frames=masks_tensor.shape[0],
                            height=masks_tensor.shape[1],
                            width=masks_tensor.shape[2],
                            num_inference_steps=minimax_steps,
                            generator=torch.Generator(device=device).manual_seed(42),
                        ).frames[0]
                except Exception as e:
                    progress_dialog.close()
                    if "cancelled" in str(e).lower():
                        tqdm.write("User cancelled MiniMax processing.")
                        return 0
                    raise
                finally:
                    del frames_tensor, masks_tensor

                # Save only the new frames. Context frames were saved by an earlier chunk,
                # and padding frames are dropped.
                progress_dialog.setLabelText("Saving frames...")
                pbar.set_postfix_str("Saving frames")
                QApplication.processEvents()
                try:
                    with core.BackgroundTasks() as saver:
                        for index in range(new_start, chunk_end):
                            result = output[index - chunk_start]
                            saver.submit(self._save_removal_frame, np.uint8(result * 255),
                                         start_frame + index, points, extension, crop_rect)

                            # Keep real pixels outside the mask, so color shifts don't carry over
                            if len(chunks) > 1:
                                filled[index] = np.where(masks[index - new_start][:, :, None] > 127,
                                                         result * 2.0 - 1.0,
                                                         to_model_range(frames[index - new_start])).astype(np.float32)
                except Exception:
                    progress_dialog.close()
                    raise

                # The with block above has finished writing these frames
                pbar.update(chunk_end - new_start)

                # Show the last finished frame. setValue() does nothing if the slider is
                # already there (e.g. on a re-run), so redraw explicitly in that case.
                if parent_window is not None:
                    last_frame = start_frame + chunk_end - 1
                    if parent_window.frame_slider.value() == last_frame:
                        parent_window._update_current_frame_display()
                    else:
                        parent_window.frame_slider.setValue(last_frame)
                    QApplication.processEvents()

                # No later chunk reaches further back than one chunk length
                for index in [i for i in filled if i < chunk_end - chunk_length]:
                    del filled[index]
                del output, frames, masks, loaded, chunk_frames, chunk_masks
                core.DeviceManager.clear_cache()

        if frame_count == frames_to_process:  # only set propagated if the whole video was processed
            self.propagated = True
        else:
            self.propagated = False
        print("Processing complete!")
        progress_dialog.close()
        return True

    def _load_all_frames_and_masks(self, points_list, resize_fn, inpaint_grow, start_frame, end_frame,
                                   progress_dialog, crop_rect=None, process_size=None):
        """
        Load all frames and corresponding combined masks into memory, resized for the model.
        They are kept as uint8, because float32 would need four times the RAM.

        Args:
            points_list (list): List of point dictionaries containing object_id and frame info.
            resize_fn: resize_image_minimax or resize_image_propainterx
            inpaint_grow (int): Grow/shrink parameter for masks.
            start_frame (int): Starting frame (inclusive)
            end_frame (int): Ending frame (inclusive)
            progress_dialog: Shows the progress, and is checked for cancellation

        Returns:
            tuple: (frames, masks), or None if the user cancelled
                - frames: list of np.ndarray (uint8, HxWx3, RGB)
                - masks: list of np.ndarray (uint8, HxW, {0, 255})
        """
        extension = core.get_frame_extension()

        # Get all unique object IDs
        object_ids = sorted(list(set(p['object_id'] for p in points_list if 'object_id' in p)))
        if not object_ids:
            tqdm.write("No objects found — returning empty frame/mask arrays.")
            return [], []

        frames = []
        masks = []
        total = end_frame - start_frame + 1

        for i, frame_number in enumerate(range(start_frame, end_frame + 1)):
            progress_dialog.setLabelText(f"Loading frames and masks... ({i}/{total})")
            if progress_dialog.maximum() > 0:
                progress_dialog.setValue(int(i / total * 100))
            QApplication.processEvents()
            if progress_dialog.wasCanceled():
                tqdm.write("User cancelled while loading frames.")
                return None

            frame_path = os.path.join(core.frames_dir, f"{frame_number:05d}.{extension}")

            # Load frame
            frame = cv2.imread(frame_path)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Combine postprocessed masks for all objects on this frame (falls back to an
            # all-black mask, matching the frame's shape, if none are found)
            combined_mask = core.load_postprocessed_masks_for_frame(
                frame_number, object_ids, return_combined=True
            )
            if combined_mask is None:
                combined_mask = np.zeros(frame.shape[:2], np.uint8)

            # Only apply the inpaint_grow portion (grow was already applied in core.apply_mask_postprocessing)
            if inpaint_grow != 0:
                combined_mask = core.grow_shrink(combined_mask, inpaint_grow)

            # Crop and resize frame and mask
            frame = self._resize_for_model(frame, resize_fn, crop_rect, process_size)
            combined_mask = self._resize_for_model(combined_mask, resize_fn, crop_rect, process_size, mask=True)
            combined_mask = ((combined_mask > 127) * 255).astype(np.uint8)

            frames.append(frame)
            masks.append(combined_mask)

        tqdm.write(f"Loaded {len(frames)} frames and masks into memory.")
        return frames, masks

    def _save_removal_frame(self, frame, frame_number, points, extension, crop_rect=None):
        """Composite one processed RGB uint8 frame and write it. Safe to run on a worker thread."""
        composited = self.composite_removal_over_original(frame, frame_number, points, crop_rect=crop_rect)
        output_path = os.path.join(core.removal_dir, f"{frame_number:05d}.{extension}")
        core.imwrite(output_path, cv2.cvtColor(composited, cv2.COLOR_RGB2BGR))

    def composite_removal_over_original(self, processed_frame, frame_number, points, crop_rect=None):
        """
        Composite a processed removal frame over the original full-resolution frame.
        Only the masked regions use the processed (lower-res) frame, everything else
        uses the original full-resolution frame.

        Args:
            processed_frame: Processed frame from removal pipeline (RGB, may be lower resolution)
            frame_number: Frame number to load original for
            points: Points list to determine which masks to use
            crop_rect: Region of the original frame that processed_frame covers, or None

        Returns:
            np.ndarray: Composited RGB frame at original resolution
        """
        settings_mgr = get_settings_manager()
        original_size = (core.VideoInfo.width, core.VideoInfo.height)  # (width, height) for cv2.resize

        # Load original full-resolution image
        original_frame = core.load_base_frame(frame_number)
        if original_frame is None:
            print(f"Warning: Could not load original frame {frame_number}, using processed frame only")
            if crop_rect is None:
                return cv2.resize(processed_frame, original_size, interpolation=cv2.INTER_LINEAR)
            raise OSError(f"Could not load original frame {frame_number}")

        # Resize processed frame to original size, or back into its place in the frame
        if crop_rect is None:
            frame_restored = cv2.resize(processed_frame, original_size, interpolation=cv2.INTER_LINEAR)
        else:
            x1, y1, x2, y2 = crop_rect
            frame_restored = original_frame.copy()
            frame_restored[y1:y2 + 1, x1:x2 + 1] = cv2.resize(
                processed_frame, (x2 - x1 + 1, y2 - y1 + 1), interpolation=cv2.INTER_LINEAR)

        # Load postprocessed original masks
        object_ids = list(dict.fromkeys(p['object_id'] for p in points if 'object_id' in p))
        original_mask = (
            core.load_postprocessed_masks_for_frame(frame_number, object_ids, return_combined=True)
            if object_ids else None
        )

        if original_mask is None:
            return original_frame

        # Apply additional inpaint_grow
        inpaint_grow = settings_mgr.get_session_setting("inpaint_grow", 0)
        inpaint_grow = inpaint_grow + self.COMPOSITE_GROW  # make room for feathering

        if inpaint_grow != 0:
            original_mask = core.grow_shrink(original_mask, inpaint_grow)

        # Apply feathering to the mask for smoother transitions
        feather_radius = self.FEATHER_RADIUS
        mask_feathered = cv2.GaussianBlur(original_mask, (feather_radius * 2 + 1, feather_radius * 2 + 1), 0)

        # Only pixels under the feathered mask can change, so blend just that box
        x, y, w, h = cv2.boundingRect(mask_feathered)
        if w == 0:
            return original_frame
        box = (slice(y, y + h), slice(x, x + w))
        alpha = mask_feathered[box][:, :, None].astype(np.float32) / 255.0

        # Composite in floating point to avoid precision loss
        composited_float = (frame_restored[box].astype(np.float32) * alpha +
                            original_frame[box].astype(np.float32) * (1 - alpha))

        # Convert back to uint8 (original_frame was loaded for this call, so edit it in place)
        original_frame[box] = np.clip(composited_float, 0, 255).astype(np.uint8)

        return original_frame

    def resize_image_minimax(self, image, mask=False):
        """
        Resize image based on minimax internal resolution setting.
        - Downscales if the smaller side exceeds max_size.
        - Always ensures dimensions are multiples of 16 (rounded down).
        - Skips resizing if the output size would be identical.
        - Uses INTER_NEAREST for masks, INTER_AREA otherwise.
        """
        settings_mgr = get_settings_manager()
        max_size = settings_mgr.get_session_setting("minimax_resolution", 480)
        return core.resize_to_limit(image, max_size, multiple=16, mask=mask)

    def load_propainterx_model(self, parent_window=None):
        from propainterx.propainterx_pipeline import ProPainterXPipeline

        device = core.DeviceManager.get_device()
        core.DeviceManager.clear_cache()

        model_dir = "./checkpoints/propainterx/"
        propainter_ckpt = os.path.join(model_dir, "ProPainter.pth")
        flowcomp_ckpt = os.path.join(model_dir, "recurrent_flow_completion.pth")
        memfof_model_dir = os.path.join(model_dir, "memfof")

        # download models if they don't exist
        if not ensure_models(["propainter", "flow_completion", "memfof"], parent=parent_window):
            return False

        self.propainterx_pipeline = ProPainterXPipeline(
            device=device,
            propainter_ckpt=propainter_ckpt,
            flowcomp_ckpt=flowcomp_ckpt,
            memfof_model_dir=memfof_model_dir,
            fp16=True,
            clear_cache=core.DeviceManager.clear_cache,
        )
        self.propainterx_pipeline.load()
        return self.propainterx_pipeline

    def unload_propainterx_model(self):
        if self.propainterx_pipeline is not None:
            try:
                self.propainterx_pipeline.unload()
            except Exception as e:
                print(f"Warning: Could not unload ProPainterX model cleanly: {e}")
            self.propainterx_pipeline = None

        gc.collect()
        core.DeviceManager.clear_cache()
        tqdm.write("Unloaded ProPainterX model")

    def resize_image_propainterx(self, image, mask=False):
        """
        Resize image based on the propainterx internal resolution setting.
        - Downscales if the smaller side exceeds max_size.
        - Always ensures dimensions are multiples of 8 (rounded down), as required by ProPainterX.
        - Skips resizing if the output size would be identical.
        - Uses INTER_NEAREST for masks, INTER_AREA otherwise.
        """
        settings_mgr = get_settings_manager()
        max_size = settings_mgr.get_session_setting("propainterx_resolution", 720)
        return core.resize_to_limit(image, max_size, multiple=8, mask=mask)

    def run_object_removal_propainterx(self, points, parent_window=None):
        """
        Run ProPainterX (inpainting) on all frames.
        Combines masks for all objects and loads all frames and masks into memory upfront.

        Args:
            points (list): List of point dictionaries containing object_id and frame information
            parent_window: Parent window for progress dialog

        Returns:
            int: 1 if successful, 0 if cancelled/failed
        """
        from propainterx.propainterx_pipeline import CancelledError

        frame_count = core.VideoInfo.total_frames
        settings_mgr = get_settings_manager()
        self.propagated = False

        # Determine frame range to process
        start_frame, end_frame, frames_to_process = core.get_frame_range()

        print(f"Processing removal from frame {start_frame} to {end_frame} ({frames_to_process} frames)")

        # Get settings
        inpaint_grow = settings_mgr.get_session_setting("inpaint_grow", 0)  # object removal grow

        extension = core.get_frame_extension()

        progress_dialog = QProgressDialog("Loading ProPainterX model...", "Cancel", 0, 0, parent_window)
        progress_dialog.setWindowTitle("Object Removal Progress")
        progress_dialog.setWindowModality(Qt.ApplicationModal)
        progress_dialog.setAutoClose(False)
        progress_dialog.setAutoReset(False)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.show()
        QApplication.processEvents()

        try:
            if self.load_propainterx_model(parent_window=parent_window) is False:
                progress_dialog.close()
                return 0
        except Exception:
            progress_dialog.close()
            raise

        progress_dialog.setRange(0, 100)
        progress_dialog.setValue(0)
        # Create output directory if it doesn't exist (don't clear existing frames)
        os.makedirs(core.removal_dir, exist_ok=True)

        # One bar for the whole run (after model load), so the elapsed time covers every stage
        with tqdm(total=frames_to_process, desc="Object Removal Progress", unit="frame") as pbar:
            pbar.set_postfix_str("Loading frames and masks")

            try:
                plan = self._plan_crop(points, start_frame, end_frame, self.resize_image_propainterx, 8,
                                       inpaint_grow, progress_dialog)
                if plan is False:
                    progress_dialog.close()
                    return 0
                crop_rect, process_size = plan
                loaded = self._load_all_frames_and_masks(points, self.resize_image_propainterx, inpaint_grow,
                                                         start_frame, end_frame, progress_dialog,
                                                         crop_rect=crop_rect, process_size=process_size)
                if loaded is None:
                    progress_dialog.close()
                    return 0
                frames, masks = loaded
            except Exception:
                progress_dialog.close()
                raise

            # Between loading and the first pipeline stage, show a busy state instead of a stale 100%
            progress_dialog.setLabelText("Preparing ProPainterX...")
            progress_dialog.setRange(0, 0)
            QApplication.processEvents()

            if not frames:
                tqdm.write("No frames to process.")
                progress_dialog.close()
                return 0

            def on_progress(stage_idx, stage_count, label, done, total):
                if progress_dialog.maximum() == 0:
                    progress_dialog.setRange(0, 100)
                percent = int((done / total) * 100) if total else 100
                progress_dialog.setLabelText(f"Stage {stage_idx + 1}/{stage_count}: {label} ({done}/{total})")
                progress_dialog.setValue(percent)
                pbar.set_postfix_str(f"Stage {stage_idx + 1}/{stage_count}: {label} ({done}/{total})")
                QApplication.processEvents()

            def should_cancel():
                QApplication.processEvents()
                return progress_dialog.wasCanceled()

            try:
                with core.BackgroundTasks() as saver:
                    def on_frame_done(idx, frame):
                        saver.submit(self._save_removal_frame, frame, start_frame + idx,
                                     points, extension, crop_rect)
                        pbar.update()

                    self.propainterx_pipeline.run(
                        frames, masks, on_progress=on_progress, on_frame_done=on_frame_done,
                        should_cancel=should_cancel
                    )
            except CancelledError:
                tqdm.write("User cancelled ProPainterX processing.")
                self.propagated = False
                progress_dialog.close()
                self.unload_propainterx_model()
                return 0
            except Exception:  # not only RuntimeError: numpy raises MemoryError if the RAM is full
                self.propagated = False
                progress_dialog.close()
                self.unload_propainterx_model()
                raise
            finally:
                del frames, masks

        if frame_count == frames_to_process:  # only set propagated if the whole video was processed
            self.propagated = True
        else:
            self.propagated = False
        print("Processing complete!")
        progress_dialog.close()
        self._notify('removal_complete')
        return 1

    def clear_removal(self):
        """Clear removal data"""
        if os.path.exists(core.removal_dir):
            shutil.rmtree(core.removal_dir)
        os.makedirs(core.removal_dir)
        self.propagated = False
        print("Object removal data cleared")
