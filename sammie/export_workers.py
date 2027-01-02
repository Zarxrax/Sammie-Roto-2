# sammie/export_workers.py
"""
Export worker threads for different export modes.
"""
import os
import cv2
import av
import numpy as np
import OpenEXR
import Imath
from fractions import Fraction
from PySide6.QtCore import QThread, Signal
from sammie import sammie
from sammie.core import BackgroundTasks, VideoInfo, has_combined_matte, COMBINED_OBJECT_ID, frames_missing_split_masks
from sammie.export_formats import ExportSettings, FormatRegistry
import re


# Color primaries and transfer characteristics to tag exported videos with, by color matrix
# (VideoInfo.color_space). The numbers only partly match: 9 is BT.2020 as matrix and as
# primaries, but a log curve as transfer. The transfer of BT.2020 sources is not known
# (it can be SDR, PQ or HLG), so it is left unspecified (2).
COLOR_TAGS = {
    1: (1, 1),   # BT.709
    4: (4, 4),   # FCC
    5: (5, 6),   # BT.601 PAL
    6: (6, 6),   # BT.601 NTSC
    7: (7, 7),   # SMPTE 240M
    9: (9, 2),   # BT.2020
}


def get_sequence_offset(settings_mgr) -> int:
    """Start frame of an imported image sequence (0 if none).
    Added to the internal 0-based frame index when naming exported frames."""
    if settings_mgr is None:
        return 0
    try:
        return max(0, int(settings_mgr.get_session_setting("sequence_start_frame", 0) or 0))
    except (TypeError, ValueError):
        return 0


def sequence_frame_filename(base_filename: str, frame_num: int, ext: str,
                            total_frames: int, offset: int = 0) -> str:
    """Filename for one frame of a sequence export.
    Single-frame projects get no frame number. Used by SequenceExportWorker to write
    frames and by the export dialog to predict them for the overwrite check"""
    if total_frames < 2:
        return f"{base_filename}.{ext}"
    return f"{base_filename}.{frame_num + offset:04d}.{ext}"


def export_frame_range(use_inout: bool, in_point, out_point, total_frames: int):
    """(start_frame, end_frame) of an export, inclusive. Each marker also works without
    the other, as in tracking and matting."""
    start_frame, end_frame = 0, total_frames - 1
    if use_inout:
        if in_point is not None:
            start_frame = max(0, in_point)
        if out_point is not None:
            end_frame = min(total_frames - 1, out_point)
    return start_frame, end_frame


class ExportError(Exception):
    """An export problem to show to the user as it is, without a traceback"""


class BaseExportWorker(QThread):
    """Base worker thread for exports"""
    
    progress_updated = Signal(int)
    status_updated = Signal(str)
    finished = Signal(bool, str)
    
    def __init__(self, settings: ExportSettings, points, total_frames, parent_window=None):
        super().__init__()
        self.settings = settings
        self.points = points
        self.total_frames = total_frames
        self.should_cancel = False
        self.parent_window = parent_window
        
        # Calculate frame range
        self.start_frame, self.end_frame = export_frame_range(settings.use_inout, settings.in_point, settings.out_point, total_frames)
        
        self.export_frame_count = self.end_frame - self.start_frame + 1
    
    def cancel(self):
        self.should_cancel = True
    
    def _has_nothing_to_export(self) -> bool:
        """True if there would be no image to write: a matte needs at least one object"""
        return self.settings.output_type.endswith('-Matte') and not self.points

    def _get_view_options(self, output_type: str, antialias: bool) -> dict:
        """Get view options for rendering"""
        settings_mgr = self.parent_window.settings_mgr if self.parent_window else None
        bgcolor = (0, 255, 0)
        if settings_mgr:
            bgcolor = settings_mgr.get_session_setting("bgcolor", (0, 255, 0))
        
        view_options = {'view_mode': output_type}
        
        if output_type.startswith('Segmentation-'):
            view_options['antialias'] = antialias
            if output_type == 'Segmentation-BGcolor':
                view_options['bgcolor'] = bgcolor
        elif output_type.startswith('Matting-'):
            if output_type == 'Matting-BGcolor':
                view_options['bgcolor'] = bgcolor
        elif output_type == 'ObjectRemoval':
            view_options['show_removal_mask'] = False
        
        return view_options
    
    def _no_image_error(self, frame_num: int) -> ExportError:
        """Error for a frame without an image. Skipping it would shorten the video or leave
        a gap in the sequence, or report success without having written anything."""
        if not self.points:
            return ExportError("Nothing to export: there are no objects. "
                               "Add points on the Segmentation tab first.")
        return ExportError(f"Export stopped: there is no {self.settings.output_type} image for frame {frame_num}. "
                           "See the console for details.")

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Sanitize name for use in filenames or layer names"""
        if not name:
            return "unnamed"
        sanitized = re.sub(r'[^\w]', '_', name)
        sanitized = re.sub(r'_+', '_', sanitized)
        sanitized = sanitized.strip('_')
        return sanitized[:20] if len(sanitized) > 20 else sanitized or "unnamed"


class VideoExportWorker(BaseExportWorker):
    """Worker for video export (single or multiple files)"""
    
    def __init__(self, settings: ExportSettings, points, total_frames, 
                 output_paths: list, object_ids: list = None, parent_window=None):
        super().__init__(settings, points, total_frames, parent_window)
        self.output_paths = output_paths  # List of output paths
        self.object_ids = object_ids or [settings.object_id]
        self.format = FormatRegistry.get_format(settings.format_id)
    
    def run(self):
        if self._has_nothing_to_export():
            self.finished.emit(False, "No objects found to export")
            return
        try:
            if len(self.output_paths) > 1:
                self._export_multiple()
            else:
                self._export_single(self.output_paths[0], self.object_ids[0])
                if self.should_cancel:
                    self._cleanup_files([self.output_paths[0]])
                    raise InterruptedError("Export was cancelled by user")
                frame_range_msg = f" (frames {self.start_frame}-{self.end_frame})" if self.settings.use_inout else ""
                self.finished.emit(True, f"Video exported successfully{frame_range_msg} to {self.output_paths[0]}")
        except InterruptedError as e:
            # User cancelled - emit with cancel message
            self.finished.emit(False, str(e))
        except ExportError as e:
            self.finished.emit(False, str(e))
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self.finished.emit(False, f"Export failed: {e}\n\n{tb}")
    
    def _export_multiple(self):
        """Export multiple videos for different objects"""
        total_progress_steps = len(self.output_paths) * self.export_frame_count
        current_step = 0
        exported_files = []
        
        for i, (output_path, object_id) in enumerate(zip(self.output_paths, self.object_ids)):
            if self.should_cancel:
                self._cleanup_files(exported_files)
                raise InterruptedError("Export was cancelled by user")
            
            object_label = "combined matte" if object_id == COMBINED_OBJECT_ID else f"object {object_id}"
            self.status_updated.emit(f"Exporting {object_label} ({i+1}/{len(self.output_paths)})...")
            
            try:
                self._export_single(output_path, object_id, current_step, total_progress_steps)
                exported_files.append(output_path)
                current_step += self.export_frame_count
            except InterruptedError:
                # Re-raise cancel exception after cleanup
                self._cleanup_files(exported_files)
                raise
            except Exception as e:
                self._cleanup_files(exported_files)
                raise e
        
        if self.should_cancel:
            self._cleanup_files(exported_files)
            raise InterruptedError("Export was cancelled by user")
        
        self.status_updated.emit("All exports completed successfully")
        files_text = "\n".join([os.path.basename(f) for f in exported_files])
        frame_range_msg = f" (frames {self.start_frame}-{self.end_frame})" if self.settings.use_inout else ""
        self.finished.emit(True, f"Successfully exported {len(exported_files)} videos{frame_range_msg}:\n{files_text}")
    
    def _export_single(self, output_path: str, object_id: int, 
                      progress_offset: int = 0, total_progress_steps: int = None):
        """Export a single video file. If it fails or is cancelled, the incomplete file is deleted."""
        if total_progress_steps is None:
            total_progress_steps = self.export_frame_count
        
        object_id_filter = None if object_id == -1 else object_id
        has_alpha = 'Alpha' in self.settings.output_type
        
        # Create output container
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)  # the filename can contain subfolders
        # Without write_colr, MOV and MP4 files get no color tags if any of them is unspecified
        is_mov = output_path.lower().endswith(('.mov', '.mp4'))
        container = av.open(output_path, mode='w', options={'movflags': 'write_colr'} if is_mov else {})
        
        # Get frame rate
        fps = VideoInfo.fps
        fps_rational = self._convert_fps_to_fraction(fps)
        
        # Create video stream
        stream = container.add_stream(self.format.get_codec_name(), rate=fps_rational)
        # x264 and x265 only accept even sizes: repeat the last column / row if needed
        needs_even_size = self.format.get_codec_name() in ('libx264', 'libx265')
        pad_right = VideoInfo.width % 2 if needs_even_size else 0
        pad_bottom = VideoInfo.height % 2 if needs_even_size else 0
        stream.codec_context.width = VideoInfo.width + pad_right
        stream.codec_context.height = VideoInfo.height + pad_bottom
        stream.codec_context.pix_fmt = self.format.get_pixel_format(has_alpha)
        stream.codec_context.sample_aspect_ratio = Fraction(VideoInfo.pixel_aspect)
        
        # Restore the source colorspace metadata onto the output stream
        src_cs    = int(VideoInfo.color_space)
        if src_cs not in COLOR_TAGS: src_cs = 1 # Default to BT.709 if unspecified
        primaries, transfer = COLOR_TAGS[src_cs]

        # Determine whether the output pixel format is YUV or RGB
        is_yuv_output = not stream.codec_context.pix_fmt.startswith(('rgb', 'rgba', 'bgr', 'bgra', 'gbr', 'abgr', 'argb'))
        output_range = 1 if is_yuv_output else 2  # limited for YUV, full for RGB

        stream.codec_context.color_primaries = primaries
        stream.codec_context.color_trc       = transfer
        stream.codec_context.colorspace      = src_cs
        stream.codec_context.color_range     = output_range

        # Set codec options
        codec_options = self.format.get_codec_options(self.settings.quality, has_alpha)
        
        for key, value in codec_options.items():
            stream.codec_context.options[key] = value

        writing = False  # until then, a file that is being replaced is still intact

        def write(packets):
            nonlocal writing
            for packet in packets:
                if not writing:
                    container.start_encoding()  # creates the file, or fails without touching it
                    writing = True
                container.mux(packet)

        try:
            pts_counter = 0
            for i, frame_num in enumerate(range(self.start_frame, self.end_frame + 1)):

                if self.should_cancel:
                    raise InterruptedError("Export was cancelled by user")
                
                # Get frame data
                view_options = self._get_view_options(self.settings.output_type, self.settings.antialias)
                frame_array = sammie.update_image(
                    frame_num, view_options, self.points, 
                    return_numpy=True, object_id_filter=object_id_filter
                )
                
                if frame_array is None:
                    raise self._no_image_error(frame_num)
                
                # Handle alpha channel
                if has_alpha and frame_array.shape[2] != 4:
                    alpha_channel = np.full((frame_array.shape[0], frame_array.shape[1], 1), 255, dtype=np.uint8)
                    frame_array = np.concatenate([frame_array, alpha_channel], axis=2)
                elif not has_alpha and frame_array.shape[2] == 4:
                    frame_array = frame_array[:, :, :3]

                if pad_right or pad_bottom:
                    frame_array = cv2.copyMakeBorder(frame_array, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE)

                # Create AV frame
                av_format = 'rgba' if has_alpha else 'rgb24'
                av_frame = av.VideoFrame.from_ndarray(frame_array, format=av_format)
                
                # Force proper conversion to encoder format
                if is_yuv_output:
                    av_frame = av_frame.reformat(
                        format=stream.codec_context.pix_fmt,
                        src_colorspace=src_cs,
                        dst_colorspace=src_cs,
                        src_color_range=2,  # input is always full range RGB
                        dst_color_range=1,  # we want limited range YUV output
                    )
                    av_frame.colorspace  = src_cs
                    av_frame.color_range = 1  # frame is now limited range YUV
                else:
                    # RGB formats keep full range
                    av_frame.colorspace  = src_cs
                    av_frame.color_range = 2     # frame remains full range RGB

                # Set PTS
                av_frame.pts = pts_counter
                pts_counter += 1

                # Encode and write
                write(stream.encode(av_frame))

                # Update progress
                current_progress_step = progress_offset + i + 1
                progress = int(current_progress_step / total_progress_steps * 100)
                self.progress_updated.emit(progress)
            
            # Flush remaining frames
            write(stream.encode())
            container.close()
        except BaseException:
            try:
                container.close()
            except Exception:
                pass  # e.g. the disk is full; the first error is the one to report
            if writing:
                self._cleanup_files([output_path])
            raise
    
    @staticmethod
    def _convert_fps_to_fraction(fps: float) -> Fraction:
        """Convert float FPS to fraction for exact representation"""
        if abs(fps - 29.97) < 0.01:
            return Fraction(30000, 1001)
        elif abs(fps - 23.976) < 0.01:
            return Fraction(24000, 1001)
        elif abs(fps - 59.94) < 0.01:
            return Fraction(60000, 1001)
        else:
            return Fraction(fps).limit_denominator()
    
    @staticmethod
    def _cleanup_files(file_paths: list):
        """Clean up partially exported files"""
        for path in file_paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass


class SequenceExportWorker(BaseExportWorker):
    """Worker for frame sequence export (EXR, PNG)"""
    
    def __init__(self, settings: ExportSettings, points, total_frames, 
                 base_filename: str, parent_window=None):
        super().__init__(settings, points, total_frames, parent_window)
        self.base_filename = base_filename
        self.format = FormatRegistry.get_format(settings.format_id)
        # Added to the internal 0-based frame index when naming files, so exports
        # keep the numbering of an imported sequence that didn't start at 0
        self.sequence_offset = get_sequence_offset(getattr(self.parent_window, 'settings_mgr', None))

    def _frame_filename(self, frame_num: int, ext: str) -> str:
        """Numbered filename for sequences; no frame number for a single-frame project"""
        return sequence_frame_filename(
            self.base_filename, frame_num, ext, self.total_frames, self.sequence_offset
        )
    
    def run(self):
        if self._has_nothing_to_export():
            self.finished.emit(False, "No objects found to export")
            return
        try:
            os.makedirs(self.settings.output_dir, exist_ok=True)  # the filename can contain subfolders
            if self.format.format_id == 'exr':
                self._export_exr_sequence()
            elif self.format.format_id == 'png':
                self._export_png_sequence()
            else:
                raise ValueError(f"Unsupported sequence format: {self.format.format_id}")
        except InterruptedError as e:
            # User cancelled - emit with cancel message
            self.finished.emit(False, str(e))
        except ExportError as e:
            self.finished.emit(False, str(e))
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self.finished.emit(False, f"Export failed: {e}\n\n{tb}")
    
    def _export_exr_sequence(self):
        """Export EXR frame sequence with multiple object layers"""
        output_dir = self.settings.output_dir
        
        # Get all unique object IDs
        all_object_ids = sorted(set(point['object_id'] for point in self.points))
        has_objects = bool(all_object_ids)

        # Objects that would have to be split out of a combined matte but have no
        # segmentation mask on some frame are left out instead of exported as empty layers.
        skipped_ids = []
        if self.settings.output_type.startswith('Matting'):
            unavailable = frames_missing_split_masks(all_object_ids, self.start_frame, self.end_frame)
            skipped_ids = sorted(unavailable)
            all_object_ids = [i for i in all_object_ids if i not in unavailable]

        # A combined matte (combined.png) is not tied to any point object.
        # Add it as its own layer so Matting-Matte EXR exports aren't empty.
        if (self.settings.output_type.startswith('Matting') and has_objects
                and any(has_combined_matte(f) for f in range(self.start_frame, self.end_frame + 1))):
            all_object_ids = [COMBINED_OBJECT_ID] + all_object_ids

        if not all_object_ids:
            self.finished.emit(False, "No objects found to export")
            return
        
        # Get object names
        object_names = {}
        if self.parent_window and hasattr(self.parent_window, 'settings_mgr'):
            object_names = self.parent_window.settings_mgr.get_session_setting("object_names", {})
        
        exported_files = []
        
        for i, frame_num in enumerate(range(self.start_frame, self.end_frame + 1)):
            if self.should_cancel:
                self._cleanup_files(exported_files)
                raise InterruptedError("Export was cancelled by user")
            
            self.status_updated.emit(f"Exporting frame {frame_num + 1}/{self.end_frame + 1}...")
            
            frame_filename = self._frame_filename(frame_num, "exr")
            frame_path = os.path.join(output_dir, frame_filename)
            
            try:
                exr_data = {}
                view_options = self._get_view_options(self.settings.output_type, self.settings.antialias)
                
                # Export each object as a layer
                for obj_id in all_object_ids:
                    mask_array = sammie.update_image(
                        frame_num, view_options, self.points,
                        return_numpy=True, object_id_filter=obj_id
                    )

                    # Always write every layer, black if the object isn't visible, so the
                    # sequence has no missing frames and the same layers on all of them
                    if mask_array is None:
                        mask_array = np.zeros((VideoInfo.height, VideoInfo.width), dtype=np.uint8)
                    # Convert to grayscale if needed
                    if len(mask_array.shape) == 3 and mask_array.shape[2] > 1:
                        mask_array = mask_array[:, :, 0]

                    # Normalize to 0-1 range
                    if mask_array.dtype == np.uint8:
                        mask_array = mask_array.astype(np.float32) / 255.0
                    elif mask_array.dtype != np.float32:
                        mask_array = mask_array.astype(np.float32)

                    # Generate layer name
                    object_name = object_names.get(str(obj_id), "")
                    if obj_id == COMBINED_OBJECT_ID:
                        layer_name = 'Combined.Y'
                    elif object_name:
                        sanitized_name = self._sanitize_name(object_name)
                        layer_name = f'{obj_id}_{sanitized_name}.Y'
                    else:
                        layer_name = f'Object_{obj_id}.Y'

                    exr_data[layer_name] = mask_array

                # Include original frame if requested
                if self.settings.include_original:
                    original_view_options = {'view_mode': 'None'}
                    original_array = sammie.update_image(
                        frame_num, original_view_options, self.points,
                        return_numpy=True, object_id_filter=None
                    )
                    
                    if original_array is None:
                        raise ExportError(f"Export stopped: the original image of frame {frame_num} "
                                          "can't be read. See the console for details.")
                    if original_array.dtype == np.uint8:
                        original_array = original_array.astype(np.float32) / 255.0
                    elif original_array.dtype != np.float32:
                        original_array = original_array.astype(np.float32)
                    
                    # Convert sRGB-encoded values to linear for exr
                    original_array = np.clip(original_array, 0.0, 1.0)
                    original_array = np.where(original_array <= 0.04045, original_array / 12.92, ((original_array + 0.055) / 1.055) ** 2.4).astype(np.float32)
                    
                    # Split RGB channels
                    if len(original_array.shape) == 3 and original_array.shape[2] >= 3:
                        exr_data['R'] = original_array[:, :, 0]
                        exr_data['G'] = original_array[:, :, 1]
                        exr_data['B'] = original_array[:, :, 2]
                    else:
                        exr_data['Y'] = original_array
                
                # Write EXR file
                self._write_exr_file(frame_path, exr_data)
                exported_files.append(frame_path)
                
                progress = int((i + 1) / self.export_frame_count * 100)
                self.progress_updated.emit(progress)
                
            except InterruptedError:
                # Re-raise cancel exception
                raise
            except Exception as e:
                print(f"Error exporting frame {frame_num + 1}: {e}")
                self._cleanup_files(exported_files)
                raise e
        
        if self.should_cancel:
            self._cleanup_files(exported_files)
            raise InterruptedError("Export was cancelled by user")
        
        self.status_updated.emit("EXR sequence export completed")
        frame_range_msg = f" (frames {self.start_frame}-{self.end_frame})" if self.settings.use_inout else ""
        message = f"Successfully exported {len(exported_files)} EXR frames{frame_range_msg} to {output_dir}"
        if skipped_ids:
            skipped_text = ", ".join(f"object {i}" for i in skipped_ids)
            message += (f"\n\nSkipped {skipped_text}: they can't be extracted from the combined matte "
                        "because segmentation masks are missing on some frames.")
        self.finished.emit(True, message)
    
    def _export_png_sequence(self):
        """Export PNG frame sequence"""
        output_dir = self.settings.output_dir
        object_id_filter = None if self.settings.object_id == -1 else self.settings.object_id
        has_alpha = 'Alpha' in self.settings.output_type
        
        exported_files = []
        
        def save(frame_array, frame_path):
            """Encode and write one frame. Runs on a worker thread."""
            code = cv2.COLOR_RGBA2BGRA if has_alpha else cv2.COLOR_RGB2BGR
            ok, encoded = cv2.imencode('.png', cv2.cvtColor(frame_array, code),
                                       [cv2.IMWRITE_PNG_COMPRESSION, 4])
            if not ok:
                raise RuntimeError(f"Failed to encode PNG {frame_path}")
            try:
                encoded.tofile(frame_path)
            except OSError:
                self._cleanup_files([frame_path])  # several writes can fail at once if the disk is full
                raise
            exported_files.append(frame_path)

        try:
            # Frames are rendered here one at a time, then encoded and written in the background
            with BackgroundTasks() as saver:
                for i, frame_num in enumerate(range(self.start_frame, self.end_frame + 1)):
                    if self.should_cancel:
                        break

                    self.status_updated.emit(f"Exporting frame {frame_num + 1}/{self.end_frame + 1}...")

                    frame_path = os.path.join(output_dir, self._frame_filename(frame_num, "png"))

                    # Get frame data
                    view_options = self._get_view_options(self.settings.output_type, self.settings.antialias)
                    frame_array = sammie.update_image(
                        frame_num, view_options, self.points,
                        return_numpy=True, object_id_filter=object_id_filter
                    )

                    if frame_array is None:
                        raise self._no_image_error(frame_num)

                    # Handle alpha channel
                    if has_alpha and frame_array.shape[2] != 4:
                        alpha_channel = np.full((frame_array.shape[0], frame_array.shape[1], 1), 255, dtype=np.uint8)
                        frame_array = np.concatenate([frame_array, alpha_channel], axis=2)
                    elif not has_alpha and frame_array.shape[2] == 4:
                        frame_array = frame_array[:, :, :3]

                    saver.submit(save, frame_array, frame_path)

                    self.progress_updated.emit(int((i + 1) / self.export_frame_count * 100))
        except Exception as e:
            # The with block has finished all writes, so none can recreate a removed file
            print(f"Error exporting PNG sequence: {e}")
            self._cleanup_files(exported_files)
            raise

        if self.should_cancel:
            self._cleanup_files(exported_files)
            raise InterruptedError("Export was cancelled by user")
        
        self.status_updated.emit("PNG sequence export completed")
        frame_range_msg = f" (frames {self.start_frame}-{self.end_frame})" if self.settings.use_inout else ""
        self.finished.emit(True, f"Successfully exported {len(exported_files)} PNG frames{frame_range_msg} to {output_dir}")
    
    @staticmethod
    def _write_exr_file(filepath: str, data_dict: dict, color_space: int = 1):
        """Write EXR file with multiple layers"""

        try:
            first_layer = next(iter(data_dict.values()))
            height, width = first_layer.shape
            
            header = OpenEXR.Header(width, height)
            header['pixelAspectRatio'] = float(Fraction(VideoInfo.pixel_aspect))
            FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
            
            # Declare channels
            header['channels'] = {name: Imath.Channel(FLOAT) for name in data_dict.keys()}
            
            # Enable ZIP compression
            header['compression'] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
            
            out = OpenEXR.OutputFile(filepath, header)
            
            # Prepare channel data
            channels = {}
            for name, arr in data_dict.items():
                if arr.dtype != np.float32:
                    arr = arr.astype(np.float32)
                arr = np.ascontiguousarray(arr)
                channels[name] = arr.tobytes()
            
            out.writePixels(channels)
            out.close()
            
        except Exception as e:
            raise RuntimeError(f"Failed to write EXR file: {e}")
    
    @staticmethod
    def _cleanup_files(file_paths: list):
        """Clean up partially exported files"""
        for path in file_paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass
