# sammie/core.py
import cv2
import os
import numpy as np
import torch
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from sammie.settings_manager import get_settings_manager

# .........................................................................................
# Global variables
# .........................................................................................

temp_dir = "temp"
frames_dir = os.path.join(temp_dir, "frames")
mask_dir = os.path.join(temp_dir, "masks")
backup_dir = os.path.join(temp_dir, "masks_backup")
matting_dir = os.path.join(temp_dir, "matting")
removal_dir = os.path.join(temp_dir, "removal")

def imwrite(path, image, params=None):
    """cv2.imwrite that fails loudly.

    cv2.imwrite returns False instead of raising when it cannot write (disk
    full, missing folder, no permission, unsupported extension), which would
    otherwise drop frames, masks or mattes silently.
    """
    ok = cv2.imwrite(path, image, params) if params is not None else cv2.imwrite(path, image)
    if not ok:
        raise IOError(f"Could not write image: {path} (disk full, no permission or unsupported format?)")
    return True


PALETTE = [
    (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128), (128, 0, 128), (0, 128, 128),
    (128, 128, 128), (64, 0, 0), (191, 0, 0), (64, 128, 0), (191, 128, 0), (64, 0, 128),
    (191, 0, 128), (64, 128, 128), (191, 128, 128), (0, 64, 0), (128, 64, 0), (0, 191, 0),
    (128, 191, 0), (0, 64, 128), (128, 64, 128)
]

class VideoInfo:
    width = 0
    height = 0
    fps = 0
    total_frames = 0
    color_space = 1
    pixel_aspect = "1"  # width / height of a pixel as a fraction, e.g. "64/45" for anamorphic video

class DeviceManager:
    _device = None
    _dtype = torch.float32

    @classmethod
    def setup_device(cls):
        """Detect and set up the best available device"""
        if cls._device is not None:
            return cls._device  # already set

        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        print("PyTorch version:", torch.__version__)

        is_rocm = "rocm" in torch.__version__.lower()

        # Prevent MIOpen from recompiling kernels on every run 
        if is_rocm:
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

        # On Windows, redirect MIOpen's (AMD ROCm) db/cache files 
        # into this app's own folder instead of the user's global profile 
        if os.name == "nt" and is_rocm:
            miopen_cache_root = Path(__file__).resolve().parents[1] / ".runtime_cache" / "miopen"
            miopen_db_path = miopen_cache_root / "db"
            miopen_kernel_cache_path = miopen_cache_root / "cache"
            miopen_db_path.mkdir(parents=True, exist_ok=True)
            miopen_kernel_cache_path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MIOPEN_USER_DB_PATH", str(miopen_db_path))
            os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(miopen_kernel_cache_path))

        settings_mgr = get_settings_manager()
        force_cpu = settings_mgr.get_app_setting("force_cpu", 0)

        if torch.cuda.is_available():
            cls._device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            cls._device = torch.device("mps")
        elif torch.xpu.is_available():
            cls._device = torch.device("xpu")
        else:
            cls._device = torch.device("cpu")

        if force_cpu:
            cls._device = torch.device("cpu")

        if cls._device.type != "cuda":
            print(f"Using device: {cls._device}")

        if cls._device.type == "cuda":
            is_rocm = torch.version.hip is not None
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                props = torch.cuda.get_device_properties(0)
                gpu_name = props.name

                if is_rocm:
                    print(f"ROCm Device: {gpu_name}")
                    print(f"ROCm/HIP version: {torch.version.hip}")
                    if torch.cuda.is_bf16_supported():
                        cls._dtype = torch.bfloat16
                    else:
                        cls._dtype = torch.float16
                else:
                    capability = (props.major, props.minor)
                    print(f"CUDA Device: {gpu_name}")
                    print(f"CUDA Capability: {capability[0]}.{capability[1]}")

                    # Enable bfloat16 for Ampere and newer
                    if torch.cuda.is_bf16_supported():
                        cls._dtype = torch.bfloat16
                        torch.backends.cuda.matmul.allow_tf32 = True
                        torch.backends.cudnn.allow_tf32 = True
                    # Turing and newer have FP16 support
                    elif capability >= (7, 5):
                        # Don't let gtx 16 series use FP16
                        if "gtx 16" in gpu_name.lower():
                            cls._dtype = torch.float32
                        else:
                            cls._dtype = torch.float16
                    # Older NVIDIA GPUs: stay with FP32
                    else:
                        cls._dtype = torch.float32
                torch.autocast("cuda", dtype=cls._dtype).__enter__()

        elif cls._device.type == "mps":
            cls._dtype = torch.float16
            torch.autocast("mps", dtype=cls._dtype).__enter__()
        
        elif cls._device.type == "xpu":
            # A user confirmed that bf16 and fp16 gave broken masks on Arc A750
            cls._dtype = torch.float32
            torch.autocast("xpu", dtype=cls._dtype).__enter__()

        return cls._device

    @classmethod
    def get_device(cls):
        """Return the already initialized device (or setup if needed)"""
        if cls._device is None:
            return cls.setup_device()
        return cls._device

    @classmethod
    def get_dtype(cls):
        """Return the storage/compute dtype matching the active autocast setup"""
        if cls._device is None:
            cls.setup_device()
        return cls._dtype

    @classmethod
    def clear_cache(cls):
        if cls._device is None:
            return
        if cls._device.type == "cuda":
            torch.cuda.empty_cache()
        elif cls._device.type == "mps":
            torch.mps.empty_cache()
        elif cls._device.type == "xpu":
            torch.xpu.empty_cache()


class CallbackMixin:
    """
    Callback support for manager classes (PointManager, SamManager, 
    MattingManager, RemovalManager). Provides self.callbacks, add_callback(), 
    and a default _notify() that logs and swallows callback errors.
    """

    def __init__(self):
        self.callbacks = []

    def add_callback(self, callback):
        """Register a callback to be invoked on state changes"""
        self.callbacks.append(callback)

    def _notify(self, action, **kwargs):
        """Notify all registered callbacks of a change"""
        for callback in self.callbacks:
            try:
                callback(action, **kwargs)
            except Exception as e:
                print(f"Callback error: {e}")


class PointManager(CallbackMixin):
    def __init__(self):
        super().__init__()
        self.points = []  # List of dicts: {'frame': int, 'object_id': int, 'positive': bool, 'x': int, 'y': int}
        self.tracked_masks = {}  # (frame, object_id) -> PNG data of the tracked mask that a point replaced

    def _notify(self, action, **kwargs):
        """Notify callbacks of changes. Disk errors are raised, so that the user sees them
        instead of being left with masks that don't match the points."""
        for callback in self.callbacks:
            try:
                callback(action, **kwargs)
            except OSError:
                raise
            except Exception as e:
                print(f"Point callback error: {e}")

    def add_point(self, frame, object_id, positive, x, y):
        """Add a point"""
        point = {'frame': frame, 'object_id': object_id, 'positive': positive, 'x': x, 'y': y}
        self._keep_tracked_mask(frame, object_id)
        self.points.append(point)
        settings_mgr = get_settings_manager()
        settings_mgr.save_points(self.points)
        self._notify('add', point=point)
        return point

    def _keep_tracked_mask(self, frame, object_id):
        """Remember the mask that the first point of an object on a frame is about to replace.
        It can only come from tracking, so replaying the points wouldn't restore it."""
        if any(p['frame'] == frame and p['object_id'] == object_id for p in self.points):
            return
        mask_filename = os.path.join(mask_dir, f"{frame:05d}", matte_filename(object_id))
        if os.path.exists(mask_filename):
            with open(mask_filename, 'rb') as f:
                self.tracked_masks[(frame, object_id)] = f.read()

    def remove_masks_of_points(self, removed_points):
        """Delete the masks that removed points belonged to. If no points are left for the object
        on that frame, bring back the tracked mask they had replaced. Masks of other objects on
        the same frames are kept: replaying the points wouldn't restore tracked ones."""
        in_use = {(p['frame'], p['object_id']) for p in self.points}
        for frame, object_id in {(p['frame'], p['object_id']) for p in removed_points}:
            mask_filename = os.path.join(mask_dir, f"{frame:05d}", matte_filename(object_id))
            tracked_mask = None
            if (frame, object_id) not in in_use:
                tracked_mask = self.tracked_masks.pop((frame, object_id), None)
            if tracked_mask is not None:
                os.makedirs(os.path.dirname(mask_filename), exist_ok=True)
                with open(mask_filename, 'wb') as f:
                    f.write(tracked_mask)
            elif os.path.exists(mask_filename):
                os.remove(mask_filename)

    def remove_point(self, frame, object_id, x, y):
        """Remove a specific point"""
        before_count = len(self.points)
        point_to_remove = None

        # Find the matching point
        for i, point in enumerate(self.points):
            if (point['frame'] == frame and
                point['object_id'] == object_id and
                point['x'] == x and
                point['y'] == y):
                point_to_remove = self.points.pop(i)
                break

        if point_to_remove:
            settings_mgr = get_settings_manager()
            settings_mgr.save_points(self.points)
            self._notify('remove_point', point=point_to_remove)
            return point_to_remove
        return None

    def remove_last(self):
        """Remove last point"""
        if self.points:
            point = self.points.pop()
            self.remove_masks_of_points([point])
            settings_mgr = get_settings_manager()
            settings_mgr.save_points(self.points)
            self._notify('remove_last', point=point)
            return point
        return None

    def clear_all(self):
        """Clear all points"""
        if self.points:  # Only notify if there were points to clear
            self.points.clear()
            settings_mgr = get_settings_manager()
            settings_mgr.save_points(self.points)
            self._notify('clear_all')

    def clear_frame(self, frame):
        """Clear points for a frame"""
        before_count = len(self.points)
        points_to_remove = [p for p in self.points if p['frame'] == frame]
        self.points = [p for p in self.points if p['frame'] != frame]
        removed_count = before_count - len(self.points)

        if removed_count > 0:
            self.remove_masks_of_points(points_to_remove)
            settings_mgr = get_settings_manager()
            settings_mgr.save_points(self.points)
            self._notify('clear_frame', frame=frame, count=removed_count, points=points_to_remove)
        return removed_count

    def clear_object(self, object_id):
        """Clear points for an object"""
        before_count = len(self.points)
        points_to_remove = [p for p in self.points if p['object_id'] == object_id]
        self.points = [p for p in self.points if p['object_id'] != object_id]
        self.tracked_masks = {key: mask for key, mask in self.tracked_masks.items() if key[1] != object_id}
        removed_count = before_count - len(self.points)

        if removed_count > 0:
            # Remove mask files for this object across all frames
            for folder in (mask_dir, matting_dir):
                if not os.path.isdir(folder):
                    continue
                for frame_name in os.listdir(folder):
                    path = os.path.join(folder, frame_name, f'{object_id}.png')
                    if os.path.exists(path):
                        os.remove(path)
            settings_mgr = get_settings_manager()
            settings_mgr.save_points(self.points)
            self._notify('clear_object', object_id=object_id, count=removed_count, points=points_to_remove)
        return removed_count

    def get_sam2_points(self, frame, object_id=None):
        """Get points in SAM2 format: (coordinates, labels)"""
        frame_points = [p for p in self.points if p['frame'] == frame]
        if object_id is not None:
            frame_points = [p for p in frame_points if p['object_id'] == object_id]

        if not frame_points:
            return [], []

        coordinates = [[p['x'], p['y']] for p in frame_points]
        labels = [1 if p['positive'] else 0 for p in frame_points]
        return coordinates, labels

    def get_points_for_frame(self, frame):
        """Get all points for a frame"""
        return [p for p in self.points if p['frame'] == frame]

    def get_all_points(self):
        """Get all points"""
        return self.points.copy()


# .........................................................................................
# Frame / mask loading utilities
# .........................................................................................

class BackgroundTasks:
    """
    Run save jobs on a few threads with a bounded queue. submit() blocks while the
    queue is full, which limits RAM use. A failed job's exception is raised from a
    later submit(), or when the with block ends.
    """
    def __init__(self, workers=None, max_pending=None):
        workers = workers or min(4, os.cpu_count() or 1)
        self.max_pending = max_pending or workers * 2
        self._pool = ThreadPoolExecutor(workers)
        self._pending = deque()

    def submit(self, fn, *args):
        if len(self._pending) >= self.max_pending:
            self._pending.popleft().result()
        self._pending.append(self._pool.submit(fn, *args))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Frames already queued are finished even if the run was cancelled
        self._pool.shutdown(wait=True)
        if exc_type is None:
            for future in self._pending:
                future.result()
        return False


def get_frame_extension():
    """Get the frame file extension from session settings, fallback to PNG"""
    settings_mgr = get_settings_manager()
    frame_format = settings_mgr.get_session_setting("frame_format", "png")
    return frame_format


def read_frame(path):
    """Read a frame file as RGB. Raises OSError if it is missing or damaged."""
    image = cv2.imread(path)
    if image is None:
        raise OSError(f"Could not read frame {path}. The file is missing or damaged. "
                      "Load the video again to restore it.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_base_frame(frame_number):
    """Load the base frame image from disk. Returns None if it can't be read."""
    extension = get_frame_extension()
    frame_filename = os.path.join(frames_dir, f"{frame_number:05d}.{extension}")
    try:
        return read_frame(frame_filename)
    except OSError as e:
        print(e)
        return None


# Combined matting (the "Combine All Objects" option) saves its single matte under
# its own filename instead of borrowing an object ID, so it can never collide with
# a real object (SAM2 object IDs are allowed to be 0).
COMBINED_MATTE_NAME = "combined"

# Pseudo object ID used by the viewer/export code to request the combined matte
# explicitly. -1 already means "all objects" in the export code, so use -2.
COMBINED_OBJECT_ID = -2


def object_label(object_id):
    """Human-readable label for an object ID, for progress text and messages."""
    return "combined matte" if object_id == COMBINED_OBJECT_ID else f"object {object_id}"


def matte_stem(object_id):
    """File name stem for an object's mask/matte: '<id>', or 'combined' for the combined matte."""
    return COMBINED_MATTE_NAME if object_id == COMBINED_OBJECT_ID else str(object_id)


def matte_filename(object_id):
    """File name of an object's mask/matte: '<id>.png', or 'combined.png' for the combined matte."""
    return f"{matte_stem(object_id)}.png"


def combined_matte_path(frame_number):
    """Path of the combined matte for a frame (the file may not exist)."""
    return os.path.join(matting_dir, f"{frame_number:05d}", matte_filename(COMBINED_OBJECT_ID))


def has_combined_matte(frame_number):
    """True if a combined matte (matting/<frame>/combined.png) exists on disk for this frame."""
    return os.path.exists(combined_matte_path(frame_number))


def frames_missing_split_masks(object_ids, start_frame, end_frame):
    """
    Check which objects can be split out of the combined matte over a frame range.

    Splitting object N out of a combined matte needs N's segmentation mask. For every
    frame in the range that has a combined matte, each object must either have its own
    matte file (no split needed) or have a segmentation mask file. Only file existence
    is checked: a blank mask is a legitimate "object not visible on this frame".

    Returns {object_id: [frame numbers missing a segmentation mask]}, containing only
    the objects that cannot be split. An empty dict means every object can be split
    (or no frame in the range has a combined matte).
    """
    missing = {}
    for frame_number in range(start_frame, end_frame + 1):
        if not has_combined_matte(frame_number):
            continue
        frame_name = f"{frame_number:05d}"
        for object_id in object_ids:
            if os.path.exists(os.path.join(matting_dir, frame_name, matte_filename(object_id))):
                continue  # real per-object matte on this frame
            if not os.path.exists(os.path.join(mask_dir, frame_name, matte_filename(object_id))):
                missing.setdefault(object_id, []).append(frame_number)
    return missing


def matted_frame_numbers():
    """Sorted frame numbers that have a matting folder on disk."""
    if not os.path.isdir(matting_dir):
        return []
    return sorted(
        int(name) for name in os.listdir(matting_dir)
        if name.isdigit() and os.path.isdir(os.path.join(matting_dir, name))
    )


def list_matte_ids(frame_number):
    """
    Object IDs that have a matte on disk for a frame, sorted. The combined matte is
    reported as COMBINED_OBJECT_ID.
    """
    frame_dir = os.path.join(matting_dir, f"{frame_number:05d}")
    if not os.path.isdir(frame_dir):
        return []
    ids = []
    for f in os.listdir(frame_dir):
        stem, ext = os.path.splitext(f)
        if ext.lower() != ".png":
            continue
        if stem.isdigit():
            ids.append(int(stem))
        elif stem == COMBINED_MATTE_NAME:
            ids.append(COMBINED_OBJECT_ID)
    return sorted(ids)


def load_masks_for_frame(frame_number, points, return_combined=True, object_id_filter=None, folder=None):
    """
    Load masks for a frame, returning either individual masks or a combined mask.

    Args:
        frame_number (int): Frame number to load masks for
        points (list): List of point dictionaries containing object_id information
        return_combined (bool): If True, return single combined mask. If False, return dict of individual masks.
        object_id_filter (int): only load masks for a specific object id. Pass
            COMBINED_OBJECT_ID to load only the combined matte (matting folder only).
        folder: which mask folder to get images from; defaults to mask_dir

    Returns:
        If return_combined=True: Single numpy array (grayscale) or None if no masks
        If return_combined=False: Dict {object_id: mask_array} or empty dict if no masks
    """
    if folder is None:
        folder = mask_dir

    # Get unique object IDs from points
    object_ids = list(set(p['object_id'] for p in points if 'object_id' in p))

    # The combined matte is not tied to any point object; treat it as one more entry.
    if object_ids and folder == matting_dir and has_combined_matte(frame_number):
        object_ids.append(COMBINED_OBJECT_ID)

    # Filter by specific object ID if requested
    if object_id_filter is not None:
        object_ids = [obj_id for obj_id in object_ids if obj_id == object_id_filter]

    if not object_ids:
        return None if return_combined else {}

    individual_masks = {}

    # Load each mask file
    for object_id in object_ids:
        mask_filename = os.path.join(folder, f"{frame_number:05d}", matte_filename(object_id))
        if os.path.exists(mask_filename):
            mask = cv2.imread(mask_filename, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise OSError(f"Could not read {mask_filename}. The file is damaged. "
                              "Run tracking or matting again to rewrite it.")
            individual_masks[object_id] = mask
        else:
            # if mask doesn't exist, create a blank frame
            individual_masks[object_id] = np.zeros((VideoInfo.height, VideoInfo.width), dtype=np.uint8)

    if not individual_masks:
        return None if return_combined else {}

    if return_combined:
        # Combine all masks into a single mask (union operation)
        combined_mask = np.zeros((VideoInfo.height, VideoInfo.width), dtype=np.uint8)
        for mask in individual_masks.values():
            combined_mask = np.maximum(combined_mask, mask)
        return combined_mask
    else:
        return individual_masks


def get_frame_range():
    """
    Resolve the (start_frame, end_frame, frames_to_process) tuple from the in_point/out_point settings
    """
    settings_mgr = get_settings_manager()
    frame_count = VideoInfo.total_frames
    in_point = settings_mgr.get_session_setting("in_point", None)
    out_point = settings_mgr.get_session_setting("out_point", None)
    start_frame = in_point if in_point is not None else 0
    end_frame = out_point if out_point is not None else frame_count - 1
    frames_to_process = end_frame - start_frame + 1
    return start_frame, end_frame, frames_to_process


def limited_size(width, height, max_size, multiple=8, zero_means_unlimited=False):
    """(width, height) that resize_to_limit produces for an image of this size."""
    scale = 1.0
    if not (zero_means_unlimited and max_size <= 0) and min(width, height) > max_size:
        scale = max_size / min(width, height)
    return (int(width * scale) // multiple * multiple,
            int(height * scale) // multiple * multiple)


def resize_to_limit(image, max_size, multiple=8, mask=False, interpolation=None,
                     always_resize=False, zero_means_unlimited=False):
    """
    Resize `image` so its shorter side is at most `max_size`, then align both
    resulting dimensions down to the nearest multiple of `multiple`.

    Args:
        image: numpy array (H, W) or (H, W, C)
        max_size: cap for the shorter side
        multiple: dimensions are aligned down to a multiple of this value
        mask: if True and `interpolation` is not given, INTER_NEAREST is used
              (preserves hard mask edges) instead of INTER_AREA
        interpolation: explicit cv2 interpolation flag; overrides `mask` when set
        always_resize: if True, cv2.resize is always called, even when the
                       computed size matches the input size. If False (default),
                       resizing is skipped when the size would be unchanged.
        zero_means_unlimited: if True, a non-positive max_size disables the
                               downscale step entirely (only the multiple-of-N
                               alignment is applied).

    Returns:
        Resized numpy array.
    """
    h, w = image.shape[:2]
    new_w, new_h = limited_size(w, h, max_size, multiple, zero_means_unlimited)

    if always_resize or (new_w, new_h) != (w, h):
        if interpolation is None:
            interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
        image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    return image


def compute_inpaint_crop_rect(bbox, frame_size, margin, multiple=8,
                              context=0.25, min_context=32, min_side=384):
    """
    Turn a tight mask bounding box into a crop window for inpainting.

    Unlike matting, inpainting needs to see plenty of background around the object,
    so the padding is larger. The crop is not enlarged beyond that.

    Args:
        bbox:        (x1, y1, x2, y2) pixel-inclusive box around the mask on all frames
        frame_size:  (width, height) of the source frames
        margin:      pixels beyond the bbox that compositing may touch (grow + feather)
        multiple:    crop dimensions are aligned to this value where the frame allows
        context:     padding per side as a fraction of the bbox size
        min_context: minimum background per side, in addition to margin
        min_side:    smallest crop dimension (frame permitting)

    Returns:
        (x1, y1, x2, y2) pixel-inclusive, or None if the full frame should be used.
    """
    frame_w, frame_h = frame_size
    x1, y1, x2, y2 = bbox

    def round_up(v):
        return -(-int(v) // multiple) * multiple

    # Required region: the object plus its context, clamped to the frame
    pad_x = max(margin + min_context, int((x2 - x1 + 1) * context))
    pad_y = max(margin + min_context, int((y2 - y1 + 1) * context))
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(frame_w - 1, x2 + pad_x), min(frame_h - 1, y2 + pad_y)

    req_w = min(frame_w, round_up(max(x2 - x1 + 1, min_side)))
    req_h = min(frame_h, round_up(max(y2 - y1 + 1, min_side)))

    # Not worth cropping if it covers nearly the whole frame
    if req_w * req_h >= 0.9 * frame_w * frame_h:
        return None

    # Center on the required region, shifting as needed to stay inside the frame
    left = min(max(0, (x1 + x2 + 1 - req_w) // 2), frame_w - req_w)
    top = min(max(0, (y1 + y2 + 1 - req_h) // 2), frame_h - req_h)
    return (left, top, left + req_w - 1, top + req_h - 1)


def fit_to_pixel_budget(size, budget_size, multiple=8):
    """
    Processing size for a (width, height) crop: native if it fits within the area of
    budget_size, otherwise downscaled to fit. Aligned down to `multiple`.
    """
    w, h = size
    scale = min(1.0, (budget_size[0] * budget_size[1] / (w * h)) ** 0.5)
    return (max(multiple, int(w * scale) // multiple * multiple),
            max(multiple, int(h * scale) // multiple * multiple))


# .........................................................................................
# Mask postprocessing utilities
# .........................................................................................

def apply_mask_postprocessing(mask):
    """Apply postprocessing to a mask using current session settings"""
    settings_mgr = get_settings_manager()

    holes = settings_mgr.get_session_setting("holes", 0)
    dots = settings_mgr.get_session_setting("dots", 0)
    border_fix = settings_mgr.get_session_setting("border_fix", 0)
    grow = settings_mgr.get_session_setting("grow", 0)

    if holes > 0:
        mask = fill_small_holes(mask, holes)
    if dots > 0:
        mask = remove_small_dots(mask, dots)
    if border_fix > 0:
        mask = apply_border_fix(mask, border_fix)
    if grow != 0:
        mask = grow_shrink(mask, grow)

    return mask


def apply_matany_postprocessing(mask):
    """Apply postprocessing to MatAnyone results using current session settings"""
    settings_mgr = get_settings_manager()

    grow = settings_mgr.get_session_setting("matany_grow", 0)
    gamma = settings_mgr.get_session_setting("matany_gamma", 1.0)

    if grow != 0:
        mask = grow_shrink(mask, grow)
    if gamma != 1.0:
        mask = change_gamma(mask, gamma)

    return mask


def fill_small_holes(mask, holes_value):
    max_hole_area = holes_value ** 2
    filled_mask = mask.copy()
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area <= max_hole_area and hierarchy[0][i][3] != -1:  # Check if it's a hole (child contour)
            cv2.drawContours(filled_mask, [contour], -1, 255, thickness=cv2.FILLED)

    return filled_mask


def remove_small_dots(mask, dots_value):
    max_dot_area = dots_value ** 2
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Remap every label to 255 (keep) or 0 (dot) with a lookup table and remove them all at once.
    lut = np.zeros(num_labels, dtype=mask.dtype)
    lut[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] > max_dot_area, 255, 0)  # label 0 is background
    return lut[labels]


def grow_shrink(mask, grow_value):
    if grow_value == 0:
        return mask
    radius = abs(grow_value)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    if grow_value > 0:
        return cv2.dilate(mask, kernel, iterations=1)
    else:
        return cv2.erode(mask, kernel, iterations=1)


def apply_border_fix(mask, border_size):
    if border_size == 0:
        return mask
    height, width = mask.shape
    y_start = border_size
    y_end = height - border_size
    x_start = border_size
    x_end = width - border_size
    return cv2.copyMakeBorder(
        mask[y_start:y_end, x_start:x_end],
        border_size, border_size, border_size, border_size,
        cv2.BORDER_REPLICATE,
        value=None
    )


def close_inter_object_gaps(masks_dict, gap_size):
    """
    Close small background gaps between different segmented objects and assign
    each filled pixel to the nearest object via Voronoi distance partitioning.

    Only pixels that lie inside the morphological closing of the union AND
    have (dist_nearest + dist_second_nearest) <= gap_size + 1.5 are filled,
    which prevents filling concavities within a single object.
    """
    if gap_size <= 0 or len(masks_dict) < 2:
        return masks_dict

    non_empty = [(oid, m) for oid, m in masks_dict.items() if m is not None and np.any(m)]
    if len(non_empty) < 2:
        return masks_dict

    union = np.zeros_like(non_empty[0][1], dtype=np.uint8)
    for _, m in non_empty:
        union = np.maximum(union, m)

    r = (gap_size + 1) // 2
    k = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed_union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel)
    candidates = (closed_union > 0) & (union == 0)
    if not np.any(candidates):
        return masks_dict

    ys, xs = np.where(candidates)
    h, w = union.shape[:2]
    pad = gap_size + 2
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)

    roi_shape = (y1 - y0, x1 - x0)
    min1_dist = np.full(roi_shape, np.inf, dtype=np.float32)
    min2_dist = np.full(roi_shape, np.inf, dtype=np.float32)
    min1_idx = np.full(roi_shape, -1, dtype=np.int32)

    for idx, (_, mask) in enumerate(non_empty):
        dist = cv2.distanceTransform((mask[y0:y1, x0:x1] == 0).astype(np.uint8), cv2.DIST_L2, 5)
        better1 = dist < min1_dist
        better2 = (~better1) & (dist < min2_dist)
        min2_dist = np.where(better1, min1_dist, np.where(better2, dist, min2_dist))
        min1_dist = np.where(better1, dist, min1_dist)
        min1_idx = np.where(better1, idx, min1_idx)

    fill_mask = candidates[y0:y1, x0:x1] & ((min1_dist + min2_dist) <= (gap_size + 1.5))
    if not np.any(fill_mask):
        return masks_dict

    result = dict(masks_dict)
    for idx, (oid, mask) in enumerate(non_empty):
        assign = fill_mask & (min1_idx == idx)
        if np.any(assign):
            updated = mask.copy()
            roi_view = updated[y0:y1, x0:x1]
            roi_view[assign] = 255
            result[oid] = updated

    return result


def apply_multi_mask_postprocessing(masks_dict):
    """
    Apply segmentation postprocessing to a dict of {object_id: mask}. Each object is
    processed on its own, then gaps between objects are closed as the final step, so the
    gap size refers to what is left after grow/shrink.
    """
    processed = {oid: apply_mask_postprocessing(m) for oid, m in masks_dict.items()}
    close_gaps = get_settings_manager().get_session_setting("close_gaps", 0)
    return close_inter_object_gaps(processed, close_gaps)


def load_postprocessed_masks_for_frame(frame_number, object_ids, return_combined=True, object_id_filter=None):
    """
    Load segmentation masks for a frame and postprocess each object individually.
    object_ids must list every object that should take part (gap closing needs the
    neighbouring objects); object_id_filter then selects which one to return.
    Returns the union of the processed masks (None if there are none), or the dict
    {object_id: mask} if return_combined is False.
    """
    close_gaps = get_settings_manager().get_session_setting("close_gaps", 0)
    load_ids = set(object_ids)
    if close_gaps <= 0 and object_id_filter is not None:
        load_ids &= {object_id_filter}  # neighbours only matter when closing gaps

    masks = load_masks_for_frame(frame_number, [{'object_id': oid} for oid in load_ids], return_combined=False)
    masks = apply_multi_mask_postprocessing(masks)

    keep = [oid for oid in dict.fromkeys(object_ids) if object_id_filter in (None, oid) and oid in masks]
    if not return_combined:
        return {oid: masks[oid] for oid in keep}
    return np.maximum.reduce([masks[oid] for oid in keep]) if keep else None


def change_gamma(mask, gamma_value):
    inv_gamma = 1.0 / gamma_value
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(mask, table)



# .........................................................................................
# Crop / bounding-box utilities
# .........................................................................................

def find_mask_bbox(frame_numbers, object_ids, object_id_filter=None,
                   on_progress=None, stop_when=None):
    """
    Tight box around the postprocessed masks on all the given frames. Frames are
    read in parallel (OpenCV releases the GIL).

    Args:
        frame_numbers:    absolute frame numbers to scan
        object_ids:       as for load_postprocessed_masks_for_frame
        object_id_filter: as for load_postprocessed_masks_for_frame
        on_progress:      callable(done, total), called on the calling thread.
                          Return False to cancel.
        stop_when:        callable(bbox) -> True if scanning further is pointless

    Returns:
        (x1, y1, x2, y2) pixel-inclusive, None if all masks are blank,
        or False if cancelled.
    """
    def frame_bbox(frame_number):
        mask = load_postprocessed_masks_for_frame(
            frame_number, object_ids, object_id_filter=object_id_filter)
        if mask is None:
            return None
        x, y, w, h = cv2.boundingRect(mask)
        return (x, y, x + w - 1, y + h - 1) if w else None

    frame_numbers = list(frame_numbers)
    total = len(frame_numbers)
    workers = min(8, os.cpu_count() or 1)
    box = None
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, total, workers):
            for b in pool.map(frame_bbox, frame_numbers[start:start + workers]):
                if b is not None:
                    box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                                 max(box[2], b[2]), max(box[3], b[3]))
            if on_progress and on_progress(min(start + workers, total), total) is False:
                return False
            if box and stop_when and stop_when(box):
                break
    return box


def compute_matting_crop_rect(bbox, frame_size, buffer=0.10):
    """
    Turn a tight mask bounding box into a crop window for matting: a small buffer
    (at least 32px per side), with a size that is a multiple of 8 where the frame
    allows, so that the crop doesn't need to be resampled for the model.

    Returns (x1, y1, x2, y2) pixel-inclusive, or None if the full frame should be used.
    """
    if bbox is None:
        return None
    frame_w, frame_h = frame_size
    x1, y1, x2, y2 = bbox
    if (x2 - x1) >= frame_w * 0.9 and (y2 - y1) >= frame_h * 0.9:
        return None

    pad_x = max(32, int((x2 - x1) * buffer))
    pad_y = max(32, int((y2 - y1) * buffer))
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(frame_w - 1, x2 + pad_x), min(frame_h - 1, y2 + pad_y)

    # Grow the size to a multiple of 8, shifting as needed to stay inside the frame
    crop_w = min(frame_w, (x2 - x1 + 8) // 8 * 8)
    crop_h = min(frame_h, (y2 - y1 + 8) // 8 * 8)
    left, top = min(x1, frame_w - crop_w), min(y1, frame_h - crop_h)
    return (left, top, left + crop_w - 1, top + crop_h - 1)


def crop_and_resize(image, crop_rect, process_size, mask=False):
    """Crop to crop_rect, then resize to process_size (width, height)."""
    image = apply_crop(image, crop_rect)
    if (image.shape[1], image.shape[0]) != process_size:
        interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
        return cv2.resize(image, process_size, interpolation=interpolation)
    return np.ascontiguousarray(image)


def apply_crop(image, crop_rect):
    """
    Crop an image to the given rect.

    Args:
        image:     numpy array (H, W) or (H, W, C)
        crop_rect: (x1, y1, x2, y2) as returned by compute_*_crop_rect

    Returns:
        Cropped numpy array.
    """
    x1, y1, x2, y2 = crop_rect
    return image[y1:y2 + 1, x1:x2 + 1]


def expand_to_full(image, crop_rect, full_w, full_h):
    """
    Paste a cropped image back into a black canvas of the original frame size.

    Args:
        image:     numpy array (H, W) or (H, W, C) — the cropped region
        crop_rect: (x1, y1, x2, y2) as returned by compute_*_crop_rect
        full_w:    original frame width
        full_h:    original frame height

    Returns:
        Full-size numpy array with the cropped content pasted at the correct position.
    """
    x1, y1, x2, y2 = crop_rect
    if image.ndim == 3:
        canvas = np.zeros((full_h, full_w, image.shape[2]), dtype=image.dtype)
    else:
        canvas = np.zeros((full_h, full_w), dtype=image.dtype)
    canvas[y1:y2 + 1, x1:x2 + 1] = image
    return canvas

