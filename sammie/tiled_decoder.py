# sammie/tiled_decoder.py
"""
Strip-tiled MatAnyone mask decoder, to matte at resolutions whose activations do
not fit in VRAM.

It is adaptive: the decoder first runs untiled, exactly as before (no slowdown when
the frame fits). Only if that runs out of VRAM is the same call repeated with the
fewest strips that fit (2, 3, 4, 6, ...), and that choice is kept for the rest of the
clip. Recomputing the halo costs speed, so fewer, taller strips are faster.

Nearly all of MatAnyone's VRAM at high resolution is taken by the mask decoder's
full-resolution activations (the weights are ~140 MB and the memory bank is tiny).
The decoder only uses local operations (1x1/3x3 convolutions, bilinear upsampling,
area downsampling), so it can run on horizontal strips of the image with a halo of
extra rows; only the center of each strip is kept. Everything global (pixel
encoder, memory readout, object transformer, the sensory GRU at 1/16 scale) still
runs on the whole frame, so results match the untiled decoder up to floating-point
rounding.

Strips are aligned to the 1/16 feature grid, so the area-downsampled features fed
to the sensory update can be built strip by strip and concatenated exactly.
"""
import math
import types

import torch
import torch.nn.functional as F

from matanyone.model.group_modules import downsample_groups
from matanyone.model.modules import _recurrent_update

# Halo and smallest strip, in rows of the 1/16 feature grid (1 row = 16 pixels)
DEFAULT_HALO_ROWS = 6  # 4 is exact in bf16; 6 is exact in fp32 too (measured)
MIN_STRIP_ROWS = 4

_SCALES = (2, 4, 8, 16)  # strides 8, 4, 2, 1 relative to the 1/16 grid


def _head(dec, p1, last_mask, seg_pass, sigmoid_residual):
    """Prediction head, identical to MaskDecoder.forward."""
    with torch.amp.autocast("cuda", enabled=False):
        x = F.relu(p1.flatten(start_dim=0, end_dim=1).float())
        res = dec.pred_seg(x) if seg_pass else dec.pred_mat(x)
        if last_mask is None:
            return res
        if sigmoid_residual:
            res = (torch.sigmoid(res) - 0.5) * 2
        return last_mask + res


def tiled_decoder_forward(dec, ms_image_feat, memory_readout, sensory, *,
                          chunk_size=-1, update_sensory=True, seg_pass=False,
                          last_mask=None, sigmoid_residual=False,
                          strip_rows, halo_rows=DEFAULT_HALO_ROWS):
    batch_size, num_objects = memory_readout.shape[:2]
    h16 = memory_readout.shape[-2]

    # Per-object chunking, or a frame that fits in one strip: original code
    if (1 <= chunk_size < num_objects) or h16 <= strip_rows:
        return dec._untiled_forward(ms_image_feat, memory_readout, sensory,
                                    chunk_size=chunk_size, update_sensory=update_sensory,
                                    seg_pass=seg_pass, last_mask=last_mask,
                                    sigmoid_residual=sigmoid_residual)

    feats = ms_image_feat[1:]  # strides 8, 4, 2, 1
    logit_strips = []
    down = {s: [] for s in _SCALES}  # area-downsampled p8, p4, p2, p1+logits per strip

    for a in range(0, h16, strip_rows):
        b = min(a + strip_rows, h16)
        a0, b0 = max(0, a - halo_rows), min(h16, b + halo_rows)
        top, rows = a - a0, b - a

        p16 = memory_readout[..., a0:b0, :]
        f8, f4, f2, f1 = dec.decoder_feat_proc([f[..., a0 * s:b0 * s, :] for f, s in zip(feats, _SCALES, strict=True)])
        p8 = dec.up_16_8(p16, f8)
        del f8
        p4 = dec.up_8_4(p8, f4)
        del f4
        p2 = dec.up_4_2(p4, f2)
        del f2
        p1 = dec.up_2_1(p2, f1)
        del f1

        lm = None if last_mask is None else last_mask[..., a0 * 16:b0 * 16, :]
        logits = _head(dec, p1, lm, seg_pass, sigmoid_residual)  # on the whole strip (3x3 conv)
        logits = logits[..., top * 16:(top + rows) * 16, :]
        logit_strips.append(logits)

        if update_sensory:
            def center(t, s, top=top, rows=rows):
                return t[..., top * s:(top + rows) * s, :]
            p1c = torch.cat([center(p1, 16),
                             logits.view(batch_size, num_objects, 1, *logits.shape[-2:])], 2)
            down[2].append(downsample_groups(center(p8, 2), ratio=1 / 2))
            down[4].append(downsample_groups(center(p4, 4), ratio=1 / 4))
            down[8].append(downsample_groups(center(p2, 8), ratio=1 / 8))
            down[16].append(downsample_groups(p1c, ratio=1 / 16))
            del p1c
        del p8, p4, p2, p1

    logits = torch.cat(logit_strips, dim=-2)
    logits = logits.view(batch_size, num_objects, *logits.shape[-2:])

    if not update_sensory:
        return sensory, logits

    su = dec.sensory_update
    g = (su.g16_conv(memory_readout)
         + su.g8_conv(torch.cat(down[2], dim=-2))
         + su.g4_conv(torch.cat(down[4], dim=-2))
         + su.g2_conv(torch.cat(down[8], dim=-2))
         + su.g1_conv(torch.cat(down[16], dim=-2)))
    with torch.amp.autocast("cuda", enabled=False):
        g = g.float()
        h = sensory.float()
        values = su.transform(torch.cat([g, h], dim=2))
        new_sensory = _recurrent_update(h, values)
    return new_sensory, logits


def supports_tiling(model):
    """True if the model's mask decoder has the structure this module expects."""
    dec = getattr(model, "mask_decoder", None)
    needed = ("decoder_feat_proc", "up_16_8", "up_8_4", "up_4_2", "up_2_1", "pred_mat", "pred_seg", "sensory_update")
    return dec is not None and all(hasattr(dec, n) for n in needed) and hasattr(dec.sensory_update, "g1_conv")


def _next_strip_rows(strip_rows, h16, min_rows=MIN_STRIP_ROWS):
    """Strip height for the next attempt after an out-of-memory, or None if none is left.
    strip_rows 0 means untiled; strip counts go 2, 3, 4, 6, 9, ..."""
    n = 1 if strip_rows == 0 else math.ceil(h16 / strip_rows)
    while True:
        n = max(n + 1, int(n * 1.5))
        rows = math.ceil(h16 / n)
        if rows < min_rows:
            return None
        if rows != strip_rows:
            return rows


def adaptive_decoder_forward(dec, ms_image_feat, memory_readout, sensory, **kwargs):
    """Untiled when it fits; on out-of-memory, retry with the fewest strips that fit."""
    h16, w16 = memory_readout.shape[-2:]
    key = (tuple(memory_readout.shape), kwargs.get("chunk_size", -1))
    strip_rows = dec._strip_plan.get(key, 0)
    while True:
        try:
            if strip_rows == 0:
                return dec._untiled_forward(ms_image_feat, memory_readout, sensory, **kwargs)
            return tiled_decoder_forward(dec, ms_image_feat, memory_readout, sensory,
                                         strip_rows=strip_rows, halo_rows=dec._halo_rows, **kwargs)
        except torch.OutOfMemoryError:
            nxt = _next_strip_rows(strip_rows, h16) if memory_readout.is_cuda else None
            if nxt is None:
                raise
        # retry outside the except block, so the failed attempt's tensors are freed
        torch.cuda.empty_cache()
        strip_rows = dec._strip_plan[key] = nxt
        print(f"Mask decoder: not enough VRAM at {w16 * 16}x{h16 * 16}, "
              f"continuing in {math.ceil(h16 / strip_rows)} strips")


def enable_tiled_decoder(model, halo_rows=DEFAULT_HALO_ROWS):
    """Make model.mask_decoder fall back to strips when it runs out of VRAM. Safe to call
    more than once. Returns False (and leaves the model untouched) if the decoder is not
    supported."""
    if not supports_tiling(model):
        return False
    dec = model.mask_decoder
    if not hasattr(dec, "_untiled_forward"):
        dec._untiled_forward = dec.forward
    dec._strip_plan = {}  # (readout shape, chunk_size) -> strip rows; 0 = untiled
    dec._halo_rows = halo_rows
    dec.forward = types.MethodType(adaptive_decoder_forward, dec)
    return True


def disable_tiled_decoder(model):
    dec = model.mask_decoder
    if hasattr(dec, "_untiled_forward"):
        dec.forward = dec._untiled_forward
        del dec._untiled_forward
    return model
