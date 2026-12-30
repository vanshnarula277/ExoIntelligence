"""Per-event scaling. Never pool values across targets."""
import numpy as np


def scale_views(arrays, depth):
    if len(arrays) != 2:
        raise ValueError('Need two views')
    depth = np.asarray(depth, dtype=float)
    views = [np.array(a, dtype=np.float32, copy=True) for a in arrays]
    for a in views:
        if a.ndim != 3 or a.shape[1] != 2 or depth.shape != (len(a),):
            raise ValueError('View shape or event count mismatch')
        if not np.isin(a[:,1], (0,1)).all() or not np.isfinite(depth).all():
            raise ValueError('Bad mask or depth')
        a[:,0][a[:,1] == 0] = 0
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite flux')
    local = views[1]
    wing = np.abs(np.linspace(-1,1,local.shape[2])) >= 0.5
    scales = np.maximum(np.abs(depth), 1e-6)
    for i,(flux,mask) in enumerate(local):
        outside = flux[wing & mask.astype(bool)]
        if len(outside):
            noise = 1.4826 * np.median(np.abs(outside - np.median(outside)))
            scales[i] = max(scales[i], noise)
    for a in views:
        a[:,0] = np.clip(a[:,0] / scales[:,None], -5, 5)
    return views, scales
