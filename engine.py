"""Core engine: fit a Canon PF2 / PF3 profile from an (original, graded) JPEG pair.

The mapping is fitted in the sRGB numeric domain of the two JPEGs, so that
applying the resulting LUT to the original image reproduces the graded image as
closely as possible.  Note: a camera body applies the profile to linear scene
data, not to an sRGB JPEG, so in-camera results will differ somewhat; this is a
practical numerical replica, not a physical recovery of the original recipe.
"""
from __future__ import annotations

import math
import struct
import numpy as np
from PIL import Image

import pf_codec as pf3
from cal_factors import CAL_FIRST, CAL_SECOND

CAL = pf3.Calibration(bytes(CAL_FIRST), bytes(CAL_SECOND))
MAGIC_PF2 = bytes.fromhex("0000200150535000")
GRID = 33
CODE_MAX = 4095
IDENTITY_CURVE = struct.pack("<75I", *([2, 0, 0, 255, 255] + [0] * 20) * 3)


# --------------------------------------------------------------------------- #
# Image I/O and sampling
# --------------------------------------------------------------------------- #
def load_pair(src_path: str, dst_path: str, max_side: int = 1600):
    """Load both JPEGs, align to identical size, return float RGB arrays [0,1]."""
    a = Image.open(src_path).convert("RGB")
    b = Image.open(dst_path).convert("RGB")
    if a.size != b.size:
        # Resize the graded image to the original's size (assume same framing).
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    if max(a.size) > max_side:
        scale = max_side / max(a.size)
        size = (max(1, int(a.width * scale)), max(1, int(a.height * scale)))
        a = a.resize(size, Image.Resampling.LANCZOS)
        b = b.resize(size, Image.Resampling.LANCZOS)
    return (np.asarray(a, dtype=np.float64) / 255.0,
            np.asarray(b, dtype=np.float64) / 255.0)


def sample_pixels(a: np.ndarray, b: np.ndarray, count: int = 200000, seed: int = 0):
    """Randomly sample aligned pixel pairs (x=original, y=graded)."""
    rng = np.random.default_rng(seed)
    h, w, _ = a.shape
    total = h * w
    count = min(count, total)
    idx = rng.choice(total, size=count, replace=False)
    ys = idx // w
    xs = idx % w
    return a[ys, xs], b[ys, xs]


# --------------------------------------------------------------------------- #
# Global affine base (3x3 matrix + bias) via ridge least squares
# --------------------------------------------------------------------------- #
def fit_affine(x: np.ndarray, y: np.ndarray, ridge: float = 1e-4):
    """Return M (3x3), bias (3,) minimizing ||x@M.T + bias - y||^2 + ridge||M-I||^2."""
    X = np.concatenate([x, np.ones((len(x), 1))], axis=1)  # N x 4
    A = X.T @ X
    B = X.T @ y
    # small ridge on all coefficients (bias lightly regularized)
    reg = np.eye(4) * ridge
    reg[3, 3] *= 0.1
    sol = np.linalg.solve(A + reg, B)  # 4 x 3
    M = sol[:3].T  # 3x3
    bias = sol[3]  # 3
    return M, bias


def fit_matrix_only(x: np.ndarray, y: np.ndarray, ridge: float = 1e-4):
    """Return 3x3 matrix M minimizing ||x@M.T - y||^2 (for PF2)."""
    A = x.T @ x + np.eye(3) * ridge
    B = x.T @ y
    return np.linalg.solve(A, B).T


# --------------------------------------------------------------------------- #
# PF2 colour model: 3x3 matrix followed by one shared master tone curve
#
# A real PF2 stores two colour stages: 0x1021 / 0x1029 are colour matrices
# (up to 20 fixed-point coefficients per output channel, i.e. a cubic
# polynomial whose first three coefficients are the linear R,G,B terms), and
# 0x1018 / 0x1019 are per-channel tone curves (in every real-world file the
# curves of a stage are identical across R, G, B).  The camera applies
# stage 1 (matrix 0x1021 -> curve 0x1018) and then stage 2 (0x1029 -> 0x1019).
#
# We deliberately stay inside the simplest, provably well-behaved subset:
#   out = C( x @ M.T )
# where M is a single well-conditioned 3x3 matrix (written to 0x1021, with
# stage 2 reset to identity) and C is one shared monotone 12-point curve
# (written to 0x1018, identical on all channels).  A shared monotone curve
# cannot rotate hues, and fitting the matrix *first* and the curve *after*
# the colour mix avoids the degenerate "curve collapses to zero, matrix
# explodes" solutions that an unconstrained per-channel fit falls into.
# --------------------------------------------------------------------------- #
PF2_CURVE_FIELD = 0x1018
PF2_CURVE_POINTS = 12
PF2_MATRIX_MAX = 2.5       # reject fitted matrices with larger coefficients
PF2_MATRIX_COND = 8.0      # reject ill-conditioned matrices

# clarity (通透) look parameters
CLARITY_CURVE = 0.35
CLARITY_SATURATION = 0.05
CLARITY_BLUE = 0.03
_CLEAR_X = np.array([0, 53, 109, 138, 196, 255], dtype=np.float64) / 255.0
_CLEAR_Y = np.array([0, 14, 64, 119, 206, 255], dtype=np.float64) / 255.0


def _curve_knots(points: int = PF2_CURVE_POINTS):
    """Fixed x knots of the PF2 tone curve, in 8-bit code values 0..255."""
    return np.round(np.linspace(0, 255, points)).astype(np.int32)


def _curve_weights(v: np.ndarray, knots01: np.ndarray, points: int):
    """Piecewise-linear interpolation weights (len(v), points) at fixed knots."""
    W = np.zeros((len(v), points))
    idx = np.clip(np.searchsorted(knots01, v, side="right") - 1, 0, points - 2)
    t = (v - knots01[idx]) / (knots01[idx + 1] - knots01[idx])
    rows = np.arange(len(v))
    W[rows, idx] = 1.0 - t
    W[rows, idx + 1] = t
    return W


def _identity_curve(points: int = PF2_CURVE_POINTS) -> np.ndarray:
    """(points, 3) integer curve that maps x -> x on every channel."""
    k = _curve_knots(points)
    return np.repeat(k[:, None], 3, axis=1).astype(np.int32)


def decode_pf2_curve(data: bytes):
    """Decode a 0x1018/0x1019 tone-curve field into ([xs...],[ys...]), else None.

    Each of the three 25-int blocks is [n, x0,y0, ...]; n < 2 means the block
    is disabled (identity).  Returns None when all three blocks are identity.
    """
    if len(data) != 300:
        return None
    vals = struct.unpack("<75i", data)
    xs, ys, identity = [], [], True
    for c in range(3):
        blk = vals[c * 25:(c + 1) * 25]
        n = int(blk[0])
        if n < 2:
            px = np.array([0.0, 1.0])
            py = np.array([0.0, 1.0])
        elif n > 12:
            return None
        else:
            px = np.array(blk[1:1 + 2 * n:2], dtype=np.float64) / 255.0
            py = np.array(blk[2:2 + 2 * n:2], dtype=np.float64) / 255.0
            if np.any(np.diff(px) <= 0) or np.any(py < 0) or np.any(py > 1):
                return None
            if not np.allclose(px, py, atol=1e-6):
                identity = False
        xs.append(px)
        ys.append(py)
    return None if identity else (xs, ys)


def apply_pf2_curve(img: np.ndarray, curve) -> np.ndarray:
    """Apply decoded per-channel tone curves to a float image."""
    xs, ys = curve
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = np.interp(img[..., c], xs[c], ys[c])
    return out


def apply_pf2_model(img: np.ndarray, M: np.ndarray, curves_int) -> np.ndarray:
    """Apply a fitted PF2 model (3x3 matrix, then shared tone curve) to a float image."""
    z = np.clip(np.asarray(img, dtype=np.float64) @ np.asarray(M, dtype=np.float64).T,
                0.0, 1.0)
    if curves_int is None:
        return z
    pts = curves_int.shape[0]
    knots01 = _curve_knots(pts).astype(np.float64) / 255.0
    V = np.asarray(curves_int, dtype=np.float64).T / 255.0  # (3, pts)
    out = np.empty_like(z)
    for c in range(3):
        w = _curve_weights(z[..., c].ravel(), knots01, pts)
        out[..., c] = (w @ V[c]).reshape(z.shape[:2])
    return np.clip(out, 0.0, 1.0)


def _matrix_ok(M: np.ndarray) -> bool:
    """True when M is finite, bounded and well-conditioned (safe for the camera)."""
    if M is None or not np.all(np.isfinite(M)):
        return False
    if float(np.max(np.abs(M))) > PF2_MATRIX_MAX:
        return False
    try:
        if float(np.linalg.cond(M)) > PF2_MATRIX_COND:
            return False
    except np.linalg.LinAlgError:
        return False
    # each output channel must stay mostly driven by its own input
    if np.any(np.diag(M) < 0.25) or np.any(np.sum(M, axis=1) < 0.15):
        return False
    return True


def _fit_master_curve(z: np.ndarray, y: np.ndarray, knots01: np.ndarray,
                      points: int, smooth: float = 1e-2,
                      identity_reg: float = 1e-2) -> np.ndarray:
    """Fit a single monotone piecewise-linear curve f (f(0)=0, f(1)=1) to y ~ f(z).

    A ridge toward the identity curve + a second-difference smoothness penalty
    keep the curve well-behaved; the result is projected onto non-decreasing
    sequences so it can never fold back on itself.
    """
    Wd = _curve_weights(np.clip(z, 0.0, 1.0), knots01, points)
    A = Wd[:, 1:points - 1]
    b = y - Wd[:, points - 1]
    N = len(z)
    D = np.diff(np.eye(points), 2, axis=0)
    ls = smooth * N
    li = identity_reg * N
    A2 = np.vstack([A, np.sqrt(ls) * D[:, 1:points - 1], np.sqrt(li) * np.eye(points - 2)])
    b2 = np.concatenate([b, -np.sqrt(ls) * D[:, points - 1],
                         np.sqrt(li) * knots01[1:points - 1]])
    v = np.linalg.lstsq(A2, b2, rcond=None)[0]
    V = np.concatenate([[0.0], v, [1.0]])
    V = np.maximum.accumulate(np.clip(V, 0.0, 1.0))
    V[0] = 0.0
    V[-1] = 1.0
    return V


def _invert_curve(y: np.ndarray, V: np.ndarray, knots01: np.ndarray) -> np.ndarray:
    """Inverse of a monotone curve V at values y (clamped to [0,1])."""
    # add a tiny slope so the inverse is always well-defined
    Vy = np.maximum.accumulate(V + knots01 * 1e-6)
    Vy = Vy / Vy[-1]
    return np.interp(np.clip(y, 0.0, 1.0), Vy, knots01)


def fit_pf2_model(x: np.ndarray, y: np.ndarray, points: int = PF2_CURVE_POINTS,
                  iters: int = 60, smooth: float = 1e-2, identity_reg: float = 1e-2):
    """Fit out = C(x @ M.T): 3x3 colour matrix first, then a shared tone curve.

    Returns (M, curves_int): M is 3x3, curves_int is (points, 3) integers 0..255
    (all three columns identical, matching real PF2 files).
    """
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
    x = np.asarray(x, dtype=np.float64)
    knots01 = _curve_knots(points).astype(np.float64) / 255.0
    M = fit_matrix_only(x, y)
    if not _matrix_ok(M):
        return M, _identity_curve(points)
    V = knots01.copy()
    for _ in range(iters):
        z = x @ M.T
        V = _fit_master_curve(z.reshape(-1), y.reshape(-1), knots01, points,
                              smooth=smooth, identity_reg=identity_reg)
        zp = _invert_curve(y, V, knots01)
        M = np.linalg.lstsq(x, zp, rcond=None)[0].T
        if not np.all(np.isfinite(M)) or float(np.max(np.abs(M))) > 5.0:
            break
    vint = np.clip(np.rint(V * 255.0), 0, 255).astype(np.int32)
    vint = np.maximum.accumulate(vint)
    vq = vint.astype(np.float64) / 255.0
    # final matrix consistent with the quantised curve that is actually stored
    zp = _invert_curve(y, vq, knots01)
    M = np.linalg.lstsq(x, zp, rcond=None)[0].T
    curves_int = np.repeat(vint[:, None], 3, axis=1).astype(np.int32)
    return M, curves_int


def _rmse255(p, q):
    return float(np.sqrt(np.mean((np.clip(p, 0.0, 1.0) - q) ** 2)) * 255.0)


def _pf2_err(M, curves, x, y):
    return _rmse255(apply_pf2_model(x.reshape(-1, 1, 3), M, curves).reshape(-1, 3), y)


def fit_pf2_best(x: np.ndarray, y: np.ndarray, clarity: float = CLARITY_CURVE,
                 saturation: float = 0.0, blue: float = 0.0,
                 tolerance: float = 0.05, rel: float = 0.005):
    """Fit PF2 as 3x3 matrix + shared master curve, with clarity as a bonus only.

    Colour fidelity comes first: the curve+matrix model is kept only if it beats
    the plain linear matrix, and it must stay well-conditioned.  Clarity (通透)
    is then tried from strongest to weakest and accepted only when the chart
    error does not get meaningfully worse (<= base + 0.05 / 255), so it can
    never sacrifice colour accuracy.  Saturation/blue arguments are accepted
    for API compatibility but intentionally not applied.

    Returns (M, curves): M is 3x3, curves is a (points, 3) int array.
    """
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
    x = np.asarray(x, dtype=np.float64)
    pts = PF2_CURVE_POINTS
    M0 = fit_matrix_only(x, y)
    if not _matrix_ok(M0):
        # extremely defensive: fall back to a shrunk matrix
        M0 = np.eye(3) * 0.9
    e0 = _pf2_err(M0, None, x, y)

    Mc, curves = fit_pf2_model(x, y, points=pts)
    e1 = _pf2_err(Mc, curves, x, y) if _matrix_ok(Mc) else float("inf")
    if not np.isfinite(e1) or e1 > e0:
        Mc, curves, e1 = M0, _identity_curve(pts), e0

    allowed = min(e1 + max(0.0, tolerance), e1 * (1.0 + max(0.0, rel)))
    for i in range(20, 0, -1):          # 强度由 1.0 逐步降到 0.05
        s = i * 0.05
        M2, c2 = enhance_pf2_clarity(Mc, curves, x, y, curve=clarity * s)
        if not _matrix_ok(M2):
            continue
        if _pf2_err(M2, c2, x, y) <= allowed + 1e-9:
            return M2, c2
    return Mc, curves


# --------------------------------------------------------------------------- #
# PF2 "clarity" (通透) enhancement
#
# Modelled after Canon's community "Clear Magic Landscape" PF2: an S-shaped
# master tone curve (crushed shadows, lifted upper mids/highlights).  For PF2
# it only reshapes the shared tone curve — no saturation or channel-gain hacks
# — and the caller accepts it only when colour error does not increase.
# --------------------------------------------------------------------------- #


def _clarity_map(v: np.ndarray, strength: float) -> np.ndarray:
    """Blend toward the Clear-Magic S-curve shape (strength 0 = identity)."""
    ref = np.interp(v, _CLEAR_X, _CLEAR_Y)
    return np.clip(v + strength * (ref - v), 0.0, 1.0)


def enhance_pf2_clarity(M: np.ndarray, curves, x: np.ndarray, y: np.ndarray,
                        curve: float = CLARITY_CURVE,
                        saturation: float = 0.0, blue: float = 0.0):
    """Reshape the shared tone curve toward the S-shaped "clarity" curve and
    refit the matrix so color reproduction stays as close as possible.

    curves: (points, 3) integer curve array, or None for identity.
    """
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
    x = np.asarray(x, dtype=np.float64)
    pts = PF2_CURVE_POINTS if curves is None else curves.shape[0]
    knots01 = _curve_knots(pts).astype(np.float64) / 255.0
    if curves is None:
        V = knots01.copy()
    else:
        V = np.asarray(curves, dtype=np.float64).mean(axis=1) / 255.0
    V = np.clip(V, 0.0, 1.0)
    if curve:
        V = _clarity_map(V, curve)
        V[0] = 0.0
        V[-1] = 1.0
    vint = np.clip(np.rint(V * 255.0), 0, 255).astype(np.int32)
    vint = np.maximum.accumulate(vint)
    vq = vint.astype(np.float64) / 255.0
    zp = _invert_curve(y, vq, knots01)
    M2 = np.linalg.lstsq(x, zp, rcond=None)[0].T
    c2 = np.repeat(vint[:, None], 3, axis=1).astype(np.int32)
    return M2, c2


def apply_clarity_rgb(rgb: np.ndarray, curve: float = CLARITY_CURVE,
                      saturation: float = CLARITY_SATURATION,
                      blue: float = CLARITY_BLUE) -> np.ndarray:
    """Apply the same "clarity" look directly to RGB values (for 3D LUTs)."""
    out = np.asarray(rgb, dtype=np.float64)
    if curve:
        out = out + curve * (np.interp(out, _CLEAR_X, _CLEAR_Y) - out)
    if saturation:
        luma = np.array([0.2126, 0.7152, 0.0722])
        L = out @ luma
        out = L[..., None] + (1.0 + saturation) * (out - L[..., None])
    if blue:
        out = out.copy()
        out[..., 2] *= 1.0 + blue
    return np.clip(out, 0.0, 1.0)


def enhance_lut_clarity(lut: np.ndarray, curve: float = CLARITY_CURVE,
                        saturation: float = CLARITY_SATURATION,
                        blue: float = CLARITY_BLUE) -> np.ndarray:
    """Fold the clarity look into every entry of a 33^3 3-D LUT."""
    return apply_clarity_rgb(lut.reshape(-1, 3), curve, saturation,
                             blue).reshape(lut.shape)


def fit_pf3_best(x: np.ndarray, y: np.ndarray, locality: float = 0.02,
                 shrink: float = 0.05, smooth: float = 0.0,
                 clarity: float = CLARITY_CURVE,
                 saturation: float = CLARITY_SATURATION,
                 blue: float = CLARITY_BLUE, tolerance: float = 1.5):
    """Fit the PF3 3-D LUT, then fold in the mildest clarity that keeps the
    chart error within ``base_err + tolerance`` (0-255 scale).

    Returns (lut, scale, base_err, final_err).
    """
    base_lut = fit_lut(x, y, locality=locality, shrink=shrink, smooth=smooth)
    xs = x.reshape(-1, 1, 3)

    def err(l):
        return _rmse255(apply_lut(xs, l).reshape(-1, 3), y)

    base_err = err(base_lut)
    allowed = base_err + tolerance
    for i in range(20, 0, -1):
        s = i * 0.05
        cand = enhance_lut_clarity(base_lut, clarity * s, saturation * s, blue * s)
        e = err(cand)
        if e <= allowed:
            return cand, s, base_err, e
    return base_lut, 0.0, base_err, base_err


# --------------------------------------------------------------------------- #
# 3D grid helpers
# --------------------------------------------------------------------------- #
def grid_coords():
    """Return 33^3 x 3 normalized coordinates in R,G,B order (index = r*33*33+g*33+b)."""
    v = np.arange(GRID, dtype=np.float64) / (GRID - 1)
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r, g, b], axis=-1).reshape(-1, 3)


def trilinear_splat(x: np.ndarray, vals: np.ndarray):
    """Splat N samples (x in [0,1]^3, vals NxC) onto the 33^3 grid with trilinear weights.

    Returns numerator (33^3, C) and denominator (33^3,) of the weighted sum.
    """
    pos = np.clip(x, 0.0, 1.0) * (GRID - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, GRID - 1)
    frac = pos - lo
    C = vals.shape[1] if vals.ndim > 1 else 1
    vv = vals.reshape(len(x), C)
    num = np.zeros((GRID ** 3, C), dtype=np.float64)
    den = np.zeros(GRID ** 3, dtype=np.float64)
    for dr in (0, 1):
        wr = np.where(dr == 0, 1 - frac[:, 0], frac[:, 0])
        ir = np.where(dr == 0, lo[:, 0], hi[:, 0])
        for dg in (0, 1):
            wg = np.where(dg == 0, 1 - frac[:, 1], frac[:, 1])
            ig = np.where(dg == 0, lo[:, 1], hi[:, 1])
            for db in (0, 1):
                wb = np.where(db == 0, 1 - frac[:, 2], frac[:, 2])
                ib = np.where(db == 0, lo[:, 2], hi[:, 2])
                w = wr * wg * wb
                flat = (ir * GRID + ig) * GRID + ib
                np.add.at(num, flat, w[:, None] * vv)
                np.add.at(den, flat, w)
    return num, den


def gaussian_smooth_3d(field: np.ndarray, sigma: float):
    """Separable Gaussian smoothing of a (33,33,33[,C]) field with reflection padding."""
    if sigma <= 0:
        return field
    rad = max(1, int(math.ceil(3 * sigma)))
    k = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (k / sigma) ** 2)
    k /= k.sum()
    out = field
    for axis in range(3):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (rad, rad)
        padded = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + out.shape[axis])
            acc += w * padded[tuple(sl)]
        out = acc
    return out


# --------------------------------------------------------------------------- #
# Fit PF3 3D LUT
# --------------------------------------------------------------------------- #
def fit_lut(x: np.ndarray, y: np.ndarray,
            locality: float = 0.22, shrink: float = 2.0,
            smooth: float = 0.9, ridge: float = 1e-4):
    """Fit a 33^3x3 LUT.

    Strategy: global affine base for generalization + trilinearly splatted
    residual field with density shrinkage + Gaussian smoothing.  Empty regions
    fall back to the affine base, so unseen colours stay sane.
    """
    M, bias = fit_affine(x, y, ridge)
    resid = y - (x @ M.T + bias)
    coords = grid_coords()  # 33^3 x 3
    base = coords @ M.T + bias  # 33^3 x 3

    num, den = trilinear_splat(x, resid)
    # Smooth numerator and denominator so neighbours share evidence
    num_s = gaussian_smooth_3d(num.reshape(GRID, GRID, GRID, 3), locality).reshape(-1, 3)
    den_s = gaussian_smooth_3d(den.reshape(GRID, GRID, GRID), locality).reshape(-1)
    # James-Stein style shrinkage: low-evidence cells -> residual 0 (affine base)
    conf = den_s / (den_s + shrink)
    delta = np.divide(num_s, np.maximum(den_s, 1e-9)[:, None]) * conf[:, None]

    lut = base + delta
    lut = gaussian_smooth_3d(lut.reshape(GRID, GRID, GRID, 3), smooth).reshape(-1, 3)
    return np.clip(lut, 0.0, 1.0).reshape(GRID, GRID, GRID, 3)


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a 33^3x3 LUT to an HxWx3 float image via trilinear interpolation."""
    pos = np.clip(img, 0.0, 1.0) * (GRID - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, GRID - 1)
    f = pos - lo
    out = np.zeros_like(img)
    for dr in (0, 1):
        wr = np.where(dr == 0, 1 - f[..., 0], f[..., 0])[..., None]
        ir = np.where(dr == 0, lo[..., 0], hi[..., 0])
        for dg in (0, 1):
            wg = np.where(dg == 0, 1 - f[..., 1], f[..., 1])[..., None]
            ig = np.where(dg == 0, lo[..., 1], hi[..., 1])
            for db in (0, 1):
                wb = np.where(db == 0, 1 - f[..., 2], f[..., 2])[..., None]
                ib = np.where(db == 0, lo[..., 2], hi[..., 2])
                w = wr * wg * wb
                out += w * lut[ir, ig, ib]
    return np.clip(out, 0.0, 1.0)


def evaluate(x: np.ndarray, y: np.ndarray, lut: np.ndarray):
    """Return RMSE and MAE (0..255 scale) of LUT applied to x vs y."""
    pred = apply_lut(x.reshape(-1, 1, 1, 3), lut).reshape(-1, 3)
    diff = (pred - y) * 255.0
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae


# --------------------------------------------------------------------------- #
# PF file construction
# --------------------------------------------------------------------------- #
def build_pf3(lut: np.ndarray, title: str = "PF Replica",
              sharpness: int = 0, contrast: int = 0,
              saturation: int = 0, color_tone: int = 0) -> bytes:
    """Build a valid 434511-byte PF3 carrying the fitted 3D LUT."""
    title = "".join(c for c in title if 32 <= ord(c) <= 126)[:31] or "PF Replica"
    return pf3.build_profile(lut, title, CAL, base_style=0x84,
                             sharpness=sharpness, contrast=contrast,
                             saturation=saturation, color_tone=color_tone)


import os as _os
_TEMPLATE_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "template.pf2")


def _load_template_fields():
    """Load the neutral real-PF2 template's field dict, preserving TLV order."""
    import struct as _s
    raw = open(_TEMPLATE_PATH, "rb").read()
    plain = CAL.transform(raw[12:])
    fields = {}
    cur = 0
    while cur + 8 <= len(plain):
        ident, kind, size = _s.unpack_from(">HHI", plain, cur)
        cur += 8
        data = plain[cur:cur + size]
        cur += size
        if ident == 0xFFFF:
            break
        if ident == 0xFFFE:
            continue
        if kind in (2, 3, 4, 0xFFFF):
            data = pf3._swap_words(data, pf3._field_width(kind))
        fields[ident] = pf3.Field(kind, data)
    return fields


def _matrix_field(M: np.ndarray) -> "pf3.Field":
    """Encode a 3x3 matrix into the 0x1021 layout: 3 output channels x 20
    fixed-point coefficients, the first three being the linear R,G,B terms."""
    M = np.asarray(M, dtype=np.float64)
    coeff = [0] * 60
    for row, base in enumerate((0, 20, 40)):
        for col in range(3):
            coeff[base + col] = max(-2 ** 31, min(2 ** 31 - 1,
                                    int(round(float(M[row, col]) * 65536))))
    return pf3.Field(4, struct.pack("<60i", *coeff))


def build_pf2(M: np.ndarray, title: str = "PF Replica",
              sharpness: int = 0, contrast: int = 0,
              saturation: int = 0, color_tone: int = 0,
              curves=None, matrix2=None, curves2=None) -> bytes:
    """Write both fitted stages and their mirror fields into the PF2 template."""
    title = "".join(c for c in title if 32 <= ord(c) <= 126)[:31] or "PF Replica"
    fields = _load_template_fields()
    id_matrix = _matrix_field(np.eye(3))     # true identity (diag at 0, 21, 42)
    id_curve = pf3.Field(4, IDENTITY_CURVE)  # identity curve on all channels
    for values, keys in [(curves,(0x1018,0x9018)),(curves2,(0x1019,0x9019))]:
        if values is None or np.array_equal(values,_identity_curve()):
            for k in keys:
                fields[k] = id_curve
            continue
        cur = np.asarray(values, dtype=np.int64)
        if cur.ndim != 2 or cur.shape[1] != 3 or not 2 <= cur.shape[0] <= 12:
            raise ValueError("curves must be a (points, 3) array with 2..12 points")
        pts = cur.shape[0]
        xs = _curve_knots(pts)
        flat = []
        for c in range(3):
            blk = [pts]
            for k in range(pts):
                blk += [int(xs[k]), int(cur[k, c])]
            blk += [0] * (25 - len(blk))
            flat += blk
        curve_field = pf3.Field(4, struct.pack("<75i", *flat))
        for k in keys:
            fields[k] = curve_field
    matrix = _matrix_field(M)
    for k in (0x1021, 0x9021):
        fields[k] = matrix
    for k in (0x1029, 0x9029):
        fields[k] = id_matrix if matrix2 is None else _matrix_field(matrix2)
    for ident, val in ((0x1030, sharpness), (0x1031, contrast),
                       (0x1032, saturation), (0x1033, color_tone),
                       (0x9030, sharpness), (0x9031, contrast),
                       (0x9032, saturation), (0x9033, color_tone)):
        fields[ident] = pf3.Field(4, struct.pack("<i", int(val)))
    enc_title = title.encode("ascii").ljust(32, b"\0")
    for k in (0x1002, 0x9002):
        fields[k] = pf3.Field(2, enc_title)
    body = pf3.encode_fields(fields, CAL)
    return MAGIC_PF2 + body[8:]


def verify_profile(raw: bytes) -> bool:
    """Read back a generated PF2 or PF3 profile and verify its TLV/checksum structure."""
    try:
        # PF2 shares the 0x3000 body envelope but uses magic 0x2001
        patched = pf3.MAGIC + raw[8:] if raw[:8] == MAGIC_PF2 else raw
        pf3.parse_profile(patched, CAL)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Calibration chart (approach 2): cover every one of the 33^3 grid cells
# --------------------------------------------------------------------------- #
# The chart is 33 "slices" (one per blue level), each a 33x33 grid of solid
# colour tiles (r across x, g across y).  Slices are laid out in a 6x6 mosaic.
# Every one of the 35937 grid points gets its own exact, known input colour.
CHART_CELL = 8          # px per colour tile
CHART_PAD = 8           # px gap between slices (neutral grey)
CHART_COLS = 6          # mosaic columns (6x6 holds 33 slices)
CHART_TILE_PX = GRID * CHART_CELL                       # 264
CHART_STRIDE = CHART_TILE_PX + CHART_PAD                # 272
CHART_SIDE = CHART_COLS * CHART_TILE_PX + (CHART_COLS + 1) * CHART_PAD  # 1640
CHART_TOTAL = GRID ** 3                                 # 35937


def generate_chart() -> Image.Image:
    """Build the full-gamut calibration chart (1640x1640 RGB JPEG-friendly)."""
    arr = np.full((CHART_SIDE, CHART_SIDE, 3), 128, dtype=np.uint8)
    levels = np.round(np.arange(GRID) / (GRID - 1) * 255).astype(np.uint8)
    for b in range(GRID):
        sc, sr = b % CHART_COLS, b // CHART_COLS
        ox = CHART_PAD + sc * CHART_STRIDE
        oy = CHART_PAD + sr * CHART_STRIDE
        # build one 33x33x3 tile block for this blue slice
        block = np.empty((CHART_TILE_PX, CHART_TILE_PX, 3), dtype=np.uint8)
        for r in range(GRID):
            for g in range(GRID):
                block[g * CHART_CELL:(g + 1) * CHART_CELL,
                      r * CHART_CELL:(r + 1) * CHART_CELL] = (
                    levels[r], levels[g], levels[b])
        arr[oy:oy + CHART_TILE_PX, ox:ox + CHART_TILE_PX] = block
    return Image.fromarray(arr)


def _chart_centers():
    """Return arrays cx, cy (tile centre pixels) and exact inputs for all 33^3 cells."""
    cx = np.empty(CHART_TOTAL, dtype=np.int32)
    cy = np.empty(CHART_TOTAL, dtype=np.int32)
    inputs = np.empty((CHART_TOTAL, 3), dtype=np.float64)
    k = 0
    for b in range(GRID):
        sc, sr = b % CHART_COLS, b // CHART_COLS
        ox = CHART_PAD + sc * CHART_STRIDE
        oy = CHART_PAD + sr * CHART_STRIDE
        for r in range(GRID):
            for g in range(GRID):
                cx[k] = ox + r * CHART_CELL + CHART_CELL // 2
                cy[k] = oy + g * CHART_CELL + CHART_CELL // 2
                inputs[k] = (r / (GRID - 1), g / (GRID - 1), b / (GRID - 1))
                k += 1
    return cx, cy, inputs


_CHART_CX, _CHART_CY, CHART_INPUTS = _chart_centers()
# centre 4x4 patch offsets inside an 8x8 tile (avoids JPEG edge ringing)
_OFF = np.array([(dy, dx) for dy in range(-2, 2) for dx in range(-2, 2)], dtype=np.int32)


def sample_chart(graded: np.ndarray):
    """Sample the graded chart at all 33^3 tile centres.

    graded: float HxWx3 [0,1] aligned to the chart's geometry.
    Returns x (exact grid inputs), y (mean colour of each tile's centre 4x4).
    """
    h, w, _ = graded.shape
    ys = np.clip(_CHART_CY[:, None] + _OFF[None, :, 0], 0, h - 1)
    xs = np.clip(_CHART_CX[:, None] + _OFF[None, :, 1], 0, w - 1)
    # (N, 16, 3) -> mean over the 16 centre pixels
    patches = graded[ys, xs]
    y = patches.mean(axis=1)
    return CHART_INPUTS.copy(), y


def read_rgb(path):
    from PIL import ImageCms, ImageOps
    from io import BytesIO
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src)
        icc = img.info.get("icc_profile")
        rgb = img.convert("RGB")
        if icc:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.ImageCmsProfile(BytesIO(icc)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
        return rgb


def load_chart_graded(graded_path):
    graded = read_rgb(graded_path)
    if abs(graded.width/graded.height-1) > .02 or min(graded.size)<820:
        raise ValueError("基准图比例或尺寸异常，请导出 1640 × 1640 原尺寸图片。")
    if graded.size != (CHART_SIDE, CHART_SIDE):
        graded = graded.resize((CHART_SIDE, CHART_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(graded, dtype=np.float64)/255, 1.0


# --------------------------------------------------------------------------- #
# Apply an existing PF2 / PF3 file to an arbitrary image (filter test)
# --------------------------------------------------------------------------- #
def _fields_from_raw(raw: bytes):
    """Decode the TLV fields of a PF2 or PF3 file (both share the body envelope)."""
    import struct as _s
    plain = CAL.transform(raw[12:])
    fields = {}
    cur = 0
    while cur + 8 <= len(plain):
        ident, kind, size = _s.unpack_from(">HHI", plain, cur)
        cur += 8
        data = plain[cur:cur + size]
        cur += size
        if ident == 0xFFFF:
            break
        if ident == 0xFFFE:
            continue
        if kind in (2, 3, 4, 0xFFFF):
            data = pf3._swap_words(data, pf3._field_width(kind))
        fields[ident] = pf3.Field(kind, data)
    return fields


def _apply_controls(out: np.ndarray, fields) -> np.ndarray:
    """Approximate the camera saturation / contrast controls on a float [0,1] image."""
    def ctrl(ident):
        item = fields.get(ident)
        return struct.unpack("<i", item.data)[0] if item is not None else 0
    sat = ctrl(0x1032)
    con = ctrl(0x1031)
    if sat:
        lum = out @ np.array([0.299, 0.587, 0.114])
        out = np.clip(lum[..., None] + (1 + 0.15 * sat) * (out - lum[..., None]), 0.0, 1.0)
    if con:
        out = np.clip((out - 0.5) * (1 + 0.10 * con) + 0.5, 0.0, 1.0)
    return out


def load_profile_transform(pf_path: str):
    """Return a callable f(float HxWx3 [0,1]) -> graded float image for a PF2/PF3 file.

    Uses the 3D colour table (0x1070) when present; otherwise applies the PF2
    pipeline stage 1 (linear matrix 0x1021 -> tone curve 0x1018) and stage 2
    (linear matrix 0x1029 -> tone curve 0x1019), then approximate
    saturation/contrast controls.
    """
    raw = open(pf_path, "rb").read()
    fields = _fields_from_raw(raw)
    if 0x1070 in fields:
        lut = np.frombuffer(fields[0x1070].data, dtype="<u2", offset=6).reshape(
            GRID, GRID, GRID, 3).astype(np.float64) / CODE_MAX
        base = lambda im: apply_lut(im, lut)
    elif 0x1021 in fields:
        def _lin_matrix(key):
            s = struct.unpack("<60i", fields[key].data)
            return np.array([[s[base + col] / 65536.0 for col in range(3)]
                             for base in (0, 20, 40)], dtype=np.float64)

        M1 = _lin_matrix(0x1021)
        M2 = _lin_matrix(0x1029) if 0x1029 in fields else None
        c1 = decode_pf2_curve(fields[0x1018].data) if 0x1018 in fields else None
        c2 = decode_pf2_curve(fields[0x1019].data) if 0x1019 in fields else None
        has_m2 = M2 is not None and not np.array_equal(M2, np.eye(3))

        def base(im, M1=M1, c1=c1, M2=M2, c2=c2, has_m2=has_m2):
            # stage 1: matrix (linear part) -> tone curve
            z = np.clip(im @ M1.T, 0.0, 1.0)
            if c1 is not None:
                z = apply_pf2_curve(z, c1)
            # stage 2: matrix -> tone curve (identity for our generated files)
            if has_m2:
                z = np.clip(z @ M2.T, 0.0, 1.0)
            if c2 is not None:
                z = apply_pf2_curve(z, c2)
            return np.clip(z, 0.0, 1.0)
    else:
        raise ValueError("无法识别的滤镜文件：缺少色彩表或色彩矩阵")
    return lambda im: _apply_controls(base(im), fields)


def _load_test_image(image_path: str, max_side: int = 1400):
    img = read_rgb(image_path)
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                         Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float64) / 255.0


def test_filter(image_path: str, pf_path: str, max_side: int = 1400):
    """Load an image and a PF2/PF3 file, return (original, filtered) float arrays."""
    a = _load_test_image(image_path, max_side)
    transform = load_profile_transform(pf_path)
    return a, transform(a)


def test_filter_multi(image_path: str, pf_paths, max_side: int = 1400,
                      skip_errors: bool = False):
    """Load one image and several PF2/PF3 files.

    Returns (original, [(pf_path, filtered), ...], [(pf_path, error), ...]).
    With skip_errors=True a bad profile is recorded in errors instead of raising.
    """
    a = _load_test_image(image_path, max_side)
    outs, errors = [], []
    for p in pf_paths:
        try:
            outs.append((p, load_profile_transform(p)(a)))
        except Exception as e:
            if not skip_errors:
                raise ValueError(f"{_os.path.basename(p)}：{e}") from e
            errors.append((p, str(e)))
    return a, outs, errors
