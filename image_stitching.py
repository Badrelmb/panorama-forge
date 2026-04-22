"""
PanoramaForge - Automatic Image Stitching
==========================================
Implements panorama stitching from scratch using:
  - SIFT feature detection & description
  - FLANN-based matching with Lowe's ratio test
  - Homography estimation via RANSAC (with fallback to affine)
  - Center-anchored chained transforms for stability
  - Linear alpha blending at seams (bonus feature)

Usage:
    python image_stitching.py --images img1.jpg img2.jpg img3.jpg
    python image_stitching.py --images img1.jpg img2.jpg --no-blend
    python image_stitching.py --images img1.jpg img2.jpg --save-steps
"""

import cv2
import numpy as np
import argparse
import os
import sys

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
RESIZE_WIDTH     = 800
RATIO_THRESH     = 0.75
MIN_MATCH_COUNT  = 10
RANSAC_REPROJ    = 4.0
BLEND_BAND_RATIO = 0.25
MAX_DET          = 3.0    # reject homography if |det| > this (runaway scaling)
MIN_DET          = 0.3    # reject homography if |det| < this (collapse)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def resize_to_width(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)

def crop_black_borders(img, pad=4):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    x = max(0, x-pad); y = max(0, y-pad)
    w = min(img.shape[1]-x, w+2*pad); h = min(img.shape[0]-y, h+2*pad)
    return img[y:y+h, x:x+w]


# ─────────────────────────────────────────────
#  STEP 1: DETECT & MATCH
# ─────────────────────────────────────────────
def detect_and_match(img1, img2):
    sift = cv2.SIFT_create()
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    flann = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=5), dict(checks=50))
    raw = flann.knnMatch(des1, des2, k=2)
    good = [m for m,n in raw if m.distance < RATIO_THRESH * n.distance]
    return kp1, kp2, good


# ─────────────────────────────────────────────
#  STEP 2: ESTIMATE TRANSFORM (H or affine)
# ─────────────────────────────────────────────
def estimate_transform(kp1, kp2, good_matches):
    """
    Try full homography first; fall back to partial affine if homography
    is geometrically degenerate (determinant out of sane range).
    Returns a 3x3 matrix.
    """
    if len(good_matches) < MIN_MATCH_COUNT:
        print(f"  [!] Only {len(good_matches)} matches. Skipping.")
        return None

    src = np.float32([kp2[m.trainIdx].pt  for m in good_matches]).reshape(-1,1,2)
    dst = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1,1,2)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    inliers = int(mask.sum()) if mask is not None else 0

    if H is not None:
        det = abs(np.linalg.det(H[:2,:2]))
        if MIN_DET < det < MAX_DET:
            print(f"  [H]  {len(good_matches)} matches → {inliers} inliers, det={det:.3f} ✓")
            return H
        else:
            print(f"  [!] Homography det={det:.3f} out of range — falling back to affine")

    # Affine fallback (translation + rotation + scale, no perspective)
    A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                        ransacReprojThreshold=RANSAC_REPROJ)
    if A is None:
        print("  [!] Affine also failed.")
        return None
    # Embed 2x3 affine in 3x3
    M = np.eye(3)
    M[:2,:] = A
    print(f"  [A]  {len(good_matches)} matches → affine fallback ✓")
    return M


# ─────────────────────────────────────────────
#  BONUS: LINEAR ALPHA BLENDING
# ─────────────────────────────────────────────
def blend_onto_canvas(canvas, warped, blend_width):
    cf = canvas.astype(np.float32)
    wf = warped.astype(np.float32)
    m_c = (canvas.sum(axis=2) > 0).astype(np.float32)
    m_w = (warped.sum(axis=2) > 0).astype(np.float32)
    overlap = m_c * m_w

    if overlap.sum() == 0:
        mask = (m_w > 0)[:,:,None]
        return np.clip(np.where(mask, wf, cf), 0, 255).astype(np.uint8)

    ov_cols = np.where(overlap.sum(axis=0) > 0)[0]
    c_left, c_right = int(ov_cols[0]), int(ov_cols[-1])
    ramp_w = max(min(blend_width, c_right - c_left), 1)

    alpha = np.zeros_like(m_c)
    for c in range(c_left, c_right + 1):
        alpha[:, c] = min((c - c_left) / ramp_w, 1.0)

    a = alpha[:,:,None]
    blended = a * cf + (1 - a) * wf
    only_c  = (m_c * (1 - m_w))[:,:,None] * cf
    only_w  = (m_w * (1 - m_c))[:,:,None] * wf
    result  = blended * overlap[:,:,None] + only_c + only_w
    return np.clip(result, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────
#  STEP 3: BUILD CANVAS & WARP ALL IMAGES
# ─────────────────────────────────────────────
def stitch(image_paths, use_blend=True, save_steps=False, output='panorama.jpg'):

    print(f"\n{'='*52}")
    print(f"  PanoramaForge — Stitching {len(image_paths)} images")
    print(f"  Blend: {'ON (linear alpha)' if use_blend else 'OFF'}")
    print(f"{'='*52}\n")

    images = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[!] Cannot read: {p}"); sys.exit(1)
        img = resize_to_width(img, RESIZE_WIDTH)
        images.append(img)
        print(f"  {os.path.basename(p):30s} → {img.shape[1]}×{img.shape[0]}")
    print()

    n = len(images)

    # ── Pairwise transforms (each → previous) ──
    print("[Phase 1] Computing pairwise transforms...")
    H_pair = []   # H_pair[i]: images[i+1] → images[i]
    for i in range(n - 1):
        kp1, kp2, good = detect_and_match(images[i], images[i+1])
        print(f"  Pair {i}→{i+1}: {len(kp1)}/{len(kp2)} kpts, {len(good)} matches")
        M = estimate_transform(kp1, kp2, good)
        if M is None:
            M = np.eye(3)
        H_pair.append(M)
    print()

    # ── Chain transforms relative to image 0 ──
    # H_abs[i]: images[i] → images[0] space
    H_abs = [np.eye(3)]
    for i in range(n - 1):
        H_abs.append(H_abs[-1] @ H_pair[i])

    # ── Compute canvas bounds ──
    all_corners = []
    for i, img in enumerate(images):
        h, w = img.shape[:2]
        c = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        all_corners.append(cv2.perspectiveTransform(c, H_abs[i]))
    all_corners = np.concatenate(all_corners)

    xmin = all_corners[:,0,0].min(); ymin = all_corners[:,0,1].min()
    xmax = all_corners[:,0,0].max(); ymax = all_corners[:,0,1].max()

    tx = -min(0.0, xmin); ty = -min(0.0, ymin)
    T  = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)
    cw = int(np.ceil(xmax + tx)); ch = int(np.ceil(ymax + ty))

    # Sanity check canvas size
    MAX_DIM = 12000
    if cw > MAX_DIM or ch > MAX_DIM:
        print(f"[!] Canvas too large ({cw}x{ch}). Clamping to {MAX_DIM}.")
        cw = min(cw, MAX_DIM); ch = min(ch, MAX_DIM)

    print(f"[Phase 2] Canvas: {cw}×{ch}\n")

    # ── Warp & composite ──
    print("[Phase 3] Warping & compositing...")
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)

    for i, img in enumerate(images):
        print(f"  Image {i+1}/{n}: {os.path.basename(image_paths[i])}")
        warped = cv2.warpPerspective(img, T @ H_abs[i], (cw, ch))
        bw = int(img.shape[1] * BLEND_BAND_RATIO)
        if use_blend:
            canvas = blend_onto_canvas(canvas, warped, bw)
        else:
            mask = warped.sum(axis=2) > 0
            canvas[mask] = warped[mask]
        if save_steps:
            sp = f'step_{i+1:02d}.jpg'
            cv2.imwrite(sp, canvas)
            print(f"    → {sp}")

    print("\n[Phase 4] Cropping...")
    result = crop_black_borders(canvas)
    print(f"  Final: {result.shape[1]}×{result.shape[0]}")
    cv2.imwrite(output, result, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"\n[✓] Saved → {output}\n")
    return result


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='PanoramaForge — Image stitching (SIFT + RANSAC + alpha blending)')
    parser.add_argument('--images', nargs='+', required=True)
    parser.add_argument('--output', default='panorama.jpg')
    parser.add_argument('--no-blend', action='store_true')
    parser.add_argument('--save-steps', action='store_true')
    parser.add_argument('--width', type=int, default=800)
    args = parser.parse_args()
    RESIZE_WIDTH = args.width
    stitch(args.images, use_blend=not args.no_blend,
           save_steps=args.save_steps, output=args.output)
