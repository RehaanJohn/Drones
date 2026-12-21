"""Recover distant symbols using local contrast and version-1 grid sampling."""
from itertools import combinations
import time

import cv2
import numpy as np


# A finder is seven modules wide. Version 1 has 14 modules between centers.
FINDER = np.zeros((7, 7), np.uint8)
FINDER[1:6, 1:6] = 255
FINDER[2:5, 2:5] = 0
TEMPLATES = [cv2.resize(FINDER, (size, size)) for size in range(7, 23)]
ROWS, COLS = np.mgrid[-3:18, -3:18].astype(np.float32) / 14
SHIFTS = np.float32([(0, 0), (-.25, -.25), (.25, .25), (-.25, .25), (.25, -.25)])


def _regions(gray, scores, limit):
    # Local peaks survive even when foliage and the target merge into one
    # connected component in the ordinary texture detector.
    energy = scores.astype(np.float32)
    peaks = np.maximum.reduce([
        cv2.blur(energy, (size, size)) - .85 * cv2.blur(energy, (2*size+1, 2*size+1))
        for size in (3, 5)
    ])
    height, width = gray.shape
    for _ in range(limit):
        _, strength, _, (x, y) = cv2.minMaxLoc(peaks)
        if strength < 8:
            break
        peaks[max(0, y-5):y+6, max(0, x-5):x+6] = 0
        cx = round((x+.5) * width / scores.shape[1])
        cy = round((y+.5) * height / scores.shape[0])
        left, top = max(0, cx-56), max(0, cy-56)
        yield gray[top:cy+56, left:cx+56], np.float32([left, top])


def _subpixel(left, center, right):
    if center <= max(left, right):
        return 0.
    return .5 * (left-right) / (left-2*center+right)


def _finders(crop):
    peaks = []
    for template in TEMPLATES:
        size = len(template)
        response = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
        maxima = (response > .5) & (response == cv2.dilate(response, None))
        maxima[[0, -1], :] = False
        maxima[:, [0, -1]] = False
        # Repeated patterns (e.g. paving) can produce hundreds of peaks.
        ys, xs = np.nonzero(maxima)
        for index in np.argsort(response[ys, xs])[-10:]:
            y, x = ys[index], xs[index]
            cx = x + (size-1)/2 + _subpixel(*response[y, x-1:x+2])
            cy = y + (size-1)/2 + _subpixel(*response[y-1:y+2, x])
            peaks.append((response[y, x], cx, cy, size))
    best = []
    for score, x, y, size in sorted(peaks, reverse=True):
        if all((x-px)**2 + (y-py)**2 > (size/2)**2 for _, px, py, _ in best):
            best.append((score, x, y, size))
            if len(best) == 10:
                break
    return best


def _triangle(peaks):
    """Rank right triangles by finder confidence, spacing and orthogonality."""
    best = None
    best_score = 0
    for confidence, x, y, size in peaks:
        neighbors = []
        for score, px, py, width in peaks:
            dx, dy = px-x, py-y
            distance = np.hypot(dx, dy)
            if .7*size <= width <= 1.4*size and 1.6*size <= distance <= 2.5*size:
                neighbors.append((score, dx, dy, distance))
        for (s1, ax, ay, a), (s2, bx, by, b) in combinations(neighbors, 2):
            angle = abs(ax*bx + ay*by) / (a*b)
            if angle > .22 or min(a, b) < .78*max(a, b):
                continue
            rank = confidence + s1 + s2 - angle - abs(a-b)/max(a, b)
            if rank > best_score:
                best_score = rank
                axes = np.float32([[ax, ay], [bx, by]])
                if ax*by < ay*bx:
                    axes = axes[::-1]
                best = np.float32([x, y]), axes
    return best


def _core_triangle(gray):
    """Find rotated symbols whose outer finder rings have blurred into the paper."""
    small = cv2.pyrDown(gray)
    paper = cv2.dilate(small, np.ones((13, 13), np.uint8))
    mask = cv2.threshold(cv2.subtract(paper, small), 48, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    peaks = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 8 < area < 45:
            continue
        (x, y), (width, height), _ = cv2.minAreaRect(contour)
        if area <= .68*width*height or min(width, height) <= .65*max(width, height):
            continue
        i, j = round(x), round(y)
        if not (6 <= i < small.shape[1]-6 and 6 <= j < small.shape[0]-6):
            continue
        patch = small[j-6:j+7, i-6:i+7]
        contrast = float(patch.mean()) - float(small[j, i])
        if contrast > 25:
            # Nominal 26px finder covers roughly 3–4.5 native pixels per module.
            peaks.append((contrast/100, 2*x, 2*y, 26))
    triangle = _triangle(sorted(peaks, reverse=True)[:24])
    if triangle is None:
        return None

    # Refine on native pixels using the ink centroid of each dark square.
    origin, axes = triangle
    centers = []
    for x, y in np.vstack([origin, origin+axes]):
        i, j = round(x), round(y)
        patch = gray[j-8:j+9, i-8:i+9]
        ink = cv2.subtract(int(np.percentile(patch, 90))-30, patch)
        moments = cv2.moments(ink)
        if not moments['m00']:
            return None
        centers.append([i-8+moments['m10']/moments['m00'], j-8+moments['m01']/moments['m00']])
    points = np.rint(centers).astype(np.float32)
    return points[0], points[1:]-points[0]


def _sample_curved(gray, origin, axes, zxing, deadline):
    """Allow mild bowing between finders and locally varying ink contrast."""
    grid = origin + COLS[..., None]*axes[0] + ROWS[..., None]*axes[1]
    direction = axes[1] / np.linalg.norm(axes[1])
    bow = (4*ROWS*(1-ROWS))[..., None] * direction
    kernel = np.ones((3, 3), np.uint8)
    for bend in (-1, 1, 0):
        for dx in (0, 1, -1):
            for dy in (0, -1, 1, -2, 2, -3, 3):
                if time.perf_counter() >= deadline:
                    return None
                warped = grid + bend*bow + (ROWS*COLS)[..., None]*np.float32([dx, dy])
                samples = cv2.remap(gray, warped, None, cv2.INTER_CUBIC)
                low = cv2.erode(samples, kernel)
                high = cv2.dilate(samples, kernel)
                for weight in (.65, .55, .75):
                    binary = np.uint8(samples > low + weight*(high-low))*255
                    text = _read_grid(binary, zxing)
                    if text:
                        return text
    return None


def _read_grid(binary, zxing):
    view = cv2.copyMakeBorder(binary, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    view = cv2.resize(view, (116, 116), interpolation=cv2.INTER_NEAREST)
    result = zxing.read_barcode(view, formats=zxing.BarcodeFormat.QRCode,
                               is_pure=True, text_mode=zxing.TextMode.Plain)
    return result.text if result and result.valid and result.text else None


def _sample(crop, origin, axes, zxing, deadline):
    # Sample native module centers. Allow subpixel registration error and
    # small displacement of the unsupported fourth corner on bent paper.
    grid = origin + COLS[..., None]*axes[0] + ROWS[..., None]*axes[1]
    for dx, dy in ((0, 0), (-1, 0), (0, -1), (1, 0), (0, 1),
                   (-1, -1), (1, -1), (-1, 1), (1, 1)):
        warped = grid + (ROWS*COLS)[..., None]*np.float32([dx, dy])
        for shift in SHIFTS:
            if time.perf_counter() >= deadline:
                return None
            samples = cv2.remap(crop, warped+shift, None, cv2.INTER_CUBIC)
            low, high = np.percentile(samples, (10, 90))
            for threshold in (0, low+.5*(high-low), low+.6*(high-low), low+.7*(high-low)):
                mode = cv2.THRESH_BINARY if threshold else cv2.THRESH_OTSU
                binary = cv2.threshold(samples, threshold, 255, mode)[1]
                # Restore only invariant locator cells. All format and payload
                # bits come from this capture and must pass ZXing validation.
                binary[:7, :7] = binary[:7, -7:] = binary[-7:, :7] = FINDER
                text = _read_grid(binary, zxing)
                if text:
                    return text
    return None


def _upscaled_views(crop):
    """Try uniform bright paper first, then compensate for uneven glare."""
    enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    white = float(np.percentile(enlarged[::2, ::2], 98))
    for fraction in (.90, .96):
        yield cv2.threshold(enlarged, round(white*fraction), 255, cv2.THRESH_BINARY)[1]
    # Estimate the local ink and paper levels over several modules. A bias
    # toward paper keeps faint dark strokes intact under a moving reflection.
    for size, weight in ((25, .8), (11, .65)):
        kernel = np.ones((size, size), np.uint8)
        paper = cv2.dilate(enlarged, kernel)
        ink = cv2.erode(enlarged, kernel)
        threshold = cv2.addWeighted(paper, weight, ink, 1-weight, 0)
        yield cv2.compare(enlarged, threshold, cv2.CMP_GT)


def recover_small_qr(gray, scores, zxing, limit, deadline, read=None):
    corners = np.float32([[-.25, -.25], [1.25, -.25], [1.25, 1.25], [-.25, 1.25]])
    if limit and time.perf_counter() < deadline:
        triangle = _core_triangle(gray)
        if triangle is not None:
            origin, axes = triangle
            text = _sample(gray, origin, axes, zxing, deadline)
            if not text and read is not None:
                text = _sample_curved(gray, origin, axes, zxing, deadline)
            if text:
                return [(text, origin + corners @ axes)]
    for index, (crop, offset) in enumerate(_regions(gray, scores, limit)):
        if time.perf_counter() >= deadline:
            break
        triangle = _triangle(_finders(crop))
        if triangle is not None:
            origin, axes = triangle
            text = _sample(crop, origin, axes, zxing, deadline)
            if text:
                return [(text, origin + offset + corners @ axes)]
        # A tilted or larger symbol can extend beyond the finder crop.
        # Bound the extra work to two expanded regions on the Pi.
        if read is None or index >= 2 or time.perf_counter() >= deadline:
            continue
        x, y = offset.astype(int)
        left, top = max(0, x-40), max(0, y-40)
        region = gray[top:y+crop.shape[0]+40, left:x+crop.shape[1]+40]
        for view in _upscaled_views(region):
            if time.perf_counter() >= deadline:
                return []
            found = read(view)
            if found:
                return [(text, points/2 + (left, top)) for text, points in found]
    return []
