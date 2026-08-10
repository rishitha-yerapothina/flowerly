"""
Air Writing -> Flower Bloom
----------------------------
Pipeline:
  1. Track one hand via MediaPipe Hands.
  2. INDEX-FINGER-ONLY gesture = pen down. Fingertip (landmark 8) trace is
     recorded, smoothed (EMA), and drawn live.
  3. Shape closes two ways:
       a) proximity close  - trace comes back near its own start point
       b) fallback close   - gesture is released before the loop is closed;
          the recorded points are auto-closed as a polygon anyway.
     (Pure proximity-only closing is fragile with MediaPipe jitter and a
     shaky hand, so the fallback exists specifically to avoid dead states
     where the shape never registers as "done".)
  4. OPEN-HAND (5 fingers) gesture on a CLOSED shape triggers bloom:
     flowers are procedurally generated (no external image assets) and
     scattered inside the polygon via rejection sampling + point-in-polygon
     test, then bloom in over N frames with an additive glow/bloom pass.
  5. A FIST resets the state machine back to IDLE.

State machine: IDLE -> DRAWING -> CLOSED -> BLOOMING -> BLOOMED -> (fist) IDLE

Run:
    pip install opencv-python mediapipe numpy
    python air_writing_flowers.py

Controls:
    q = quit
    c = clear / reset manually
    fist gesture = reset (same as 'c')
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import random

# ---------------- Config ----------------
CAM_INDEX = 0
DRAW_COLOR = (0, 255, 255)
DRAW_THICKNESS = 3
CLOSE_DIST_THRESHOLD = 40          # px - how close the trace must return to its start
MIN_POINTS_TO_ALLOW_CLOSE = 30     # avoid closing on frame 1 (start == current trivially)
MIN_SHAPE_AREA = 1500              # px^2 - reject tiny/noise shapes
BLOOM_FRAMES = 40                  # frames over which flowers fade/pop in
NUM_FLOWERS = 35
SMOOTHING_ALPHA = 0.5              # EMA smoothing factor for fingertip jitter

STATE_IDLE = "IDLE"
STATE_DRAWING = "DRAWING"
STATE_CLOSED = "CLOSED"
STATE_BLOOMING = "BLOOMING"
STATE_BLOOMED = "BLOOMED"

mp_hands = mp.solutions.hands


# ---------------- Geometry / gesture helpers ----------------

def landmark_px(lm, w, h):
    return np.array([lm.x * w, lm.y * h])


def dist(a, b):
    return np.linalg.norm(a - b)


def fingers_extended(landmarks, w, h):
    """
    Distance-based extension test: compares tip-to-wrist distance against
    the corresponding PIP/IP-to-wrist distance. This is more robust to
    hand rotation/tilt than the common 'tip.y < pip.y' shortcut, which
    breaks the moment the hand isn't held roughly upright.
    Still not perfect - thumb geometry is different from the other four
    fingers, so its margin is tighter to reduce false positives.
    """
    pts = [landmark_px(l, w, h) for l in landmarks]
    wrist = pts[0]

    def ext(tip_idx, ref_idx, margin):
        return dist(pts[tip_idx], wrist) > dist(pts[ref_idx], wrist) * margin

    return {
        "thumb":  ext(4, 2, 1.05),
        "index":  ext(8, 6, 1.15),
        "middle": ext(12, 10, 1.15),
        "ring":   ext(16, 14, 1.15),
        "pinky":  ext(20, 18, 1.15),
    }


def is_index_only(f):
    return f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]


def is_open_hand(f):
    return f["thumb"] and f["index"] and f["middle"] and f["ring"] and f["pinky"]


def is_fist(f):
    return not any(f.values())


class EMA:
    """Exponential moving average smoother for the fingertip point,
    otherwise the drawn line is visibly jagged from landmark jitter."""
    def __init__(self, alpha):
        self.alpha = alpha
        self.value = None

    def update(self, pt):
        self.value = pt if self.value is None else self.alpha * pt + (1 - self.alpha) * self.value
        return self.value


# ---------------- Flower rendering ----------------

def draw_flower(canvas, center, size, color, seed):
    """Procedural flower: N overlapping petal circles around a center disc.
    Deterministic per-seed so replaying frames doesn't reshuffle petal layout."""
    rnd = random.Random(seed)
    center_color = (30, 220, 255)
    num_petals = rnd.randint(5, 7)
    for i in range(num_petals):
        angle = (2 * math.pi / num_petals) * i + rnd.uniform(-0.15, 0.15)
        px = int(center[0] + math.cos(angle) * size)
        py = int(center[1] + math.sin(angle) * size)
        petal_r = int(size * rnd.uniform(0.55, 0.75))
        cv2.circle(canvas, (px, py), petal_r, color, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(center[0]), int(center[1])), int(size * 0.45),
               center_color, -1, lineType=cv2.LINE_AA)


def sample_points_in_polygon(polygon, n, w, h):
    """Rejection-sample n points strictly inside the closed polygon."""
    poly_np = np.array(polygon, dtype=np.int32)
    x, y, pw, ph = cv2.boundingRect(poly_np)
    pts, attempts = [], 0
    while len(pts) < n and attempts < n * 40:
        attempts += 1
        rx = random.randint(x, x + max(pw, 1))
        ry = random.randint(y, y + max(ph, 1))
        if cv2.pointPolygonTest(poly_np, (rx, ry), False) >= 0:
            pts.append((rx, ry))
    return pts


def apply_bloom(frame, glow_layer, intensity=1.3, blur_ksize=25):
    """Cheap bloom: threshold bright pixels, blur them, additive-blend back."""
    gray = cv2.cvtColor(glow_layer, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    bright = cv2.bitwise_and(glow_layer, glow_layer, mask=mask)
    blurred = cv2.GaussianBlur(bright, (blur_ksize, blur_ksize), 0)
    return cv2.addWeighted(frame, 1.0, blurred, intensity, 0)


# ---------------- Main loop ----------------

def main():
    # CAP_DSHOW avoids the multi-second open-camera lag on Windows that you
    # already hit in the earlier CV challenge setup.
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Could not open webcam. Check CAM_INDEX or camera permissions.")
        return

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    state = STATE_IDLE
    points = []
    closed_polygon = None
    ema = EMA(SMOOTHING_ALPHA)
    bloom_frame_count = 0
    flower_plan = []

    palette = [(180, 105, 255), (147, 20, 255), (203, 192, 255), (255, 0, 255), (238, 130, 238)]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            lm_list = result.multi_hand_landmarks[0].landmark
            f = fingers_extended(lm_list, w, h)
            tip = landmark_px(lm_list[8], w, h)

            if state == STATE_IDLE:
                if is_index_only(f):
                    state = STATE_DRAWING
                    ema = EMA(SMOOTHING_ALPHA)
                    smoothed = ema.update(tip)
                    points = [tuple(smoothed.astype(int))]

            elif state == STATE_DRAWING:
                if is_index_only(f):
                    smoothed = ema.update(tip)
                    pt = tuple(smoothed.astype(int))
                    if dist(np.array(pt), np.array(points[-1])) > 3:
                        points.append(pt)

                    if len(points) > MIN_POINTS_TO_ALLOW_CLOSE:
                        if dist(np.array(pt), np.array(points[0])) < CLOSE_DIST_THRESHOLD:
                            area = cv2.contourArea(np.array(points, dtype=np.int32))
                            if area > MIN_SHAPE_AREA:
                                closed_polygon = points[:]
                                state = STATE_CLOSED
                else:
                    # gesture released before the loop closed itself -> auto-close
                    if len(points) > 10:
                        area = cv2.contourArea(np.array(points, dtype=np.int32))
                        if area > MIN_SHAPE_AREA:
                            closed_polygon = points[:]
                            state = STATE_CLOSED
                        else:
                            state, points = STATE_IDLE, []
                    else:
                        state, points = STATE_IDLE, []

            elif state == STATE_CLOSED:
                if is_open_hand(f):
                    state = STATE_BLOOMING
                    bloom_frame_count = 0
                    seed_points = sample_points_in_polygon(closed_polygon, NUM_FLOWERS, w, h)
                    flower_plan = [
                        (sp, random.randint(10, 22), random.choice(palette))
                        for sp in seed_points
                    ]
                elif is_fist(f):
                    state, points, closed_polygon = STATE_IDLE, [], None

            elif state == STATE_BLOOMING:
                bloom_frame_count += 1
                if bloom_frame_count >= BLOOM_FRAMES:
                    state = STATE_BLOOMED

            elif state == STATE_BLOOMED:
                if is_fist(f):
                    state, points, closed_polygon, flower_plan = STATE_IDLE, [], None, []

        # ---------------- render ----------------
        if state == STATE_DRAWING and len(points) > 1:
            cv2.polylines(frame, [np.array(points, dtype=np.int32)], False,
                          DRAW_COLOR, DRAW_THICKNESS, cv2.LINE_AA)

        if state == STATE_CLOSED:
            cv2.polylines(frame, [np.array(closed_polygon, dtype=np.int32)], True,
                          DRAW_COLOR, DRAW_THICKNESS, cv2.LINE_AA)
            cv2.putText(frame, "Open hand (5 fingers) to bloom flowers", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if state in (STATE_BLOOMING, STATE_BLOOMED):
            glow_layer = np.zeros_like(frame)
            progress = min(1.0, bloom_frame_count / BLOOM_FRAMES) if state == STATE_BLOOMING else 1.0
            n_show = int(len(flower_plan) * progress)
            for center, size, color in flower_plan[:n_show]:
                draw_flower(glow_layer, center, size, color, seed=hash(center))
            frame = apply_bloom(frame, glow_layer)
            cv2.polylines(frame, [np.array(closed_polygon, dtype=np.int32)], True,
                          (255, 255, 0), 1, cv2.LINE_AA)

        cv2.putText(frame, f"State: {state}", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "c: clear   q: quit   fist: reset", (20, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Air Writing - Flower Bloom", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('c'):
            state, points, closed_polygon, flower_plan = STATE_IDLE, [], None, []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
