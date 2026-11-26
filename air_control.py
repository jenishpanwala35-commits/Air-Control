"""
AIR CONTROL - control your desktop and write in the air with your hand.

Install (Python 3.9 - 3.12):
    pip install opencv-python mediapipe pyautogui numpy
Optional (handwriting -> text):
    pip install pytesseract   (and install the Tesseract OCR program)

Run:
    python air_control.py

------------------------------ GESTURES ------------------------------
Hold the hand upright, palm facing the camera.

MOUSE MODE (default)
  Index finger up only ............ move the cursor
  Quick pinch (thumb + index) ..... left click
  Two quick pinches ............... double click  (opens apps / folders)
  Pinch and hold (~0.4 s) ......... drag  (release to drop)
  Index + middle fingers up ....... scroll (move hand up / down)
  Fist ............................ pause (cursor stays still)

WRITE MODE
  Index finger up only ............ draw
  Index + middle up ............... lift the pen (move without drawing)
  Index + middle + ring up ........ eraser
  Fist held for 1.5 s ............. clear the canvas

BOTH MODES
  Open palm (4 fingers) held 1.5 s  switch between MOUSE <-> WRITE mode

KEYBOARD (click the camera window first)
  q quit | m switch mode | c clear | s save drawing as PNG
  1-4 pen colour | + / - pen size | o OCR (needs pytesseract)

SAFETY: move the real mouse into any screen corner to stop (PyAutoGUI failsafe).
"""

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pyautogui

# ----------------------------- SETTINGS -----------------------------
CAM_W, CAM_H = 640, 480        # camera resolution
FRAME_MARGIN = 100             # unused border of camera frame (lets you reach screen edges)
SMOOTHING = 4.0                # higher = smoother but slower cursor
POINTER_LANDMARK = 5           # 5 = index knuckle (very stable for clicking), 8 = fingertip
PINCH_ON = 0.30                # pinch closes below this (relative to hand size)
PINCH_OFF = 0.42               # pinch opens above this
DRAG_HOLD = 0.40               # seconds of pinch before it becomes a drag
DOUBLE_TAP_WINDOW = 0.45       # seconds between two pinches for a double click
MODE_HOLD = 1.5                # seconds to hold palm / fist for mode switch / clear
SCROLL_GAIN = 0.15             # scroll speed
PREVIEW_SMALL = (320, 240)     # preview size in mouse mode

PEN_COLORS = [(255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 0, 255)]  # BGR
WIN = "Air Control"

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_model():
    """Download the hand-tracking model once (about 8 MB)."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand model (one time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


TIPS = [8, 12, 16, 20]
PIPS = [6, 10, 14, 18]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class HoldDetector:
    """Fires once when a gesture has been held for `secs` seconds."""

    def __init__(self, secs):
        self.secs = secs
        self.start = None
        self.fired = False

    def update(self, active):
        if not active:
            self.start, self.fired = None, False
            return False
        if self.start is None:
            self.start = time.time()
        if not self.fired and time.time() - self.start >= self.secs:
            self.fired = True
            return True
        return False


class AirControl:
    def __init__(self):
        self.sw, self.sh = pyautogui.size()
        self.mode = "MOUSE"

        # mouse state
        self.cursor = np.array(pyautogui.position(), dtype=float)
        self.pinching = False
        self.pinch_t = 0.0
        self.pinch_pos = (0, 0)
        self.dragging = False
        self.pending = None            # (time, pos) of a single tap waiting for a possible 2nd tap
        self.scroll_y = None
        self.scroll_acc = 0.0

        # writing state
        self.canvas = np.zeros((CAM_H, CAM_W, 3), np.uint8)
        self.last_pt = None
        self.smooth_pt = None
        self.color_i = 0
        self.thickness = 6

        self.palm_hold = HoldDetector(MODE_HOLD)
        self.fist_hold = HoldDetector(MODE_HOLD)
        self.status = ""
        self.ocr_text = ""

    # ------------------------- helpers -------------------------
    def move_cursor(self, pts):
        px, py = pts[POINTER_LANDMARK]
        tx = np.interp(px, (FRAME_MARGIN, CAM_W - FRAME_MARGIN), (0, self.sw))
        ty = np.interp(py, (FRAME_MARGIN, CAM_H - FRAME_MARGIN), (0, self.sh))
        self.cursor += (np.array([tx, ty]) - self.cursor) / SMOOTHING
        x = int(np.clip(self.cursor[0], 3, self.sw - 4))   # stay off corners (failsafe)
        y = int(np.clip(self.cursor[1], 3, self.sh - 4))
        pyautogui.moveTo(x, y)

    def release_all(self):
        if self.dragging:
            pyautogui.mouseUp()
        self.dragging = False
        self.pinching = False
        self.scroll_y = None

    def tick(self):
        """Run every frame: fires a single click if no second tap arrived in time."""
        if self.pending and time.time() - self.pending[0] > DOUBLE_TAP_WINDOW:
            pyautogui.click(*self.pending[1])
            self.pending = None

    # ------------------------- mouse mode -------------------------
    def mouse_step(self, pts, fingers, pinch):
        idx, mid, ring, pinky = fingers
        now = time.time()
        two_up = idx and mid and not ring and not pinky
        fist = not any(fingers)

        if pinch:
            self.status = "PINCH"
            if not self.pinching:
                self.pinching = True
                self.pinch_t = now
                self.pinch_pos = (int(self.cursor[0]), int(self.cursor[1]))
            elif not self.dragging and now - self.pinch_t > DRAG_HOLD:
                pyautogui.mouseDown(*self.pinch_pos)
                self.dragging = True
            if self.dragging:
                self.status = "DRAGGING"
                self.move_cursor(pts)
            self.scroll_y = None
            return

        # pinch just ended
        if self.pinching:
            self.pinching = False
            if self.dragging:
                pyautogui.mouseUp()
                self.dragging = False
            else:
                if self.pending and now - self.pending[0] <= DOUBLE_TAP_WINDOW:
                    pyautogui.doubleClick(*self.pending[1])
                    self.pending = None
                    self.status = "DOUBLE CLICK"
                else:
                    self.pending = (now, self.pinch_pos)
                    self.status = "CLICK"

        if two_up:
            self.status = "SCROLL"
            y = pts[8][1]
            if self.scroll_y is not None:
                self.scroll_acc += (self.scroll_y - y) * SCROLL_GAIN
                n = int(self.scroll_acc)
                if n:
                    pyautogui.scroll(n)
                    self.scroll_acc -= n
            self.scroll_y = y
        else:
            self.scroll_y = None
            if idx and not mid and not ring and not pinky:
                self.status = "MOVE"
                self.move_cursor(pts)
            elif fist:
                self.status = "PAUSED"

    # ------------------------- write mode -------------------------
    def write_step(self, pts, fingers, pinch):
        idx, mid, ring, pinky = fingers
        raw = pts[8]
        if self.smooth_pt is None:
            self.smooth_pt = np.array(raw, dtype=float)
        self.smooth_pt += (np.array(raw) - self.smooth_pt) / 2.0
        pos = (int(self.smooth_pt[0]), int(self.smooth_pt[1]))

        if idx and not mid and not ring and not pinky and not pinch:
            self.status = "DRAWING"
            if self.last_pt is not None:
                cv2.line(self.canvas, self.last_pt, pos, PEN_COLORS[self.color_i], self.thickness)
            self.last_pt = pos
        elif idx and mid and ring and not pinky:
            self.status = "ERASER"
            cv2.circle(self.canvas, pos, 30, (0, 0, 0), -1)
            self.last_pt = None
        else:
            self.status = "PEN UP" if idx and mid else "IDLE"
            self.last_pt = None

    def ocr(self):
        try:
            import pytesseract
            gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, bw = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY_INV)
            bw = cv2.dilate(255 - bw, np.ones((3, 3), np.uint8))
            bw = 255 - bw
            self.ocr_text = pytesseract.image_to_string(bw, config="--psm 7").strip()
        except Exception as e:  # noqa
            self.ocr_text = f"OCR unavailable: {e.__class__.__name__}"

    # ------------------------- main loop -------------------------
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        if not cap.isOpened():
            print("Could not open the webcam.")
            return

        ensure_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        t0 = time.time()

        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass
        self.place_window()
        pinch_state = False

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (CAM_W, CAM_H))
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_image, int((time.time() - t0) * 1000))
            self.tick()

            if res.hand_landmarks:
                hl = res.hand_landmarks[0]
                pts = [(l.x * CAM_W, l.y * CAM_H) for l in hl]
                fingers = [pts[t][1] < pts[p][1] for t, p in zip(TIPS, PIPS)]
                hand_size = max(dist(pts[0], pts[9]), 1e-6)
                ratio = dist(pts[4], pts[8]) / hand_size
                pinch_state = ratio < (PINCH_OFF if pinch_state else PINCH_ON)

                palm = all(fingers) and not pinch_state
                fist = not any(fingers) and not pinch_state

                if self.palm_hold.update(palm):
                    self.switch_mode()
                elif self.mode == "WRITE" and self.fist_hold.update(fist):
                    self.canvas[:] = 0
                    self.status = "CLEARED"
                else:
                    if self.mode != "WRITE":
                        self.fist_hold.update(False)

                    if self.mode == "MOUSE":
                        if not palm:
                            self.mouse_step(pts, fingers, pinch_state)
                        else:
                            self.release_all()
                            self.status = "PALM (hold to switch)"
                    else:
                        self.write_step(pts, fingers, pinch_state)

                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                             (int(pts[b][0]), int(pts[b][1])), (0, 200, 0), 2)
                for x, y in pts:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.circle(frame, (int(pts[POINTER_LANDMARK][0]), int(pts[POINTER_LANDMARK][1])),
                           8, (0, 255, 255), -1)
            else:
                self.release_all()
                self.last_pt = None
                self.smooth_pt = None
                self.status = "NO HAND"

            # ---------- draw preview ----------
            view = frame.copy()
            cv2.rectangle(view, (FRAME_MARGIN, FRAME_MARGIN),
                          (CAM_W - FRAME_MARGIN, CAM_H - FRAME_MARGIN), (255, 255, 255), 1)
            if self.mode == "WRITE":
                mask = self.canvas.any(axis=2)
                view[mask] = self.canvas[mask]
            cv2.putText(view, f"{self.mode} | {self.status}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if self.mode == "WRITE" and self.ocr_text:
                cv2.putText(view, f"Text: {self.ocr_text}", (10, CAM_H - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if self.mode == "MOUSE":
                view = cv2.resize(view, PREVIEW_SMALL)
            cv2.imshow(WIN, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                self.switch_mode()
            elif key == ord("c"):
                self.canvas[:] = 0
                self.ocr_text = ""
            elif key == ord("s"):
                name = time.strftime("air_drawing_%Y%m%d_%H%M%S.png")
                white = 255 - self.canvas
                cv2.imwrite(name, white)
                print("Saved", name)
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                self.color_i = key - ord("1")
            elif key in (ord("+"), ord("=")):
                self.thickness = min(30, self.thickness + 2)
            elif key == ord("-"):
                self.thickness = max(2, self.thickness - 2)
            elif key == ord("o"):
                self.ocr()

        self.release_all()
        cap.release()
        cv2.destroyAllWindows()

    def switch_mode(self):
        self.release_all()
        self.mode = "WRITE" if self.mode == "MOUSE" else "MOUSE"
        self.last_pt = None
        self.status = f"SWITCHED TO {self.mode}"
        self.place_window()

    def place_window(self):
        try:
            if self.mode == "MOUSE":
                cv2.moveWindow(WIN, self.sw - PREVIEW_SMALL[0] - 20, self.sh - PREVIEW_SMALL[1] - 100)
            else:
                cv2.moveWindow(WIN, 100, 100)
        except cv2.error:
            pass


if __name__ == "__main__":
    AirControl().run()
