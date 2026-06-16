"""
Built-in tools: Camera, Detector, Servo, Angle measurement.
Each tool is self-contained and auto-detects hardware.
"""
import time
import numpy as np
import cv2


class CameraTool:
    """Auto-detect camera and capture frames."""

    def __init__(self, config=None):
        cfg = config or {}
        self.width = cfg.get("width", 640)
        self.height = cfg.get("height", 480)
        self.cap = None
        self._open(cfg.get("device"))

    def _open(self, device):
        if device is not None:
            self.cap = cv2.VideoCapture(device)
            if self.cap.isOpened():
                self.cap.set(3, self.width)
                self.cap.set(4, self.height)
                return

        import sys
        if sys.platform == "linux":
            backends = [(cv2.CAP_V4L2, "V4L2")]
        elif sys.platform == "win32":
            backends = [(cv2.CAP_DSHOW, "DirectShow")]
        else:
            backends = [(cv2.CAP_AVFOUNDATION, "AVFoundation")]

        for bid, name in backends:
            for dev in range(4):
                try:
                    cap = cv2.VideoCapture(dev, bid)
                    if cap.isOpened():
                        self.cap = cap
                        self.cap.set(3, self.width)
                        self.cap.set(4, self.height)
                        return
                except Exception:
                    continue

        for dev in range(4):
            cap = cv2.VideoCapture(dev)
            if cap.isOpened():
                self.cap = cap
                return

    def capture(self):
        if self.cap is None:
            return self._emulator()
        ret, frame = self.cap.read()
        return frame if ret else None

    def is_open(self):
        return self.cap is not None and self.cap.isOpened()

    def _emulator(self):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.circle(img, (self.width // 2, self.height // 2), 30, (0, 0, 200), -1)
        time.sleep(0.03)
        return img

    def close(self):
        if self.cap:
            self.cap.release()


class DetectTool:
    """Color-based object detection with EMA smoothing."""

    def __init__(self, config=None):
        cfg = config or {}
        self.lower = np.array(cfg.get("lower", [0, 100, 100]), dtype=np.uint8)
        self.upper = np.array(cfg.get("upper", [10, 255, 255]), dtype=np.uint8)
        self.min_area = cfg.get("min_area", 200)
        self.alpha = cfg.get("ema_alpha", 0.5)
        self._ema = None

    def find(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._ema = None
            return None

        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < self.min_area:
            self._ema = None
            return None

        M = cv2.moments(c)
        if M["m00"] == 0:
            return None
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        if self._ema is None:
            self._ema = (cx, cy)
        else:
            self._ema = (int(self.alpha * cx + (1 - self.alpha) * self._ema[0]),
                         int(self.alpha * cy + (1 - self.alpha) * self._ema[1]))

        return (self._ema[0], self._ema[1], int(area))


class ServoTool:
    """Servo control with auto-detect (UART/PWM/Emulator)."""

    def __init__(self, config=None):
        cfg = config or {}
        self.pan_angle = 0
        self.tilt_angle = 0
        self.pan_min = cfg.get("pan_min", -90)
        self.pan_max = cfg.get("pan_max", 90)
        self.tilt_min = cfg.get("tilt_min", -60)
        self.tilt_max = cfg.get("tilt_max", 60)
        self._servo = None
        self._detect_servo(cfg)

    def _detect_servo(self, cfg):
        import glob
        ports = glob.glob('/dev/ttyUSB*')
        if ports:
            try:
                import serial
                self._servo = serial.Serial(ports[0], 115200, timeout=0.1)
                self._type = "uart"
                return
            except Exception:
                pass

        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(18, GPIO.OUT)
            self._pwm = GPIO.PWM(18, 50)
            self._pwm.start(0)
            self._gpio = GPIO
            self._type = "pwm"
            return
        except (ImportError, RuntimeError):
            pass

        self._type = "emulator"

    def move(self, pan=None, tilt=None):
        if pan is not None:
            self.pan_angle = max(self.pan_min, min(self.pan_max, pan))
        if tilt is not None:
            self.tilt_angle = max(self.tilt_min, min(self.tilt_max, tilt))

    def nudge(self, dpan=0, dtilt=0):
        self.move(self.pan_angle + dpan, self.tilt_angle + dtilt)

    def query(self):
        return (self.pan_angle, self.tilt_angle)

    def center(self):
        self.move(0, 0)

    def close(self):
        if self._type == "uart" and self._servo:
            self._servo.close()


class AngleTool:
    """PCA-based angle measurement for V-shaped objects (surgical clips)."""

    def __init__(self, config=None):
        cfg = config or {}
        self.alpha = cfg.get("ema_alpha", 0.4)
        self._prev = None

    def measure(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 500:
            return None

        pts = c.reshape(-1, 2).astype(np.float32)
        if len(pts) < 6:
            return None

        mean, eigenvectors = cv2.PCACompute(pts, mean=None, maxComponents=2)
        proj = pts @ eigenvectors[:, 0]
        s1, s2 = pts[proj < 0], pts[proj >= 0]

        if len(s1) < 3 or len(s2) < 3:
            return None

        [vx1, vy1, _, _] = cv2.fitLine(s1, cv2.DIST_L2, 0, 0.01, 0.01)
        [vx2, vy2, _, _] = cv2.fitLine(s2, cv2.DIST_L2, 0, 0.01, 0.01)
        a1 = np.degrees(np.arctan2(vy1.item(), vx1.item()))
        a2 = np.degrees(np.arctan2(vy2.item(), vx2.item()))

        ca = abs(a1 - a2)
        if ca > 180:
            ca = 360 - ca
        if ca > 90:
            ca = 180 - ca

        if self._prev is None:
            self._prev = ca
        else:
            self._prev = self.alpha * ca + (1 - self.alpha) * self._prev

        return self._prev
