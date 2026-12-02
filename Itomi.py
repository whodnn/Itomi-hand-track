import ctypes
import math
import os
import threading
import time
import tkinter as tk
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import pyautogui

# Standard 21-landmark MediaPipe Hands bone topology:
# 0: wrist
# 1-4: thumb (CMC, MCP, IP, TIP)
# 5-8: index (MCP, PIP, DIP, TIP)
# 9-12: middle (MCP, PIP, DIP, TIP)
# 13-16: ring (MCP, PIP, DIP, TIP)
# 17-20: pinky (MCP, PIP, DIP, TIP)
HAND_BONE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

FINGER_TIP_INDICES = {4, 8, 12, 16, 20}


class OneEuroFilter:
    """Adaptive low-pass: heavy smoothing when the hand is still, lighter when it moves.

    Operates in normalized camera space so the feel does not depend on screen size.
    A single-frame landmark spike is ignored unless it persists, so one bad
    detection cannot throw the cursor across the canvas.
    """

    def __init__(
        self,
        min_cutoff: float,
        beta: float,
        d_cutoff: float = 1.0,
        spike: float = 0.22,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.spike = spike
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev: float | None = None
        self._spikes = 0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def snap(self, x: float, t: float) -> float:
        self.x_prev = x
        self.dx_prev = 0.0
        self.t_prev = t
        self._spikes = 0
        return x

    def filter(self, x: float, t: float) -> float:
        if self.x_prev is None or self.t_prev is None:
            return self.snap(x, t)

        dt = t - self.t_prev
        if dt <= 0.0:
            return self.x_prev

        if abs(x - self.x_prev) > self.spike and dt < 0.12:
            self._spikes += 1
            if self._spikes < 3:
                self.t_prev = t
                return self.x_prev
        self._spikes = 0

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class CursorCircleOverlay:
    def __init__(self, root: tk.Tk, radius: int = 14, color: str = "#7c3aed") -> None:
        self.root = root
        self.radius = radius
        self.color = color
        self.size = radius * 2 + 4
        self._last_lift = 0.0

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", "white")
        self.win.configure(bg="white")

        self.canvas = tk.Canvas(
            self.win,
            width=self.size,
            height=self.size,
            bg="white",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.circle = self.canvas.create_oval(
            2, 2, self.size - 2, self.size - 2, outline=color, width=2
        )
        self._make_click_through()
        self.win.withdraw()

    def _make_click_through(self) -> None:
        self.win.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(self.win.winfo_id())
        style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
        ctypes.windll.user32.SetWindowLongW(
            hwnd, -20, style | 0x00080000 | 0x00000020
        )

    def move_to(self, x: int, y: int) -> None:
        pos_x = x - self.size // 2
        pos_y = y - self.size // 2
        self.win.geometry(f"{self.size}x{self.size}+{pos_x}+{pos_y}")
        if not self.win.winfo_viewable():
            self.win.deiconify()
            self.win.lift()
            self._last_lift = time.monotonic()
        elif time.monotonic() - self._last_lift > 1.0:
            # Periodic re-lift so the ring stays above other windows,
            # without paying the WM round-trip every frame.
            self.win.lift()
            self._last_lift = time.monotonic()

    def hide(self) -> None:
        if self.win.winfo_viewable():
            self.win.withdraw()

    def set_color(self, color: str) -> None:
        self.color = color
        self.canvas.itemconfig(self.circle, outline=color)

    def destroy(self) -> None:
        if self.win.winfo_exists():
            self.win.destroy()


class HandTrackerApp:
    # Pinch latches on below PINCH_ON and stays latched until PINCH_OFF,
    # so a ratio flickering around one threshold cannot strobe the button.
    PINCH_ON = 0.30
    PINCH_OFF = 0.48
    # How far a pinch may travel before it becomes a stroke instead of a click.
    DRAG_SLOP_PX = 8.0
    VISUAL_WINDOW_NAME = "Hand Bone Visualizer"

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Finger Tracker - Status")
        self.root.geometry("240x105")
        self.root.resizable(True, True)

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0
        pyautogui.MINIMUM_DURATION = 0
        pyautogui.MINIMUM_SLEEP = 0
        self.screen_w, self.screen_h = pyautogui.size()

        self.themes = {
            "dark": {
                "bg": "#0b0712",
                "panel": "#1a0f2e",
                "accent": "#7c3aed",
                "accent_hover": "#6d28d9",
                "fg": "#ffffff",
                "muted": "#d8b4fe",
                "border": "#4c1d95",
            },
            "white": {
                "bg": "#ffffff",
                "panel": "#fff0f6",
                "accent": "#ec4899",
                "accent_hover": "#db2777",
                "fg": "#000000",
                "muted": "#831843",
                "border": "#f9a8d4",
            },
        }
        self.current_theme = "dark"

        self.running = True
        self.visual_enabled = False
        self.edge_band_enabled = False
        self._visual_window_open = False
        self.hand_detected = False
        self.paused = False
        self.action_text = "Action: Idle"
        self.finger_coords = "X: -- | Y: --"
        self.camera_status = "Cam: Init..."

        # Quicker than before. Stillness is handled by a slack band in
        # _move_pointer, so the filter no longer has to be sluggish to look stable.
        self.fx_tip = OneEuroFilter(min_cutoff=1.8, beta=2.4, d_cutoff=1.0, spike=0.25)
        self.fy_tip = OneEuroFilter(min_cutoff=1.8, beta=2.4, d_cutoff=1.0, spike=0.25)
        self.fx_anchor = OneEuroFilter(min_cutoff=1.3, beta=1.7, d_cutoff=1.0, spike=0.2)
        self.fy_anchor = OneEuroFilter(min_cutoff=1.3, beta=1.7, d_cutoff=1.0, spike=0.2)

        self.smooth_x: float | None = None
        self.smooth_y: float | None = None
        self._snap_pointer = False
        self._last_hand_time = 0.0
        self._open_since = 0.0
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._visual_lock = threading.Lock()
        self._latest_visual_frame = None
        self.cap = None

        self.pinch_active = False
        self._pinch_since = 0.0
        self._pinch_ratio_s: float | None = None
        self._pinch_off_x = 0.0
        self._pinch_off_y = 0.0
        self._pinch_origin_x = 0.0
        self._pinch_origin_y = 0.0
        self._pinch_moved = False
        self.mouse_down_held = False

        self.right_click_active = False
        self.last_right_click = 0.0
        self._two_finger = False
        self._two_finger_since = 0.0
        self._two_finger_x = 0.0
        self._two_finger_y = 0.0
        self._two_finger_scrolling = False
        self._scroll_residue = 0.0

        self._build_ui()
        self.overlay = CursorCircleOverlay(
            self.root, radius=14, color=self.themes[self.current_theme]["accent"]
        )
        self._apply_theme()

        model_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
        )
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.60,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.50,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self.worker_thread = threading.Thread(
            target=self._tracking_loop, daemon=True
        )
        self.capture_thread.start()
        self.worker_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_ui_state()

    def _build_ui(self) -> None:
        self.main_frame = tk.Frame(self.root, padx=6, pady=4)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.top_bar = tk.Frame(self.main_frame)
        self.top_bar.pack(fill=tk.X, pady=(0, 2))

        self.title_label = tk.Label(
            self.top_bar, text="TRACKER", font=("Segoe UI", 8, "bold")
        )
        self.title_label.pack(side=tk.LEFT)

        self.theme_btn = tk.Button(
            self.top_bar,
            text="White",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            padx=4,
            pady=1,
            cursor="hand2",
            command=self._toggle_theme,
        )
        self.theme_btn.pack(side=tk.RIGHT)

        self.visual_btn = tk.Button(
            self.top_bar,
            text="Visual",
            font=("Segoe UI", 7, "bold"),
            relief=tk.FLAT,
            padx=4,
            pady=1,
            cursor="hand2",
            command=self._toggle_visual,
        )
        self.visual_btn.pack(side=tk.RIGHT, padx=(0, 4))

        self.card_frame = tk.Frame(
            self.main_frame, padx=6, pady=3, highlightthickness=1
        )
        self.card_frame.pack(fill=tk.BOTH, expand=True)

        self.status_badge = tk.Label(
            self.card_frame, text="ACTIVE & RUNNING", font=("Segoe UI", 8, "bold")
        )
        self.status_badge.pack(anchor=tk.W)

        self.camera_label = tk.Label(
            self.card_frame, text=self.camera_status, font=("Segoe UI", 7)
        )
        self.camera_label.pack(anchor=tk.W)

        self.hand_label = tk.Label(
            self.card_frame, text="Action: Idle", font=("Segoe UI", 7, "bold")
        )
        self.hand_label.pack(anchor=tk.W)

        self.coord_label = tk.Label(
            self.card_frame, text=self.finger_coords, font=("Consolas", 7)
        )
        self.coord_label.pack(anchor=tk.W)

    def _apply_theme(self) -> None:
        t = self.themes[self.current_theme]
        self.root.configure(bg=t["bg"])
        self.main_frame.configure(bg=t["bg"])
        self.top_bar.configure(bg=t["bg"])

        self.title_label.configure(bg=t["bg"], fg=t["fg"])
        self.card_frame.configure(
            bg=t["panel"],
            highlightbackground=t["border"],
            highlightcolor=t["border"],
        )

        self.status_badge.configure(bg=t["panel"], fg=t["fg"])
        self.camera_label.configure(bg=t["panel"], fg=t["muted"])
        self.hand_label.configure(bg=t["panel"], fg=t["fg"])
        self.coord_label.configure(bg=t["panel"], fg=t["fg"])

        self.theme_btn.configure(
            bg=t["accent"],
            fg=t["fg"],
            activebackground=t["accent_hover"],
            activeforeground=t["fg"],
            text="White" if self.current_theme == "dark" else "Dark",
        )

        visual_bg = t["accent_hover"] if self.visual_enabled else t["panel"]
        self.visual_btn.configure(
            bg=visual_bg,
            fg=t["fg"],
            activebackground=t["accent_hover"],
            activeforeground=t["fg"],
            highlightbackground=t["border"],
            highlightthickness=1,
            text="Visual: ON" if self.visual_enabled else "Visual",
        )

        if hasattr(self, "overlay"):
            self.overlay.set_color(t["accent"])

    def _toggle_theme(self) -> None:
        self.current_theme = "white" if self.current_theme == "dark" else "dark"
        self._apply_theme()

    def _toggle_visual(self) -> None:
        self.visual_enabled = not self.visual_enabled
        if not self.visual_enabled:
            with self._visual_lock:
                self._latest_visual_frame = None
            if self._visual_window_open:
                cv2.destroyWindow(self.VISUAL_WINDOW_NAME)
                self._visual_window_open = False
        self._apply_theme()

    @staticmethod
    def _dist(p1, p2) -> float:
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def _finger_out(self, lm, tip_idx: int, pip_idx: int, margin: float) -> bool:
        # Distance from the wrist, so a tilted hand still counts as pointing.
        # Image-Y alone fails as soon as the finger isn't straight up.
        return self._dist(lm[0], lm[tip_idx]) > self._dist(lm[0], lm[pip_idx]) + margin

    def _draw_hand_skeleton(self, canvas_bgr, lm) -> None:
        """Draw the 21-point MediaPipe hand bone structure onto a BGR frame."""
        h, w = canvas_bgr.shape[:2]
        pts: list[tuple[int, int]] = []
        for p in lm:
            px = min(max(int(round(p.x * w)), 0), w - 1)
            py = min(max(int(round(p.y * h)), 0), h - 1)
            pts.append((px, py))

        # Bone segments (dark outline + crisp light core for readability)
        for start_idx, end_idx in HAND_BONE_CONNECTIONS:
            p1 = pts[start_idx]
            p2 = pts[end_idx]
            cv2.line(canvas_bgr, p1, p2, (20, 10, 35), 4, cv2.LINE_AA)
            cv2.line(canvas_bgr, p1, p2, (245, 230, 255), 2, cv2.LINE_AA)

        # Thumb-to-index pinch link indicator
        cv2.line(canvas_bgr, pts[4], pts[8], (120, 255, 220), 1, cv2.LINE_AA)

        # Joint nodes
        for idx, (px, py) in enumerate(pts):
            if idx == 0:
                cv2.circle(canvas_bgr, (px, py), 6, (255, 180, 90), -1, cv2.LINE_AA)
                cv2.circle(canvas_bgr, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
            elif idx in FINGER_TIP_INDICES:
                cv2.circle(canvas_bgr, (px, py), 5, (124, 58, 237), -1, cv2.LINE_AA)
                cv2.circle(canvas_bgr, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas_bgr, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas_bgr, (px, py), 3, (76, 29, 149), 1, cv2.LINE_AA)

    def _render_visual_frame(self, mirrored_bgr, lm) -> None:
        vis = mirrored_bgr.copy()
        h, w = vis.shape[:2]

        if self.edge_band_enabled:
            band_top = int(h * 0.34)
            band_bot = int(h * 0.56)
            band_left = int(w * 0.16)
            band_right = int(w * 0.84)
            roi = vis[band_top:band_bot, band_left:band_right]
            if roi.size > 0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 70, 160)
                edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
                vis[band_top:band_bot, band_left:band_right] = edge_bgr
                cv2.rectangle(
                    vis,
                    (band_left, band_top),
                    (band_right, band_bot),
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        if lm is not None:
            self._draw_hand_skeleton(vis, lm)

        # HUD strip at top-left
        cv2.rectangle(vis, (8, 8), (w - 8, 56), (15, 10, 26), -1)
        status_line = f"{self.action_text} | {self.finger_coords}"
        cv2.putText(
            vis,
            status_line,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        edge_state = "ON" if self.edge_band_enabled else "OFF"
        cv2.putText(
            vis,
            f"[E] Edge Band: {edge_state}   [Q] Close Visual",
            (16, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (216, 180, 254),
            1,
            cv2.LINE_AA,
        )

        with self._visual_lock:
            self._latest_visual_frame = vis

    def _map_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        min_x, max_x = 0.10, 0.90
        min_y, max_y = 0.10, 0.90

        clamped_x = min(max(norm_x, min_x), max_x)
        clamped_y = min(max(norm_y, min_y), max_y)

        rel_x = (clamped_x - min_x) / (max_x - min_x)
        rel_y = (clamped_y - min_y) / (max_y - min_y)

        return rel_x * self.screen_w, rel_y * self.screen_h

    def _release_mouse_hold(self) -> None:
        if self.mouse_down_held:
            self.mouse_down_held = False
            try:
                pyautogui.mouseUp(button="left", _pause=False)
            except pyautogui.FailSafeException:
                pass

    def _filtered_points(self, lm, now: float) -> tuple[float, float, float, float]:
        # Keep a steady palm/index-knuckle anchor for drag offset, but bias
        # the cursor point toward the actual fingertip for more precise aiming.
        # The filtered fingertip still suppresses the small landmark jitter.
        anchor_x = lm[5].x * 0.82 + lm[0].x * 0.18
        anchor_y = lm[5].y * 0.82 + lm[0].y * 0.18
        tip_x = lm[5].x * 0.28 + lm[8].x * 0.72
        tip_y = lm[5].y * 0.28 + lm[8].y * 0.72

        if self._snap_pointer:
            self.fx_anchor.snap(anchor_x, now)
            self.fy_anchor.snap(anchor_y, now)
            self.fx_tip.snap(tip_x, now)
            self.fy_tip.snap(tip_y, now)
            self._snap_pointer = False

        return (
            self.fx_anchor.filter(anchor_x, now),
            self.fy_anchor.filter(anchor_y, now),
            self.fx_tip.filter(tip_x, now),
            self.fy_tip.filter(tip_y, now),
        )

    def _move_pointer(self, norm_x: float, norm_y: float) -> None:
        target_x, target_y = self._map_to_screen(norm_x, norm_y)
        if self.smooth_x is None or self.smooth_y is None:
            self.smooth_x, self.smooth_y = target_x, target_y
        else:
            dx = target_x - self.smooth_x
            dy = target_y - self.smooth_y
            dist = math.hypot(dx, dy)

            # A small deadband removes sensor shimmer without making the
            # pointer feel stuck. Blend more aggressively for large movements
            # so precision and responsiveness are both preserved.
            deadband = 2.5
            if dist <= deadband:
                return
            alpha = 0.58 + min(dist / 900.0, 0.30)
            self.smooth_x += dx * alpha
            self.smooth_y += dy * alpha

        ix = int(round(self.smooth_x))
        iy = int(round(self.smooth_y))
        try:
            pyautogui.failSafeCheck()
        except pyautogui.FailSafeException:
            return
        ctypes.windll.user32.SetCursorPos(ix, iy)

    def _scroll_by_norm(self, dy_norm: float) -> None:
        # dy_norm is in camera units. Convert to a few wheel ticks per
        # centimetre of hand travel, and keep the fraction between frames.
        self._scroll_residue += -dy_norm * 90.0
        ticks = int(self._scroll_residue)
        if ticks == 0:
            return
        self._scroll_residue -= ticks
        try:
            pyautogui.scroll(ticks, _pause=False)
        except pyautogui.FailSafeException:
            pass

    def _end_pinch(self, now: float) -> None:
        if not self.pinch_active:
            return
        held = now - self._pinch_since
        if self.mouse_down_held:
            self._release_mouse_hold()
            self.action_text = "Action: Drop"
        elif held < 0.45 and not self._pinch_moved:
            try:
                pyautogui.click(button="left", _pause=False)
            except pyautogui.FailSafeException:
                pass
            self.action_text = "Action: Left Click"
        self.pinch_active = False
        self._pinch_moved = False

    def _process_gestures(self, lm, now: float) -> None:
        index_up = self._finger_out(lm, 8, 6, 0.012)
        anchor_x, anchor_y, tip_x, tip_y = self._filtered_points(lm, now)

        # 1. Stop / pause only after the open hand has actually held.
        #    A relaxed finger used to match this instantly and freeze the cursor.
        open_hand = (
            self._finger_out(lm, 8, 6, 0.04)
            and self._finger_out(lm, 12, 10, 0.04)
            and self._finger_out(lm, 16, 14, 0.04)
            and self._finger_out(lm, 20, 18, 0.04)
        )
        if open_hand:
            if self._open_since == 0.0:
                self._open_since = now
        else:
            self._open_since = 0.0

        if open_hand and now - self._open_since >= 0.18:
            self._release_mouse_hold()
            self.pinch_active = False
            self._pinch_moved = False
            self.right_click_active = False
            self._two_finger = False
            self.paused = True
            self._snap_pointer = True
            self.action_text = "Action: Stopped"
            return

        was_paused = self.paused
        self.paused = False
        if was_paused:
            self._snap_pointer = True
            anchor_x, anchor_y, tip_x, tip_y = self._filtered_points(lm, now)

        palm_scale = max(self._dist(lm[0], lm[9]), 1e-4)
        pinch_ratio = self._dist(lm[4], lm[8]) / palm_scale
        if self._pinch_ratio_s is None:
            self._pinch_ratio_s = pinch_ratio
        else:
            self._pinch_ratio_s += (pinch_ratio - self._pinch_ratio_s) * 0.45

        pinched = (
            self._pinch_ratio_s < self.PINCH_OFF
            if self.pinch_active
            else self._pinch_ratio_s < self.PINCH_ON
        )

        # 2. Pinch thumb + index: a tap clicks, a move draws.
        #    The cursor keeps the fingertip's offset from the knuckle, so
        #    pinching does not teleport the pointer to the pinch midpoint.
        if pinched:
            self._two_finger = False
            self.right_click_active = False
            if not self.pinch_active:
                self.pinch_active = True
                self._pinch_since = now
                self._pinch_off_x = tip_x - anchor_x
                self._pinch_off_y = tip_y - anchor_y
                self._pinch_moved = False
                drawn_x, drawn_y = tip_x, tip_y
                self._move_pointer(drawn_x, drawn_y)
                self._pinch_origin_x = self.smooth_x or 0.0
                self._pinch_origin_y = self.smooth_y or 0.0
            else:
                drawn_x = anchor_x + self._pinch_off_x
                drawn_y = anchor_y + self._pinch_off_y
                self._move_pointer(drawn_x, drawn_y)
            # Keep the aim filter on the stroke. The raw fingertip collapses
            # into the thumb while pinched, and following that draws a spike.
            self.fx_tip.snap(drawn_x, now)
            self.fy_tip.snap(drawn_y, now)

            if self.smooth_x is not None and self.smooth_y is not None:
                travel = math.hypot(
                    self.smooth_x - self._pinch_origin_x,
                    self.smooth_y - self._pinch_origin_y,
                )
                if travel >= self.DRAG_SLOP_PX:
                    self._pinch_moved = True

            if self._pinch_moved and not self.mouse_down_held:
                self.mouse_down_held = True
                try:
                    pyautogui.mouseDown(button="left", _pause=False)
                except pyautogui.FailSafeException:
                    pass

            self.action_text = "Action: Dragging" if self._pinch_moved else "Action: Pinching"
            return

        if self.pinch_active:
            # Stay on the end of the stroke. The fingertip is still against
            # the thumb for a frame or two, and chasing it hops the cursor.
            drawn_x = anchor_x + self._pinch_off_x
            drawn_y = anchor_y + self._pinch_off_y
            self._end_pinch(now)
            self.fx_tip.snap(drawn_x, now)
            self.fy_tip.snap(drawn_y, now)
            return

        # 3. Index + middle, clearly: hold still to right-click, slide vertically to scroll.
        #    A slightly lifted middle finger must not steal the pointer.
        two_finger = (
            self._finger_out(lm, 8, 6, 0.03)
            and self._finger_out(lm, 12, 10, 0.03)
            and not self._finger_out(lm, 16, 14, 0.02)
            and not self._finger_out(lm, 20, 18, 0.02)
        )
        if two_finger:
            if not self._two_finger:
                self._two_finger = True
                self._two_finger_since = now
                self._two_finger_x = tip_x
                self._two_finger_y = tip_y
                self._scroll_prev_y = tip_y
                self._two_finger_scrolling = False
                self._scroll_residue = 0.0

            dx = tip_x - self._two_finger_x
            dy = tip_y - self._two_finger_y
            if abs(dy) > 0.03 and abs(dy) > abs(dx) * 1.35:
                self._two_finger_scrolling = True

            if self._two_finger_scrolling:
                self._scroll_by_norm(tip_y - self._scroll_prev_y)
                self._scroll_prev_y = tip_y
                self.action_text = "Action: Scrolling"
                return

            self._scroll_prev_y = tip_y
            travel = math.hypot(dx, dy)
            if (
                not self.right_click_active
                and travel < 0.025
                and (now - self._two_finger_since) > 0.40
                and (now - self.last_right_click) > 0.45
            ):
                self.right_click_active = True
                self.last_right_click = now
                try:
                    pyautogui.click(button="right", _pause=False)
                except pyautogui.FailSafeException:
                    pass
            self._move_pointer(tip_x, tip_y)
            self.action_text = "Action: Right Click" if self.right_click_active else "Action: Moving"
            return

        self._two_finger = False
        self.right_click_active = False

        # 4. Move cursor: index finger raised.
        if index_up:
            self._move_pointer(tip_x, tip_y)
            self.action_text = "Action: Moving"
        else:
            self.action_text = "Action: Idle"

    def _lost_hand(self) -> None:
        self._release_mouse_hold()
        self.hand_detected = False
        self.pinch_active = False
        self._pinch_moved = False
        self._pinch_ratio_s = None
        self.right_click_active = False
        self._two_finger = False
        self.smooth_x = None
        self.smooth_y = None
        self._snap_pointer = True
        self.finger_coords = "X:-- Y:--"
        self.action_text = "Action: No hand"

    def _capture_loop(self) -> None:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(0)
        self.cap = cap
        if not cap.isOpened():
            cap.release()
            self.cap = None
            self.camera_status = "Cam: No camera"
            return

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera_status = "Cam: Active BG"

        try:
            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    self.camera_status = "Cam: Read err"
                    time.sleep(0.03)
                    continue
                # Publish a copy. The next read() reuses OpenCV's buffer,
                # and the detector only keeps the newest frame.
                with self._frame_lock:
                    self._latest_frame = frame.copy()
        finally:
            cap.release()
            if self.cap is cap:
                self.cap = None

    def _take_frame(self):
        with self._frame_lock:
            frame = self._latest_frame
            self._latest_frame = None
            return frame

    def _tracking_loop(self) -> None:
        last_timestamp_ms = 0

        while self.running:
            frame = self._take_frame()
            if frame is None:
                time.sleep(0.004)
                continue

            mirrored = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            try:
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            except Exception:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            lm = result.hand_landmarks[0] if result.hand_landmarks else None

            if lm is not None:
                self.hand_detected = True
                self._last_hand_time = now
                self.finger_coords = f"X:{lm[8].x:.2f} Y:{lm[8].y:.2f}"
                self._process_gestures(lm, now)
            elif now - self._last_hand_time < 0.14 and self._last_hand_time > 0.0:
                # A one- or two-frame dropout used to reset the filter and
                # fling the cursor on the next detection.
                pass
            else:
                self._lost_hand()

            if self.visual_enabled:
                self._render_visual_frame(mirrored, lm)

    def _pump_visual_window(self) -> None:
        if not self.visual_enabled:
            if self._visual_window_open:
                cv2.destroyWindow(self.VISUAL_WINDOW_NAME)
                self._visual_window_open = False
            return

        frame_to_show = None
        with self._visual_lock:
            if self._latest_visual_frame is not None:
                frame_to_show = self._latest_visual_frame
                self._latest_visual_frame = None

        if frame_to_show is not None:
            cv2.imshow(self.VISUAL_WINDOW_NAME, frame_to_show)
            self._visual_window_open = True

        if not self._visual_window_open:
            return

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            self.visual_enabled = False
            cv2.destroyWindow(self.VISUAL_WINDOW_NAME)
            self._visual_window_open = False
            self._apply_theme()
            return
        if key in (ord("e"), ord("E")):
            self.edge_band_enabled = not self.edge_band_enabled

        # Detect if the user clicked the window's close [X] button
        try:
            visible = cv2.getWindowProperty(
                self.VISUAL_WINDOW_NAME, cv2.WND_PROP_VISIBLE
            )
            if visible < 1:
                self.visual_enabled = False
                self._visual_window_open = False
                self._apply_theme()
        except cv2.error:
            self.visual_enabled = False
            self._visual_window_open = False
            self._apply_theme()

    def _refresh_ui_state(self) -> None:
        if not self.running:
            return

        self.camera_label.configure(text=self.camera_status)
        self.hand_label.configure(text=self.action_text)
        self.coord_label.configure(text=self.finger_coords)
        self._pump_visual_window()

        if self.hand_detected and not self.paused:
            try:
                mx, my = pyautogui.position()
                self.overlay.move_to(mx, my)
            except pyautogui.FailSafeException:
                self.overlay.hide()
        else:
            self.overlay.hide()

        self.root.after(16, self._refresh_ui_state)

    def _on_close(self) -> None:
        self.running = False
        self._release_mouse_hold()
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        if self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.landmarker.close()
        self.overlay.destroy()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = HandTrackerApp(root)
    root.mainloop()