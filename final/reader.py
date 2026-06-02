"""
reader.py — BCI Reader Controller (main application, real-time streaming)
====================================================================
Final-project Task 2 deliverable.

Real hardware (BrainLink device connected, Windows/macOS):
    python reader.py --pptx demo_slides.pptx --port COM3
    python reader.py --pptx demo_slides.pptx --port /dev/cu.BrainLink_Pro

No device (replay the dataset as a fake live stream, any OS):
    python reader.py --pptx demo_slides.pptx --simulate ./bci_dataset_114-2_any

The system:
  1. Renders the pptx into per-slide images and displays them.
  2. Connects to the BrainLink via BrainLinkParser and receives the raw
     512 Hz sample stream (brainlink_stream.py). A rolling 4 s window is
     classified every ~2 s.
  3. For each classified window: MLP classifier -> action.
        Blink  -> next page
        Relax  -> summon a jumpscare ghost (懲罰放空分心)
        Focus  -> detected & displayed, but bound to no action
     While the ghost is on screen:
        Blink  -> dismiss the ghost (用力眨眼趕走鬼)
  4. Previous page is keyboard / button only (← key).
  5. Shows an event log + state panel on the right.

Demo mode (manual buttons, no stream needed):
    python reader.py --pptx demo_slides.pptx --demo
    -> tap the [Demo: Blink / Relax / Focus] buttons to fake predictions.
"""
import argparse
import math
import os
import queue
import random
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import List, Optional

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classifier import TrainedClassifier, CLASS_NAMES, CLASS_ZH
from state_machine import ReaderStateMachine, StateConfig
from slide_renderer import render_pptx_to_images
from brainlink_stream import BrainLinkStream, SimulatedStream
from state_machine import CLASS_RELAX, CLASS_FOCUS, CLASS_BLINK
from fitness import (FitnessState, draw_lifter, EXERCISES, EXERCISE_ZH,
                     EXERCISE_EN, EXERCISE_FRAMES, MAX_LEVEL)

try:
    from PIL import Image, ImageTk, ImageDraw, ImageFilter
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ---------------------------------------------------------------- #
# Theme — match the demo slides
# ---------------------------------------------------------------- #
BG_DARK = "#2C5F2D"
BG_LIGHT = "#F5F5F5"
ACCENT = "#97BC62"
TEXT_DARK = "#1A1A1A"
TEXT_MUTED = "#6B6B6B"
FONT_TITLE = ("微軟正黑體", 18, "bold")
FONT_BODY = ("微軟正黑體", 12)
FONT_LOG = ("Consolas", 10)


# ---------------------------------------------------------------- #
# Main application
# ---------------------------------------------------------------- #
class ReaderApp(tk.Tk):
    def __init__(self, pptx_path: str, model_path: str,
                 port: Optional[str] = None, simulate_root: Optional[str] = None,
                 demo_mode: bool = False, book_mode: bool = False,
                 ghost_image: Optional[str] = None,
                 window_sec: float = 4.0, step_sec: float = 2.0,
                 sim_speed: float = 8.0, fit_scale: float = 0.18):
        super().__init__()
        self.title("EEG 腦波控制簡報系統 — BCI Reader (real-time)")
        self.geometry("1400x800")
        self.configure(bg=BG_LIGHT)

        self.pptx_path = pptx_path
        self.model_path = model_path
        self.port = port
        self.simulate_root = simulate_root
        self.demo_mode = demo_mode
        self.book_mode = book_mode
        self.ghost_image_path = ghost_image
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.sim_speed = sim_speed
        self.fit_scale = max(0.10, min(0.40, fit_scale))  # figure box as fraction of width

        # State
        self.slide_images: List[ImageTk.PhotoImage] = []
        self.slide_paths: List[str] = []
        self.current_slide = 0
        self.ghost_active = False
        self._ghost_after = None        # pending tk .after id for animation
        self._ghost_photo = None        # keep reference to ghost image
        self.event_q = queue.Queue()    # (source, window_array) from stream
        self.classifier: Optional[TrainedClassifier] = None
        self.stream = None
        self.log_text = None            # created in _build_ui; _log buffers until then
        self._log_buffer = []
        self.sm = ReaderStateMachine(
            StateConfig(),
            on_action=self._on_action
        )

        # Fitness gamification (focus = workout)
        self.fit = FitnessState()
        self._fit_photo = None          # keep ref to lifter image
        self._fit_exercise_idx = 0      # which exercise is showing
        self._fit_anim_phase = 0.0      # 0..1 animation phase
        self._fit_anim_after = None
        self._summary_shown = False
        self._has_anim_assets = False
        self._fit_frame_idx = 0         # A/B frame toggle for animation
        # Time tracking for the summary
        self._time_focus = 0.0          # accumulated seconds in each state
        self._time_relax = 0.0
        self._time_blink = 0.0
        self._time_ghost = 0.0          # seconds with the ghost on screen
        self._last_window_t = None      # wall-clock of previous window
        self._session_start = time.time()
        self._timeline = []             # list of (state_char,) per window for the bar
        # Load level artwork assets/lv1..lv10.png if present (else fall back
        # to the procedural stick figure). Cached as PIL images.
        self._lvl_imgs = self._load_level_assets()

        # UI
        self._build_ui()

        # Load model
        try:
            self.classifier = TrainedClassifier(model_path)
            self._log(f"✓ 已載入模型: {model_path}", "ok")
        except Exception as e:
            self._log(f"✗ 載入模型失敗: {e}", "err")
            messagebox.showerror("模型錯誤", f"無法載入 {model_path}\n{e}")

        # Render slides
        self.after(100, self._load_slides)

        # Start the EEG stream
        self.after(300, self._start_stream)

        # Process queue
        self.after(100, self._poll_queue)

    def _start_stream(self):
        """Start the real-time EEG source: hardware, simulation, or none (demo)."""
        try:
            if self.port:
                self.stream = BrainLinkStream(
                    self.event_q, port=self.port,
                    window_sec=self.window_sec, step_sec=self.step_sec).start()
                self._log(f"🧠 連線 BrainLink 串流: {self.port} "
                          f"(window {self.window_sec}s / step {self.step_sec}s)", "info")
            elif self.simulate_root:
                self.stream = SimulatedStream(
                    self.event_q, data_root=self.simulate_root,
                    window_sec=self.window_sec, step_sec=self.step_sec,
                    speed=self.sim_speed).start()
                self._log(f"🧪 模擬串流（重放 dataset）: {self.simulate_root} "
                          f"@ {self.sim_speed}x", "info")
            else:
                self._log("（無串流來源；可用 Demo 按鈕或鍵盤操作）", "info")
        except Exception as e:
            self._log(f"✗ 串流啟動失敗: {e}", "err")
            messagebox.showwarning(
                "串流錯誤",
                f"無法啟動 EEG 串流:\n{e}\n\n"
                f"可改用 --simulate <dataset> 或 --demo 模式。")
        # kick off the workout figure animation regardless of source
        self._animate_lifter()

    # ---------------- UI ---------------- #
    def _build_ui(self):
        # Top status bar
        top = tk.Frame(self, bg=BG_DARK, height=60)
        top.pack(side="top", fill="x")
        top.pack_propagate(False)
        tk.Label(top, text="腦波控制簡報系統", bg=BG_DARK, fg="white",
                 font=FONT_TITLE).pack(side="left", padx=20, pady=10)
        self.status_label = tk.Label(top, text="準備中…", bg=BG_DARK, fg=ACCENT,
                                     font=FONT_BODY)
        self.status_label.pack(side="right", padx=20)

        # Main area: slide canvas (left) + side panel (right)
        main = tk.Frame(self, bg=BG_LIGHT)
        main.pack(side="top", fill="both", expand=True)

        # Slide display
        self.slide_frame = tk.Frame(main, bg="black")
        self.slide_frame.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        self.slide_canvas = tk.Canvas(self.slide_frame, bg="black", highlightthickness=0)
        self.slide_canvas.pack(fill="both", expand=True)
        self.slide_canvas.bind("<Configure>", lambda e: self._on_canvas_resize())

        # Side panel
        side = tk.Frame(main, bg=BG_LIGHT, width=380)
        side.pack(side="right", fill="y", padx=(0, 10), pady=10)
        side.pack_propagate(False)

        # Page indicator
        pg_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                            highlightbackground=ACCENT, highlightthickness=1)
        pg_frame.pack(fill="x", pady=(0, 10))
        tk.Label(pg_frame, text="目前頁數", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 0))
        self.page_label = tk.Label(pg_frame, text="—", bg="white", fg=BG_DARK,
                                   font=("微軟正黑體", 28, "bold"))
        self.page_label.pack(pady=(0, 8))

        # Current EEG state indicator
        state_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                               highlightbackground=ACCENT, highlightthickness=1)
        state_frame.pack(fill="x", pady=(0, 10))
        tk.Label(state_frame, text="最新偵測狀態", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 0))
        self.state_label = tk.Label(state_frame, text="等待中…", bg="white",
                                    fg=TEXT_DARK,
                                    font=("微軟正黑體", 22, "bold"))
        self.state_label.pack()
        self.conf_label = tk.Label(state_frame, text="", bg="white",
                                   fg=TEXT_MUTED, font=("微軟正黑體", 10))
        self.conf_label.pack(pady=(0, 8))

        # Ghost / mode indicator
        mode_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                              highlightbackground=ACCENT, highlightthickness=1)
        mode_frame.pack(fill="x", pady=(0, 10))
        tk.Label(mode_frame, text="👻 鬼魂狀態", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 0))
        self.ghost_label = tk.Label(mode_frame, text="平靜（放空會召喚鬼）",
                                    bg="white", fg=TEXT_DARK,
                                    font=("微軟正黑體", 13, "bold"))
        self.ghost_label.pack(pady=(0, 8))

        # Fitness panel (focus = workout)
        fit_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                             highlightbackground=ACCENT, highlightthickness=1)
        fit_frame.pack(fill="x", pady=(0, 10))
        tk.Label(fit_frame, text="💪 健身進度（專注練壯）", bg="white",
                 fg=TEXT_MUTED, font=("微軟正黑體", 10)).pack(pady=(8, 0))
        self.fit_level_label = tk.Label(fit_frame, text="Lv 1 / 10",
                                        bg="white", fg=BG_DARK,
                                        font=("微軟正黑體", 18, "bold"))
        self.fit_level_label.pack()
        self.fit_bar = ttk.Progressbar(fit_frame, length=300,
                                       mode="determinate", maximum=100)
        self.fit_bar.pack(padx=15, pady=(2, 0))
        self.fit_exp_label = tk.Label(fit_frame, text="經驗 0 / 2",
                                      bg="white", fg=TEXT_MUTED,
                                      font=("Consolas", 10))
        self.fit_exp_label.pack(pady=(0, 8))

        # Probability bars
        bar_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                             highlightbackground=ACCENT, highlightthickness=1)
        bar_frame.pack(fill="x", pady=(0, 10))
        tk.Label(bar_frame, text="分類機率", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 4))
        self.bars = {}
        for cls_idx, label in [(0, "放鬆"), (1, "專注"), (2, "眨眼")]:
            row = tk.Frame(bar_frame, bg="white")
            row.pack(fill="x", padx=15, pady=2)
            tk.Label(row, text=label, bg="white", fg=TEXT_DARK,
                     font=("微軟正黑體", 11), width=4, anchor="w").pack(side="left")
            bar = ttk.Progressbar(row, length=200, mode="determinate", maximum=100)
            bar.pack(side="left", padx=5)
            pct = tk.Label(row, text="0%", bg="white", fg=TEXT_MUTED,
                           font=("Consolas", 10), width=5)
            pct.pack(side="left")
            self.bars[cls_idx] = (bar, pct)
        tk.Label(bar_frame, text="", bg="white").pack(pady=2)

        # Control legend
        legend_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                                highlightbackground=ACCENT, highlightthickness=1)
        legend_frame.pack(fill="x", pady=(0, 10))
        tk.Label(legend_frame, text="控制對應", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 4))
        legend = [
            "眨眼 → 下一頁",
            "放鬆 → 召喚鬼 👻（也會消肌）",
            "鬼出現時，眨眼 → 趕走鬼",
            "專注 → 健身練壯 💪",
            "← 鍵 / 按鈕 → 上一頁",
            "最後一頁眨眼 → 結算",
        ]
        for line in legend:
            tk.Label(legend_frame, text=line, bg="white", fg=TEXT_DARK,
                     font=("微軟正黑體", 10), anchor="w").pack(fill="x", padx=15)
        tk.Label(legend_frame, text="", bg="white").pack(pady=2)

        # Log
        log_frame = tk.Frame(side, bg="white", relief="flat", bd=1,
                             highlightbackground=ACCENT, highlightthickness=1)
        log_frame.pack(fill="both", expand=True)
        tk.Label(log_frame, text="事件紀錄", bg="white", fg=TEXT_MUTED,
                 font=("微軟正黑體", 10)).pack(pady=(8, 4))
        log_inner = tk.Frame(log_frame, bg="white")
        log_inner.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.log_text = tk.Text(log_inner, font=FONT_LOG, bg="#fafafa",
                                fg=TEXT_DARK, wrap="word", height=10,
                                relief="flat", borderwidth=0)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll = tk.Scrollbar(log_inner, command=self.log_text.yview)
        scroll.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=scroll.set)
        self.log_text.tag_config("ok", foreground="#2C5F2D")
        self.log_text.tag_config("err", foreground="#B85042")
        self.log_text.tag_config("info", foreground="#1C7293")
        self.log_text.tag_config("action", foreground="#2C5F2D", font=(FONT_LOG[0], FONT_LOG[1], "bold"))
        self.log_text.tag_config("ghost", foreground="#7B2CBF", font=(FONT_LOG[0], FONT_LOG[1], "bold"))

        # Bottom: keyboard controls + demo
        bot = tk.Frame(self, bg=BG_LIGHT, height=60)
        bot.pack(side="bottom", fill="x", padx=10, pady=10)
        bot.pack_propagate(False)
        tk.Button(bot, text="◀ 上一頁 (← 鍵)", command=self._prev_page,
                  font=FONT_BODY, bg="white").pack(side="left", padx=5)
        tk.Button(bot, text="下一頁 (Blink) ▶", command=self._next_page,
                  font=FONT_BODY, bg="white").pack(side="left", padx=5)
        tk.Button(bot, text="👻 召喚鬼 (Relax)", command=self._spawn_ghost,
                  font=FONT_BODY, bg="white").pack(side="left", padx=5)
        tk.Button(bot, text="趕走鬼 (Blink)", command=self._dismiss_ghost,
                  font=FONT_BODY, bg="white").pack(side="left", padx=5)

        if self.demo_mode:
            tk.Label(bot, text="  Demo 模式: ", bg=BG_LIGHT,
                     fg=TEXT_MUTED, font=FONT_BODY).pack(side="left", padx=(20, 5))
            tk.Button(bot, text="模擬 Blink", command=lambda: self._demo_inject(2),
                      font=FONT_BODY, bg=ACCENT).pack(side="left", padx=2)
            tk.Button(bot, text="模擬 Relax", command=lambda: self._demo_inject(0),
                      font=FONT_BODY, bg=ACCENT).pack(side="left", padx=2)
            tk.Button(bot, text="模擬 Focus", command=lambda: self._demo_inject(1),
                      font=FONT_BODY, bg=ACCENT).pack(side="left", padx=2)
            tk.Button(bot, text="🏁 結算", command=self._show_summary,
                      font=FONT_BODY, bg=ACCENT).pack(side="left", padx=2)

        # Keyboard fallback
        self.bind("<Right>", lambda e: self._next_page())
        self.bind("<Left>", lambda e: self._prev_page())
        self.bind("<space>", lambda e: self._dismiss_ghost())
        self.bind("<Escape>", lambda e: self._on_close())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # UI is ready: flush any messages logged during __init__
        self._flush_log_buffer()
    def _on_close(self):
        try:
            if self.stream is not None:
                self.stream.stop()
        except Exception:
            pass
        self.destroy()

    # ---------------- Slide loading ---------------- #
    def _load_slides(self):
        self.status_label.config(text="渲染簡報中…")
        self.update()
        try:
            cache = os.path.join(os.path.dirname(self.pptx_path), ".slide_cache")
            self.slide_paths = render_pptx_to_images(self.pptx_path, cache,
                                                     two_page_mode=self.book_mode)
            mode_tag = " (雙頁書本模式)" if self.book_mode else ""
            self._log(f"✓ 載入 {len(self.slide_paths)} 張投影片{mode_tag}", "ok")
            self.current_slide = 0
            self._redraw_slide()
            self.status_label.config(text="運行中")
        except Exception as e:
            self._log(f"✗ 簡報載入失敗: {e}", "err")
            self.status_label.config(text="錯誤")
            messagebox.showerror("簡報錯誤", str(e))

    def _on_canvas_resize(self):
        self._redraw_slide()
        if self.ghost_active:
            # keep the ghost sized to the canvas
            self._render_ghost_frame(scale=1.0)

    def _redraw_slide(self):
        if not self.slide_paths or not HAS_PIL:
            return
        path = self.slide_paths[self.current_slide]
        try:
            img = Image.open(path)
            cw = max(self.slide_canvas.winfo_width(), 100)
            ch = max(self.slide_canvas.winfo_height(), 100)
            # Fit while preserving aspect
            iw, ih = img.size
            scale = min(cw / iw, ch / ih)
            new_size = (int(iw * scale), int(ih * scale))
            img = img.resize(new_size, Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(img)  # keep reference!
            self.slide_canvas.delete("slide")
            self.slide_canvas.create_image(cw // 2, ch // 2, image=self._photo,
                                           tags="slide")
            # ghost should stay on top if active
            if self.ghost_active:
                self.slide_canvas.tag_raise("ghost")
        except Exception as e:
            self._log(f"渲染錯誤: {e}", "err")
        self._update_page_label()

    def _update_page_label(self):
        if self.slide_paths:
            self.page_label.config(
                text=f"{self.current_slide + 1} / {len(self.slide_paths)}"
            )

    # ---------------- Page actions ---------------- #
    def _next_page(self):
        if self.slide_paths and self.current_slide < len(self.slide_paths) - 1:
            self.current_slide += 1
            self._redraw_slide()
            self._log(f"→ 翻到第 {self.current_slide + 1} 頁", "action")
        else:
            # Already on the last slide: a blink here triggers the summary
            self._log("已在最後一頁 → 顯示健身結算", "action")
            self._show_summary()

    def _prev_page(self):
        if self.current_slide > 0:
            self.current_slide -= 1
            self._redraw_slide()
            self._log(f"← 翻到第 {self.current_slide + 1} 頁", "action")
        else:
            self._log("已在第一頁", "info")

    # ---------------- Ghost (jumpscare) ---------------- #
    def _load_ghost_image(self, w: int, h: int):
        """
        Return a PIL.Image of the ghost sized to roughly fill (w, h).
        Uses a user-supplied image if given, else draws a procedural ghost.
        """
        if self.ghost_image_path and os.path.isfile(self.ghost_image_path):
            try:
                gimg = Image.open(self.ghost_image_path).convert("RGBA")
                # scale to cover
                gw, gh = gimg.size
                scale = max(w / gw, h / gh) * 0.95
                gimg = gimg.resize((int(gw * scale), int(gh * scale)), Image.LANCZOS)
                return gimg
            except Exception as e:
                self._log(f"鬼圖載入失敗，改用內建鬼: {e}", "err")
        return self._draw_procedural_ghost(w, h)

    @staticmethod
    def _draw_procedural_ghost(w: int, h: int):
        """A simple but creepy classic white ghost on transparent background."""
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cx = w // 2
        body_w = int(min(w, h) * 0.55)
        body_h = int(min(w, h) * 0.75)
        top = (h - body_h) // 2
        left = cx - body_w // 2
        right = cx + body_w // 2
        # head (semicircle) + rectangular body
        d.pieslice([left, top, right, top + body_w],
                   start=180, end=360, fill=(245, 245, 245, 235))
        d.rectangle([left, top + body_w // 2, right, top + body_h - body_w // 4],
                    fill=(245, 245, 245, 235))
        # wavy bottom
        n_waves = 5
        wave_w = body_w / n_waves
        wave_top = top + body_h - body_w // 4
        for i in range(n_waves):
            wx0 = left + i * wave_w
            d.pieslice([wx0, wave_top - wave_w // 2,
                        wx0 + wave_w, wave_top + wave_w // 2],
                       start=0, end=180, fill=(245, 245, 245, 235))
        # eyes
        eye_r = body_w // 10
        eye_y = top + body_w // 2
        d.ellipse([cx - body_w // 4 - eye_r, eye_y - eye_r,
                   cx - body_w // 4 + eye_r, eye_y + eye_r], fill=(10, 10, 10, 255))
        d.ellipse([cx + body_w // 4 - eye_r, eye_y - eye_r,
                   cx + body_w // 4 + eye_r, eye_y + eye_r], fill=(10, 10, 10, 255))
        # mouth (open scream)
        mouth_r = body_w // 8
        my = eye_y + body_w // 4
        d.ellipse([cx - mouth_r, my - mouth_r,
                   cx + mouth_r, my + int(mouth_r * 1.4)], fill=(10, 10, 10, 255))
        return img

    def _spawn_ghost(self):
        """Trigger the jumpscare overlay."""
        if self.ghost_active:
            return
        self.ghost_active = True
        self.sm.mode = "ghost"  # keep state machine in sync if triggered by button
        self.ghost_label.config(text="👻 鬼出現了！眨眼趕走牠", fg="#7B2CBF")
        self._log("👻 偵測到放空 → 鬼出現！（眨眼可趕走）", "ghost")
        # ghost immediately drains 1 EXP
        if self.fit.on_ghost_spawn():
            self._log(f"  👻 鬼一出現就吸走肌肉 → Lv{self.fit.level}", "ghost")
        self._update_fitness_panel()
        self._jumpscare_step(0)

    def _jumpscare_step(self, frame: int):
        """Animate a quick zoom-in + shake for the jumpscare effect."""
        if not self.ghost_active:
            return
        cw = max(self.slide_canvas.winfo_width(), 100)
        ch = max(self.slide_canvas.winfo_height(), 100)
        # zoom 0 -> 1 over first ~6 frames, then idle bob
        if frame < 6:
            scale = 0.4 + 0.6 * (frame / 6)
        else:
            scale = 1.0 + 0.02 * math.sin(frame / 2.0)
        self._render_ghost_frame(scale=scale, frame=frame)
        # schedule next frame
        delay = 40 if frame < 6 else 90
        self._ghost_after = self.after(delay, lambda: self._jumpscare_step(frame + 1))

    def _render_ghost_frame(self, scale: float = 1.0, frame: int = 0):
        cw = max(self.slide_canvas.winfo_width(), 100)
        ch = max(self.slide_canvas.winfo_height(), 100)
        # dark overlay behind the ghost
        overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 180))
        ghost = self._load_ghost_image(int(cw * scale), int(ch * scale))
        # paste ghost centered (with a small shake)
        shake = 0
        if frame < 6:
            shake = random.randint(-8, 8)
        gx = (cw - ghost.width) // 2 + shake
        gy = (ch - ghost.height) // 2 + shake
        overlay.alpha_composite(ghost, (gx, gy))
        self._ghost_photo = ImageTk.PhotoImage(overlay)
        self.slide_canvas.delete("ghost")
        self.slide_canvas.create_image(cw // 2, ch // 2,
                                       image=self._ghost_photo, tags="ghost")
        self.slide_canvas.tag_raise("ghost")

    def _dismiss_ghost(self):
        """Blink dismisses the ghost; harmless if no ghost is active."""
        if not self.ghost_active:
            return
        self.ghost_active = False
        self.sm.mode = "normal"
        if self._ghost_after is not None:
            try:
                self.after_cancel(self._ghost_after)
            except Exception:
                pass
            self._ghost_after = None
        self.slide_canvas.delete("ghost")
        self._ghost_photo = None
        self.ghost_label.config(text="平靜（放空會召喚鬼）", fg=TEXT_DARK)
        self._log("✦ 眨眼成功，鬼被趕走了", "ghost")

    # ---------------- Fitness gamification ---------------- #
    def _load_level_assets(self):
        """Load assets/{ex}_{A|B}_lv{N}.png. Returns nested dict:
        imgs[exercise][frame][level] -> PIL.Image. Falls back to old single
        assets/lvN.png, then to procedural drawing if nothing is found."""
        imgs = {}
        if not HAS_PIL:
            return imgs
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        loaded = 0
        for ex in EXERCISES:
            imgs[ex] = {}
            for fr in EXERCISE_FRAMES:
                imgs[ex][fr] = {}
                for lv in range(1, MAX_LEVEL + 1):
                    p = os.path.join(base, f"{ex}_{fr}_lv{lv}.png")
                    if os.path.isfile(p):
                        try:
                            imgs[ex][fr][lv] = Image.open(p).convert("RGBA")
                            loaded += 1
                        except Exception:
                            pass
        if loaded:
            self._log(f"💪 載入健身動畫圖 {loaded} 張（{len(EXERCISES)} 動作 × 2 幀 × {MAX_LEVEL} 級）", "ok")
            self._has_anim_assets = True
            # Per-exercise, per-level reference box = max(A,B) bounding size, so
            # A and B render at the SAME scale (no size flicker between frames).
            self._frame_ref = {}
            for ex in EXERCISES:
                self._frame_ref[ex] = {}
                for lv in range(1, MAX_LEVEL + 1):
                    a = imgs[ex]["A"].get(lv)
                    b = imgs[ex]["B"].get(lv)
                    ws = [im.width for im in (a, b) if im]
                    hs = [im.height for im in (a, b) if im]
                    if ws and hs:
                        self._frame_ref[ex][lv] = (max(ws), max(hs))
            # Size multiplier per exercise: push-up is a wide/short pose so it
            # renders small in a square box; boost it. Tune here if needed.
            self._ex_size_mult = {"curl": 1.0, "bench": 1.0, "pushup": 1.7}
            return imgs
        # fallback: old single-pose assets/lvN.png
        self._has_anim_assets = False
        single = {}
        for lv in range(1, MAX_LEVEL + 1):
            p = os.path.join(base, f"lv{lv}.png")
            if os.path.isfile(p):
                try:
                    single[lv] = Image.open(p).convert("RGBA")
                except Exception:
                    pass
        if single:
            self._log(f"💪 載入健身角色圖 {len(single)} 張（靜態 pose）", "ok")
        else:
            self._log("💪 未找到 assets 圖，使用內建線條小人", "info")
        return single

    def _update_fitness_panel(self):
        lv = self.fit.level
        self.fit_level_label.config(text=f"Lv {lv} / {MAX_LEVEL}")
        if lv >= MAX_LEVEL:
            self.fit_bar["value"] = 100
            self.fit_exp_label.config(text="MAX 猛男！")
        else:
            req = self.fit.req_for_next()
            self.fit_bar["value"] = self.fit.progress_fraction() * 100
            self.fit_exp_label.config(text=f"經驗 {self.fit.exp_in_level} / {req}")

    def _animate_lifter(self):
        """Advance the workout animation. With 2-frame artwork we toggle A/B
        to make the figure actually perform the exercise; the exercise rotates
        every few reps."""
        self._fit_anim_phase = (self._fit_anim_phase + 1) % 1000
        if self._has_anim_assets:
            # toggle A/B each tick = one half-rep
            self._fit_frame_idx ^= 1
            # rotate exercise every 8 toggles (~ a few reps)
            if self._fit_anim_phase % 8 == 0:
                self._fit_exercise_idx = (self._fit_exercise_idx + 1) % len(EXERCISES)
        if not self._summary_shown:
            self._render_lifter()
        # workout cadence: ~0.45 s per half-rep when using frames, else smooth bob
        delay = 450 if self._has_anim_assets else 80
        self._fit_anim_after = self.after(delay, self._animate_lifter)

    def _render_lifter(self):
        """Draw the workout figure in the bottom-right of the slide canvas.
        Uses level artwork (assets/lvN.png) if available, else procedural."""
        if not HAS_PIL:
            return
        cw = max(self.slide_canvas.winfo_width(), 100)
        ch = max(self.slide_canvas.winfo_height(), 100)
        box = min(int(cw * self.fit_scale), int(ch * 0.42), 240)
        box = max(box, 110)
        pad = 12
        # backdrop card
        layer = Image.new("RGBA", (box, box), (255, 255, 255, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([0, 0, box - 1, box - 1], radius=14,
                            fill=(255, 255, 255, 170),
                            outline=(151, 188, 98, 255), width=2)
        lv = self.fit.level

        if self._has_anim_assets:
            # animated artwork: pick exercise + current A/B frame at this level
            ex = EXERCISES[self._fit_exercise_idx]
            fr = EXERCISE_FRAMES[self._fit_frame_idx]
            frames = self._lvl_imgs.get(ex, {}).get(fr, {})
            art = frames.get(lv) or (frames.get(max(frames)) if frames else None)
            if art is not None:
                avail_h = box - 30
                avail_w = box - 16
                # scale based on the per-exercise reference box (max of A/B) so
                # both frames render at the SAME size; apply per-exercise boost.
                ref_w, ref_h = self._frame_ref.get(ex, {}).get(
                    lv, (art.width, art.height))
                mult = self._ex_size_mult.get(ex, 1.0)
                scale = min(avail_w / ref_w, avail_h / ref_h) * mult
                nw, nh = max(1, int(art.width * scale)), max(1, int(art.height * scale))
                # clamp so an oversized boost can't overflow the card
                if nw > box - 8 or nh > box - 30:
                    fit = min((box - 8) / nw, (box - 30) / nh)
                    nw, nh = max(1, int(nw * fit)), max(1, int(nh * fit))
                art_r = art.resize((nw, nh), Image.LANCZOS)
                ax = (box - nw) // 2
                ay = (box - 26 - nh) // 2 + 6
                layer.alpha_composite(art_r, (ax, max(4, ay)))
            d.text((10, box - 22), f"Lv {lv}/{MAX_LEVEL}  {EXERCISE_EN[ex]}",
                   fill=(44, 95, 45))
        elif self._lvl_imgs:
            # static single-pose artwork (old assets/lvN.png), gentle bob
            art = self._lvl_imgs.get(lv) or self._lvl_imgs[max(self._lvl_imgs)]
            avail_h = box - 30
            avail_w = box - 16
            scale = min(avail_w / art.width, avail_h / art.height)
            nw, nh = max(1, int(art.width * scale)), max(1, int(art.height * scale))
            art_r = art.resize((nw, nh), Image.LANCZOS)
            bob = int(3 * math.sin(self._fit_anim_phase * 0.4))
            ax = (box - nw) // 2
            ay = (box - 26 - nh) // 2 + 6 + bob
            layer.alpha_composite(art_r, (ax, max(4, ay)))
            d.text((10, box - 22), f"Lv {lv} / {MAX_LEVEL}", fill=(44, 95, 45))
        else:
            # procedural fallback (animated stick figure)
            palette = {"body": (40, 40, 40), "muscle": (44, 95, 45),
                       "weight": (60, 60, 60), "accent": (120, 120, 120)}
            ex = EXERCISES[self._fit_exercise_idx]
            ph = (self._fit_anim_phase * 0.12) % 1.0
            draw_lifter(d, 0, 0, box, box - 26, lv, ex, ph, palette)
            d.text((10, box - 22), f"Lv {lv}  {EXERCISE_EN[ex]}",
                   fill=(44, 95, 45))

        self._fit_photo = ImageTk.PhotoImage(layer)
        self.slide_canvas.delete("lifter")
        self.slide_canvas.create_image(cw - pad, ch - pad, anchor="se",
                                       image=self._fit_photo, tags="lifter")
        if self.ghost_active:
            self.slide_canvas.tag_raise("ghost")

    def _show_summary(self):
        """Final results screen: skinny -> current physique."""
        if self._summary_shown:
            return
        self._summary_shown = True
        if self._fit_anim_after is not None:
            try:
                self.after_cancel(self._fit_anim_after)
            except Exception:
                pass
        cw = max(self.slide_canvas.winfo_width(), 600)
        ch = max(self.slide_canvas.winfo_height(), 400)
        img = Image.new("RGBA", (cw, ch), (245, 245, 245, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, cw, 70], fill=(44, 95, 45, 255))
        d.text((cw // 2 - 80, 26), "Workout Summary", fill=(255, 255, 255))
        half = cw // 2

        def level_art(lv):
            """Get a representative image for a level from whatever assets exist."""
            if self._has_anim_assets:
                # use curl frame B (flexed-ish) as the showcase pose
                frames = self._lvl_imgs.get("curl", {}).get("B", {})
                return frames.get(lv) or (frames.get(max(frames)) if frames else None)
            elif self._lvl_imgs:
                return self._lvl_imgs.get(lv) or self._lvl_imgs[max(self._lvl_imgs)]
            return None

        art_start = level_art(1)
        art_final = level_art(self.fit.level)
        fig_top = 88
        fig_maxh = ch - 250          # leave room at bottom for stats + timeline
        if art_start is not None and art_final is not None:
            def place(art, cx, top, maxh):
                scale = min((half - 80) / art.width, maxh / art.height)
                nw, nh = int(art.width*scale), int(art.height*scale)
                ar = art.resize((nw, nh), Image.LANCZOS)
                img.alpha_composite(ar, (cx - nw//2, top))
            place(art_start, half // 2, fig_top, fig_maxh)
            place(art_final, half + half // 2, fig_top, fig_maxh)
        else:
            palette = {"body": (40, 40, 40), "muscle": (44, 95, 45),
                       "weight": (60, 60, 60), "accent": (120, 120, 120)}
            draw_lifter(d, 0, fig_top, half, fig_maxh, 1, "curl", 0.5, palette)
            draw_lifter(d, half, fig_top, half, fig_maxh, self.fit.level, "curl", 0.5, palette)
        y_caption = fig_top + fig_maxh + 6
        d.text((half // 2 - 28, y_caption), "Start: Lv 1", fill=(120, 120, 120))
        d.text((half + half // 2 - 44, y_caption),
               f"Final: Lv {self.fit.level} / {MAX_LEVEL}", fill=(44, 95, 45))

        # ---- core summary: time stats ----
        def fmt(sec):
            m, s = divmod(int(sec), 60)
            return f"{m}m{s:02d}s" if m else f"{s}s"
        active = self._time_focus + self._time_relax + self._time_blink + self._time_ghost
        focus_pct = (self._time_focus / active * 100) if active > 0 else 0
        stats_y = ch - 120
        line1 = (f"Focus {fmt(self._time_focus)}   "
                 f"Relax {fmt(self._time_relax)}   "
                 f"Blink {fmt(self._time_blink)}   "
                 f"Ghost {fmt(self._time_ghost)}")
        line2 = f"Focus rate {focus_pct:.0f}%    Total EXP {self.fit.total_exp}    Final Lv {self.fit.level}/{MAX_LEVEL}"
        d.text((cw // 2 - len(line1) * 3, stats_y), line1, fill=(44, 95, 45))
        d.text((cw // 2 - len(line2) * 3, stats_y + 20), line2, fill=(60, 60, 60))

        # ---- timeline bar (green=focus, gray=relax/other, red=ghost) ----
        bar_x0, bar_x1 = 60, cw - 60
        bar_y = ch - 60
        bar_h = 22
        colors = {"F": (44, 150, 60), "R": (150, 150, 150),
                  "B": (110, 160, 200), "G": (185, 70, 70), "?": (220, 220, 220)}
        tl = self._timeline if self._timeline else ["?"]
        d.rectangle([bar_x0, bar_y, bar_x1, bar_y + bar_h], outline=(120, 120, 120))
        seg_w = (bar_x1 - bar_x0) / len(tl)
        for i, ch_state in enumerate(tl):
            x0 = bar_x0 + i * seg_w
            d.rectangle([x0, bar_y, x0 + seg_w + 1, bar_y + bar_h],
                        fill=colors.get(ch_state, (220, 220, 220)))
        d.text((bar_x0, bar_y - 18), "Timeline", fill=(90, 90, 90))
        # legend
        lx = bar_x0 + 90
        for lab, col, key in [("Focus", colors["F"], 0), ("Relax", colors["R"], 0),
                              ("Blink", colors["B"], 0), ("Ghost", colors["G"], 0)]:
            d.rectangle([lx, bar_y - 16, lx + 12, bar_y - 6], fill=col)
            d.text((lx + 16, bar_y - 18), lab, fill=(90, 90, 90))
            lx += 70
        d.text((cw - 150, ch - 24), "Press Esc to exit", fill=(120, 120, 120))
        self._summary_photo = ImageTk.PhotoImage(img)
        self.slide_canvas.delete("ghost")
        self.slide_canvas.delete("lifter")
        self.slide_canvas.delete("slide")
        self.slide_canvas.create_image(cw // 2, ch // 2,
                                       image=self._summary_photo, tags="summary")
        self._log(f"🏁 結算：最終 Lv{self.fit.level}/{MAX_LEVEL}，"
                  f"總經驗 {self.fit.total_exp}", "action")

    # ---------------- Queue processing ---------------- #
    def _poll_queue(self):
        try:
            while True:
                source, data = self.event_q.get_nowait()
                self._process_file(source, data)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _process_file(self, source: str, data):
        """Classify one rolling window from the EEG stream."""
        if self.classifier is None:
            self._log("略過一個視窗（無模型）", "err")
            return
        try:
            class_idx, conf, probs = self.classifier.predict_segment(data)
        except Exception as e:
            self._log(f"分類失敗: {e}", "err")
            return

        # Update state display
        cls_name = CLASS_ZH[class_idx]
        self.state_label.config(text=cls_name)
        self.conf_label.config(text=f"信心度 {conf*100:.1f}%")
        for i, (bar, pct) in self.bars.items():
            bar["value"] = probs[i] * 100
            pct.config(text=f"{probs[i]*100:.0f}%")

        self._log(
            f"🧠 視窗 {len(data)} 點 → {cls_name} ({conf*100:.0f}%)",
            "info"
        )

        # --- Time accounting: attribute elapsed wall-time to the state ---
        now = time.time()
        if self._last_window_t is not None:
            dt = now - self._last_window_t
            # cap dt so a long pause / breakpoint doesn't skew totals
            dt = min(dt, 10.0)
            if self.ghost_active:
                self._time_ghost += dt
            elif class_idx == CLASS_FOCUS:
                self._time_focus += dt
            elif class_idx == CLASS_RELAX:
                self._time_relax += dt
            elif class_idx == CLASS_BLINK:
                self._time_blink += dt
        self._last_window_t = now
        # timeline marker: G=ghost, F/R/B = focus/relax/blink
        self._timeline.append(
            "G" if self.ghost_active else "FRB"[class_idx] if class_idx in (0,1,2) else "?"
        )

        # --- Fitness gamification: react to each classified window ---
        if self.ghost_active:
            # ghost drains muscle every few windows
            if self.fit.on_ghost_window():
                self._log(f"  👻 鬼吸走肌肉 → Lv{self.fit.level}", "ghost")
        elif class_idx == CLASS_FOCUS and conf >= self.sm.cfg.confidence_threshold:
            leveled = self.fit.on_focus_window()
            if leveled:
                self._fit_exercise_idx = (self._fit_exercise_idx + 1) % len(EXERCISES)
                self._log(f"  💪 升級！Lv{self.fit.level} "
                          f"（{EXERCISE_ZH[EXERCISES[self._fit_exercise_idx]]}）", "action")
        else:
            self.fit.on_non_focus_window()
        self._update_fitness_panel()

        # Push to state machine
        self.sm.push_prediction(class_idx, conf, probs, source)

    def _on_action(self, action: Optional[str], info: dict):
        if action is None:
            if info.get("reason"):
                self._log(f"  ⊘ 未執行: {info['reason']}", "err")
            return
        if action == "next_page":
            self._next_page()
        elif action == "ghost_spawn":
            self._spawn_ghost()
        elif action == "ghost_dismiss":
            self._dismiss_ghost()

    # ---------------- Demo helper ---------------- #
    def _demo_inject(self, class_idx: int):
        """Fake a brainlink.exe output without writing a file."""
        import numpy as np
        if self.classifier is None:
            return
        probs = np.array([0.1, 0.1, 0.1])
        probs[class_idx] = 0.8
        cls_name = CLASS_ZH[class_idx]
        self.state_label.config(text=cls_name)
        self.conf_label.config(text=f"信心度 80.0%")
        for i, (bar, pct) in self.bars.items():
            bar["value"] = probs[i] * 100
            pct.config(text=f"{probs[i]*100:.0f}%")
        self._log(f"🧪 Demo 注入: {cls_name}", "info")
        # time + timeline accounting (treat each demo click as ~step_sec of time)
        dt = self.step_sec
        if self.ghost_active:
            self._time_ghost += dt
            self._timeline.append("G")
        elif class_idx == CLASS_FOCUS:
            self._time_focus += dt; self._timeline.append("F")
        elif class_idx == CLASS_RELAX:
            self._time_relax += dt; self._timeline.append("R")
        elif class_idx == CLASS_BLINK:
            self._time_blink += dt; self._timeline.append("B")
        # drive fitness from demo too
        if self.ghost_active:
            self.fit.on_ghost_window()
        elif class_idx == CLASS_FOCUS:
            if self.fit.on_focus_window():
                self._fit_exercise_idx = (self._fit_exercise_idx + 1) % len(EXERCISES)
        else:
            self.fit.on_non_focus_window()
        self._update_fitness_panel()
        self.sm.push_prediction(class_idx, 0.8, probs, "<demo>")

    def _log(self, msg: str, tag: str = ""):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        # log_text may not exist yet if _log is called during __init__ before
        # _build_ui(); buffer such early messages and flush them once the UI
        # is ready.
        if getattr(self, "log_text", None) is None:
            if not hasattr(self, "_log_buffer"):
                self._log_buffer = []
            self._log_buffer.append((line, tag))
            return
        self.log_text.insert("end", line, tag)
        self.log_text.see("end")

    def _flush_log_buffer(self):
        buf = getattr(self, "_log_buffer", None)
        if buf and getattr(self, "log_text", None) is not None:
            for line, tag in buf:
                self.log_text.insert("end", line, tag)
            self.log_text.see("end")
            self._log_buffer = []


# ---------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(
        description="BCI Reader — real-time BrainLink-controlled slide reader")
    p.add_argument("--pptx", required=True, help="path to .pptx or .pdf slides")
    p.add_argument("--model", default="model.pkl", help="path to trained model bundle")
    # EEG source (mutually-informative): pick one of --port / --simulate, else --demo
    p.add_argument("--port", default=None,
                   help="BrainLink serial port for live streaming "
                        "(e.g. COM3 on Windows, /dev/cu.BrainLink_Pro on macOS)")
    p.add_argument("--simulate", default=None, metavar="DATASET_DIR",
                   help="replay a dataset folder as a fake live stream "
                        "(no device needed), e.g. ./bci_dataset_114-2_any")
    p.add_argument("--sim_speed", type=float, default=8.0,
                   help="simulation playback speed multiplier (default 8x)")
    p.add_argument("--window_sec", type=float, default=4.0,
                   help="sliding classification window length in seconds")
    p.add_argument("--step_sec", type=float, default=2.0,
                   help="how often to classify (seconds between windows)")
    p.add_argument("--demo", action="store_true",
                   help="enable manual demo buttons (no stream needed)")
    p.add_argument("--book", action="store_true",
                   help="book mode: show two pages side by side (cover stays solo)")
    p.add_argument("--ghost", default=None,
                   help="optional path to a custom ghost image (png with alpha)")
    p.add_argument("--fit_size", type=float, default=0.18,
                   help="workout figure size as fraction of window width "
                        "(0.10-0.40, default 0.18; smaller = less intrusive)")
    args = p.parse_args()

    if not HAS_PIL:
        print("ERROR: Pillow not installed. Run: pip install Pillow")
        sys.exit(1)

    app = ReaderApp(
        pptx_path=args.pptx,
        model_path=args.model,
        port=args.port,
        simulate_root=args.simulate,
        demo_mode=args.demo,
        book_mode=args.book,
        ghost_image=args.ghost,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        sim_speed=args.sim_speed,
        fit_scale=args.fit_size,
    )
    app.mainloop()


if __name__ == "__main__":
    main()
