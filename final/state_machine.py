"""
state_machine.py
====================================================================
Receives classification results from the real-time EEG stream and decides
what action to take on the reader.

Control mapping (人性化設計):
  Normal mode:
    Blink  → next_page    (短促主動 = 推進)
    Relax  → ghost_spawn  (偵測到放空發呆 → 召喚鬼嚇你，懲罰分心)
    Focus  → (no action)  (僅偵測顯示，不綁動作)

  Ghost mode (鬼出現中):
    Blink  → ghost_dismiss (用力眨眼把鬼趕走，回到正常模式)
    Relax  → (ignored, stay in ghost mode)
    Focus  → (ignored, stay in ghost mode)

  上一頁 → 交給鍵盤 ← / 按鈕手動，不綁 EEG。

Why edge-triggering (重要):
  The old design read one .txt file = one discrete command. Now the EEG
  arrives as a continuous stream classified on a sliding window, so the
  SAME state (e.g. sustained blink) would otherwise fire next_page on every
  window. We therefore act only on a *transition* into an actionable class
  (edge-triggered), not on every window of that class (level-triggered).
  A class must also be held for `min_consecutive` windows before it counts,
  which suppresses single-window misclassifications.

Anti-misfire layers:
  1. Confidence threshold  — reject low-confidence windows
  2. min_consecutive       — require N consecutive same-class windows, PER CLASS
                             (Relax/Focus need 5 ≈ 10 s; Blink needs 1 ≈ 2 s)
  3. Edge trigger          — act once per entry into a class, not repeatedly
  4. Cooldown              — minimum time between two actions
"""
import time
from dataclasses import dataclass
from typing import Optional, Callable

CLASS_RELAX = 0
CLASS_FOCUS = 1
CLASS_BLINK = 2

MODE_NORMAL = "normal"
MODE_GHOST  = "ghost"


@dataclass
class StateConfig:
    confidence_threshold: float = 0.45   # below this we refuse to act
    cooldown_sec: float = 1.0            # min time between two actions
    edge_triggered: bool = True          # act on transition, not every window
    # Per-class debounce: how many consecutive same-class windows are required
    # before an action fires. With step_sec=2, each window ≈ 2 s.
    #   Relax / Focus : 5 windows ≈ 10 s  (must be sustained to count)
    #   Blink         : 1 window  ≈ 2 s   (quick to act)
    min_consecutive_relax: int = 5
    min_consecutive_focus: int = 5
    min_consecutive_blink: int = 1

    def min_consecutive_for(self, class_idx: int) -> int:
        if class_idx == CLASS_RELAX:
            return self.min_consecutive_relax
        if class_idx == CLASS_FOCUS:
            return self.min_consecutive_focus
        if class_idx == CLASS_BLINK:
            return self.min_consecutive_blink
        return 1


class ReaderStateMachine:
    """
    Tracks the current mode (normal / ghost) plus a short history of recent
    predictions so it can edge-trigger actions on stable state transitions.
    """

    def __init__(self, config: Optional[StateConfig] = None,
                 on_action: Optional[Callable[[str, dict], None]] = None):
        self.cfg = config or StateConfig()
        self.last_action_time = 0.0
        self.on_action = on_action          # callback: (action_name, info_dict)
        self.history = []                   # list of dicts for the GUI log
        self.mode = MODE_NORMAL
        self._run_class = None              # current run's class
        self._run_len = 0                   # how many consecutive windows
        self._acted_this_run = False        # already acted for this run?

    def _emit(self, action, info):
        self.history.append(info)
        if self.on_action:
            self.on_action(action, info)
        return action

    def push_prediction(self, class_idx: int, confidence: float,
                        all_probs, source_file: str = ""):
        """Called whenever a new stream window has been classified."""
        now = time.time()
        info = {
            "time": now,
            "class": class_idx,
            "confidence": confidence,
            "probs": list(all_probs),
            "file": source_file,
            "action": None,
            "reason": "",
            "mode": self.mode,
        }

        # ---- track consecutive-run length for edge triggering ----
        if class_idx == self._run_class:
            self._run_len += 1
        else:
            self._run_class = class_idx
            self._run_len = 1
            self._acted_this_run = False

        # Confidence gate
        if confidence < self.cfg.confidence_threshold:
            info["reason"] = (f"信心度過低 "
                              f"({confidence:.2f} < {self.cfg.confidence_threshold:.2f})")
            return self._emit(None, info)

        # Require the class to be held for a few windows (debounce, per-class)
        need = self.cfg.min_consecutive_for(class_idx)
        if self._run_len < need:
            info["reason"] = (f"等待狀態穩定 ({self._run_len}/{need})")
            return self._emit(None, info)

        # Edge trigger: only act once per entry into this class
        if self.cfg.edge_triggered and self._acted_this_run:
            info["reason"] = "同一狀態已觸發過（等待狀態改變）"
            return self._emit(None, info)

        # Cooldown gate
        if (now - self.last_action_time) < self.cfg.cooldown_sec:
            info["reason"] = "冷卻時間中"
            return self._emit(None, info)

        # ---- dispatch by mode ----
        action = None
        if self.mode == MODE_GHOST:
            # 鬼出現中：只有眨眼能趕走鬼，其他狀態維持鬼出現
            if class_idx == CLASS_BLINK:
                action = "ghost_dismiss"
                self.mode = MODE_NORMAL
            else:
                info["reason"] = "鬼出現中，只有眨眼可趕走鬼"
                return self._emit(None, info)
        else:  # MODE_NORMAL
            if class_idx == CLASS_BLINK:
                action = "next_page"
            elif class_idx == CLASS_RELAX:
                action = "ghost_spawn"
                self.mode = MODE_GHOST
            elif class_idx == CLASS_FOCUS:
                info["reason"] = "專注狀態（不綁動作）"
                return self._emit(None, info)

        info["action"] = action
        self.last_action_time = now
        self._acted_this_run = True
        return self._emit(action, info)
