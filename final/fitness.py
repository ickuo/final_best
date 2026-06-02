"""
fitness.py
====================================================================
The "focus = workout" gamification for the BCI Reader.

Rules (agreed spec):
  - +1 EXP per 3 consecutive Focus windows (~6 s of sustained focus).
  - Level curve is 1.5x: Lv1->2 needs 2 EXP, then x1.5 each level
    (2, 3, 4, 7, 10, 15, 23, 34, 51). Max level 10.
  - When the ghost appears it immediately costs 1 EXP, then 1 more EXP
    every 3 ghost windows (~6 s). Never drops below Lv1.
  - The little figure cycles through three exercises (bench press, biceps
    curl, push-up) and gets visibly more muscular as the level rises.
  - A final summary is shown when the user blinks on the last slide.

This module holds:
  - FitnessState: pure logic (exp, level, progress) — easy to unit test.
  - draw_lifter(): procedural stick figure on a PIL image, parameterised by
    level (muscle size) + exercise + animation phase.
"""
import math
from dataclasses import dataclass, field
from typing import List

MAX_LEVEL = 10
FOCUS_WINDOWS_PER_EXP = 3      # consecutive focus windows -> +1 EXP
GHOST_WINDOWS_PER_DRAIN = 3    # ghost windows -> -1 EXP (after the initial -1)

EXERCISES = ["bench", "curl", "pushup"]
EXERCISE_ZH = {"bench": "臥推", "curl": "二頭彎舉", "pushup": "伏地挺身"}
# English labels for PIL-drawn text (PIL's default font can't render CJK)
EXERCISE_EN = {"bench": "Bench Press", "curl": "Biceps Curl", "pushup": "Push-up"}
# Each exercise has two animation frames (A/B). Artwork files are named
# assets/{exercise}_{A|B}_lv{level}.png (60 files: 3 exercises x 2 frames x 10 lv).
EXERCISE_FRAMES = ["A", "B"]


def _level_thresholds():
    """EXP needed to go FROM level i TO i+1 (1-indexed up to MAX_LEVEL-1)."""
    need = 2.0
    out = {}
    for lv in range(1, MAX_LEVEL):
        out[lv] = round(need)
        need *= 1.5
    return out


LEVEL_REQ = _level_thresholds()   # {1:2, 2:3, 3:4, 4:7, ...}


@dataclass
class FitnessState:
    """Pure leveling logic. Feed it focus / ghost windows; read level & progress."""
    level: int = 1
    exp_in_level: int = 0          # EXP accumulated toward the next level
    total_exp: int = 0             # lifetime EXP (for the summary)
    _focus_run: int = 0            # consecutive focus windows counter
    _ghost_run: int = 0            # ghost windows counter (for draining)
    history: List[int] = field(default_factory=lambda: [1])  # level over time

    # ---- EXP requirement for current level ----
    def req_for_next(self) -> int:
        if self.level >= MAX_LEVEL:
            return 0
        return LEVEL_REQ[self.level]

    # ---- called once per classified window while user is FOCUSED ----
    def on_focus_window(self) -> bool:
        """Returns True if the user just LEVELED UP this window."""
        self._ghost_run = 0
        self._focus_run += 1
        leveled = False
        if self._focus_run >= FOCUS_WINDOWS_PER_EXP:
            self._focus_run = 0
            leveled = self._add_exp(1)
        return leveled

    # ---- called when focus is broken (other class) to reset the run ----
    def on_non_focus_window(self):
        self._focus_run = 0

    # ---- called when the ghost first appears ----
    def on_ghost_spawn(self) -> bool:
        """Immediate -1 EXP. Returns True if leveled DOWN."""
        self._focus_run = 0
        self._ghost_run = 0
        return self._drain_exp(1)

    # ---- called once per window while the ghost is active ----
    def on_ghost_window(self) -> bool:
        """Every GHOST_WINDOWS_PER_DRAIN windows -> -1 EXP. Returns True if leveled down."""
        self._ghost_run += 1
        if self._ghost_run >= GHOST_WINDOWS_PER_DRAIN:
            self._ghost_run = 0
            return self._drain_exp(1)
        return False

    # ---- internal ----
    def _add_exp(self, amount: int) -> bool:
        if self.level >= MAX_LEVEL:
            self.exp_in_level = 0
            return False
        self.total_exp += amount
        self.exp_in_level += amount
        leveled = False
        while self.level < MAX_LEVEL and self.exp_in_level >= self.req_for_next():
            self.exp_in_level -= self.req_for_next()
            self.level += 1
            leveled = True
        if self.level >= MAX_LEVEL:
            self.exp_in_level = 0
        self.history.append(self.level)
        return leveled

    def _drain_exp(self, amount: int) -> bool:
        leveled_down = False
        self.exp_in_level -= amount
        while self.exp_in_level < 0:
            if self.level <= 1:
                self.exp_in_level = 0           # floor at Lv1, 0 progress
                break
            self.level -= 1
            self.exp_in_level += self.req_for_next()
            leveled_down = True
        self.history.append(self.level)
        return leveled_down

    def progress_fraction(self) -> float:
        if self.level >= MAX_LEVEL:
            return 1.0
        req = self.req_for_next()
        return max(0.0, min(1.0, self.exp_in_level / req)) if req else 0.0


# ---------------------------------------------------------------- #
# Procedural drawing of the exercising figure
# ---------------------------------------------------------------- #
def draw_lifter(draw, ox, oy, w, h, level, exercise, phase, palette):
    """
    Draw a stick/blocky weightlifter into an existing PIL ImageDraw `draw`,
    inside the box (ox, oy, w, h).

    level    : 1..10  -> muscle thickness scales up
    exercise : 'bench' | 'curl' | 'pushup'
    phase    : 0..1   -> animation phase (use a sine of time outside)
    palette  : dict with 'body','muscle','weight','accent' colors
    """
    # muscle factor: 1 at Lv1 -> ~2.6 at Lv10
    m = 1.0 + (level - 1) / (MAX_LEVEL - 1) * 1.6
    limb = max(3, int(4 * m))           # limb thickness
    torso_w = int(18 * m)               # torso half-width
    body = palette["body"]
    musc = palette["muscle"]
    weight = palette["weight"]

    cx = ox + w // 2
    cy = oy + h // 2

    def line(p1, p2, width):
        draw.line([p1, p2], fill=musc, width=width)

    def circle(c, r, fill):
        draw.ellipse([c[0]-r, c[1]-r, c[0]+r, c[1]+r], fill=fill)

    # animation swing
    sw = math.sin(phase * 2 * math.pi)

    if exercise == "curl":
        # standing, curling both forearms up and down
        hip = (cx, cy + int(28 * m))
        sho = (cx, cy - int(18 * m))
        head = (cx, sho[1] - int(12 * m))
        circle(head, int(8 * m), body)
        line(hip, sho, torso_w)                      # torso
        # legs
        line(hip, (cx - int(10*m), hip[1] + int(22*m)), limb)
        line(hip, (cx + int(10*m), hip[1] + int(22*m)), limb)
        # upper arms fixed at sides, forearms swing up
        elbow_y = sho[1] + int(16 * m)
        for sgn in (-1, 1):
            elbow = (cx + sgn * int(14 * m), elbow_y)
            line(sho, elbow, limb + int(2*m))        # upper arm (bicep)
            # forearm: angle from down (phase0) to up (phase1)
            ang = math.radians(20 + 70 * (0.5 + 0.5 * sw))
            fx = elbow[0] + sgn * int(14 * m * math.cos(ang))
            fy = elbow[1] - int(14 * m * math.sin(ang))
            line(elbow, (fx, fy), limb)
            circle((fx, fy), int(5 * m), weight)     # dumbbell
        _label(draw, ox, oy, w, EXERCISE_EN["curl"], palette)

    elif exercise == "bench":
        # lying on a bench, pressing a barbell up/down
        by = cy + int(10 * m)
        # bench
        draw.rectangle([cx - int(34*m), by + int(6*m), cx + int(34*m), by + int(12*m)],
                       fill=palette["accent"])
        # body lying horizontally
        head = (cx - int(30 * m), by)
        hip = (cx + int(26 * m), by)
        circle(head, int(8 * m), body)
        line(head, hip, torso_w)
        # legs bent down to floor
        line(hip, (hip[0] + int(8*m), hip[1] + int(20*m)), limb)
        line(hip, (hip[0] - int(2*m), hip[1] + int(20*m)), limb)
        # arms press the bar: phase0 = down (near chest), phase1 = extended up
        press = 0.5 + 0.5 * sw
        bar_y = by - int((10 + 26 * press) * m)
        chest = (cx - int(6 * m), by - int(2*m))
        bar_x = cx - int(6 * m)
        line(chest, (bar_x, bar_y), limb + int(2*m))
        # barbell
        draw.line([(bar_x - int(26*m), bar_y), (bar_x + int(26*m), bar_y)],
                  fill=weight, width=max(4, int(5*m)))
        circle((bar_x - int(26*m), bar_y), int(7*m), weight)
        circle((bar_x + int(26*m), bar_y), int(7*m), weight)
        _label(draw, ox, oy, w, EXERCISE_EN["bench"], palette)

    else:  # pushup
        # body diagonal, pushing up and down
        up = 0.5 + 0.5 * sw
        base_y = cy + int(24 * m)
        rise = int(14 * m * up)
        head = (cx - int(30 * m), base_y - int(16*m) - rise)
        hip = (cx + int(22 * m), base_y - int(6*m) - rise//2)
        circle(head, int(8 * m), body)
        line(head, hip, torso_w)
        # legs to toes on floor
        line(hip, (hip[0] + int(22*m), base_y + int(6*m)), limb)
        # arms down to floor (straighten as they push up)
        hand = (head[0] + int(4*m), base_y + int(8*m))
        line(head, hand, limb + int(2*m))
        # floor line
        draw.line([(ox + int(6), base_y + int(9*m)),
                   (ox + w - int(6), base_y + int(9*m))],
                  fill=palette["accent"], width=2)
        _label(draw, ox, oy, w, EXERCISE_EN["pushup"], palette)


def _label(draw, ox, oy, w, text, palette):
    # small exercise label at top of the box (font optional; default bitmap ok)
    try:
        draw.text((ox + 6, oy + 4), text, fill=palette["accent"])
    except Exception:
        pass
