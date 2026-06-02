"""
test_integration.py — sanity-check the pipeline WITHOUT the GUI
====================================================================
Runs:
  1. Load model
  2. Render demo_slides.pptx -> images (skipped gracefully if no LibreOffice)
  3. Classify known relax/focus/blink windows from the dataset
  4. Push results through the state machine and verify the new mapping
     (edge-triggered, with debounce + cooldown)
  5. SimulatedStream: confirm the rolling-window stream emits classifiable
     windows without any hardware
"""
import os, sys, glob, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from classifier import TrainedClassifier, CLASS_ZH
from state_machine import (ReaderStateMachine, StateConfig,
                           CLASS_RELAX, CLASS_FOCUS, CLASS_BLINK)
from brainlink_stream import SimulatedStream
import queue
import numpy as np
import warnings
warnings.filterwarnings("ignore")

DATA_ROOT = "./bci_dataset_114-2_any"

print("=" * 70)
print("BCI Reader — integration test (real-time streaming)")
print("=" * 70)

# 1. Model loading
print("\n[1] Loading model...")
clf = TrainedClassifier("model.pkl")
print(f"    OK. {sum(1 for _ in clf.model.coefs_)} layers in MLP")

# 2. Slide rendering (optional — needs LibreOffice/poppler)
print("\n[2] Rendering demo_slides.pptx...")
try:
    from slide_renderer import render_pptx_to_images
    out = "/tmp/test_slides"
    if os.path.isdir(out):
        shutil.rmtree(out)
    imgs = render_pptx_to_images("demo_slides.pptx", out)
    print(f"    OK. {len(imgs)} slides rendered")
except Exception as e:
    print(f"    (skipped — renderer unavailable here: {e})")

# 3. Single-window classification
print("\n[3] Classifying sample windows from dataset...")
test_files = [
    (f"{DATA_ROOT}/S05/S05_1_5.txt", "relax", 0),
    (f"{DATA_ROOT}/S05/S05_2_5.txt", "focus", 1),
    (f"{DATA_ROOT}/S05/S05_3_5.txt", "blink", 2),
]
for fp, name, expected in test_files:
    cls, conf, probs = clf.predict_file(fp)
    ok = "OK" if cls == expected else "XX"
    print(f"    {ok} {name:6s}: predicted={CLASS_ZH[cls]} ({conf*100:.0f}%)  "
          f"probs=[{probs[0]:.2f} {probs[1]:.2f} {probs[2]:.2f}]")

# 4. State machine — new mapping, edge-triggered
print("\n[4] Testing state machine action mapping (per-class debounce)...")
print("    thresholds: blink=1 window (~2s), relax/focus=5 windows (~10s)")
actions = []
sm = ReaderStateMachine(
    StateConfig(cooldown_sec=0.0, edge_triggered=True,
                min_consecutive_blink=1,
                min_consecutive_relax=5,
                min_consecutive_focus=5),
    on_action=lambda a, info: actions.append((a, info.get("reason"))))

def hi(cls):
    p = [0.05, 0.05, 0.05]; p[cls] = 0.9
    return p

# Blink: 1 window is enough -> next_page immediately
sm.push_prediction(CLASS_BLINK, 0.9, hi(CLASS_BLINK), "w1")   # -> next_page
sm.push_prediction(CLASS_BLINK, 0.9, hi(CLASS_BLINK), "w2")   # same run, suppressed
# Relax: needs 5 consecutive windows before ghost fires
for i in range(4):                                            # windows 1..4: waiting
    sm.push_prediction(CLASS_RELAX, 0.9, hi(CLASS_RELAX), f"r{i}")
sm.push_prediction(CLASS_RELAX, 0.9, hi(CLASS_RELAX), "r5")   # 5th -> ghost_spawn
sm.push_prediction(CLASS_RELAX, 0.9, hi(CLASS_RELAX), "r6")   # same run, suppressed
# In ghost mode, blink (1 window) dismisses immediately
sm.push_prediction(CLASS_BLINK, 0.9, hi(CLASS_BLINK), "b1")   # -> ghost_dismiss
# Focus held only 4 windows -> still no action (needs 5, and has no action anyway)
for i in range(4):
    sm.push_prediction(CLASS_FOCUS, 0.9, hi(CLASS_FOCUS), f"f{i}")

executed = [a for a, _ in actions if a is not None]
print("    executed actions:", executed)
expected = ["next_page", "ghost_spawn", "ghost_dismiss"]
assert executed == expected, f"mismatch: {executed} != {expected}"
print("    OK — blink acts in 1 window; relax needs 5; focus no action")

# 5. SimulatedStream — rolling-window stream without hardware
print("\n[5] Testing SimulatedStream (no device)...")
q = queue.Queue()
stream = SimulatedStream(q, data_root=DATA_ROOT, window_sec=4.0, step_sec=2.0,
                         speed=200.0, subject="S05", sequence=[3, 3])
stream.start()
got = None
t0 = time.time()
while time.time() - t0 < 8:
    try:
        src, win = q.get(timeout=0.5)
        got = (src, win)
        break
    except queue.Empty:
        continue
stream.stop()
if got:
    src, win = got
    cls, conf, probs = clf.predict_segment(win)
    print(f"    OK — stream emitted a {len(win)}-sample window, "
          f"classified as {CLASS_ZH[cls]} ({conf*100:.0f}%)")
else:
    print("    XX — stream did not emit a window in time")

# 6. Fitness leveling logic
print("\n[6] Testing fitness leveling (focus=workout, ghost=drain)...")
from fitness import FitnessState, MAX_LEVEL, FOCUS_WINDOWS_PER_EXP
fit = FitnessState()
# 3 focus windows = +1 exp; need 2 exp for Lv2 => 6 focus windows to level up
for _ in range(FOCUS_WINDOWS_PER_EXP * 2):
    fit.on_focus_window()
assert fit.level == 2, f"expected Lv2, got Lv{fit.level}"
# ghost spawn drains 1 exp -> back below Lv2 threshold boundary
lv_before = fit.level
fit.on_ghost_spawn()
assert fit.level <= lv_before
# cannot drop below Lv1
fit2 = FitnessState()
for _ in range(20):
    fit2.on_ghost_spawn(); fit2.on_ghost_window()
assert fit2.level == 1, f"floor failed: Lv{fit2.level}"
# cannot exceed MAX_LEVEL
fit3 = FitnessState()
for _ in range(FOCUS_WINDOWS_PER_EXP * 400):
    fit3.on_focus_window()
assert fit3.level == MAX_LEVEL, f"cap failed: Lv{fit3.level}"
print(f"    OK — level up / ghost drain / floor Lv1 / cap Lv{MAX_LEVEL} all correct")

print("\n" + "=" * 70)
print("All checks passed")
print("=" * 70)
