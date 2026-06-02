"""
e2e_test.py — full end-to-end test of the real-time streaming reader.
====================================================================
Launches the GUI with a SimulatedStream replaying the dataset as a fake
live BrainLink feed, so the whole flow (stream -> rolling window ->
classify -> state machine -> ghost / page-turn) runs without hardware.

Requires a display + tkinter. On a headless box this will exit early;
use test_integration.py for headless validation instead.

Run:
    python e2e_test.py
"""
import os, sys, time, threading, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = "./bci_dataset_114-2_any"

try:
    from reader import ReaderApp
except Exception as e:
    print(f"Cannot import ReaderApp (need tkinter + Pillow): {e}")
    sys.exit(1)

start_time = time.time()

# Launch the app with a simulated stream (subject S05 streams cleanly).
# Sequence: blink, blink (next page x2), relax (ghost), blink (dismiss).
app = ReaderApp(
    pptx_path="demo_slides.pptx",
    model_path="model.pkl",
    simulate_root=DATA_ROOT,
    sim_speed=20.0,            # 20x real time so the demo moves quickly
    window_sec=4.0,
    step_sec=2.0,
)

def auto_quit():
    time.sleep(25)            # let several windows stream + actions fire
    try:
        subprocess.run(["xwd", "-root", "-out", "/tmp/e2e.xwd"], timeout=2)
        subprocess.run(["convert", "/tmp/e2e.xwd", "/tmp/e2e.png"], timeout=5)
        print("E2E screenshot at /tmp/e2e.png")
    except Exception as e:
        print(f"screenshot skipped: {e}")
    app.after(100, app._on_close)

threading.Thread(target=auto_quit, daemon=True).start()
app.mainloop()
print("E2E run complete")
