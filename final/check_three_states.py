"""
check_three_states.py — 實機三狀態診斷 (single-connection 版)
====================================================================
戴上 BrainLink,依指示分別做「放鬆 / 專注 / 眨眼」各 15 秒。
整個過程只開一次 COM 埠(三狀態共用同一條連線),避免反覆開關埠造成
'could not open port' 錯誤。

這支只「測試 / 診斷」,不訓練、不修改任何模型 —— 符合「用 dataset 訓練」規定。

用法 (Windows):
    python check_three_states.py --port COM7
可選:
    --seconds 15      每個狀態錄幾秒 (預設 15)
    --window_sec 4    分析視窗長度 (跟 reader 一致, 預設 4)
    --step_sec 2      多久分析一次 (預設 2)
"""
import argparse
import threading
import time
import numpy as np

from features import rich_features
from classifier import TrainedClassifier, CLASS_ZH

FS = 512
STATES = [("放鬆", 0), ("專注", 1), ("眨眼", 2)]  # (名稱, label)


class RawCollector:
    """Opens the BrainLink serial port ONCE and buffers raw samples.
    Call .snapshot_start() / .snapshot_stop() to grab a slice for one state."""
    def __init__(self, port, baud):
        from BrainLinkParser import BrainLinkParser
        from cushy_serial import CushySerial
        self._all = []
        self._lock = threading.Lock()
        def on_raw(raw):
            with self._lock:
                self._all.append(raw)
        noop = lambda *a, **k: None
        self._parser = BrainLinkParser(noop, noop, noop, noop, on_raw)
        self._serial = CushySerial(port, baud)
        parser = self._parser
        @self._serial.on_message()
        def handle(msg: bytes):
            parser.parse(msg)
        self._mark = 0

    def count(self):
        with self._lock:
            return len(self._all)

    def mark(self):
        with self._lock:
            self._mark = len(self._all)

    def take_since_mark(self):
        with self._lock:
            return np.array(self._all[self._mark:], dtype=float)

    def close(self):
        try:
            self._serial.close()
        except Exception:
            pass


def windows(sig, win_n, step_n):
    out = []
    i = 0
    while i + win_n <= len(sig):
        out.append(sig[i:i+win_n])
        i += step_n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--window_sec", type=float, default=4.0)
    ap.add_argument("--step_sec", type=float, default=2.0)
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    clf = TrainedClassifier(args.model)
    win_n = int(args.window_sec * FS)
    step_n = int(args.step_sec * FS)

    print("=" * 60)
    print("實機三狀態診斷 — 依序做 放鬆 / 專注 / 眨眼")
    print("(整個過程只連線一次，請勿中途拔除裝置)")
    print("=" * 60)

    print("\n連線中...")
    coll = RawCollector(args.port, args.baud)
    time.sleep(1.0)
    if coll.count() == 0:
        print("⚠ 連線後沒收到任何樣本，等 3 秒再看...")
        time.sleep(3.0)
        if coll.count() == 0:
            print("✗ 完全沒收到資料 — 檢查 COM 埠是否選到『輸出』埠、裝置是否配對。")
            coll.close()
            return
    print(f"  已連線，目前累積 {coll.count()} 點")

    raw_by_state = {}
    for name, label in STATES:
        input(f"\n>>> 準備好做【{name}】{args.seconds:.0f} 秒，按 Enter 開始...")
        coll.mark()
        print(f"    開始！請保持【{name}】", end="", flush=True)
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            time.sleep(0.5)
            print(".", end="", flush=True)
        sig = coll.take_since_mark()
        print(f" 完成 ({len(sig)} 點, std={np.std(sig):.0f})")
        raw_by_state[name] = (sig, label)

    coll.close()

    # ---- analyze ----
    print("\n" + "=" * 60)
    print("分析結果")
    print("=" * 60)
    confusion = {n: [0, 0, 0] for n, _ in STATES}
    accs = {}
    for name, label in STATES:
        sig, lab = raw_by_state[name]
        wins = windows(sig, win_n, step_n)
        if not wins:
            print(f"\n【{name}】視窗不足 (只有 {len(sig)} 點)，跳過")
            accs[name] = 0.0
            continue
        preds, confs = [], []
        for w in wins:
            try:
                c, conf, p = clf.predict_segment(w)
            except Exception:
                continue
            preds.append(c); confs.append(conf); confusion[name][c] += 1
        preds = np.array(preds)
        acc = float(np.mean(preds == lab)) if len(preds) else 0.0
        accs[name] = acc
        dist = confusion[name]; tot = sum(dist) or 1
        print(f"\n【{name}】(std={np.std(sig):.0f}, {len(wins)} 視窗)")
        print(f"  判對率 {acc*100:.0f}%   平均信心 {np.mean(confs)*100:.0f}%")
        print(f"  被判為 → 放鬆 {dist[0]/tot*100:.0f}% | "
              f"專注 {dist[1]/tot*100:.0f}% | 眨眼 {dist[2]/tot*100:.0f}%")

    overall = float(np.mean(list(accs.values()))) if accs else 0.0
    print("\n" + "=" * 60)
    print(f"三狀態平均判對率: {overall*100:.0f}%")
    if overall >= 0.7:
        print("→ 模型在你的裝置上分得不錯，可直接用 reader.py 跑。")
    elif overall >= 0.5:
        print("→ 堪用但有混淆。把上面每狀態的『被判為』分佈與 std 貼給我，我幫你調。")
    else:
        print("→ 分不太開。把完整輸出(含各 std、被判為分佈)貼給我，我針對性調整。")
    print("=" * 60)


if __name__ == "__main__":
    main()
