"""
check_raw_scale.py — 量你的 BrainLink raw 訊號實際振幅
====================================================================
接上裝置跑這個,放空坐 10 秒,看印出來的 std / range。
拿這個數字跟 dataset 比(放鬆 std≈27、專注≈47、眨眼≈263)。

如果你的 std 跟這些差一個數量級(例如幾百、幾千),就確認是
「BrainLinkParser raw 單位 ≠ brainlink.exe 單位」造成的尺度不匹配。

用法(Windows):  python check_raw_scale.py --port COM3
"""
import argparse, time, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()

    from BrainLinkParser import BrainLinkParser
    from cushy_serial import CushySerial

    buf = []
    def on_raw(raw):
        buf.append(raw)
    noop = lambda *a, **k: None
    parser = BrainLinkParser(noop, noop, noop, noop, on_raw)
    serial = CushySerial(args.port, args.baud)

    @serial.on_message()
    def handle(msg: bytes):
        parser.parse(msg)

    print(f"收集 {args.seconds:.0f} 秒 raw 訊號中... 請放空坐好")
    t0 = time.time()
    while time.time() - t0 < args.seconds:
        time.sleep(0.2)
        print(f"\r  已收集 {len(buf)} 點", end="")
    print()

    if not buf:
        print("沒收到任何 raw 樣本 — 檢查 COM 埠/配對/是否選輸出埠")
        return
    a = np.array(buf, dtype=float)
    fs_est = len(buf) / args.seconds
    print(f"\n收到 {len(buf)} 點，估計取樣率 ≈ {fs_est:.0f} Hz (dataset 是 512 Hz)")
    print(f"min={a.min():.0f}  max={a.max():.0f}  mean={a.mean():.1f}  std={a.std():.1f}")
    print("\n對照 dataset 放鬆 std≈27 / 專注≈47 / 眨眼≈263")
    if a.std() > 150:
        print("→ 你的 raw 振幅明顯偏大，極可能是尺度不匹配（見下方解法）")
    elif a.std() < 10:
        print("→ 你的 raw 振幅偏小，可能單位不同或電極接觸不良")
    else:
        print("→ 振幅尺度看起來接近 dataset，問題可能在別處（取樣率/濾波）")

if __name__ == "__main__":
    main()
