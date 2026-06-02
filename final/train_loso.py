"""
train_loso.py — Task 1: EEG Signal Classification (LOSO cross-validation)
====================================================================
Trains and evaluates the 3-class EEG classifier (放鬆 / 專注 / 眨眼) on the
bci_dataset_114-2 dataset using Leave-One-Subject-Out cross-validation.

Pipeline (identical to the deployed model.pkl bundle so reader.py stays
compatible):

    rich_features (24-D)  ->  StandardScaler  ->  SelectKBest(k=15)  ->  MLP(128,64)

Dataset layout expected:
    <data_root>/
        S01/ S01_1_1.txt ... S01_1_30.txt   (class 1 = 放鬆 / Relax)
                 S01_2_1.txt ... S01_2_30.txt   (class 2 = 專注 / Focus)
                 S01_3_1.txt ... S01_3_30.txt   (class 3 = 眨眼 / Blink)
        S02/ ...
        ...
        S18/

Filename convention: S{subject}_{class}_{trial}.txt, class in {1,2,3}.
Internally classes are mapped to 0-based indices:
    file class 1 (放鬆) -> 0
    file class 2 (專注) -> 1
    file class 3 (眨眼) -> 2
which matches CLASS_ZH = {0:放鬆, 1:專注, 2:眨眼} in classifier.py.

Outputs (into --outdir, default ./report_outputs):
    confusion_matrix.png      aggregated confusion matrix across all folds
    per_subject_accuracy.png  bar chart of accuracy per held-out subject
    metrics_report.txt        precision/recall/F1 + timing summary
    model.pkl                 bundle re-fit on ALL subjects (for deployment)

Usage:
    python train_loso.py --data_root ./bci_dataset_114-2_any
    python train_loso.py --data_root ./bci_dataset_114-2_any --outdir ./report_outputs
"""
import argparse
import glob
import os
import pickle
import re
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")            # headless
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_recall_fscore_support)

from features import rich_features


def _setup_cjk_font():
    """Make matplotlib render Chinese labels if a CJK font is available."""
    from matplotlib import font_manager
    candidates = [
        "Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
        "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
        "Heiti TC", "SimHei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    # also try registering the Noto CJK ttc by path (common on Linux)
    for path in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]:
        if os.path.isfile(path):
            try:
                font_manager.fontManager.addfont(path)
                fam = font_manager.FontProperties(fname=path).get_name()
                plt.rcParams["font.sans-serif"] = [fam]
                plt.rcParams["axes.unicode_minus"] = False
                return fam
            except Exception:
                pass
    return None


_CJK_FONT = _setup_cjk_font()

# file class index (1/2/3) -> 0-based label, matching classifier.CLASS_ZH
FILE_CLASS_TO_LABEL = {1: 0, 2: 1, 3: 2}
CLASS_ZH = {0: "放鬆", 1: "專注", 2: "眨眼"}
CLASS_EN = {0: "Relax", 1: "Focus", 2: "Blink"}

_FNAME_RE = re.compile(r"S(\d+)_(\d+)_(\d+)\.txt$", re.IGNORECASE)


# ---------------------------------------------------------------- #
# Data loading
# ---------------------------------------------------------------- #
def load_dataset(data_root, exclude=None):
    """
    Walk the dataset folder, extract features from every .txt file.

    Parameters
    ----------
    data_root : dataset root containing S01.. folders
    exclude   : optional iterable of subject ids to skip entirely
                (e.g. {'S09','S13','S14'}). Exclusion is at the SUBJECT level
                — we never drop individual trials, to avoid cherry-picking the
                test set. Excluded subjects are documented in the report.

    Returns
    -------
    X        : (N, 24) feature matrix
    y        : (N,)    0-based class labels
    subjects : (N,)    subject id strings (e.g. 'S01') for LOSO grouping
    """
    exclude = {s.upper() for s in (exclude or [])}
    X, y, subjects = [], [], []
    txt_files = sorted(glob.glob(os.path.join(data_root, "S*", "S*.txt")))
    if not txt_files:
        raise FileNotFoundError(
            f"No dataset files found under {data_root!r}. "
            f"Expected e.g. {data_root}/S01/S01_1_1.txt")

    print(f"Found {len(txt_files)} files under {data_root}")
    if exclude:
        print(f"Excluding subjects (subject-level, documented): {sorted(exclude)}")
    n_bad = 0
    n_excluded = 0
    for fp in txt_files:
        m = _FNAME_RE.search(os.path.basename(fp))
        if not m:
            n_bad += 1
            continue
        subj = f"S{int(m.group(1)):02d}"
        if subj in exclude:
            n_excluded += 1
            continue
        file_cls = int(m.group(2))
        if file_cls not in FILE_CLASS_TO_LABEL:
            n_bad += 1
            continue
        label = FILE_CLASS_TO_LABEL[file_cls]
        try:
            sig = np.loadtxt(fp)
        except Exception as e:
            print(f"  ! could not read {fp}: {e}")
            n_bad += 1
            continue
        if sig.ndim != 1 or len(sig) < 256:
            n_bad += 1
            continue
        try:
            feats = rich_features(sig)
        except Exception as e:
            print(f"  ! feature extraction failed on {fp}: {e}")
            n_bad += 1
            continue
        X.append(feats)
        y.append(label)
        subjects.append(subj)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    subjects = np.asarray(subjects)
    print(f"Loaded {len(X)} usable samples "
          f"({n_bad} skipped, {n_excluded} from excluded subjects). "
          f"Subjects: {sorted(set(subjects))}")
    # class balance
    for lbl in sorted(set(y)):
        print(f"  class {lbl} ({CLASS_ZH[lbl]}): {(y == lbl).sum()} samples")
    return X, y, subjects


# ---------------------------------------------------------------- #
# Model factory — single source of truth for the architecture
# ---------------------------------------------------------------- #
def build_pipeline(random_state=42):
    scaler = StandardScaler()
    selector = SelectKBest(score_func=f_classif, k=15)
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=32,
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=random_state,
    )
    return scaler, selector, model


def fit_bundle(X_train, y_train, random_state=42):
    """Fit scaler+selector+model and return them as a deployable bundle dict."""
    scaler, selector, model = build_pipeline(random_state)
    Xs = scaler.fit_transform(X_train)
    # SelectKBest needs k <= n_features
    k = min(15, X_train.shape[1])
    selector.set_params(k=k)
    Xk = selector.fit_transform(Xs, y_train)
    model.fit(Xk, y_train)
    return {"scaler": scaler, "selector": selector, "model": model}


def predict_bundle(bundle, X):
    Xs = bundle["scaler"].transform(X)
    Xk = bundle["selector"].transform(Xs)
    return bundle["model"].predict(Xk)


# ---------------------------------------------------------------- #
# LOSO cross-validation
# ---------------------------------------------------------------- #
def run_loso(X, y, subjects, random_state=42):
    uniq_subjects = sorted(set(subjects))
    all_true, all_pred = [], []
    per_subject_acc = {}
    train_times, infer_times = [], []
    loss_curves = []
    cms = []

    print("\n" + "=" * 60)
    print("Leave-One-Subject-Out cross-validation")
    print("=" * 60)
    for held in uniq_subjects:
        test_mask = subjects == held
        train_mask = ~test_mask
        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask], y[test_mask]

        t0 = time.perf_counter()
        bundle = fit_bundle(X_tr, y_tr, random_state)
        t1 = time.perf_counter()
        y_hat = predict_bundle(bundle, X_te)
        t2 = time.perf_counter()

        train_times.append(t1 - t0)
        infer_times.append((t2 - t1) / max(len(X_te), 1))

        acc = accuracy_score(y_te, y_hat)
        per_subject_acc[held] = acc
        all_true.extend(y_te.tolist())
        all_pred.extend(y_hat.tolist())
        cms.append(confusion_matrix(y_te, y_hat, labels=[0, 1, 2]))
        mlp = bundle["model"]
        loss_curves.append(list(getattr(mlp, "loss_curve_", [])))
        print(f"  fold {held}: test n={len(X_te):3d}  acc={acc*100:5.1f}%  "
              f"train={t1-t0:5.2f}s")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    total_cm = np.sum(cms, axis=0)
    return {
        "y_true": all_true,
        "y_pred": all_pred,
        "per_subject_acc": per_subject_acc,
        "train_times": train_times,
        "infer_times": infer_times,
        "loss_curves": loss_curves,
        "total_cm": total_cm,
    }


# ---------------------------------------------------------------- #
# Reporting / figures (Exp-3-style outputs)
# ---------------------------------------------------------------- #
def plot_results_3panel(results, outpath, title="BCI Classifier (Improved 24-feature) - LOSO Results"):
    """
    Produce the same 3-panel figure style as the Exp-3 example (Figure 2):
      [0] per-subject accuracy bar chart (mean line + 0.65 target line)
      [1] aggregated 3x3 confusion matrix heatmap
      [2] training loss curves (one line per fold)
    """
    try:
        import seaborn as sns
        _HAS_SNS = True
    except ImportError:
        _HAS_SNS = False

    subs = sorted(results["per_subject_acc"].keys())
    accs = [results["per_subject_acc"][s] for s in subs]
    mean_acc = float(np.mean(accs))
    total_cm = results["total_cm"]
    loss_curves = results["loss_curves"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(title, fontsize=16)

    # Panel 0 — per-subject accuracy
    axes[0].bar(subs, accs, color="green")
    axes[0].axhline(y=mean_acc, color="r", linestyle="--",
                    label=f"Mean: {mean_acc:.3f}")
    axes[0].axhline(y=0.65, color="blue", linestyle=":", label="Target: 0.65")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Per-subject Accuracy (LOSO)")
    axes[0].legend()
    plt.setp(axes[0].get_xticklabels(), rotation=45, ha="right")

    # Panel 1 — confusion matrix
    tick = ["Relax", "Focus", "Blink"]
    if _HAS_SNS:
        sns.heatmap(total_cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=tick, yticklabels=tick, ax=axes[1])
    else:
        im = axes[1].imshow(total_cm, cmap="Blues")
        axes[1].set_xticks(range(3)); axes[1].set_yticks(range(3))
        axes[1].set_xticklabels(tick); axes[1].set_yticklabels(tick)
        for i in range(3):
            for j in range(3):
                axes[1].text(j, i, str(total_cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=axes[1])
    axes[1].set_title("Aggregated Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    # Panel 2 — loss curves
    for i, loss in enumerate(loss_curves):
        if len(loss) > 0:
            axes[2].plot(loss, label=subs[i])
    axes[2].set_title("Training Loss Curves")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Loss")
    axes[2].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    print(f"  saved {outpath}")


def write_metrics_report(results, outpath):
    y_true = results["y_true"]
    y_pred = results["y_pred"]
    accs = np.array(list(results["per_subject_acc"].values()))
    train_times = np.array(results["train_times"])
    infer_times = np.array(results["infer_times"])

    target_names = [f"{CLASS_EN[i]}({CLASS_ZH[i]})" for i in [0, 1, 2]]
    report = classification_report(y_true, y_pred, labels=[0, 1, 2],
                                   target_names=target_names, digits=3,
                                   zero_division=0)
    overall_acc = accuracy_score(y_true, y_pred)

    lines = []
    lines.append("=" * 60)
    lines.append("Task 1 — EEG Classification — LOSO Results")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Subjects (folds)      : {len(accs)}")
    lines.append(f"Total test samples    : {len(y_true)}")
    lines.append("")
    lines.append(f"Mean LOSO accuracy    : {accs.mean()*100:.1f}% "
                 f"± {accs.std()*100:.1f}%")
    lines.append(f"Pooled accuracy       : {overall_acc*100:.1f}%")
    lines.append(f"Min / Max fold acc    : {accs.min()*100:.1f}% / "
                 f"{accs.max()*100:.1f}%")
    lines.append("")
    lines.append(f"Avg training time/fold: {train_times.mean():.2f}s "
                 f"(total {train_times.sum():.1f}s over {len(train_times)} folds)")
    lines.append(f"Avg inference time    : {infer_times.mean()*1000:.3f} ms / sample")
    lines.append("")
    lines.append("Per-class precision / recall / F1:")
    lines.append(report)
    lines.append("")
    lines.append("Per-subject accuracy:")
    for s in sorted(results["per_subject_acc"]):
        lines.append(f"  {s}: {results['per_subject_acc'][s]*100:.1f}%")

    text = "\n".join(lines)
    with open(outpath, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"\n  saved {outpath}")


# ---------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True,
                    help="path to dataset root containing S01..S18 folders")
    ap.add_argument("--outdir", default="./report_outputs",
                    help="where to write figures / report / model.pkl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=None, metavar="SUBJ",
                    help="subject ids to exclude entirely, e.g. --exclude S09 S13 S14")
    ap.add_argument("--no_deploy_model", action="store_true",
                    help="skip re-fitting a model on all subjects")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    X, y, subjects = load_dataset(args.data_root, exclude=args.exclude)

    results = run_loso(X, y, subjects, random_state=args.seed)

    n_subj = len(set(subjects))
    title = f"BCI Classifier (Improved 24-feature) - LOSO Results ({n_subj} subjects"
    if args.exclude:
        title += f", excl. {','.join(s.upper() for s in args.exclude)}"
    title += ")"

    print("\nGenerating report outputs...")
    plot_results_3panel(results,
                        os.path.join(args.outdir, "bci_results_loso.png"),
                        title=title)
    write_metrics_report(results,
                         os.path.join(args.outdir, "metrics_report.txt"))

    if not args.no_deploy_model:
        print("\nRe-fitting deployment model on retained subjects...")
        bundle = fit_bundle(X, y, random_state=args.seed)
        model_path = os.path.join(args.outdir, "model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(bundle, f)
        print(f"  saved {model_path}  "
              f"(scaler + SelectKBest(k={bundle['selector'].get_params()['k']}) + "
              f"MLP{bundle['model'].hidden_layer_sizes})")
        print("  -> copy this over final/model.pkl to deploy with reader.py")


if __name__ == "__main__":
    main()
