"""Measure the saved model on the test split and write reports/.

    python -m scripts.evaluate --data data

The threshold comes from metadata.json, where training stored it after choosing it on
validation data. Nothing is tuned here.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from model.dataset import load_split
from model.evaluation import classification_metrics, grouped_confidence_intervals
from model.gradcam import GradCam, render
from model.inference import Inspector

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY = "#1f5fa8", "#c0392b", "#8a939c"
LABELS = {
    "recall": "Defect recall",
    "false_acceptance_rate": "False acceptance rate (defects passed)",
    "false_rejection_rate": "False rejection rate (good products rejected)",
    "precision": "Precision",
    "specificity": "Specificity",
    "f1": "F1 score",
    "accuracy": "Accuracy",
    "roc_auc": "ROC-AUC (0 to 1)",
}


def read_manifest(root: Path) -> dict[str, dict]:
    path = root / "manifest.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["file"]: row for row in csv.DictReader(handle)}


def localisation(cam: GradCam, paths, images, scores, threshold, masks: Path) -> dict | None:
    """Does the Grad-CAM peak land on the labelled defect? Caught defects only."""
    hits, areas = [], []
    for path, image, score in zip(paths, images, scores, strict=True):
        mask_path = masks / f"{path.stem}.png"
        if score < threshold or not mask_path.exists():
            continue
        heatmap, _ = cam(image)
        n = heatmap.shape[0]
        # A cell counts as defective if any labelled pixel falls inside it.
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            continue
        cells = np.zeros((n, n), bool)
        cells[rows * n // mask.shape[0], cols * n // mask.shape[1]] = True
        hits.append(bool(cells[np.unravel_index(heatmap.argmax(), heatmap.shape)]))
        areas.append(cells.mean())
    if not hits:
        return None
    return {
        "images": len(hits),
        "peak_on_defect": float(np.mean(hits)),
        "expected_by_chance": float(np.mean(areas)),
    }


def plot_results(labels, scores, threshold, metrics, output: Path) -> None:
    c = metrics["confusion"]
    table = np.array(
        [[c["defect_caught"], c["defect_missed"]], [c["good_rejected"], c["good_accepted"]]]
    )
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(table / table.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.3)
    for (i, j), value in np.ndenumerate(table):
        share = value / table[i].sum()
        ax.text(j, i, f"{value}\n{share:.0%}", ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Rejected (FAIL)", "Accepted (PASS)"])
    ax.set_yticks([0, 1], ["Defective", "Good"])
    ax.set_ylabel("Actual")
    ax.set_title(f"Test set, {len(labels)} photos")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    cuts = np.r_[np.inf, np.sort(scores)[::-1]]
    tpr = [(scores[labels == 1] >= t).mean() for t in cuts]
    fpr = [(scores[labels == 0] >= t).mean() for t in cuts]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color=BLUE, lw=2)
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    point = (metrics["false_rejection_rate"], metrics["recall"])
    ax.plot(*point, "o", color=RED, ms=8)
    ax.annotate("operating point", point, xytext=(12, -14), textcoords="offset points", color=RED)
    ax.set_xlabel("Good products rejected")
    ax.set_ylabel("Defects caught")
    ax.set_title(f"ROC-AUC {metrics['roc_auc']:.3f} on the test set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "roc_curve.png", dpi=150)
    plt.close(fig)


def plot_history(path: Path, output: Path) -> None:
    if not path.exists():
        return
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(r["epoch"]) for r in rows]
    boundary = sum(r["phase"] == "head" for r in rows) + 0.5
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, [float(r["loss"]) for r in rows], color=BLUE)
    axes[0].set_title("Training loss (image + patch)")
    axes[1].plot(epochs, [float(r["val_auc"]) for r in rows], color=RED)
    axes[1].set_title("Validation ROC-AUC")
    for ax in axes:
        ax.axvline(boundary, color=GREY, ls="--", lw=1)
        ax.set_xlabel("Epoch (dashed line: fine-tuning starts)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "training_history.png", dpi=150)
    plt.close(fig)


def plot_examples(inspector: Inspector, paths, labels, scores, output: Path) -> None:
    """Strongest catch, then the median catch, a missed defect and a false alarm."""
    t = inspector.threshold
    caught = sorted(np.flatnonzero((labels == 1) & (scores >= t)), key=lambda i: -scores[i])
    missed = np.flatnonzero((labels == 1) & (scores < t))
    rejected = np.flatnonzero((labels == 0) & (scores >= t))
    picks = []
    if caught:
        picks += [("Defect caught", caught[0]), ("Defect caught", caught[len(caught) // 2])]
    if len(missed):
        picks.append(("Defect missed", missed[0]))
    if len(rejected):
        picks.append(("Good product rejected", rejected[0]))
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 2, figsize=(7, 2.6 * len(picks)), squeeze=False)
    for (title, index), row in zip(picks, axes, strict=True):
        with Image.open(paths[index]) as image:
            rgb = image.convert("RGB")
        prediction, heatmap, _ = inspector.explain(rgb)
        pictures = render(rgb, heatmap)
        row[0].imshow(pictures["original"])
        row[0].set_title(title, fontsize=10)
        row[1].imshow(pictures["overlay"])
        row[1].set_title(f"Grad-CAM, defect score {prediction.p_defective:.0%}", fontsize=10)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "gradcam_examples.png", dpi=130)
    plt.close(fig)


def summary(report: dict) -> str:
    c = report["metrics"]["confusion"]
    by_product = report["intervals_by_product"]
    lines = [
        "# Evaluation summary",
        "",
        f"Model `{report['model_version']}` on the test split of {report['dataset']}: "
        f"{report['images']} photos of {report['products']} "
        f"{'separate tiles' if by_product else 'products (no product ids were available)'}.",
        "",
        "| Metric | Test result | 95% interval |",
        "|---|---|---|",
    ]
    for key, label in LABELS.items():
        value, (low, high) = report["metrics"][key], report["confidence_intervals"][key]
        if key == "roc_auc":
            lines.append(f"| {label} | {value:.3f} | {low:.3f} to {high:.3f} |")
        else:
            lines.append(f"| {label} | {value:.1%} | {low:.1%} to {high:.1%} |")
    lines += [
        "",
        f"Of {c['defect_caught'] + c['defect_missed']} defective photos, {c['defect_caught']} "
        f"were caught and {c['defect_missed']} were missed. Of "
        f"{c['good_rejected'] + c['good_accepted']} good photos, {c['good_rejected']} were "
        "wrongly rejected.",
        "",
        (
            "Intervals resample whole tiles, because photos of one tile are not independent. "
            if by_product
            else "Intervals treat every photo as a separate product. "
        )
        + "The threshold was chosen on validation data.",
    ]
    if report["recall_by_defect"]:
        lines += ["", "| Defect type | Caught | Photos | Tiles |", "|---|---|---|---|"]
        for name, row in report["recall_by_defect"].items():
            lines.append(f"| {name} | {row['caught']} | {row['images']} | {row['products']} |")
    cam = report["gradcam_localisation"]
    if cam:
        lines += [
            "",
            f"Grad-CAM check on {cam['images']} caught defects with a labelled mask: the hottest "
            f"cell was on the defect in {cam['peak_on_defect']:.0%} of them. Picking a cell at "
            f"random would score {cam['expected_by_chance']:.0%}.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("saved_model"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    inspector = Inspector(args.model_dir)
    paths, images, labels = load_split(args.data, "test", inspector.size)
    scores = inspector.model.predict(images, batch_size=32, verbose=0)[:, 0]
    manifest = read_manifest(args.data)
    rows = [manifest.get(p.relative_to(args.data).as_posix(), {}) for p in paths]
    groups = np.array([r.get("tile_id", p.name) for r, p in zip(rows, paths, strict=True)])
    defects = np.array([r.get("defect_type", "") for r in rows])
    metrics = classification_metrics(labels, scores, inspector.threshold)

    by_defect = {}
    for name in sorted(set(defects[labels == 1]) - {""}):
        chosen = defects == name
        by_defect[name] = {
            "caught": int((scores[chosen] >= inspector.threshold).sum()),
            "images": int(chosen.sum()),
            "products": len(set(groups[chosen])),
        }
    report = {
        "model_version": inspector.metadata["model_version"],
        "dataset": inspector.metadata["dataset"],
        "synthetic": (args.data / "SYNTHETIC.json").exists(),
        "images": len(labels),
        "products": len(set(groups)),
        "intervals_by_product": bool(manifest),
        "threshold": inspector.threshold,
        "metrics": metrics,
        "confidence_intervals": grouped_confidence_intervals(
            labels, scores, groups, inspector.threshold
        ),
        "recall_by_defect": by_defect,
        "gradcam_localisation": localisation(
            GradCam(inspector.model),
            paths,
            images,
            scores,
            inspector.threshold,
            args.data / "masks",
        ),
    }
    (args.output / "classification_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "evaluation_summary.md").write_text(summary(report))
    with (args.output / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "tile_id", "defect_type", "actual", "defect_score", "decision"])
        for path, tile, defect, label, score in zip(
            paths, groups, defects, labels, scores, strict=True
        ):
            decision = "FAIL" if score >= inspector.threshold else "PASS"
            actual = "defective" if label else "good"
            writer.writerow([path.name, tile, defect, actual, f"{score:.5f}", decision])
    plot_results(labels, scores, inspector.threshold, metrics, args.output)
    plot_history(args.model_dir / "training_history.csv", args.output)
    plot_examples(inspector, paths, labels, scores, args.output)

    # The API shows these figures next to every result.
    keys = ("images", "products", "synthetic", "metrics", "confidence_intervals")
    inspector.metadata["test_metrics"] = {k: report[k] for k in keys}
    metadata_path = args.model_dir / "metadata.json"
    metadata_path.write_text(json.dumps(inspector.metadata, indent=2) + "\n")
    print(summary(report))


if __name__ == "__main__":
    main()
