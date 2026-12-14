#!/usr/bin/env python3
"""Evaluate the single-class "ball" detector with COCO-style AP.

Inputs (under evaluation/data/):
  test.json / val.json               COCO-format ground truth
  test_pred.json / val_pred.json     list of {score, category_id, bbox, image_id}

Output:
  evaluation/metrics.json
  console table

Only the Python standard library is required.
"""

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MODEL_NAME = "best_AnchorBaseDet_can2_5_n_20260731011647.kmodel"

IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]
CONF_THRESHOLD = 0.4


def box_iou(a, b):
    """IoU for boxes in [x, y, w, h] format."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def load_gt(path):
    gt = json.loads(path.read_text(encoding="utf-8"))
    gt_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        if ann.get("ignore", 0) == 0 and ann.get("iscrowd", 0) == 0:
            gt_by_image[ann["image_id"]].append(ann)
    return gt, gt_by_image


def precision_recall_at(gt_by_image, predictions, conf, iou_thr):
    tp = fp = fn = 0
    for image_id, gts in gt_by_image.items():
        matched = [False] * len(gts)
        for pred in sorted(
            (p for p in predictions
             if p["image_id"] == image_id and p["score"] >= conf),
            key=lambda p: -p["score"],
        ):
            best_iou, best_j = 0.0, -1
            for j, gt in enumerate(gts):
                if matched[j]:
                    continue
                value = box_iou(pred["bbox"], gt["bbox"])
                if value > best_iou:
                    best_iou, best_j = value, j
            if best_iou >= iou_thr and best_j >= 0:
                matched[best_j] = True
                tp += 1
            else:
                fp += 1
        fn += sum(1 for m in matched if not m)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "conf_threshold": conf,
        "iou_threshold": iou_thr,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate(gt_path, pred_path):
    gt, gt_by_image = load_gt(gt_path)
    predictions = json.loads(pred_path.read_text(encoding="utf-8"))
    n_gt = sum(len(v) for v in gt_by_image.values())

    # Single class: all predictions are matched against all GT boxes.
    predictions = sorted(predictions, key=lambda p: -p["score"])
    per_iou = {}
    aps = []

    for iou_thr in IOU_THRESHOLDS:
        matched = {image_id: [False] * len(gts)
                   for image_id, gts in gt_by_image.items()}
        tp_flags, fp_flags = [], []

        for pred in predictions:
            image_id = pred["image_id"]
            gts = gt_by_image.get(image_id, [])
            image_matched = matched.get(image_id, [])
            best_iou, best_j = 0.0, -1
            for j, gt_box in enumerate(gts):
                if image_matched[j]:
                    continue
                value = box_iou(pred["bbox"], gt_box["bbox"])
                if value > best_iou:
                    best_iou, best_j = value, j
            if best_iou >= iou_thr and best_j >= 0:
                image_matched[best_j] = True
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        tp = fp = 0
        recalls, precisions = [], []
        for t, f in zip(tp_flags, fp_flags):
            tp += t
            fp += f
            recalls.append(tp / n_gt if n_gt else 0.0)
            precisions.append(tp / (tp + fp) if tp + fp else 0.0)

        # 101-point interpolated AP (COCO-style).
        ap_101 = 0.0
        for i in range(101):
            recall_threshold = i / 100.0
            best_precision = max(
                (p for r, p in zip(recalls, precisions)
                 if r >= recall_threshold),
                default=0.0,
            )
            ap_101 += best_precision
        ap_101 /= 101.0

        per_iou[f"{iou_thr:.2f}"] = ap_101
        aps.append(ap_101)

    return {
        "n_images": len(gt["images"]),
        "n_gt": n_gt,
        "n_predictions": len(predictions),
        "mAP50": per_iou["0.50"],
        "mAP50_95": sum(aps) / len(aps),
        "precision_recall_at_conf0.4": precision_recall_at(
            gt_by_image, predictions, CONF_THRESHOLD, 0.5
        ),
        "per_iou_ap": per_iou,
    }


def main():
    results = {
        "model": MODEL_NAME,
        "metric": "COCO-style AP, single class 'ball', 101-point interpolation",
        "test": evaluate(DATA_DIR / "test.json", DATA_DIR / "test_pred.json"),
        "val": evaluate(DATA_DIR / "val.json", DATA_DIR / "val_pred.json"),
        "note": (
            "test and val each contain 14 images from the final v3 dataset; "
            "prediction files were exported by AICube for the final model."
        ),
    }

    out_path = HERE / "metrics.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for split in ("test", "val"):
        r = results[split]
        pr = r["precision_recall_at_conf0.4"]
        print(
            f"{split}: images={r['n_images']} gt={r['n_gt']} "
            f"mAP50={r['mAP50']:.4f} mAP50-95={r['mAP50_95']:.4f} "
            f"P@0.4={pr['precision']:.4f} R@0.4={pr['recall']:.4f}"
        )
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
