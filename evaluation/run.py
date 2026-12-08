"""Run the real OCR and cropping code on a small labelled fixture set."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

from PIL import Image, ImageDraw
import pytesseract

from evaluation.fixtures import ROOT, get_font, make_fixtures
from ocr_service import extract_text_and_boxes
from segmentation_service import segment_and_crop


def intersection_over_union(first, second):
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    area_a = (first[2] - first[0]) * (first[3] - first[1])
    area_b = (second[2] - second[0]) * (second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def score_crops(expected, predicted, threshold=0.5):
    candidates = []
    for i, truth in enumerate(expected):
        for j, crop in enumerate(predicted):
            iou = intersection_over_union(truth["bbox"], crop["bbox"])
            if truth["label"] == crop["label"] and iou >= threshold:
                candidates.append((iou, i, j))
    matched_truth, matched_predictions = set(), set()
    matches = []
    for iou, i, j in sorted(candidates, reverse=True):
        if i not in matched_truth and j not in matched_predictions:
            matched_truth.add(i)
            matched_predictions.add(j)
            matches.append({"label": expected[i]["label"], "iou": iou})
    tp = len(matches)
    return {"true_positive": tp, "false_positive": len(predicted) - tp, "false_negative": len(expected) - tp, "matches": matches}


def word_errors(reference, actual):
    # Lowercase and split on whitespace. Punctuation and math notation are retained.
    reference, actual = reference.lower().split(), actual.lower().split()
    previous = list(range(len(actual) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, candidate in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (word != candidate)))
        previous = current
    return previous[-1], len(reference)


def preview(case, crops, destination):
    font, _ = get_font(22)
    source = Image.open(case["image"]).convert("RGB")
    annotated = source.copy()
    draw = ImageDraw.Draw(annotated)
    for truth in case["expected"]:
        draw.rectangle(truth["bbox"], outline="#15803d", width=7)
    for crop in crops:
        draw.rectangle(crop["bbox"], outline="#dc2626", width=4)
    annotated.thumbnail((580, 760))
    sheet = Image.new("RGB", (1200, 850), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 15), case["id"] + ": input and returned crops", fill="black", font=font)
    draw.text((20, 50), "Green: labelled regions. Red: predicted regions.", fill="black", font=font)
    sheet.paste(annotated, (10, 90))
    top = 90
    if not crops:
        draw.text((620, top), "No crops returned.", fill="black", font=font)
    for crop in crops[:5]:
        image = Image.open(crop["file_path"]).convert("RGB")
        image.thumbnail((560, 120))
        draw.text((620, top), "Question " + crop["label"], fill="black", font=font)
        sheet.paste(image, (620, top + 28))
        top += 148
    sheet.save(destination)


def run(output):
    if shutil.which(pytesseract.pytesseract.tesseract_cmd) is None:
        raise RuntimeError("Tesseract is required. Install tesseract-ocr and put it on PATH.")
    output = Path(output)
    cases, font = make_fixtures(output / "inputs")
    rows = []
    totals = Counter()
    for case in cases:
        started = time.perf_counter()
        tokens = extract_text_and_boxes(case["image"])
        ocr_end = time.perf_counter()
        crops = segment_and_crop(case["image"], tokens, str(output / "crops" / case["id"]))
        ended = time.perf_counter()
        scoring = score_crops(case["expected"], crops)
        errors, reference_words = word_errors(case["expected_text"], " ".join(token["text"] for token in tokens))
        for key in ["true_positive", "false_positive", "false_negative"]:
            totals[key] += scoring[key]
        totals["word_errors"] += errors
        totals["reference_words"] += reference_words
        rows.append({"id": case["id"], "description": case["description"], "kind": case["kind"], "input_sha256": case["image_sha256"], "expected": case["expected"], "predicted": [{key: crop[key] for key in ["label", "bbox", "extracted_text"]} for crop in crops], "ocr_text": " ".join(token["text"] for token in tokens), "ocr_ms": (ocr_end - started) * 1000, "segmentation_ms": (ended - ocr_end) * 1000, "word_errors": errors, "reference_words": reference_words, **scoring})
        if case["id"] in ["single-column", "existing-test-image", "two-columns"]:
            preview(case, crops, output / (case["id"] + ".png"))
        print(case["id"], "expected", len(case["expected"]), "returned", len(crops), "matched", scoring["true_positive"])
    tp, fp, fn = [totals[key] for key in ["true_positive", "false_positive", "false_negative"]]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ["ocr_service.py", "segmentation_service.py", "evaluation/fixtures.py", "evaluation/run.py"]}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {"fixture_version": 1, "scope": "OCR and main-question cropping only. No VLM inference, topic accuracy, PDF rendering, or HTTP endpoint latency is measured.", "matching": "Same question label and region IoU >= 0.5; one-to-one greedy matching by descending IoU. Ground truth is the allocated question region, including its surrounding space.", "word_error_rate_definition": "Corpus edit distance after lowercasing and whitespace tokenization, with punctuation retained; no mathematical-equivalence normalization.", "source_commit": commit, "source_sha256": source_hashes, "runtime": {"python": platform.python_version(), "platform": platform.platform(), "tesseract": str(pytesseract.get_tesseract_version()).splitlines()[0], "font": font, "packages": {name: importlib.metadata.version(name) for name in ["numpy", "opencv-python-headless", "Pillow", "pytesseract"]}}, "summary": {"pages": len(cases), "synthetic_pages": 9, "existing_fixture_pages": 1, "expected_questions": tp + fn, "predicted_questions": tp + fp, "true_positive": tp, "false_positive": fp, "false_negative": fn, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "word_error_rate": totals["word_errors"] / totals["reference_words"], "mean_ocr_ms": sum(row["ocr_ms"] for row in rows) / len(rows), "mean_segmentation_ms": sum(row["segmentation_ms"] for row in rows) / len(rows)}, "cases": rows}
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "output")
    run(parser.parse_args().output)
