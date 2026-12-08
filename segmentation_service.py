import cv2
import os
import re
from pathlib import Path


def segment_and_crop(image_path: str, ocr_results: list, output_dir: str) -> list:
    """
    Segments an exam page image into individual question crops.

    Algorithm:
    1. Group OCR blocks into horizontal lines (within LINE_TOLERANCE px vertically).
    2. For each line, check if the leftmost token in the left margin is a main
       question number (e.g. "1", "2.", "Q3") followed by text on the same line.
    3. Crop from each question start to the next question start (or page bottom).
    4. Skip crops that are too small or have no text content.
    """
    os.makedirs(output_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = img.shape[:2]

    if not ocr_results:
        return []

    # ── Step 1: Group blocks into lines ──────────────────────────────────────
    # Sort by top coordinate then left
    blocks = sorted(ocr_results, key=lambda b: (b['top'], b['left']))

    LINE_TOLERANCE = 18  # px — blocks within this vertical range = same line
    lines = []
    current_line: list = []
    current_y = -9999

    for block in blocks:
        if abs(block['top'] - current_y) > LINE_TOLERANCE:
            if current_line:
                lines.append(sorted(current_line, key=lambda b: b['left']))
            current_line = [block]
            current_y = block['top']
        else:
            current_line.append(block)

    if current_line:
        lines.append(sorted(current_line, key=lambda b: b['left']))

    # ── Step 2: Detect main question number lines ─────────────────────────────
    # Pattern: standalone integer 1-30 with optional trailing . ) :
    # Must be the leftmost token on the line AND within the left 35% of page
    Q_NUM_RE = re.compile(r'^\(?Q?(\d{1,2})[.):]?\)?$', re.IGNORECASE)
    MARGIN_THRESHOLD = width * 0.35

    question_markers: list[dict] = []

    for line in lines:
        if not line:
            continue
        first = line[0]
        text = first['text'].strip()
        left = first['left']

        if left > MARGIN_THRESHOLD:
            continue

        m = Q_NUM_RE.match(text)
        if not m:
            continue

        q_num = int(m.group(1))
        if not (1 <= q_num <= 30):
            continue

        # Require at least one more text block on the same line
        # (prevents matching isolated page numbers, table cells, etc.)
        if len(line) < 2:
            continue

        question_markers.append({
            'q_num': q_num,
            'y_start': first['top'],
            'label': str(q_num),
        })

    if not question_markers:
        return []

    # ── Step 3: Deduplicate by question number (keep first occurrence) ────────
    question_markers.sort(key=lambda x: x['y_start'])
    seen: set = set()
    deduped = []
    for m in question_markers:
        if m['q_num'] not in seen:
            seen.add(m['q_num'])
            deduped.append(m)
    question_markers = deduped

    # ── Step 4: Remove markers too close together (sub-question false positives)
    MIN_VERTICAL_GAP = 60  # px
    filtered = []
    for m in question_markers:
        if not filtered or (m['y_start'] - filtered[-1]['y_start']) > MIN_VERTICAL_GAP:
            filtered.append(m)
    question_markers = filtered

    # ── Step 5: Crop ─────────────────────────────────────────────────────────
    PADDING_TOP = 55    # px above question number (scaled for 400 DPI)
    MIN_CROP_HEIGHT = 120  # px — discard tiny slivers (scaled for 400 DPI)

    crops = []

    for i, marker in enumerate(question_markers):
        y_top = max(0, marker['y_start'] - PADDING_TOP)
        y_bot = question_markers[i + 1]['y_start'] if i + 1 < len(question_markers) else height

        if y_bot - y_top < MIN_CROP_HEIGHT:
            continue

        crop_img = img[y_top:y_bot, 0:width]
        out_name = f"q_{marker['label']}_{i}.png"
        out_path = str(Path(output_dir) / out_name)
        cv2.imwrite(out_path, crop_img)

        # Collect text blocks that fall within this crop
        text_parts = [
            b['text'].strip()
            for b in ocr_results
            if y_top <= b['top'] < y_bot and b['text'].strip()
        ]

        crops.append({
            'label': marker['label'],
            'file_path': out_path,
            'extracted_text': ' '.join(text_parts),
            'bbox': [0, y_top, width, y_bot],
        })

    return crops
