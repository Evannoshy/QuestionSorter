"""
main.py — FastAPI backend for Exam Scanner AI
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pdf2image import convert_from_path
from pathlib import Path
import hashlib
import shutil
import logging

from ocr_service import extract_text_and_boxes
from segmentation_service import segment_and_crop
from llm_service import classify_question_topic, REJECT_LABEL

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("exam_scanner")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Exam Scanner AI",
    description="OCR + Vision-AI pipeline for SEAB O-Level Additional Mathematics papers.",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:3002",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:3002",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
SORTED_DIR = UPLOAD_DIR / "sorted"
SORTED_DIR.mkdir(exist_ok=True)

# SECURITY: Only serve files from the sorted/ subdirectory, NOT raw PDFs or page PNGs.
# This prevents uploaded PDFs and intermediate processing files from being publicly accessible.
app.mount("/uploads/sorted", StaticFiles(directory=str(SORTED_DIR)), name="sorted")

MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTS = {".pdf", ".png", ".jpg", ".jpeg"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_upload_path(filename: str) -> Path:
    """Resolve filename safely within UPLOAD_DIR. Raises 400 on traversal attempt."""
    # Strip ALL directory components - only allow bare filenames
    safe = Path(filename).name
    if not safe or safe in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    resolved = (UPLOAD_DIR / safe).resolve()
    if not str(resolved).startswith(str(UPLOAD_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return resolved


def _content_hash(data: bytes, ext: str) -> str:
    return hashlib.md5(data).hexdigest() + ext


def _sanitize_topic(topic: str) -> str:
    """Make topic name safe for directory use."""
    for ch, rep in [(":", " -"), ("/", "-"), ("&", "and"), ("\\", "-"), ("<", ""), (">", ""), ("|", ""), ("?", ""), ("*", "")]:
        topic = topic.replace(ch, rep)
    return topic.strip()[:80]  # Cap length


def _cleanup(filename: str) -> None:
    """Delete temporary per-page PNGs and crop directories after pipeline finishes."""
    for entry in list(UPLOAD_DIR.iterdir()):
        # Delete page PNGs: {filename}_page_*.png
        if entry.is_file() and entry.name.startswith(f"{filename}_page_") and entry.suffix == ".png":
            entry.unlink(missing_ok=True)
            log.info(f"Cleaned up temp PNG: {entry.name}")
        # Delete crop dirs: {filename}_crops* (including non-empty dirs from failed runs)
        if entry.is_dir() and entry.name.startswith(f"{filename}_crops"):
            shutil.rmtree(str(entry), ignore_errors=True)
            log.info(f"Cleaned up crop dir: {entry.name}")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "2.1.0"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or image. Validates file type and size.
    File is renamed to its MD5 content hash to prevent collisions and traversal.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
        )

    content = await file.read()

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")

    hashed_name = _content_hash(content, ext)
    dest = UPLOAD_DIR / hashed_name
    dest.write_bytes(content)
    log.info(f"Uploaded: {file.filename} -> {hashed_name} ({len(content)} bytes)")

    return {
        "filename": hashed_name,
        "original_filename": file.filename,
        "message": "Uploaded successfully.",
        "size_mb": round(len(content) / 1_048_576, 2),
    }


@app.post("/process/{filename}")
async def process_document(filename: str):
    """
    Full pipeline:
      1. Convert PDF pages → PNG at 300 DPI
      2. OCR each page → bounding boxes
      3. Segment page → question crops  (skips non-question pages automatically)
      4. VLM classifies each crop → topic label (gate + classify, two stages)
      5. Move accepted crops into uploads/sorted/{topic}/
      6. Clean up all temp files
      7. Return classified crops with metadata
    """
    file_path = _safe_upload_path(filename)

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found. Please upload first.")

    ext = file_path.suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Cannot process file type '{ext}'.")

    raw_crops: list[dict] = []

    # ── 1-3: Render → OCR → Segment ─────────────────────────────────────────
    if ext == ".pdf":
        try:
            pages = convert_from_path(str(file_path), dpi=400)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not render PDF: {exc}")

        log.info(f"Processing PDF: {filename} ({len(pages)} pages)")

        for idx, page_img in enumerate(pages):
            page_path = UPLOAD_DIR / f"{filename}_page_{idx}.png"
            page_img.save(str(page_path), "PNG")

            ocr_data = extract_text_and_boxes(str(page_path))

            # Skip pages that are clearly not readable exam question pages.
            # Strategy: compute average OCR confidence. Real text pages score >40.
            # Formula sheets, rotated pages, or blank pages score very low.
            if ocr_data:
                avg_conf = sum(b["confidence"] for b in ocr_data) / len(ocr_data)
            else:
                avg_conf = 0

            if len(ocr_data) < 5 or avg_conf < 40:
                log.info(f"  Page {idx}: SKIPPED (blocks={len(ocr_data)}, avg_conf={avg_conf:.1f})")
                page_path.unlink(missing_ok=True)
                continue

            crops_dir = UPLOAD_DIR / f"{filename}_crops_page_{idx}"
            page_crops = segment_and_crop(str(page_path), ocr_data, str(crops_dir))

            log.info(f"  Page {idx}: {len(ocr_data)} OCR blocks → {len(page_crops)} crops")
            raw_crops.extend(page_crops)

    elif ext in {".png", ".jpg", ".jpeg"}:
        ocr_data = extract_text_and_boxes(str(file_path))
        crops_dir = UPLOAD_DIR / f"{filename}_crops"
        raw_crops = segment_and_crop(str(file_path), ocr_data, str(crops_dir))

    # ── 4-5: Classify + sort ─────────────────────────────────────────────────
    accepted: list[dict] = []

    for crop in raw_crops:
        crop_path = Path(crop["file_path"])
        if not crop_path.exists():
            log.warning(f"Crop file missing: {crop_path}")
            continue

        result = classify_question_topic(str(crop_path), crop.get("extracted_text", ""))
        topic = result["topic"]
        log.info(f"  Q{crop['label']}: classified as '{topic}' (raw='{result.get('raw_answer','')}')")

        if topic == REJECT_LABEL:
            crop_path.unlink(missing_ok=True)
            continue

        topic_dir = SORTED_DIR / _sanitize_topic(topic)
        topic_dir.mkdir(exist_ok=True)

        dest = topic_dir / f"{filename}_{crop_path.name}"

        # Deduplicate filenames with counter suffix
        counter = 1
        while dest.exists():
            dest = topic_dir / f"{filename}_{crop_path.stem}_{counter}{crop_path.suffix}"
            counter += 1

        shutil.move(str(crop_path), str(dest))

        accepted.append({
            "label": crop["label"],
            "file_path": str(dest),
            "extracted_text": crop.get("extracted_text", ""),
            "sorted_topic": topic,
            "classification": result,
        })

    # ── 6: Clean up all temp files ───────────────────────────────────────────
    _cleanup(filename)

    log.info(f"Pipeline complete: {len(accepted)}/{len(raw_crops)} crops accepted")

    return {
        "status": "success",
        "questions_found": len(accepted),
        "crops": accepted,
    }
