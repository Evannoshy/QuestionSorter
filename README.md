# QuestionSorter — Exam Scanner AI

An OCR + Vision-Language document intelligence pipeline built with **FastAPI**, **OpenCV**, **Tesseract OCR**, and **PyTorch / Hugging Face Transformers (`vikhyatk/moondream2`)** to segment and classify SEAB O-Level Additional Mathematics (Syllabus 4049) exam papers by topic.

## Pipeline Architecture

1. **PDF / Image Ingestion (`POST /upload`)**: Validates file extension (`.pdf`, `.png`, `.jpg`, `.jpeg`) and 50 MB size limit; stores files under content-hashed names to prevent path traversal.
2. **Preprocessing & OCR (`ocr_service.py`)**: Converts PDF pages (`400 DPI` via `pdf2image`), applies OpenCV adaptive Gaussian thresholding, and extracts word-level bounding boxes with Tesseract (`--psm 11 --oem 1`).
3. **Question Segmentation (`segmentation_service.py`)**: Groups OCR tokens into horizontal lines, detects main question markers in the left margin, and crops individual questions while skipping low-confidence non-question pages.
4. **Two-Stage VLM + Keyword Classification (`llm_service.py`)**: Combines a `moondream2` Vision-Language gate and description pass with syllabus keyword scoring across all 10 Syllabus 4049 topics, saving sorted crops under `uploads/sorted/{topic}/`.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Docker
- **Computer Vision & OCR:** OpenCV, Pillow, Tesseract (`pytesseract`), `pdf2image`
- **ML / VLM:** PyTorch, Hugging Face `transformers` (`vikhyatk/moondream2`)
- **Frontend:** TypeScript (`frontend/`)

## Endpoints

- `GET /health` — Service health & version (`2.1.0`)
- `POST /upload` — Upload an exam PDF or image
- `POST /process/{filename}` — Run OCR, segmentation, and syllabus topic sorting

## Run Locally or via Docker

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Or build with the included `Dockerfile`:

```bash
docker build -t questionsorter .
docker run -p 8000:8000 questionsorter
```