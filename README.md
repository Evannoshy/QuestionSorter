# QuestionSorter

A prototype for finding questions in exam-page images and sorting the resulting crops by topic. It uses Tesseract for OCR, layout rules for cropping, and a local Moondream2 model for classification.

## Evaluation

The repository now has a small labelled OCR/segmentation evaluation: nine original synthetic page layouts and the existing `test_exam.jpg`. It includes ordinary single-column pages, attached question numbers, subparts, two columns, a continuation page, blur, and a formula-sheet negative case.

Run it with:

```bash
python -m pip install -r requirements-eval.txt
python -m evaluation.run --output evaluation/output
```

Tesseract and either DejaVu Sans or Arial must be installed. On Ubuntu:

```bash
sudo apt-get install tesseract-ocr fonts-dejavu-core
```

The output contains per-page predictions, precision/recall/F1, OCR word error rate, stage timings, source/input hashes, and example images. A crop counts as correct when its question number matches and its region overlaps the labelled region with IoU at least 0.5. Matching is one-to-one.

The first run matched 8 of 27 labelled questions: 53.3% precision, 29.6% recall, and 38.1% F1. Clean single-column pages worked, but several other layouts failed. [Results, crop images, and failure notes](docs/evaluation/README.md) show what happened.

These fixtures test OCR and cropping. They do not measure VLM topic accuracy or real exam-paper performance. The classifier and model weights are not loaded by this evaluation.

## Processing

1. `POST /upload` accepts PDF or image files up to 50 MB and gives them content-hashed filenames.
2. PDFs are rendered at 400 DPI. `ocr_service.py` extracts words and bounding boxes with Tesseract's sparse-text mode.
3. `segmentation_service.py` looks for main question numbers near the left margin and crops from one question to the next.
4. `llm_service.py` combines a VLM gate, content description, direct topic prediction, and keyword scores across the ten syllabus topics.

There is an adaptive-threshold helper in `ocr_service.py`, but the current OCR call uses the original image. The cropping rules assume a mainly single-column layout and rely on repeated question markers.

## Run the app

The full app needs Python, Tesseract, Poppler for PDF rendering, and the local model dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1` instead. Starting the app loads the model weights; that can require a download and substantial memory. Component tests do not need those weights.

Or use Docker:

```bash
docker build -t questionsorter .
docker run -p 8000:8000 questionsorter
```

`GET /health` reports the service version. Upload first, then call `POST /process/{filename}` with the returned filename. The frontend is in `frontend/`.

## Tests and CI

```bash
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
```

GitHub Actions runs these component tests and the measured fixture evaluation on Ubuntu. Metrics, rendered inputs, and returned crops are saved as a run artifact. The checks cover crop coordinates, ignored page numbers/subparts, empty inputs, decimal confidence, scoring errors, and a real Tesseract smoke test. The Tesseract test skips locally if its executable is unavailable.
