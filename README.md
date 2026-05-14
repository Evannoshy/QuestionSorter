# EduGrid Document Processing Backend

This is the Python FastAPI backend for processing examination papers, extracting text using OCR, and managing document uploads.

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the Server

```bash
uvicorn main:app --reload
```

## Endpoints

- `POST /api/v1/upload`: Upload a PDF or image to be processed by the OCR engine.
