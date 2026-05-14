# Use a Python base image
FROM python:3.9-slim

# Install system dependencies for OCR and PDF processing
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    poppler-utils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
# Note: we use --no-cache-dir to keep the image size down
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Create uploads directory
RUN mkdir -p uploads/sorted

# Expose FastAPI port
EXPOSE 8002

# Run with uvicorn
# We use 0.0.0.0 to allow external connections in the container
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
