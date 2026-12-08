import pytesseract
from PIL import Image
import cv2
import numpy as np

def _preprocess_image(image_path: str):
    """
    Preprocess the image for better OCR accuracy:
    - Convert to grayscale
    - Apply adaptive thresholding to handle uneven lighting
    - Slight deskew if needed
    """
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Adaptive threshold works much better than global for exam scans
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    return thresh

def extract_text_and_boxes(image_path: str) -> list:
    """
    Extracts text and bounding boxes from an image using Tesseract OCR.
    Returns a list of dicts: {text, left, top, width, height, confidence}
    """
    # Sparse-text layout with the LSTM OCR engine. See docs/evaluation for results.
    config = '--psm 11 --oem 1'

    with Image.open(image_path) as pil_image:
        data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT, config=config)

    results = []
    n_boxes = len(data['level'])
    for i in range(n_boxes):
        text = data['text'][i].strip()
        conf = float(data['conf'][i])
        # Filter empty strings AND low-confidence blobs (conf=-1 means not recognized)
        if text and conf != -1:
            results.append({
                "text": text,
                "left": data['left'][i],
                "top": data['top'][i],
                "width": data['width'][i],
                "height": data['height'][i],
                "confidence": conf
            })

    return results
