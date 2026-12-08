import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from evaluation.fixtures import get_font, make_fixtures
from evaluation.run import intersection_over_union, score_crops, word_errors
from ocr_service import extract_text_and_boxes
from segmentation_service import segment_and_crop


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.image = self.root / "page.png"
        Image.new("RGB", (800, 1000), "white").save(self.image)

    def tearDown(self):
        self.directory.cleanup()

    def crop(self, tokens):
        return segment_and_crop(str(self.image), tokens, str(self.root / "crops"))

    def token(self, text, left, top):
        return {"text": text, "left": left, "top": top, "width": 25, "height": 20, "confidence": 95}

    def test_blank_ocr_returns_no_questions(self):
        self.assertEqual(self.crop([]), [])

    def test_missing_image_is_rejected(self):
        with self.assertRaises(ValueError):
            segment_and_crop(str(self.root / "missing.png"), [], str(self.root / "crops"))

    def test_question_numbers_and_crop_coordinates(self):
        tokens = [self.token("1.", 50, 100), self.token("Differentiate", 90, 100), self.token("2.", 50, 500), self.token("Integrate", 90, 500)]
        crops = self.crop(tokens)
        self.assertEqual([crop["label"] for crop in crops], ["1", "2"])
        for crop in crops:
            left, top, right, bottom = crop["bbox"]
            with Image.open(crop["file_path"]) as saved:
                self.assertEqual(saved.size, (right - left, bottom - top))
            self.assertGreater(bottom, top)
        self.assertIn("Differentiate", crops[0]["extracted_text"])
        self.assertNotIn("Integrate", crops[0]["extracted_text"])

    def test_isolated_page_number_and_letter_subpart_are_ignored(self):
        tokens = [self.token("7", 50, 40), self.token("1.", 50, 180), self.token("Calculate", 100, 180), self.token("(a)", 50, 400), self.token("Explain", 100, 400)]
        self.assertEqual([crop["label"] for crop in self.crop(tokens)], ["1"])


class OCRTests(unittest.TestCase):
    def test_decimal_confidence_and_invalid_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "page.png"
            Image.new("RGB", (100, 100), "white").save(image)
            data = {"level": [5, 5, 5], "text": ["Calculate", "", "noise"], "conf": ["95.25", "90", "-1"], "left": [1, 2, 3], "top": [1, 2, 3], "width": [10, 10, 10], "height": [10, 10, 10]}
            with patch("ocr_service.pytesseract.image_to_data", return_value=data):
                result = extract_text_and_boxes(str(image))
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["text"], "Calculate")
            self.assertEqual(result[0]["confidence"], 95.25)

    @unittest.skipUnless(shutil.which("tesseract"), "Tesseract executable is not installed")
    def test_real_tesseract_reads_a_rendered_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "line.png"
            image = Image.new("RGB", (1200, 200), "white")
            font, _ = get_font(48)
            ImageDraw.Draw(image).text((30, 50), "Calculate the gradient", fill="black", font=font)
            image.save(path)
            text = " ".join(item["text"] for item in extract_text_and_boxes(str(path))).lower()
            self.assertIn("calculate", text)
            self.assertIn("gradient", text)


class EvaluationTests(unittest.TestCase):
    def test_matching_is_labelled_one_to_one_with_iou_threshold(self):
        expected = [{"label": "1", "bbox": [0, 0, 100, 100]}]
        duplicate = [{"label": "1", "bbox": [0, 0, 100, 100]}] * 2
        scores = score_crops(expected, duplicate)
        self.assertEqual((scores["true_positive"], scores["false_positive"], scores["false_negative"]), (1, 1, 0))
        self.assertEqual(score_crops(expected, [{"label": "2", "bbox": [0, 0, 100, 100]}])["true_positive"], 0)
        self.assertEqual(score_crops(expected, [{"label": "1", "bbox": [0, 0, 10, 10]}])["true_positive"], 0)
        self.assertEqual(intersection_over_union([0, 0, 10, 10], [20, 20, 30, 30]), 0)

    def test_missing_predictions_count_as_misses(self):
        score = score_crops([{"label": "1", "bbox": [0, 0, 10, 10]}], [])
        self.assertEqual(score["false_negative"], 1)
        self.assertEqual(score["true_positive"], 0)

    def test_word_error_counts_include_insertions_and_missing_words(self):
        self.assertEqual(word_errors("find x", "FIND x"), (0, 2))
        self.assertEqual(word_errors("find x", "find"), (1, 2))
        self.assertEqual(word_errors("find x", "find the x"), (1, 2))

    def test_fixture_labels_are_valid_and_images_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            first, first_font = make_fixtures(Path(directory) / "first")
            second, second_font = make_fixtures(Path(directory) / "second")
            self.assertEqual(len(first), 10)
            self.assertEqual(first_font, second_font)
            self.assertEqual([case["image_sha256"] for case in first], [case["image_sha256"] for case in second])
            for case in first:
                with Image.open(case["image"]) as image:
                    for truth in case["expected"]:
                        left, top, right, bottom = truth["bbox"]
                        self.assertTrue(0 <= left < right <= image.width)
                        self.assertTrue(0 <= top < bottom <= image.height)


if __name__ == "__main__":
    unittest.main()
