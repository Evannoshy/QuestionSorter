# OCR and cropping evaluation

I wanted to check whether the crops actually contained the right questions before making any claims about the classifier. This first evaluation runs the existing OCR and cropping code on ten labelled images. It does not load Moondream2.

The result is a useful baseline, but it also shows how much the layout rules still miss. Only 8 of 27 labelled questions matched. I would not describe the current pipeline as reliable on unfamiliar papers.

## The recorded run

Run on 8 December 2026: [GitHub Actions result](https://github.com/Evannoshy/QuestionSorter/actions/runs/48019405762), [tested source](https://github.com/Evannoshy/QuestionSorter/tree/c3c0a2022221b6ab0154f045bc1254b92a24cd3d), [full results](results.json).

| Measurement | Result |
| --- | ---: |
| Labelled questions | 27 |
| Crops returned | 15 |
| Correct matches | 8 |
| Unmatched crops | 7 |
| Missed questions | 19 |
| Crop precision | 53.3% |
| Crop recall | 29.6% |
| Crop F1 | 38.1% |
| OCR word error rate | 28.5% |
| Mean OCR time per page | 298.5 ms |
| Mean cropping time per page | 32.7 ms |

These timings come from one sequential pass on a GitHub-hosted Ubuntu runner, using Python 3.12.16 and Tesseract 5.5.0. They include image reading and crop writing in their respective stages. They exclude PDF rendering, model loading, topic classification, and HTTP requests. They are not production latency estimates.

## What I tested

Nine images are original synthetic pages drawn from fixed text and coordinates with Pillow. The tenth is the small `test_exam.jpg` already in this repository. The generated pages use DejaVu Sans at 40 pixels on a 1600 by 2100 canvas. This is a small diagnostic set, not a held-out collection of real exam papers.

| Page | Expected questions | Returned crops | Correct matches |
| --- | ---: | ---: | ---: |
| Clean single column | 3 | 3 | 3 |
| Five questions | 5 | 0 | 0 |
| Numbers attached to text | 3 | 0 | 0 |
| Blurred single column | 3 | 3 | 3 |
| Lettered subparts | 2 | 2 | 2 |
| Numbered working steps | 1 | 3 | 0 |
| Continued question | 1 | 0 | 0 |
| Two columns | 6 | 3 | 0 |
| Formula sheet | 0 | 0 | 0 |
| Existing test image | 3 | 1 | 0 |

The formula sheet is a negative case: returning no crops is the intended result. It adds no true positives to the precision and recall calculation.

## How a match is counted

A returned crop must have the same question number as its label and an intersection-over-union of at least 0.5 with the labelled rectangle. Each label and prediction can be used once. Missing questions lower recall; extra or incorrectly bounded crops lower precision. A crop with the wrong question number fails even if it overlaps the right region.

The labelled rectangles allocate a region to each question, including the blank space beneath it. This makes the test reproducible, but the score depends on that choice of boundaries. Passing the overlap threshold does not prove that every symbol is intact or that no neighbouring text was included. The images below are worth checking alongside the scores.

Word error rate counts word substitutions, deletions, and insertions across all ten pages. Text is lowercased and split on whitespace; punctuation and mathematical notation stay as written. A spacing or notation difference can therefore count as an error even when a person can read the expression. The two-column reference is read down the left column, then down the right, so mixed reading order also affects its score.

## What the images showed

Green rectangles are the labels. Red rectangles are the returned crop bounds. The right side shows the actual saved crops.

### Clean single column

All three questions matched. The layout fits the current assumption: question numbers appear as separate tokens near the left edge, with plenty of vertical space.

![Clean single-column input with labelled regions and actual returned crops](single-column.png)

### Two columns

The cropper returned three full-width strips rather than six separate questions. Its horizontal line grouping joins text from both columns, and its marker detection only considers the leftmost token. The three returned strips all failed the overlap test against the individual column regions.

![Two-column failure showing full-width crops that combine different questions](two-columns.png)

### Existing test image

This small image was already in the repo. OCR changed the third question number to `23`, and the cropper accepted it because its permitted range is 1 to 30. It returned only that crop, which failed the label check.

![Existing test image with one incorrectly numbered crop](existing-test-image.png)

The other failures matter too. OCR dropped the standalone question numbers on the five-question page. Attached numbers such as `1.Find` survived OCR, but did not fit the cropper's standalone-number pattern. Numbered working steps were mistaken for new questions. The continuation page had no repeated main question number, so it returned nothing.

## What I would change next

I would start with attached question numbers and column detection, then add a way to carry a question across pages. Numbered working needs more context than a number at the start of a line. Each change should get new examples as well as a rerun of this set.

I also need a separately labelled set of real papers before claiming real-world performance. Topic classification needs its own labels and evaluation. None of the numbers above measures whether Moondream2 picked the right syllabus topic.

## Reproduce it

On Ubuntu, from the repository root:

```bash
sudo apt-get install tesseract-ocr fonts-dejavu-core
python -m pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python -m evaluation.run --output evaluation/output
```

The JSON records the source revision, package versions, input hashes, font hash, OCR text, predicted rectangles, and per-page timings. Different Tesseract versions or fonts can change the result. The ten component tests passed in the recorded run, including the real OCR smoke test. Passing those tests checks the evaluation and individual behaviours; it does not mean the cropper succeeds on every fixture.

[The workflow](../../.github/workflows/tests.yml) saves new results and images as an artifact on each run. The JSON and images in this folder preserve the baseline above; they are not automatically replaced by later runs.
