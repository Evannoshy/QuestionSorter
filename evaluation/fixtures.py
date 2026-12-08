"""Original test pages with explicit labels; no model-generated images or exam data."""

import hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1600, 2100
PROMPTS = [
    "Find the roots of the quadratic equation x^2 - 5x + 6 = 0.",
    "Differentiate y = 3x^2 + 2x with respect to x.",
    "Find the gradient of the line joining (2, 3) and (6, 11).",
    "Simplify the expression sqrt(12) + sqrt(27).",
    "Find the coefficient of x^2 in the expansion of (1 + x)^5.",
]


def get_font(size=40):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for name in candidates:
        path = Path(name)
        if path.is_file():
            return ImageFont.truetype(str(path), size), path
    raise RuntimeError("Install DejaVu Sans or Arial to render the evaluation fixtures.")


def make_fixtures(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    font, font_path = get_font()
    cases = []

    def make_page(case_id, description, blocks, extras=None, blur=False):
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        draw = ImageDraw.Draw(image)
        expected = []
        printed = []
        for block in blocks:
            label, x, y, right, bottom, style, prompt = block
            if style == "attached":
                lines = [label + "." + prompt]
            elif style == "continued":
                lines = ["(continued)", prompt]
            else:
                lines = [label + ".  " + prompt]
            for offset, line in enumerate(lines):
                draw.text((x, y + offset * 65), line, fill="black", font=font)
                printed.append((x, y + offset * 65, line))
            expected.append({"label": label, "bbox": [x - 40, y - 40, right, bottom]})
        for x, y, value in extras or []:
            draw.text((x, y), value, fill="black", font=font)
            printed.append((x, y, value))
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(2))
        path = output_dir / (case_id + ".png")
        image.save(path)
        if case_id == "two-columns":
            printed.sort(key=lambda item: (item[0] // 800, item[1], item[0]))
        else:
            printed.sort(key=lambda item: (item[1], item[0]))
        cases.append({"id": case_id, "description": description, "image": str(path), "expected": expected, "expected_text": "\n".join(item[2] for item in printed), "kind": "original synthetic fixture"})

    normal = [(str(i + 1), 60, y, WIDTH, end, "spaced", PROMPTS[i]) for i, (y, end) in enumerate([(160, 710), (750, 1300), (1340, HEIGHT)])]
    make_page("single-column", "Three separated question numbers on a clean page.", normal)
    make_page("five-questions", "Five shorter questions with less vertical space.", [(str(i + 1), 60, y, WIDTH, end, "spaced", PROMPTS[i]) for i, (y, end) in enumerate([(120, 450), (490, 820), (860, 1190), (1230, 1560), (1600, HEIGHT)])])
    make_page("attached-numbers", "No space between the question number and its text.", [(label, x, y, right, bottom, "attached", prompt) for label, x, y, right, bottom, style, prompt in normal])
    make_page("blurred", "The same clean page after a two-pixel Gaussian blur.", normal, blur=True)
    make_page("subparts", "Lettered subparts under two main questions.", [("1", 60, 160, WIDTH, 1010, "spaced", "Find the roots of x^2 - 5x + 6 = 0."), ("2", 60, 1050, WIDTH, HEIGHT, "spaced", "Differentiate y = x^3.")], extras=[(120, 300, "(a) Show your working."), (120, 450, "(b) Check both solutions."), (120, 1190, "(a) Find the stationary points.")])
    make_page("numbered-working", "Numbered working steps inside one question; they are not new questions.", [("1", 60, 160, WIDTH, HEIGHT, "spaced", "Solve the equation x + 3 = 7.")], extras=[(100, 400, "2) First subtract three from both sides."), (100, 700, "3) Write down the value of x.")])
    make_page("continued-question", "A continuation page with no repeated main-question number.", [("4", 60, 160, WIDTH, HEIGHT, "continued", "Hence find the area under the curve between x = 1 and x = 3.")])
    columns = []
    for col, x in enumerate([60, 860]):
        for row, (y, end) in enumerate([(160, 710), (750, 1300), (1340, HEIGHT)]):
            number = col * 3 + row + 1
            columns.append((str(number), x, y, 800 if col == 0 else WIDTH, end, "spaced", ["Solve x + 3 = 7.", "Differentiate y = x^2.", "Find the gradient."][row]))
    make_page("two-columns", "Six questions across two columns.", columns)
    make_page("formula-sheet", "A negative page containing formulas without questions.", [], extras=[(60, 160, "Formula sheet"), (60, 400, "Area of a circle = pi r^2"), (60, 700, "Distance = speed times time")])

    cases.append({"id": "existing-test-image", "description": "The small test_exam.jpg already committed in the repository.", "image": str(ROOT / "test_exam.jpg"), "kind": "existing repository fixture", "expected": [{"label": "1", "bbox": [0, 60, 800, 260]}, {"label": "2", "bbox": [0, 260, 800, 460]}, {"label": "3", "bbox": [0, 460, 800, 1000]}], "expected_text": "1.Calculate the integral of x^2 from 0 to 1.\n2. What is the velocity of an object after 5 seconds?\n3. Balance the following chemical equation: H2 + O2 -> H2O"})
    for case in cases:
        case["image_sha256"] = hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest()
    return cases, {"name": font_path.name, "sha256": hashlib.sha256(font_path.read_bytes()).hexdigest()}
