"""
llm_service.py — High-accuracy local Vision-Language Model classifier

Strategy:
1. Gate: VLM confirms it's a math question (yes/no)
2. OCR-keyword scoring: rule-based topic scoring from extracted OCR text
3. VLM description pass: ask the model to describe the math content freely
4. Combine scores: weighted vote between OCR keywords + VLM description
5. Fallback: VLM direct topic probe if tie

Speed is intentionally sacrificed for accuracy.
"""

import torch
import re
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

# ── Model initialization ──────────────────────────────────────────────────────
device = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_ID = "vikhyatk/moondream2"
REVISION = "2024-08-26"

print(f"[llm_service] Loading {MODEL_ID} on {device}...")
_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, trust_remote_code=True, revision=REVISION
).to(device)
_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
print("[llm_service] Model ready.")

# ── Syllabus 4049 topics ──────────────────────────────────────────────────────
VALID_TOPICS = [
    "Quadratic functions",
    "Equations and inequalities",
    "Surds",
    "Polynomials and partial fractions",
    "Binomial expansions",
    "Exponential and logarithmic functions",
    "Trigonometric functions, identities and equations",
    "Coordinate geometry in two dimensions",
    "Proofs in plane geometry",
    "Differentiation and integration",
]

REJECT_LABEL = "Not a math question"

# ── Keyword scoring table ─────────────────────────────────────────────────────
# For each topic, a list of keyword patterns to look for in OCR text.
# Each match adds 1 to that topic's score.
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Quadratic functions": [
        r"quadratic", r"parabola", r"ax\^?2", r"completing the square",
        r"minimum value", r"maximum value", r"vertex", r"discriminant",
        r"b\^?2\s*-\s*4ac", r"always positive", r"always negative",
        r"\+ bx \+ c", r"quadratic model",
    ],
    "Equations and inequalities": [
        r"inequality", r"inequalit", r"simultaneous", r"substitut",
        r"number line", r"solution set", r"[<>≤≥]", r"solve for x",
        r"linear equation", r"two real roots", r"no real roots",
        r"equal roots", r"intersect",
    ],
    "Surds": [
        r"surd", r"rationalise", r"rationalize", r"√", r"\\sqrt",
        r"\d+√", r"denominator", r"simplif.*sqrt", r"surds",
    ],
    "Polynomials and partial fractions": [
        r"polynomial", r"remainder theorem", r"factor theorem", r"cubic",
        r"partial fraction", r"divisor", r"quotient", r"remainder",
        r"factoris", r"a\^3", r"b\^3",
    ],
    "Binomial expansions": [
        r"binomial", r"expansion", r"\(1\+x\)\^n", r"\(a\+b\)\^",
        r"general term", r"coefficient of x", r"pascals", r"n choose r",
        r"nCr", r"\bn\s*[C]\s*r\b",
    ],
    "Exponential and logarithmic functions": [
        r"logarithm", r"(?<![a-z])log(?![a-z])", r"(?<![a-z])ln(?![a-z])", r"(?<![a-z])exp(?![a-z])", r"e\^x",
        r"a\^x", r"laws of log", r"change of base", r"log model",
        r"exponential model", r"exponential growth", r"exponential decay",
    ],
    "Trigonometric functions, identities and equations": [
        r"(?<![a-z])sin(?![a-z])", r"(?<![a-z])cos(?![a-z])", r"(?<![a-z])tan(?![a-z])", r"(?<![a-z])sec(?![a-z])", r"(?<![a-z])cosec(?![a-z])",
        r"(?<![a-z])cot(?![a-z])", r"trig", r"identity", r"identities", r"radian",
        r"amplitude", r"period", r"R\s*cos", r"R\s*sin",
        r"double angle", r"addition formula", r"A [±] B",
    ],
    "Coordinate geometry in two dimensions": [
        r"gradient", r"perpendicular", r"parallel", r"midpoint",
        r"distance", r"equation of.*line", r"equation of.*circle",
        r"circle.*centre", r"radius", r"tangent to.*curve",
        r"normal to.*curve", r"y = mx", r"intercept",
        r"\(x-a\)\^2", r"\(y-b\)\^2", r"linear form", r"straight line graph",
        r"rectilinear", r"area of triangle", r"coordinates",
    ],
    "Proofs in plane geometry": [
        r"prove", r"proof", r"similar triangle", r"congruent",
        r"parallel lines", r"transversal", r"bisect", r"midpoint theorem",
        r"alternate segment", r"tangent.*chord", r"circle theorem",
        r"quadrilateral", r"rhombus", r"trapezium",
    ],
    "Differentiation and integration": [
        r"differentiat", r"integrat", r"dy/dx", r"dy\\/?dx",
        r"d\^?2y", r"d\^?2y/dx\^?2", r"derivative", r"stationary",
        r"turning point", r"maximum", r"minimum", r"rate of change",
        r"increasing function", r"decreasing function", r"chain rule",
        r"product rule", r"quotient rule", r"area under",
        r"definite integral", r"∫", r"velocity", r"acceleration",
        r"displacement", r"gradient of.*curve", r"tangent.*x =",
        r"normal.*x =",
    ],
}

# ── VLM description keywords (what does the free description contain?) ─────────
DESCRIPTION_KEYWORDS: dict[str, list[str]] = {
    "Quadratic functions": ["quadratic", "parabola", "vertex", "completing the square"],
    "Equations and inequalities": ["equation", "inequality", "simultaneous", "solve"],
    "Surds": ["surd", "root", "rationalise", "radical"],
    "Polynomials and partial fractions": ["polynomial", "remainder", "factor theorem", "partial fraction"],
    "Binomial expansions": ["binomial", "expansion", "coefficient"],
    "Exponential and logarithmic functions": ["logarithm", "log", "exponential", "ln"],
    "Trigonometric functions, identities and equations": [
        "trigonometric", "trigonometry", "sin", "cos", "tan", "trig", "identity"
    ],
    "Coordinate geometry in two dimensions": [
        "coordinate", "gradient", "line", "circle", "perpendicular", "midpoint"
    ],
    "Proofs in plane geometry": ["proof", "prove", "similar", "congruent", "geometry"],
    "Differentiation and integration": [
        "differentiat", "integrat", "derivative", "dy/dx", "stationary",
        "turning point", "rate of change", "calculus", "chain rule"
    ],
}


def _score_text(text: str, keyword_table: dict[str, list[str]]) -> dict[str, float]:
    """Score the OCR text against each topic's keyword list. Returns normalised scores."""
    text_lower = text.lower()
    scores: dict[str, float] = {t: 0.0 for t in VALID_TOPICS}
    for topic, patterns in keyword_table.items():
        for pat in patterns:
            if re.search(pat, text_lower, re.IGNORECASE):
                scores[topic] += 1.0
    return scores


def _ask_vlm(enc, question: str) -> str:
    """Ask the VLM a question and return the stripped answer."""
    return _model.answer_question(enc, question, _tokenizer).strip()


def classify_question_topic(image_path: str, ocr_text: str = "") -> dict:
    """
    High-accuracy multi-strategy classification pipeline:

    1. VLM gate — confirm it's a math question
    2. OCR text keyword scoring (40% weight)
    3. VLM free description → keyword scoring (35% weight)
    4. VLM direct classification with enriched prompt (25% weight)
    5. Weighted combination → pick top topic
    6. Tie-break: VLM is asked to confirm between top-2 candidates

    Returns: {topic, confidence, raw_answer, method}
    """
    try:
        image = Image.open(image_path).convert("RGB")
        enc = _model.encode_image(image)

        # ── Stage 1: Gate ────────────────────────────────────────────────────
        gate = _ask_vlm(
            enc,
            "You are looking at a cropped exam page image. Does it show a mathematics "
            "exam question containing equations, expressions, graphs or geometric diagrams? "
            "Reply with only the single word 'yes' or 'no'."
        ).lower()

        if not gate.startswith("y"):
            return {
                "topic": REJECT_LABEL,
                "confidence": 0.9,
                "raw_answer": gate,
                "method": "gate_reject",
            }

        # ── Stage 2: VLM free description ───────────────────────────────────
        description = _ask_vlm(
            enc,
            "Describe the mathematical content of this exam question in 2-3 sentences. "
            "Mention specific operations, notation, or concepts you can see "
            "(e.g. 'differentiate', 'dy/dx', 'logarithm', 'sin', 'coordinate geometry', etc.)."
        )

        # ── Stage 3: VLM direct classification with rich context ────────────
        topic_descriptions = (
            "- Quadratic functions: completing the square, ax²+bx+c, parabola, maximum/minimum value\n"
            "- Equations and inequalities: simultaneous equations, quadratic inequalities, number line\n"
            "- Surds: rationalising the denominator, √(expressions), surd arithmetic\n"
            "- Polynomials and partial fractions: remainder/factor theorem, cubic factorisation, partial fractions\n"
            "- Binomial expansions: (a+b)^n expansion, general term, nCr coefficients\n"
            "- Exponential and logarithmic functions: e^x, ln x, log laws, exponential models\n"
            "- Trigonometric functions, identities and equations: sin/cos/tan, identities, R sin(x+α), double angle\n"
            "- Coordinate geometry in two dimensions: gradients, lines, circles, tangents, normals, midpoints\n"
            "- Proofs in plane geometry: similar/congruent triangles, circle theorems, parallel lines proof\n"
            "- Differentiation and integration: dy/dx, chain/product/quotient rule, stationary points, ∫, area under curve\n"
        )
        direct_answer = _ask_vlm(
            enc,
            f"This is a mathematics exam question. Based on the mathematical content visible, "
            f"classify it into EXACTLY ONE of these topics:\n{topic_descriptions}\n"
            f"Reply with ONLY the exact topic name from the list above — nothing else."
        )

        # ── Stage 4: Combine scores ──────────────────────────────────────────
        # Isolate OCR text and description so they don't double-dip keywords
        ocr_text_scores = _score_text(ocr_text, TOPIC_KEYWORDS)
        desc_scores = _score_text(description, DESCRIPTION_KEYWORDS)

        # Normalise each score set
        def _normalise(scores: dict) -> dict:
            total = sum(scores.values()) or 1
            return {k: v / total for k, v in scores.items()}

        norm_ocr = _normalise(ocr_text_scores)
        norm_desc = _normalise(desc_scores)

        # Try to match direct answer to a known topic
        direct_match: Optional[str] = None
        direct_lower = direct_answer.lower().strip()
        for topic in VALID_TOPICS:
            if topic.lower() in direct_lower or direct_lower in topic.lower():
                direct_match = topic
                break
        # If first 12 chars match
        if not direct_match and len(direct_lower) > 4:
            for topic in VALID_TOPICS:
                part = direct_lower[:12]
                if part in topic.lower() or topic.lower()[:12] in direct_lower:
                    direct_match = topic
                    break

        # Weighted combination: 40% OCR-keyword, 35% description-keyword, 25% direct
        combined: dict[str, float] = {}
        for topic in VALID_TOPICS:
            score = (norm_ocr.get(topic, 0) * 0.40 +
                     norm_desc.get(topic, 0) * 0.35)
            if direct_match == topic:
                score += 0.25
            combined[topic] = score

        # Pick top 2
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        top_topic, top_score = ranked[0]
        second_topic, second_score = ranked[1] if len(ranked) > 1 else (REJECT_LABEL, 0)

        # ── Stage 5: Tie-break if top two are close ──────────────────────────
        if top_score > 0 and second_score > 0 and (top_score - second_score) < 0.05:
            tiebreak = _ask_vlm(
                enc,
                f"This math exam question — which topic does it test?\n"
                f"A) {top_topic}\n"
                f"B) {second_topic}\n"
                f"Reply with only 'A' or 'B'."
            ).strip().upper()
            if tiebreak.startswith("B"):
                top_topic = second_topic
                top_score = second_score

        # If score is 0 across the board, fall back to direct match or reject
        if top_score == 0:
            if direct_match:
                top_topic = direct_match
            else:
                return {
                    "topic": REJECT_LABEL,
                    "confidence": 0.4,
                    "raw_answer": direct_answer,
                    "method": "fallback_reject",
                }

        confidence = min(0.95, 0.5 + top_score)
        return {
            "topic": top_topic,
            "confidence": round(confidence, 2),
            "raw_answer": direct_answer,
            "description": description,
            "method": "multi_strategy",
        }

    except Exception as exc:
        print(f"[llm_service] Error on {image_path}: {exc}")
        return {
            "topic": REJECT_LABEL,
            "confidence": 0.0,
            "raw_answer": str(exc),
            "method": "error",
        }
