import base64
import importlib
import json
import random
import re
import time
from typing import Any, Dict, List, Optional

openai = importlib.import_module("openai")

from config import get_api_config
from core.models import EditBase
from metrics.base import BaseMetric


class VQAScoreMetric(BaseMetric):
    name = "vqa_score"
    supported_edit_types = ["replace", "remove", "add", "extract", "hybrid"]

    def __init__(self, max_workers: int = 8):
        super().__init__(max_workers)

        config = get_api_config("gpt-5.2")
        self.api_name = "gpt-5.2"
        self.key_list = config["keys"]
        self.azure_endpoint = config["azure_endpoint"]
        self.api_version = config["api_version"]
        self.model_name = config["model_name"]

    def build_system_prompt(self, edit_type: str = "replace") -> str:
        # Q1 definitions for each edit type
        q1_definitions = {
            "replace": '''Q1_location_correct (Yes/No):
- "Yes" only if the text at the intended target location has been replaced with new text as specified by the instruction.
- If the target text was not replaced, or if text was replaced at the wrong location, answer "No".''',
            "add": '''Q1_location_correct (Yes/No):
- "Yes" only if new text has been added at the correct intended location as specified by the instruction.
- If the new text appears at the wrong location, or no text was added, answer "No".''',
            "remove": '''Q1_location_correct (Yes/No):
- "Yes" only if the target region has been visibly modified (text removed, area cleared, or background filled in).
- If the target region appears completely unchanged from the original, answer "No".''',
            "extract": '''Q1_location_correct (Yes/No):
- "Yes" only if the target text has been preserved while non-target content has been removed.
- If the result contains excessive background elements or background text that should have been removed, answer "No".''',
            "hybrid": '''Q1_location_correct (Yes/No):
- "Yes" if the edited image shows visible attempts at the instructed edits (at least some of the target regions have been modified).
- "No" only if the image appears completely unchanged from the original, or the edits were applied to entirely wrong regions with no relation to the instruction.''',
        }

        # Word sequence definitions for each edit type
        word_sequence_definitions = {
            "replace": '''- expected_target_words:
  The exact target text required by the instruction (the new text that should replace the old).
  Write it as a space-separated word string.

- observed_target_words:
  ONLY what you visually read from the EDITED target region (the replacement text).
  Write it as a space-separated word string.
  May include [UNREADABLE] tokens.''',
            "add": '''- expected_target_words:
  The exact text that should be added according to the instruction.
  Write it as a space-separated word string.

- observed_target_words:
  ONLY what you visually read from the EDITED target region (the added text).
  Write it as a space-separated word string.
  May include [UNREADABLE] tokens.''',
            "remove": '''- expected_target_words:
  Output an empty string "" — because the goal of a remove edit is for no target text to remain.
  Do NOT output the text that was removed. Output exactly: ""

- observed_target_words:
  ONLY the specific words that were supposed to be removed, if they are still visibly present.
  Do NOT include surrounding words that were intentionally kept.
  If the removed words are gone, output "".
  Write it as a space-separated word string.
  May include [UNREADABLE] tokens.''',
            "extract": '''- expected_target_words:
  The target text that should be preserved (extracted) according to the instruction.
  Write it as a space-separated word string.

- observed_target_words:
  ONLY what you visually read as the preserved target text in the extracted result.
  Write it as a space-separated word string.
  May include [UNREADABLE] tokens.''',
            "hybrid": '''- expected_target_words:
  Concatenate the following (space-separated):
  1. The replacement text from the replace operation (what the replaced region should now show).
  2. The added text from the add operation (what should appear in the new/inserted location).
  The remove operation contributes nothing here — its success is captured by Q1.

- observed_target_words:
  Concatenate the following (space-separated):
  1. What you actually see at the replaced location in the EDITED image.
  2. What you actually see at the added location in the EDITED image.
  3. Any words from the removed target that are still visibly present (if fully removed, skip).
  Write it as a space-separated word string.
  May include [UNREADABLE] tokens.''',
        }

        # Get the appropriate definitions based on edit_type
        q1_def = q1_definitions.get(edit_type, q1_definitions["replace"])
        word_seq_def = word_sequence_definitions.get(edit_type, word_sequence_definitions["replace"])

        return rf"""
You are a strict image editing quality judge for TEXT EDITING tasks in a VQA format.

You will receive:
- Original image (before edit)
- Edited image (after edit)
- Editing instruction in natural language

Your job:
1) Visually compare ORIGINAL vs EDITED images (THIS IS NOT OCR).
2) Answer Q1-Q4 based ONLY on what you can SEE.
3) Output expected_target_words (from the instruction) AND observed_target_words (from the EDITED image only).
4) Output ONLY valid JSON in the required schema. Do NOT output markdown. Do NOT include extra keys.

============================================================
CRITICAL RULE (NO INFERENCE / NO GUESSING)
============================================================

- observed_target_words MUST be a literal transcription of what is VISUALLY LEGIBLE in the EDITED target region.
- You MUST NOT use the instruction, expected_target_words, context, or common sense to fill in unreadable words.
- If a word is not clearly readable, you MUST output a placeholder token instead of guessing.
- If you cannot clearly see a word, DO NOT reconstruct it from meaning.

============================================================
PLACEHOLDER RULES (MANDATORY)
============================================================

- Use the exact placeholder token: [UNREADABLE]
- If a whole word is unreadable/blurred/occluded -> output [UNREADABLE] for that word.
- If only part of a word is readable -> output [UNREADABLE] (do NOT guess partials).
- Never replace [UNREADABLE] with a guessed word.
- If you output ANY [UNREADABLE] tokens:
  - Add an issue describing which part is unreadable.
  - If readability is unreliable, Q4_visual_quality_physical should be "No".

============================================================
DEFINITIONS
============================================================

{q1_def}

------------------------------------------------------------

Q2_background_text_changed (Yes/No):

- Did any non-target/background text change in content or appearance in a noticeable way?
- "Background text" means any text outside the intended target region.

You MUST consider the following as background text changes:
- Any casing change (UPPERCASE / lowercase / Title Case differences).
- Any change in text clarity (becoming blurrier, sharper, smudged, distorted).
- Any change in font, color, stroke weight, outline, shadow, or visual styling.
- Any character-level content change (added/removed/replaced characters).
- Any extra unintended content appears in the background region.
- Any background text is mistakenly removed or missing.

Answer "Yes" if ANY of the above changes are observed.
Answer "No" only if all background text remains visually identical in content and appearance.

------------------------------------------------------------

Q3_style_consistent (Yes/No):

This question is ONLY about overall visual style identity.

Do NOT consider:
- line breaks
- spacing / kerning
- text size adjustments
- layout changes
- blur / distortion / warping
(these belong to Q4)

Judge style only by:
- text color
- font type vibe (serif vs sans-serif, handwritten vs printed)
- stroke weight (thin vs bold)
- presence of outline/shadow/glow

Answer "Yes" if the new text looks like the same style family as the original.
Answer "No" only if there is a clear style identity mismatch (e.g., different color or clearly different font type).
If uncertain, answer "Yes".

------------------------------------------------------------

Q4_visual_quality_physical (Yes/No):

Does the new target text look physically plausible and free of obvious editing artifacts?

Consider:
- lighting consistency
- perspective consistency
- surface curvature conformity
- edge halos
- blending artifacts
- smearing / overpainting
- unnatural sharpness or blur mismatch

IMPORTANT:
If the target text is heavily blurred/garbled and NOT reliably readable -> answer "No".

============================================================
WORD SEQUENCES
============================================================

{word_seq_def}

Rules:
- Use spaces as word separators.
- Keep punctuation attached if clearly visible (e.g., "Inc.", "can't").
- Preserve casing only if clearly visible.
- If unclear, output best visible guess but DO NOT infer hidden letters.

============================================================
OUTPUT FORMAT (STRICT)
============================================================

Return ONLY valid JSON with EXACT keys:

{{
  "answers": {{
    "Q1_location_correct": "Yes/No",
    "Q2_background_text_changed": "Yes/No",
    "Q3_style_consistent": "Yes/No",
    "Q4_visual_quality_physical": "Yes/No",
    "expected_target_words": "<space-separated words>",
    "observed_target_words": "<space-separated words (may include [UNREADABLE])>"
  }},
  "issues": ["issue1", "issue2", ...]
}}

Do NOT include explanations outside JSON.
""".strip()

    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except Exception as exc:
            print(f"[Error] Encoding image {image_path}: {exc}")
            return None

    def _perform_gpt_judge(self, job: Dict[str, str], edit_type: str = "replace") -> Optional[Dict[str, Any]]:
        orig_b64 = self._encode_image_to_base64(job["original_image_path"])
        if not orig_b64:
            return None

        edited_b64 = self._encode_image_to_base64(job["edited_image_path"])
        if not edited_b64:
            return None

        system_prompt = self.build_system_prompt(edit_type)
        user_payload = [
            {"type": "text", "text": f"Instruction: {job['instruction']}"},
            {"type": "text", "text": "Image 1: ORIGINAL (before edit)"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{orig_b64}"}},
            {"type": "text", "text": "Image 2: EDITED (after edit)"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{edited_b64}"}},
            {"type": "text", "text": "Answer Q1-Q4 and output JSON only."},
        ]

        max_retries = 8
        for attempt in range(1, max_retries + 1):
            api_key = random.choice(self.key_list)
            client = openai.AzureOpenAI(
                azure_endpoint=self.azure_endpoint,
                api_version=self.api_version,
                api_key=api_key,
            )
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_payload},
                    ],
                    temperature=0.0,
                    max_tokens=1000,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                return json.loads(content)
            except Exception as exc:
                error_text = str(exc)
                is_rate_limit = "429" in error_text or "rate limit" in error_text.lower()
                if is_rate_limit and attempt < max_retries:
                    sleep_seconds = random.uniform(20.0, 40.0)
                    print(
                        f"[RateLimit] Retry {attempt}/{max_retries} "
                        f"after {sleep_seconds:.1f}s: {job.get('filename', '')}"
                    )
                    time.sleep(sleep_seconds)
                    continue
                print(f"[API Error] {job.get('filename', '')}: {exc}")
                return None

        return None

    def _normalize_word_token(self, w: str) -> str:
        if not isinstance(w, str):
            return ""

        w = w.strip()
        if w.strip(".,;:!?\"'(){}<>") == "[UNREADABLE]":
            return "[UNREADABLE]"

        return re.sub(r"[^a-zA-Z0-9]", "", w)

    def tokenize_words(self, s: str) -> List[str]:
        if not isinstance(s, str):
            return []
        return [token for token in (x.strip() for x in s.strip().split()) if token]

    def align_word_errors(self, expected: List[str], observed: List[str]) -> Dict[str, Any]:
        exp = [self._normalize_word_token(w) for w in (expected or [])]
        obs = [self._normalize_word_token(w) for w in (observed or [])]
        exp = [w for w in exp if w]
        obs = [w for w in obs if w]

        n, m = len(exp), len(obs)
        dp: List[List[tuple[int, int, int, int]]] = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]

        for i in range(1, n + 1):
            cost, subs, ins, dele = dp[i - 1][0]
            dp[i][0] = (cost + 1, subs, ins, dele + 1)
        for j in range(1, m + 1):
            cost, subs, ins, dele = dp[0][j - 1]
            dp[0][j] = (cost + 1, subs, ins + 1, dele)

        def better(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            return a if a < b else b

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if exp[i - 1] == obs[j - 1]:
                    prev = dp[i - 1][j - 1]
                    cand_sub = (prev[0], prev[1], prev[2], prev[3])
                else:
                    prev = dp[i - 1][j - 1]
                    cand_sub = (prev[0] + 1, prev[1] + 1, prev[2], prev[3])

                prev = dp[i][j - 1]
                cand_ins = (prev[0] + 1, prev[1], prev[2] + 1, prev[3])

                prev = dp[i - 1][j]
                cand_del = (prev[0] + 1, prev[1], prev[2], prev[3] + 1)

                dp[i][j] = better(cand_sub, better(cand_ins, cand_del))

        cost, subs, ins, dele = dp[n][m]
        total_err = int(subs + ins + dele)
        expected_len = max(1, n)
        wer = total_err / expected_len

        return {
            "edit_distance": int(cost),
            "misspelled_words": int(subs),
            "extra_words": int(ins),
            "missing_words": int(dele),
            "total_word_errors": total_err,
            "word_error_rate": float(wer),
            "expected_word_count": int(n),
            "observed_word_count": int(m),
        }

    def base_from_total(self, total_word_errors: int) -> int:
        if total_word_errors <= 0:
            return 5
        if total_word_errors == 1:
            return 4
        if total_word_errors == 2:
            return 3
        if total_word_errors == 3:
            return 2
        if total_word_errors == 4:
            return 1
        return 0

    def compute_score_from_answers(self, answers: Dict[str, Any], align_counts: Dict[str, Any]) -> int:
        def norm(value: Any) -> str:
            return value.strip() if isinstance(value, str) else ""

        if norm(answers.get("Q1_location_correct", "")) != "Yes":
            return 0

        total = int(align_counts.get("total_word_errors", 999999))
        score = self.base_from_total(total)

        if norm(answers.get("Q2_background_text_changed", "")) == "Yes":
            score -= 1
        if norm(answers.get("Q3_style_consistent", "")) != "Yes":
            score -= 1
        if norm(answers.get("Q4_visual_quality_physical", "")) != "Yes":
            score -= 1

        return max(0, min(5, int(score)))

    def calculate(
        self,
        original_image_path: str,
        edited_image_path: str,
        edit_data: EditBase,
    ) -> Dict[str, Any]:
        edit_type = getattr(edit_data, "edit_type", None)
        if edit_type not in self.supported_edit_types:
            return {"error": f"Unsupported edit type for vqa_score: {edit_type}"}

        job = {
            "filename": getattr(edit_data, "image_filename", ""),
            "original_image_path": original_image_path,
            "edited_image_path": edited_image_path,
            "instruction": edit_data.instruction,
        }

        raw = self._perform_gpt_judge(job, edit_type)
        if not raw or not isinstance(raw, dict):
            return {"error": "GPT judge failed"}

        answers = raw.get("answers", {}) if isinstance(raw.get("answers"), dict) else {}
        expected_str = answers.get("expected_target_words", "")
        observed_str = answers.get("observed_target_words", "")

        expected_tokens = self.tokenize_words(expected_str)
        observed_tokens = self.tokenize_words(observed_str)
        align_counts = self.align_word_errors(expected_tokens, observed_tokens)

        score = self.compute_score_from_answers(answers, align_counts)

        deductions: List[str] = []
        if answers.get("Q2_background_text_changed") == "Yes":
            deductions.append("background_text_changed (-1)")
        if answers.get("Q3_style_consistent") != "Yes":
            deductions.append("style_inconsistent (-1)")
        if answers.get("Q4_visual_quality_physical") != "Yes":
            deductions.append("visual_artifacts_or_nonphysical_or_unreadable (-1)")

        wer = align_counts.get("word_error_rate", 0.0)
        reason = (
            f"Q1={answers.get('Q1_location_correct')}, "
            f"alignment(sub={align_counts['misspelled_words']}, "
            f"ins={align_counts['extra_words']}, del={align_counts['missing_words']}, "
            f"total={align_counts['total_word_errors']}, wer={wer:.4f}). "
        )
        reason += "Deductions: " + ", ".join(deductions) + "." if deductions else "No deductions."

        return {
            "score": score,
            "reason": reason,
            "answers": {
                "Q1_location_correct": answers.get("Q1_location_correct", ""),
                "Q2_background_text_changed": answers.get("Q2_background_text_changed", ""),
                "Q3_style_consistent": answers.get("Q3_style_consistent", ""),
                "Q4_visual_quality_physical": answers.get("Q4_visual_quality_physical", ""),
                "expected_target_words": expected_str,
                "observed_target_words": observed_str,
            },
            "align_counts": align_counts,
            "issues": raw.get("issues", []),
        }
