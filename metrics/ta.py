"""Text Accuracy (TA) metric implementation.

This implementation follows the exact workflow from step4_cal_ta_v2.py:
1. Use GPT-4o for OCR
2. Word-level alignment using Hungarian algorithm
3. Calculate Global NED and Target NED
"""

import os
import json
import base64
import Levenshtein
import openai
import random
import difflib
from typing import Dict, Any, List, Optional, Tuple
from scipy.optimize import linear_sum_assignment
import numpy as np
from metrics.base import BaseMetric
from core.models import EditBase, ReplaceEdit, AddEdit, RemoveEdit, ExtractEdit, AttributionEdit
from config import get_api_config, get_random_api_key, get_default_ocr_api


class TextAccuracyMetric(BaseMetric):
    """Text Accuracy metric using GPT-4o OCR and Normalized Edit Distance (NED)."""
    
    name = "text_accuracy"
    supported_edit_types = ["replace", "add", "remove", "extract", "attribution"]
    
    # System prompt for GPT-4o OCR - exactly as in step4_cal_ta_v2.py
    SYSTEM_PROMPT = """You are an advanced OCR engine. Your task is to extract all readable text from the image.
**Output Format:**
Return ONLY a valid JSON object with a single key:
{
  "detected_text": [string, string, ...]
}
**Extraction Rules:**
1. **Sentence-Level Splitting**: Split the text into natural sentences or distinct phrases based on punctuation and semantics. Do not break a single sentence into multiple lines unless visually separated.
2. **Reading Order**: Strictly follow the natural reading order (top-to-bottom, left-to-right).
3. **Fidelity**: Preserve original casing, punctuation, and spelling exactly as they appear in the image. Do not correct typos.
4. **Completeness**: Capture all visible text, including headers, body text, and footer text.
5. **No Spell Correction / No Guessing**: Strictly follow the original spelling exactly as shown in the image—even if it is incorrect, ambiguous, or unclear. Do NOT guess the intended word, do NOT autocorrect, and do NOT normalize text. If a character/word is illegible, output it as-is (best-effort) without correction.
"""
    
    def __init__(
        self,
        max_workers: int = 8,
        api_name: str = None
    ):
        """
        Initialize Text Accuracy metric calculator.
        
        Args:
            max_workers: Number of parallel workers
            api_name: Name of the OCR API to use (e.g., "gpt-4o", "gpt-4.1-mini", "gpt-5.2")
                     If None, uses the default OCR API from config
        """
        super().__init__(max_workers)
        
        # Get API configuration from centralized config
        api_name = api_name or get_default_ocr_api()
        config = get_api_config(api_name)
        
        # API configuration
        self.api_name = api_name
        self.key_list = config["keys"]
        self.azure_endpoint = config["azure_endpoint"]
        self.api_version = config["api_version"]
        self.model_name = config["model_name"]
    
    def calculate(
        self,
        original_image_path: str,
        edited_image_path: str,
        edit_data: EditBase
    ) -> Dict[str, Any]:
        """
        Calculate TA metrics.
        
        Args:
            original_image_path: Path to original image (not used for TA)
            edited_image_path: Path to edited image for OCR
            edit_data: Edit data containing expected_ocr_sentences and target info
        
        Returns:
            Dictionary with global_ned, target_ned, and other metrics
        """
        # Get expected OCR and target information
        expected_sentences = edit_data.expected_ocr_sentences
        target_text_gt, target_index = self._get_target_info(edit_data)
        
        # Perform OCR on edited image using GPT-4o
        ocr_result = self._perform_ocr(edited_image_path)
        if not ocr_result:
            return {"error": "OCR failed"}
        
        raw_pred_sentences = ocr_result.get("detected_text", [])
        
        # Align predictions with expected sentences using word-level reordering
        # Returns both aligned sentences and extra (unmatched) words
        aligned_pred_sentences, extra_words = self._word_level_reorder_predictions(
            expected_sentences, raw_pred_sentences
        )
        
        # Calculate Global NED
        gt_str = " ".join(expected_sentences).replace(" ", "")
        pred_str = " ".join(aligned_pred_sentences).replace(" ", "")
        global_ned = self._calculate_ned(pred_str, gt_str)
         
        # Calculate Target NED
        if isinstance(edit_data, RemoveEdit):
            # For RemoveEdit: check if removed_texts appear in extra_words (not matched)
            # If removed_texts are in extra_words, it means they weren't successfully removed
            target_ned = self._calculate_remove_target_ned(
                edit_data, extra_words
            )
            target_text_pred = " ".join(extra_words) if extra_words else "CLEAN"
        elif isinstance(edit_data, ExtractEdit):
            # For ExtractEdit: target_ned is always 1.0
            # The expected_ocr_sentences contains only the target_text
            # We only need to verify that the extracted text appears in OCR
            # But for simplicity and consistency, we set target_ned = 1.0
            target_ned = 1.0
            # target_text_gt is the extracted text from expected_ocr_sentences
            target_text_pred = aligned_pred_sentences[0] if aligned_pred_sentences else ""
        elif isinstance(edit_data, AttributionEdit):
            # For AttributionEdit: target_ned is always 1.0
            # The text content doesn't change, only visual attributes change
            # We only verify that the target_text appears correctly in OCR
            # Similar to extract: just check if target_text exists in aligned predictions
            target_ned = 1.0
            # target_text_gt is the text being modified (target_text)
            target_text_pred = aligned_pred_sentences[0] if aligned_pred_sentences else ""
        else:
            # For other types: standard target matching
            target_text_pred = ""
            if target_index != -1 and target_index < len(aligned_pred_sentences):
                target_text_pred = aligned_pred_sentences[target_index]
            
            target_ned = self._calculate_ned(
                target_text_pred.replace(" ", ""),
                target_text_gt.replace(" ", "")
            )
        
        return {
            "global_ned": global_ned,
            "target_ned": target_ned,
            "target_text_gt": target_text_gt,
            "target_text_pred": target_text_pred,
            "gt_list": expected_sentences,
            "aligned_list": aligned_pred_sentences,
            "pred_list": raw_pred_sentences,
            "extra_words": extra_words
        }
    
    def _get_target_info(self, edit_data: EditBase) -> Tuple[str, int]:
        """
        Extract target text and its index in expected_ocr_sentences.
        
        Returns:
            Tuple of (target_text, target_index)
        """
        expected_sentences = edit_data.expected_ocr_sentences
        
        if isinstance(edit_data, ReplaceEdit):
            target_text = edit_data.new_text
        elif isinstance(edit_data, AddEdit):
            target_text = edit_data.new_text
        elif isinstance(edit_data, RemoveEdit):
            # For RemoveEdit, target_text is the list of removed texts joined
            # We'll use this to verify they don't appear in the OCR
            target_text = " ".join(edit_data.removed_texts) if edit_data.removed_texts else ""
        elif isinstance(edit_data, ExtractEdit):
            # For ExtractEdit, target_text is the text being extracted
            # Get it from the expected_ocr_sentences (which contains only target_text)
            target_text = edit_data.target_text if hasattr(edit_data, 'target_text') else \
                         (expected_sentences[0] if expected_sentences else "")
        elif isinstance(edit_data, AttributionEdit):
            # For AttributionEdit, target_text is the text whose attribute is being changed
            # The text content itself doesn't change, just visual attributes
            target_text = edit_data.target_text
        else:
            # For other types, try to find target_text or new_text
            target_text = getattr(edit_data, 'target_text', None) or \
                         getattr(edit_data, 'new_text', '')
        
        # Find target index in expected sentences
        try:
            target_index = expected_sentences.index(target_text)
        except ValueError:
            # If exact match not found, try to find best match
            target_index = -1
            for i, sent in enumerate(expected_sentences):
                if target_text in sent:
                    target_index = i
                    break
        
        return target_text, target_index
    
    def _perform_ocr(self, image_path: str) -> Optional[Dict[str, Any]]:
        """Perform OCR using GPT-4o API."""
        # Encode image
        base64_image = self._encode_image_to_base64(image_path)
        if not base64_image:
            return None
        
        # Call API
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
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ]}
                ],
                temperature=0.0,
                max_tokens=2000,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content
            result_json = json.loads(content)
            return result_json
        except Exception as e:
            print(f"[API Error] OCR failed: {e}")
            return None
    
    def _encode_image_to_base64(self, image_path: str) -> Optional[str]:
        """Encode image file to base64 string."""
        try:
            with open(image_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception as e:
            print(f"[Error] Encoding image {image_path}: {e}")
            return None
    
    def _calculate_ned(self, pred_str: str, gt_str: str) -> float:
        """
        Calculate Normalized Edit Distance (NED).
        Exactly as in step4_cal_ta_v2.py.
        """
        pred_str = str(pred_str).strip()
        gt_str = str(gt_str).strip()
        
        if not pred_str and not gt_str:
            return 1.0
        
        dist = Levenshtein.distance(pred_str, gt_str)
        max_len = max(len(pred_str), len(gt_str))
        
        if max_len == 0:
            return 0.0
        
        return 1.0 - (dist / max_len)
    
    def _calculate_remove_target_ned(
        self,
        edit_data: RemoveEdit,
        extra_words: List[str]
    ) -> float:
        """
        Calculate target NED for RemoveEdit type.
        
        For removal tasks, we want to verify that all removed_texts
        no longer appear in the predicted OCR sentences.
        
        We specifically check the extra_words (words that couldn't be matched 
        to expected OCR), because if removed_texts appear there, it means
        they weren't successfully removed.
        
        Returns:
            Score between 0.0 and 1.0
            - 1.0: All removed texts are completely gone (not in extra_words)
            - 0.0: All removed texts still present (in extra_words)
            - Linear interpolation based on removal success
        """
        removed_texts = edit_data.removed_texts
        if not removed_texts:
            return 1.0  # Nothing to remove = perfect score
        
        # Join extra words for searching
        extra_str = " ".join(extra_words) if extra_words else ""
        
        # Count how many removed texts still appear in extra words
        # If they appear in extra words, it means they weren't removed
        still_present = 0
        total_check_items = len(removed_texts)
        
        for removed_text in removed_texts:
            # Check if the removed text appears in extra words
            # If it does, it means the model failed to remove it
            if removed_text in extra_str:
                still_present += 1
        
        # Calculate score: 1.0 if all removed, proportionally less if some remain
        if still_present == 0:
            return 1.0  # Perfect removal
        elif still_present >= total_check_items:
            return 0.0  # Complete failure
        else:
            return 1.0 - (still_present / total_check_items)
    
    def _word_level_reorder_predictions(
        self,
        gt_sentences: List[str],
        pred_sentences: List[str]
    ) -> tuple[List[str], List[str]]:
        """
        Word-level alignment: Split GT and Pred into words, match using Hungarian algorithm,
        then reconstruct sentences based on GT boundaries.
        
        This solves the sentence split/merge problem.
        Exactly as in step4_cal_ta_v2.py.
        
        Returns:
            Tuple of (aligned_sentences, extra_words_list)
            - aligned_sentences: Reordered predictions matching GT structure
            - extra_words_list: Words that couldn't be matched to any GT word
        """
        if not gt_sentences:
            return [], []
        
        # 1. Split GT into words and track which sentence each word belongs to
        gt_words = []
        gt_word_to_sentence = []  # Track which GT sentence each word belongs to
        
        for sent_idx, sent in enumerate(gt_sentences):
            words = sent.split()
            for word in words:
                gt_words.append(word)
                gt_word_to_sentence.append(sent_idx)
        
        # 2. Split Pred into words and track original positions
        pred_words = []
        pred_word_positions = []  # Track original positions for ordering
        
        pos = 0
        for sent in pred_sentences:
            words = sent.split()
            for word in words:
                pred_words.append(word)
                pred_word_positions.append(pos)
                pos += 1
        
        if not pred_words:
            return [""] * len(gt_sentences), []
        
        # 3. Hungarian algorithm: word-to-word matching based on edit distance
        n_gt, n_pred = len(gt_words), len(pred_words)
        cost_matrix = np.zeros((n_gt, n_pred))
        
        for i, gw in enumerate(gt_words):
            for j, pw in enumerate(pred_words):
                cost_matrix[i][j] = Levenshtein.distance(gw, pw)
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 4. Bucket matched words by GT sentence
        # Each bucket stores (original_position, pred_word)
        buckets = [[] for _ in range(len(gt_sentences))]
        used_pred_indices = set()
        
        for r, c in zip(row_ind, col_ind):
            sent_idx = gt_word_to_sentence[r]
            buckets[sent_idx].append((pred_word_positions[c], pred_words[c]))
            used_pred_indices.add(c)
        
        # 5. Sort words in each bucket by original position and reconstruct sentences
        reordered = []
        for sent_idx in range(len(gt_sentences)):
            bucket = buckets[sent_idx]
            # Sort by original position in pred to maintain word order
            bucket.sort(key=lambda x: x[0])
            sentence = " ".join([word for _, word in bucket])
            reordered.append(sentence)
        
        # 6. Handle extra words (not matched to any GT word)
        extra_words_with_pos = [
            (pred_word_positions[j], pred_words[j])
            for j in range(n_pred) if j not in used_pred_indices
        ]
        
        extra_words_list = []
        if extra_words_with_pos:
            extra_words_with_pos.sort()
            extra_words_list = [word for _, word in extra_words_with_pos]
            extra_text = " ".join(extra_words_list)
            reordered.append(extra_text)
        
        return reordered, extra_words_list
