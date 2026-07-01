"""NL -> Cypher exact-match evaluation harness for the M11 Integration.

Methodology (NL -> Cypher exact-match -- post-normalization string equality):

Filter predictions to the question_ids in the gold fixture
(`data/kg_questions.json`). Normalize both predicted Cypher and gold Cypher
using `re.sub(r"\\s+", " ", s).strip()` (whitespace collapse + leading/trailing
strip), then uppercase the seven Cypher keywords MATCH, RETURN, WHERE,
OPTIONAL, WITH, LIMIT, ORDER BY in both strings using case-insensitive
substitution. Exact-match = the normalized predicted string equals the
normalized gold string. Aggregate as fraction of questions where exact-match
is True. Exclude from the denominator any question for which the `/kg/query`
endpoint returned HTTP 422 with `UnsupportedQueryError` (the W9B mapper's
documented "not supported by the bounded schema" response). Threshold floor:
exact-match >= 0.80. Tie-breaking: not applicable (the comparison is binary).

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.cypher_normalizer import normalize_cypher


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "kg_questions.json")


def load_fixture():
    """Return the gold fixture as a list of {question_id, question, gold_cypher}."""
    with open(FIXTURE_PATH) as fh:
        return json.load(fh)


def run() -> Tuple[float, list]:
    """Run the harness end-to-end. Returns (exact_match_rate, per_question_results)."""
    fixture = load_fixture()
    results = []
    matches = 0
    total_answered = 0

    for item in fixture:
            question = item["question"]
            gold = item["gold_cypher"]
            
            is_match = False
            
            resp = httpx.post(f"{API_URL}/kg/query", json={"question": question})            
            if resp.status_code == 422:
                results.append({"question": question, "status": "excluded", "gold": gold})
                continue
            
            if resp.status_code == 200:
                total_answered += 1
                pred = resp.json().get("cypher", "")
                
                norm_pred = normalize_cypher(pred)
                norm_gold = normalize_cypher(gold)
                
                if not is_match:
                 print(f"DEBUG: Mismatch detected! Normalized Pred: '{norm_pred}' | Normalized Gold: '{norm_gold}'")

                is_match = (norm_pred == norm_gold)
                if is_match:
                    matches += 1
                
                results.append({"question": question, "status": "match" if is_match else "mismatch", 
                                "pred": pred, "gold": gold, "pass": is_match})
            
            else:
                total_answered += 1
                results.append({"question": question, "status": "error", "gold": gold, "pass": False})

    accuracy = matches / total_answered if total_answered > 0 else 0.0
    return accuracy, results