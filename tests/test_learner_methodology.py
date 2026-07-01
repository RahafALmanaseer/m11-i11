"""YOUR tests for the evaluation methodology helpers.

Per the integration guide, write at least 3 substantive tests against the
scorer helpers in `lib/`. At least 1 assertion per test. The autograder
enforces the structure via AST.
"""

import pytest
from lib import ner_scorer, cypher_normalizer, grounding_scorer

def test_ner_scorer_handles_perfect_match():
    """compute_micro_f1 returns (1.0, 1.0, 1.0) on identical predictions and gold."""
    pred = {"d1": [{"entity_text": "A", "entity_label": "ORG"}]}
    gold = {"d1": [{"entity_text": "A", "entity_label": "ORG"}]}
    
    results = ner_scorer.compute_micro_f1(pred, gold)
    
    assert results[2] == 1.0
    assert results[0] == 1.0
    assert results[1] == 1.0

def test_cypher_normalizer_collapses_whitespace():
    """normalize_cypher collapses runs of whitespace to a single space."""
    raw = "MATCH    (n)\n RETURN  n"
    normalized = cypher_normalizer.normalize_cypher(raw)
    assert normalized == "MATCH (n) RETURN n"

def test_grounding_scorer_excludes_declines():
    """is_decline returns True for the canonical decline string only."""
    decline_str = "I cannot answer this from the available sources."
    
    assert grounding_scorer.is_decline({"answer": decline_str}) is True
    assert grounding_scorer.is_decline({"answer": "Hello"}) is False