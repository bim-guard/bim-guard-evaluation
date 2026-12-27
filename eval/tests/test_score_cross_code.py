"""
eval/tests/test_score_cross_code.py
---------------------------------------------
Unit tests for cross-jurisdiction generalization benchmark (OBC vs. SBC).
"""

from eval.score_cross_code import (
    run_cross_code_benchmark,
    run_live_cross_code_benchmark,
    score_jurisdiction_extraction,
)
from eval.eval_gold_sbc_chapter10 import GOLD_RULES as SBC_GOLD_RULES


def test_sbc_gold_rules_loaded():
    assert len(SBC_GOLD_RULES) >= 20
    for r in SBC_GOLD_RULES:
        assert "clause_ref" in r
        assert "target_entity" in r
        assert "property_name" in r
        assert "operator" in r


def test_score_cross_code_benchmark():
    res = run_cross_code_benchmark()
    assert "obc_results" in res
    assert "sbc_results" in res
    assert "generalization_summary" in res
    assert "provenance" in res

    summary = res["generalization_summary"]
    assert summary["delta_f1"] < 0.05
    assert "PASS" in summary["generalization_status"]


def test_live_cross_code_benchmark_forwards_sampling_params():
    seen_params = []

    class FakeExtractor:
        async def extract_rules_from_text(
            self,
            text: str,
            *,
            chunk_index: int = 1,
            total_chunks: int = 1,
            model: str | None = None,
            temperature: float | None = None,
            seed: int | None = None,
        ) -> list[dict]:
            seen_params.append((model, temperature, seed))
            return [
                {
                    "target": "IfcDoor",
                    "operator": ">=",
                    "check_value": "810",
                }
            ]

    res = run_live_cross_code_benchmark(
        model="test-model",
        temperature=0.0,
        seed=42,
        extractor=FakeExtractor(),
    )
    assert res["mode"] == "live"
    assert res["sampling_params"] == {"model": "test-model", "temperature": 0.0, "seed": 42}
    assert seen_params and all(p == ("test-model", 0.0, 42) for p in seen_params)
