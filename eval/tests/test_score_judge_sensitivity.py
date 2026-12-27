"""Unit tests for live LLM-as-Judge sensitivity & calibration runner."""

from eval.score_judge_sensitivity import _parse_judge_score, run_live_judge_sensitivity


def test_parse_judge_score():
    assert _parse_judge_score('{"score": 5}') == 5
    assert _parse_judge_score('Rating: 4/5') == 4
    assert _parse_judge_score('no number here') == 3


def test_run_live_judge_sensitivity_with_fake_judge():
    prompts = []

    def fake_judge(prompt: str) -> str:
        prompts.append(prompt)
        return '{"score": 5}'

    res = run_live_judge_sensitivity(provider="anthropic", draws=2, judge_fn=fake_judge)
    assert res["mode"] == "live"
    assert res["provider"] == "anthropic"
    assert res["draws_per_case"] == 2
    assert len(prompts) == 40
