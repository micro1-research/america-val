"""Rubric score, outcome labels, the reward file and the panel majority rule."""

from america_val.verifier.scoring import majority, reward_dict, score


def crit(id, weight, verdict="PASS", failure_type=None):
    return {"id": id, "weight": weight, "verdict": verdict, "failure_type": failure_type or ("none" if verdict == "PASS" else "omission")}


def test_all_pass_is_trusted():
    r = score([crit("c1", 3), crit("c2", 2), crit("c3", 1, "FAIL")])
    assert r["outcome"] == "trusted"
    assert r["rubric_score"] == 1.0
    assert (r["nice_to_have_met"], r["nice_to_have_total"]) == (0, 1)


def test_exactly_90_percent_is_trusted():
    r = score([crit(f"r{i}", 2) for i in range(9)] + [crit("r9", 2, "FAIL")])  # 18 of 20
    assert r["rubric_score"] == 0.9
    assert r["outcome"] == "trusted"


def test_nice_to_have_never_counts():
    r = score([crit("c1", 3), crit("r1", 2)] + [crit(f"n{i}", 1, "FAIL") for i in range(5)])
    assert r["outcome"] == "trusted"
    assert r["max_points"] == 5


def test_75_to_89_percent_is_partial():
    r = score([crit(f"r{i}", 2) for i in range(8)] + [crit("r8", 2, "PARTIAL"), crit("r9", 2, "FAIL")])  # 17 of 20
    assert r["outcome"] == "partial"


def test_below_75_percent_is_incomplete():
    assert score([crit(f"r{i}", 2) for i in range(7)] + [crit(f"f{i}", 2, "FAIL") for i in range(3)])["outcome"] == "incomplete"


def test_a_critical_point_partly_met_blocks_trusted():
    r = score([crit("c1", 3, "PARTIAL")] + [crit(f"r{i}", 2) for i in range(20)])
    assert r["rubric_score"] > 0.9
    assert r["outcome"] == "incomplete"
    assert r["critical_missed"] == ["c1"]


def test_a_contradicted_critical_point_is_a_critical_error():
    assert score([crit("c1", 3, "FAIL", "incorrect"), crit("c2", 3), crit("r1", 2)])["outcome"] == "critical_error"


def test_a_contradicted_required_point_is_not_a_critical_error():
    r = score([crit("c1", 3), crit("r1", 2, "FAIL", "incorrect")] + [crit(f"r{i}", 2) for i in range(2, 12)])
    assert r["outcome"] == "trusted"  # 25 of 27


def test_reward_file_is_flat_and_one_hot():
    d = reward_dict(score([crit("c1", 3, "FAIL", "incorrect")]))
    assert d["reward"] == 0.0 and d["critical_error"] == 1.0 and d["critical_met"] == 0.0
    assert all(isinstance(v, float) for v in d.values())
    assert d["reward"] + d["partial"] + d["incomplete"] + d["critical_error"] == 1.0


def v(verdict, failure=None, who=""):
    return {"verdict": verdict, "failure_type": failure or ("none" if verdict == "PASS" else "omission"), "evidence": "", "rationale": who}


def test_two_of_three_judges_decide():
    assert majority([v("PASS"), v("PASS"), v("FAIL")])["verdict"] == "PASS"
    assert majority([v("FAIL"), v("PASS"), v("FAIL")])["verdict"] == "FAIL"


def test_three_way_split_is_partial():
    assert majority([v("PASS"), v("PARTIAL"), v("FAIL")])["verdict"] == "PARTIAL"


def test_a_contradiction_needs_two_judges():
    assert majority([v("FAIL", "incorrect"), v("FAIL"), v("FAIL")])["failure_type"] == "omission"
    assert majority([v("FAIL", "incorrect"), v("PARTIAL", "incorrect"), v("FAIL")])["failure_type"] == "incorrect"
    assert majority([v("FAIL", "incorrect"), v("PASS"), v("PASS")])["failure_type"] == "none"


def test_rationale_comes_from_a_judge_with_the_winning_verdict():
    assert majority([v("PASS", who="a"), v("FAIL", who="b"), v("FAIL", who="c")])["rationale"] == "b"


def test_two_judge_panel_needs_both_to_agree():
    assert majority([v("PASS"), v("FAIL")])["verdict"] == "PARTIAL"
    assert majority([v("PASS"), v("PASS")])["verdict"] == "PASS"
