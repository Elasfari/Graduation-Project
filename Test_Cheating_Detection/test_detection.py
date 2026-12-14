# Run from the repo root:  python -m pytest Test_Cheating_Detection
from Test_Cheating_Detection.detection import analyze_results


def frame(name, people, phone=False):
    return {"image_path": name, "people_count": people, "communication_device_present": phone}


def test_flags_phone_extra_people_and_count_changes():
    analysis = analyze_results([frame("f0", 1), frame("f1", 2), frame("f2", 1, phone=True)])
    assert analysis["phone_usage_frames"] == ["f2"]
    assert analysis["multiple_people_frames"] == ["f1"]
    assert len(analysis["people_count_changes"]) == 2


def test_steady_single_candidate_is_clean():
    analysis = analyze_results([frame(f"f{i}", 1) for i in range(5)])
    assert analysis["phone_usage_frames"] == []
    assert analysis["people_count_changes"] == []
