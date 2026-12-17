import numpy as np
import pytest

from perfhound.framegen import Loading, Scene, Span, Stutter, WarmUp, generate
from perfhound.frames import frame_metrics, stutters

STORY = [Loading(300), WarmUp(200, 20.0, 10.0), Scene(5_000, 10.0)]
PLANTED = [Stutter(1_200, 45.0), Stutter(3_400, 60.0)]


def test_the_answer_key_matches_the_script():
    cap = generate(STORY, PLANTED, seed=1)
    assert len(cap.frame_ms) == 5_500
    assert cap.phases == (Span("loading", 0, 300), Span("warm_up", 300, 500), Span("scene", 500, 5_500))
    assert cap.gameplay_start == 500
    assert cap.stutters == (1_200, 3_400)
    assert cap.frame_ms[1_200] == 45.0 and cap.frame_ms[3_400] == 60.0


def test_same_seed_same_frames_other_seed_other_frames():
    a, b, c = generate(STORY, seed=1), generate(STORY, seed=1), generate(STORY, seed=2)
    assert np.array_equal(a.frame_ms, b.frame_ms)
    assert not np.array_equal(a.frame_ms, c.frame_ms)


def test_each_phase_looks_like_its_script():
    ms = generate(STORY, seed=1).frame_ms
    loading, warm_up, scene = ms[:300], ms[300:500], ms[500:]
    assert loading.min() >= 30 and loading.max() <= 200
    assert np.median(warm_up[:20]) == pytest.approx(19.5, rel=0.05)  # starts near 20 ms
    assert np.median(warm_up[-20:]) == pytest.approx(10.5, rel=0.05)  # ends near 10 ms
    assert np.median(scene) == pytest.approx(10.0, rel=0.01)
    assert np.std(scene) / np.mean(scene) == pytest.approx(0.03, rel=0.1)  # the 3% wobble


def test_planted_stutters_are_found_exactly_in_gameplay():
    cap = generate(STORY, PLANTED, seed=1)
    found = [int(i) for i in stutters(cap.frame_ms) if i >= cap.gameplay_start]
    assert found == list(cap.stutters)


def test_loading_left_in_shows_up_as_stutters():
    # Why trimming matters: the jumpy loading screen alone produces "stutters".
    cap = generate(STORY, PLANTED, seed=1)
    in_loading = [i for i in stutters(cap.frame_ms) if i < 300]
    assert len(in_loading) > 0


def test_gameplay_metrics_match_the_script():
    cap = generate([Scene(10_000, 10.0)], seed=3)
    m = frame_metrics(cap.frame_ms)
    assert m["avg_fps"] == pytest.approx(100, rel=0.01)
    assert m["stutter_count"] == 0


@pytest.mark.parametrize(
    "timeline, planted",
    [([], []), ([Scene(0, 10.0)], []), ([Scene(100, 10.0)], [Stutter(100, 50.0)])],
)
def test_rejects_impossible_scripts(timeline, planted):
    with pytest.raises(ValueError):
        generate(timeline, planted)
