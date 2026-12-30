"""Unit tests for headless GuardVision CV inspection helpers."""

from cv_engine import compute_image_quality_metrics, detect_zone_occupancy


def test_quality_metrics_flat_vs_sharp():
    flat = [[100 for _ in range(8)] for _ in range(8)]
    step = [[0 if x < 4 else 255 for x in range(8)] for _ in range(8)]

    m_flat = compute_image_quality_metrics(flat)
    m_step = compute_image_quality_metrics(step)

    assert m_flat["mean_brightness"] == 100.0
    assert m_flat["blur_score"] == 0.0
    assert m_flat["edge_density"] == 0.0
    assert m_step["blur_score"] > m_flat["blur_score"]
    assert m_step["edge_density"] > 0.0


def test_zone_occupancy_overlap():
    assert detect_zone_occupancy((10, 10, 20, 20), (25, 25, 10, 10)) is True
    assert detect_zone_occupancy((0, 0, 10, 10), (20, 20, 10, 10)) is False
