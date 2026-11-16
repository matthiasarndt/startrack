import numpy as np
import pytest

from startrack.astrometry import stars


def test_detect_stars_uses_blob_pixels_and_returns_cluster_count(monkeypatch):
    pixels = np.array([[1, 2], [3, 4]])
    calls = {}

    def fake_identify_pixels(**kwargs):
        calls["identify"] = kwargs
        return np.zeros((5, 5)), pixels

    def fake_count_blobs(**kwargs):
        calls["count"] = kwargs
        return 2, [2], [0.8]

    monkeypatch.setattr(stars, "identify_pixels_in_blobs", fake_identify_pixels)
    monkeypatch.setattr(stars, "count_blobs_with_kmeans", fake_count_blobs)

    result = stars.detect_stars(np.ones((5, 5)), search_radius=3, min_pixels=7)

    assert result == (2, pixels)
    assert calls["identify"]["search_distance"] == 3
    assert calls["identify"]["minimum_pixels_for_blob"] == 7
    assert calls["count"]["pixels_in_blobs"] is pixels


def test_characterise_stars_builds_catalogue_and_filters_nan_results(monkeypatch):
    pixels = np.array([[1, 1], [2, 2], [8, 8]])
    calls = []

    class FakeKMeans:
        def __init__(self, n_clusters, random_state):
            assert n_clusters == 2
            assert random_state == 42

        def fit_predict(self, data):
            assert data is pixels
            return np.array([0, 0, 1])

    def fake_compute(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return [2.5, 3.5], 200
        return [np.nan, np.nan], np.nan

    monkeypatch.setattr(stars, "KMeans", FakeKMeans)
    monkeypatch.setattr(stars, "_compute_star_centroid_and_intensity", fake_compute)

    centroids, magnitudes = stars.characterise_stars(
        2, pixels, np.zeros((10, 10)), threshold=100
    )

    np.testing.assert_array_equal(centroids, [[2.5, 3.5]])
    np.testing.assert_array_equal(magnitudes, [200])
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0]["star_pixels_xy"], [[1, 1], [2, 2]])
    np.testing.assert_array_equal(calls[1]["star_pixels_xy"], [[8, 8]])
    assert all(call["detection_threshold"] == 100 for call in calls)


def test_characterise_stars_shows_catalogue_when_verbose(monkeypatch):
    centroids = np.array([[1.0, 2.0]])
    magnitudes = np.array([10.0])
    show_calls = []

    class FakeKMeans:
        def __init__(self, n_clusters, random_state):
            pass

        def fit_predict(self, data):
            return np.array([0])

    monkeypatch.setattr(stars, "KMeans", FakeKMeans)
    monkeypatch.setattr(
        stars,
        "_compute_star_centroid_and_intensity",
        lambda **kwargs: ([1.0, 2.0], 10),
    )
    monkeypatch.setattr(
        stars, "show_detected_stars", lambda **kwargs: show_calls.append(kwargs)
    )
    mono_frame = np.zeros((3, 3))

    result = stars.characterise_stars(
        1, np.array([[1, 1]]), mono_frame, threshold=100, verbosity=1
    )

    np.testing.assert_array_equal(result[0], centroids)
    np.testing.assert_array_equal(result[1], magnitudes)
    assert len(show_calls) == 1
    assert show_calls[0]["mono_array"] is mono_frame
    np.testing.assert_array_equal(show_calls[0]["centroid_list"], centroids)
    np.testing.assert_array_equal(show_calls[0]["magnitude_list"], magnitudes)


def test_characterise_stars_rejects_zero_stars():
    with pytest.raises(ValueError, match="n_clusters"):
        stars.characterise_stars(
            0, np.empty((0, 2)), np.zeros((3, 3)), threshold=100
        )


@pytest.mark.parametrize("spot_count", [0, 6])
def test_compute_star_centroid_rejects_invalid_spot_counts(monkeypatch, spot_count):
    monkeypatch.setattr(
        stars,
        "create_blob_bounding_box",
        lambda **kwargs: (4, 0, 4, 0),
    )
    monkeypatch.setattr(
        stars, "_generate_star_mask", lambda **kwargs: np.zeros((4, 4), dtype=np.uint8)
    )
    monkeypatch.setattr(stars, "count_blobs_with_flood_fill", lambda **kwargs: spot_count)

    centroid, intensity = stars._compute_star_centroid_and_intensity(
        np.zeros((5, 5)), np.array([[1, 1]]), detection_threshold=150
    )

    assert np.isnan(centroid).all()
    assert np.isnan(intensity)


def test_compute_star_centroid_uses_filtered_intensities_for_one_spot(monkeypatch):
    monkeypatch.setattr(
        stars, "create_blob_bounding_box", lambda **kwargs: (3, 0, 3, 0)
    )
    monkeypatch.setattr(
        stars,
        "_generate_star_mask",
        lambda **kwargs: np.array(
            [[255, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.uint8
        ),
    )
    monkeypatch.setattr(stars, "count_blobs_with_flood_fill", lambda **kwargs: 1)
    observed_masks = []

    def fake_centroid(blob_mask):
        observed_masks.append(blob_mask.copy())
        return [0.0, 0.0], int(blob_mask.sum())

    monkeypatch.setattr(stars, "compute_blob_centroid_and_intensity", fake_centroid)
    mono_frame = np.array(
        [[200, 150, 100], [50, 0, 0], [0, 0, 0]], dtype=np.uint8
    )

    centroid, intensity = stars._compute_star_centroid_and_intensity(
        mono_frame, np.array([[1, 1]]), detection_threshold=170
    )

    assert centroid == [0.0, 0.0]
    assert intensity == 200 + 150
    np.testing.assert_array_equal(
        observed_masks[0],
        [[200, 150, 0], [0, 0, 0], [0, 0, 0]],
    )


def test_compute_star_centroid_isolates_largest_blob_for_multiple_spots(
    monkeypatch,
):
    threshold_mask = np.full((4, 4), 255, dtype=np.uint8)
    isolated_mask = np.zeros((4, 4), dtype=np.uint8)
    isolated_mask[1, 1] = 255
    calls = {}
    monkeypatch.setattr(
        stars, "create_blob_bounding_box", lambda **kwargs: (4, 0, 4, 0)
    )
    monkeypatch.setattr(
        stars, "_generate_star_mask", lambda **kwargs: threshold_mask
    )
    monkeypatch.setattr(stars, "count_blobs_with_flood_fill", lambda **kwargs: 2)

    def fake_isolate(**kwargs):
        calls.update(kwargs)
        return isolated_mask

    monkeypatch.setattr(stars, "isolate_largest_blob_in_cluster_of_blobs", fake_isolate)
    monkeypatch.setattr(
        stars,
        "compute_blob_centroid_and_intensity",
        lambda blob_mask: ([1.0, 1.0], int(blob_mask.sum())),
    )

    centroid, intensity = stars._compute_star_centroid_and_intensity(
        np.zeros((4, 4), dtype=np.uint8),
        np.array([[1, 1]]),
        detection_threshold=120,
    )

    assert centroid == [1.0, 1.0]
    assert intensity == 255
    assert calls["input_array"] is threshold_mask
    assert calls["detection_rad_guess"] == pytest.approx(
        np.sqrt(16 / 2 / np.pi)
    )


@pytest.mark.parametrize(
    ("star_pixels", "expected_centroid", "expected_intensity"),
    [
        (np.array([[0, 0]]), [0.5, 0.5], 800),
        (np.array([[4, 4]]), [3.0, 3.0], 1800),
    ],
)
def test_compute_star_centroid_handles_crops_at_image_edges(
    monkeypatch, star_pixels, expected_centroid, expected_intensity
):
    crop_shapes = []

    def fake_generate_star_mask(bounded_star, threshold):
        crop_shapes.append(bounded_star.shape)
        return np.ones(bounded_star.shape, dtype=np.uint8) * 255

    monkeypatch.setattr(stars, "_generate_star_mask", fake_generate_star_mask)
    monkeypatch.setattr(stars, "count_blobs_with_flood_fill", lambda **kwargs: 1)
    mono_frame = np.full((5, 5), 200, dtype=np.uint8)

    centroid, intensity = stars._compute_star_centroid_and_intensity(
        mono_frame, star_pixels, detection_threshold=100
    )

    assert centroid == pytest.approx(expected_centroid)
    assert intensity == expected_intensity
    assert crop_shapes == [(2, 2) if star_pixels[0, 0] == 0 else (3, 3)]


def test_generate_star_mask_blurs_and_applies_greater_than_cutoff():
    image = np.zeros((7, 7), dtype=np.uint8)
    image[3, 3] = 255

    mask = stars._generate_star_mask(
        image, threshold=120, blur_r=0, intensity_cutoff=100
    )

    assert mask.dtype == np.uint8
    assert mask[3, 3] == 255
    assert np.count_nonzero(mask) == 1


def test_generate_star_mask_blur_includes_nearby_pixels_but_not_corners():
    image = np.zeros((7, 7), dtype=np.uint8)
    image[3, 3] = 255

    mask = stars._generate_star_mask(
        image, threshold=20, blur_r=1, intensity_cutoff=0
    )

    assert mask[3, 3] == 255
    assert mask[3, 2] == 255
    assert mask[2, 3] == 255
    assert mask[2, 2] == 0


def test_generate_star_mask_uses_larger_of_threshold_and_intensity_cutoff():
    image = np.array([[100, 101, 200]], dtype=np.uint8)

    mask = stars._generate_star_mask(
        image, threshold=150, blur_r=0, intensity_cutoff=100
    )

    np.testing.assert_array_equal(mask, [[0, 0, 255]])


def test_show_detected_stars_draws_markers_and_labels(monkeypatch):
    calls = {"scatter": []}
    monkeypatch.setattr(stars.plt, "figure", lambda **kwargs: calls.update(figure=kwargs))
    monkeypatch.setattr(stars.plt, "imshow", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        stars.plt,
        "scatter",
        lambda *args, **kwargs: calls["scatter"].append((args, kwargs)),
    )
    monkeypatch.setattr(stars.plt, "title", lambda value: calls.update(title=value))
    monkeypatch.setattr(stars.plt, "xlabel", lambda value: calls.update(xlabel=value))
    monkeypatch.setattr(stars.plt, "ylabel", lambda value: calls.update(ylabel=value))
    monkeypatch.setattr(stars.plt, "grid", lambda value: calls.update(grid=value))
    axes = type("Axes", (), {"invert_yaxis": lambda self: None})()
    monkeypatch.setattr(stars.plt, "gca", lambda: axes)
    monkeypatch.setattr(stars.plt, "show", lambda: calls.update(show=True))

    stars.show_detected_stars(
        np.zeros((3, 3)), np.array([[1.0, 2.0]]), np.array([np.pi])
    )

    assert calls["figure"] == {"figsize": (16, 12)}
    assert len(calls["scatter"]) == 1
    assert calls["scatter"][0][0] == (1.0, 2.0)
    assert calls["scatter"][0][1]["s"] == pytest.approx(51)
    assert calls["title"] == "Largest 1 stars detected inside search area"
    assert calls["xlabel"] == "x"
    assert calls["ylabel"] == "y"
    assert calls["grid"] is False
    assert calls["show"] is True
