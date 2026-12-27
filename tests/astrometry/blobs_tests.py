import numpy as np
import pytest

from startrack.astrometry import blobs


@pytest.mark.parametrize("search_distance", [1, 2, 2.5])
@pytest.mark.parametrize("minimum_pixels", [0, 3, 8])
def test_cached_neighbour_counts_match_blob_identification(search_distance, minimum_pixels):
    search_array = np.zeros((7, 7), dtype=np.uint8)
    search_array[2:5, 2:5] = 255
    search_array[0, 0] = 255
    search_array[6, 6] = 1

    pixels, counts = blobs.count_blob_neighbours(search_array, search_distance)
    _, expected = blobs.identify_pixels_in_blobs(
        search_array, search_distance, minimum_pixels
    )

    np.testing.assert_array_equal(
        pixels[counts > minimum_pixels + 1], expected.reshape(-1, 2)
    )


def test_count_blob_neighbours_handles_empty_image():
    pixels, counts = blobs.count_blob_neighbours(np.zeros((2, 2)), 2)

    assert pixels.shape == (0, 2)
    assert counts.shape == (0,)


def test_identify_pixels_in_blobs_marks_pixels_in_dense_neighborhood():
    search_array = np.zeros((7, 7), dtype=np.uint8)
    search_array[2:5, 2:5] = 255
    search_array[0, 0] = 255

    blob_mask, pixels_in_blobs = blobs.identify_pixels_in_blobs(
        search_array, search_distance=2, minimum_pixels_for_blob=3
    )

    assert blob_mask.dtype == np.uint8
    expected_blob_region = np.array(
        [[0, 255, 0], [255, 255, 255], [0, 255, 0]], dtype=np.uint8
    )
    np.testing.assert_array_equal(blob_mask[2:5, 2:5], expected_blob_region)
    assert blob_mask[0, 0] == 0
    assert set(map(tuple, pixels_in_blobs)) == {
        (3, 2),
        (2, 3),
        (3, 3),
        (4, 3),
        (3, 4),
    }


def test_identify_pixels_in_blobs_returns_empty_results_when_no_pixels_qualify():
    search_array = np.zeros((3, 3), dtype=np.uint8)
    search_array[1, 1] = 255

    blob_mask, pixels_in_blobs = blobs.identify_pixels_in_blobs(
        search_array, search_distance=1, minimum_pixels_for_blob=0
    )

    assert not blob_mask.any()
    assert pixels_in_blobs.shape == (0,)


def test_identify_pixels_in_blobs_handles_empty_image():
    blob_mask, pixels_in_blobs = blobs.identify_pixels_in_blobs(
        np.zeros((0, 0), dtype=np.uint8),
        search_distance=2,
        minimum_pixels_for_blob=1,
    )

    assert blob_mask.shape == (0, 0)
    assert pixels_in_blobs.shape == (0,)


@pytest.mark.parametrize(
    ("minimum_pixels", "expected_center"),
    [(3, 255), (4, 0)],
)
def test_identify_pixels_in_blobs_uses_strict_minimum_pixel_boundary(
    minimum_pixels, expected_center
):
    search_array = np.zeros((5, 5), dtype=np.uint8)
    search_array[2, 1:4] = 255
    search_array[1:4, 2] = 255

    blob_mask, _ = blobs.identify_pixels_in_blobs(
        search_array, search_distance=2, minimum_pixels_for_blob=minimum_pixels
    )

    assert blob_mask[2, 2] == expected_center


def test_count_blobs_with_kmeans_returns_zero_for_no_pixels():
    count, candidates, scores = blobs.count_blobs_with_kmeans(np.array([]))

    assert count == 0
    assert candidates == []
    np.testing.assert_array_equal(scores, np.array([]))


@pytest.mark.parametrize(
    "pixels",
    [np.array([[1, 2]]), np.array([[1, 2], [3, 4]])],
)
def test_count_blobs_with_kmeans_returns_one_for_at_most_two_pixels(pixels):
    count, candidates, scores = blobs.count_blobs_with_kmeans(pixels)

    assert count == 1
    assert candidates == [1]
    np.testing.assert_array_equal(scores, np.array([1.0]))


def test_count_blobs_with_kmeans_selects_candidate_with_best_silhouette(
    monkeypatch,
):
    fit_calls = []
    scores_by_k = {2: 0.2, 3: 0.8, 4: 0.4}

    class FakeKMeans:
        def __init__(self, n_clusters, random_state):
            self.n_clusters = n_clusters
            fit_calls.append((n_clusters, random_state))

        def fit_predict(self, pixels):
            return np.full(len(pixels), self.n_clusters)

    monkeypatch.setattr(blobs, "MiniBatchKMeans", FakeKMeans)
    monkeypatch.setattr(
        blobs,
        "silhouette_score",
        lambda distances, labels, metric: scores_by_k[int(labels[0])]
        if metric == "precomputed" and distances.shape == (5, 5)
        else pytest.fail("Expected precomputed pairwise distances"),
    )
    pixels = np.array([[0, 0], [1, 1], [10, 10], [11, 11], [20, 20]])

    count, candidates, scores = blobs.count_blobs_with_kmeans(
        pixels, max_n_blobs=5, random_state=13
    )

    assert count == 3
    assert candidates == [2, 3, 4]
    assert scores == [0.2, 0.8, 0.4]
    assert fit_calls == [(2, 13), (3, 13), (4, 13)]


def test_count_blobs_with_kmeans_downsamples_large_input(monkeypatch):
    sampled_pixels = np.array([[0, 0], [10, 10], [20, 20]])
    sample_calls = []

    class FakeKMeans:
        def __init__(self, n_clusters, random_state):
            self.n_clusters = n_clusters

        def fit_predict(self, pixels):
            assert pixels is sampled_pixels
            return np.arange(len(pixels)) % self.n_clusters

    def fake_resample(pixels, n_samples, random_state):
        sample_calls.append((pixels, n_samples, random_state))
        return sampled_pixels

    monkeypatch.setattr(blobs, "MiniBatchKMeans", FakeKMeans)
    monkeypatch.setattr(blobs, "resample", fake_resample)
    monkeypatch.setattr(blobs, "silhouette_score", lambda *args, **kwargs: 0.5)
    pixels = np.arange(20).reshape(10, 2)

    blobs.count_blobs_with_kmeans(
        pixels, max_n_blobs=4, max_n_pixels=3, random_state=7
    )

    assert len(sample_calls) == 1
    sampled_input, sample_count, random_state = sample_calls[0]
    assert sampled_input is pixels
    assert sample_count == 3
    assert random_state == 7


def test_count_blobs_with_kmeans_chooses_first_candidate_when_scores_tie(
    monkeypatch,
):
    class FakeKMeans:
        def __init__(self, n_clusters, random_state):
            pass

        def fit_predict(self, pixels):
            return np.arange(len(pixels)) % 2

    monkeypatch.setattr(blobs, "MiniBatchKMeans", FakeKMeans)
    monkeypatch.setattr(blobs, "silhouette_score", lambda *args, **kwargs: 0.5)
    pixels = np.arange(12).reshape(6, 2)

    count, candidates, scores = blobs.count_blobs_with_kmeans(
        pixels, max_n_blobs=4
    )

    assert count == 2
    assert candidates == [2, 3]
    assert scores == [0.5, 0.5]


def test_count_blobs_with_kmeans_propagates_degenerate_clustering_error():
    pixels = np.ones((4, 2))

    with pytest.raises(ValueError, match="Number of labels is 1"):
        blobs.count_blobs_with_kmeans(pixels, max_n_blobs=3)


def test_count_blobs_with_flood_fill_counts_four_connected_components():
    search_array = np.zeros((4, 5), dtype=np.uint8)
    search_array[0, 0] = 255
    search_array[0, 1] = 255
    search_array[2, 2] = 255
    search_array[3, 3] = 255

    assert blobs.count_blobs_with_flood_fill(search_array) == 3
    assert search_array[0, 0] == 255


def test_count_blobs_with_flood_fill_treats_diagonal_pixels_as_separate():
    search_array = np.array([[255, 0], [0, 255]], dtype=np.uint8)

    assert blobs.count_blobs_with_flood_fill(search_array) == 2


def test_flood_fill_marks_connected_bright_pixels_and_respects_bounds():
    search_array = np.array([[255, 255], [0, 255]], dtype=np.uint8)
    visited_array = np.zeros_like(search_array, dtype=bool)

    result = blobs._flood_fill(
        search_array, visited_array, 0, 0, height=2, width=2
    )

    np.testing.assert_array_equal(result, [[True, True], [False, True]])


def test_flood_fill_does_not_visit_dark_or_out_of_bounds_start():
    search_array = np.zeros((2, 2), dtype=np.uint8)
    visited_array = np.zeros_like(search_array, dtype=bool)

    blobs._flood_fill(search_array, visited_array, 1, 1, height=2, width=2)
    blobs._flood_fill(search_array, visited_array, -1, 0, height=2, width=2)

    assert not visited_array.any()


def test_assess_blob_symmetry_returns_default_score():
    assert blobs.assess_blob_symmetry(np.zeros((3, 3))) == 1


def test_isolate_largest_blob_returns_last_filter_result(monkeypatch):
    detected_masks = [
        np.array([[1]], dtype=np.uint8),
        np.array([[2]], dtype=np.uint8),
        np.array([[3]], dtype=np.uint8),
    ]
    spot_counts = iter([2, 1, 0])
    detected_radii = []

    def fake_identify_pixels_in_blobs(
        search_array, search_distance, minimum_pixels_for_blob
    ):
        detected_radii.append(search_distance)
        return detected_masks[len(detected_radii) - 1], np.array([])

    monkeypatch.setattr(
        blobs, "identify_pixels_in_blobs", fake_identify_pixels_in_blobs
    )
    monkeypatch.setattr(
        blobs, "count_blobs_with_flood_fill", lambda _: next(spot_counts)
    )
    input_array = np.zeros((2, 2), dtype=np.uint8)

    result = blobs.isolate_largest_blob_in_cluster_of_blobs(
        input_array, detection_rad_guess=2, iteration_multiplier=2
    )

    np.testing.assert_array_equal(result, detected_masks[2])
    assert detected_radii == [2, 4, 8]


def test_isolate_largest_blob_processes_real_image_without_mutating_input():
    input_array = np.zeros((11, 11), dtype=np.uint8)
    input_array[3:8, 3:8] = 255
    original = input_array.copy()

    result = blobs.isolate_largest_blob_in_cluster_of_blobs(
        input_array, detection_rad_guess=1
    )

    assert result.shape == input_array.shape
    assert np.count_nonzero(result) > 0
    assert np.all(input_array[result != 0] == 255)
    np.testing.assert_array_equal(input_array, original)


def test_create_blob_bounding_box_expands_coordinate_extents():
    coords = np.array([[3, 7], [8, 2], [5, 4]])

    assert blobs.create_blob_bounding_box(coords, perimeter_expansion=2) == (
        10,
        1,
        9,
        0,
    )


def test_compute_blob_centroid_and_intensity_returns_weighted_centroid():
    blob_mask = np.array([[0, 0, 0], [0, 2, 0], [0, 0, 6]])

    centroid, intensity = blobs.compute_blob_centroid_and_intensity(blob_mask)

    assert centroid == pytest.approx([1.75, 1.75])
    assert intensity == 8


@pytest.mark.parametrize(
    "blob_mask",
    [np.zeros((2, 2)), np.array([1, 2, 3])],
)
def test_compute_blob_centroid_and_intensity_returns_nan_for_invalid_centroid(
    blob_mask,
):
    centroid, intensity = blobs.compute_blob_centroid_and_intensity(blob_mask)

    assert np.isnan(centroid).all()
    assert np.isnan(intensity)
