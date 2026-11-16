import numpy as np
import pytest
from PIL import Image

from startrack.post_processing import post_processor
from startrack.post_processing.post_processor import PostProcessor


def make_processor(tmp_path, image=None, verbosity=0):
    processor = PostProcessor.__new__(PostProcessor)
    processor.inputs = PostProcessor.StackedImageInputs(
        data_directory=tmp_path, verbosity=verbosity
    )
    if image is None:
        image = np.zeros((4, 5, 3), dtype=np.float64)
    processor.rgb_raw = np.asarray(image, dtype=np.float64)
    processor.rgb_processing = processor.rgb_raw.copy()
    processor.background_mask = None
    processor.processing_details = {
        "dynamic_range_boosted": 0,
        "background_neutralised": 0,
        "noise_reduced": 0,
        "vignette_corrected": 0,
    }
    return processor


def test_post_processor_loads_rgb_tiff_as_float64(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    expected = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
    Image.fromarray(expected).save(output_dir / "processing_stacked_frame_rgb.tiff")

    processor = PostProcessor(data_directory=tmp_path, verbosity=0)

    np.testing.assert_array_equal(processor.rgb_raw, expected.astype(np.float64))
    assert processor.rgb_raw.dtype == np.float64
    np.testing.assert_array_equal(processor.rgb_processing, processor.rgb_raw)
    assert processor.background_mask is None


def test_post_processor_raises_if_input_tiff_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Stacked image not found"):
        PostProcessor(data_directory=tmp_path)


def test_align_channel_histogram_maps_channels_to_brightest_distribution(
    tmp_path, capsys
):
    image = np.array(
        [
            [[10, 20, 30], [20, 40, 60]],
            [[30, 60, 90], [40, 80, 120]],
        ],
        dtype=np.float64,
    )
    processor = make_processor(tmp_path, image)

    result = processor.align_channel_histogram(green_weight=1)

    assert result is processor
    assert np.all(processor.rgb_processing[:, :, 0] == image[:, :, 2])
    assert np.all(processor.rgb_processing[:, :, 1] == image[:, :, 2])
    assert "complete" in capsys.readouterr().out


@pytest.mark.parametrize("weight", [-0.01, 1.01])
def test_align_channel_histogram_rejects_out_of_range_weight(tmp_path, weight):
    processor = make_processor(tmp_path)

    with pytest.raises(ValueError, match="Invalid green_weight"):
        processor.align_channel_histogram(green_weight=weight)


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_align_channel_histogram_accepts_weight_boundaries(tmp_path, weight):
    processor = make_processor(tmp_path, np.ones((2, 2, 3)) * [10, 20, 30])

    assert processor.align_channel_histogram(green_weight=weight) is processor


def test_align_channel_histogram_runs_histograms_when_verbose(monkeypatch, tmp_path):
    processor = make_processor(tmp_path, np.ones((2, 2, 3)), verbosity=1)
    calls = []
    monkeypatch.setattr(
        processor, "_generate_histogram", lambda: calls.append("histogram")
    )

    processor.align_channel_histogram()

    assert calls == ["histogram", "histogram"]


def test_generate_histogram_plots_three_channels_and_returns_self(monkeypatch, tmp_path):
    processor = make_processor(tmp_path, np.ones((2, 3, 3)))
    calls = {"histograms": 0, "plots": 0}
    for name in (
        "figure", "title", "xlabel", "ylabel", "legend", "grid", "xlim", "show"
    ):
        monkeypatch.setattr(post_processor.plt, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        post_processor.plt,
        "semilogy",
        lambda *args, **kwargs: calls.__setitem__(
            "histograms", calls["histograms"] + 1
        ),
    )
    monkeypatch.setattr(
        post_processor.plt,
        "plot",
        lambda *args, **kwargs: calls.__setitem__("plots", calls["plots"] + 1),
    )

    assert processor._generate_histogram() is processor
    assert calls == {"histograms": 3, "plots": 3}


def test_match_channels_maps_quantiles_and_preserves_input_shape():
    source = np.array([[0, 0, 10, 20]])
    target = np.array([[5, 5, 15, 25]])

    result = PostProcessor._match_channels(source, target)

    np.testing.assert_array_equal(result, target)


def test_match_channels_handles_constant_source_channel():
    source = np.full((2, 2), 5)
    target = np.array([[10, 20], [30, 40]])

    result = PostProcessor._match_channels(source, target)

    np.testing.assert_array_equal(result, np.full((2, 2), 40))


def test_neutralise_background_colour_aligns_background_channel_means(
    tmp_path, capsys
):
    image = np.array([[[100, 120, 140], [20, 30, 40]]], dtype=np.float64)
    processor = make_processor(tmp_path, image)
    processor.background_mask = np.array([[[1, 1, 1], [0, 0, 0]]])

    result = processor.neutralise_background_colour()

    assert result is processor
    np.testing.assert_allclose(processor.rgb_processing[0, 0], [140, 140, 140])
    assert np.all((processor.rgb_processing >= 0) & (processor.rgb_processing <= 255))
    assert "Neutralising background colour" in capsys.readouterr().out


def test_neutralise_background_colour_extracts_mask_if_missing(monkeypatch, tmp_path):
    processor = make_processor(tmp_path, np.ones((2, 2, 3)) * 30)
    calls = []

    def extract_mask():
        calls.append(True)
        processor.background_mask = np.ones((2, 2, 3))

    monkeypatch.setattr(processor, "_extract_background_with_segmentation", extract_mask)

    processor.neutralise_background_colour()

    assert calls == [True]


def test_neutralise_background_colour_handles_saturated_background(tmp_path):
    image = np.array([[[255, 255, 255], [100, 120, 140]]], dtype=np.float64)
    processor = make_processor(tmp_path, image)
    processor.background_mask = np.array([[[1, 1, 1], [0, 0, 0]]])

    processor.neutralise_background_colour()

    assert np.isfinite(processor.rgb_processing).all()
    np.testing.assert_array_equal(processor.rgb_processing[0, 0], [255, 255, 255])


def test_remove_vignette_corrects_constant_image_without_changing_it(tmp_path):
    image = np.full((9, 9, 3), 80.0)
    processor = make_processor(tmp_path, image)
    processor.background_mask = np.ones((9, 9), dtype=bool)

    result = processor.remove_vignette()

    assert result is processor
    np.testing.assert_allclose(processor.rgb_processing, image, atol=1e-10)


def test_remove_vignette_requests_background_mask_if_missing(monkeypatch, tmp_path):
    processor = make_processor(tmp_path, np.full((9, 9, 3), 80.0))
    calls = []

    def extract_mask():
        calls.append(True)
        processor.background_mask = np.ones((9, 9), dtype=bool)

    monkeypatch.setattr(processor, "_extract_background_with_segmentation", extract_mask)

    processor.remove_vignette()

    assert calls == [True]


def test_boost_dynamic_range_applies_gamma_and_returns_self(tmp_path):
    processor = make_processor(tmp_path, np.array([[[0, 25, 100]]], dtype=float))

    result = processor.boost_dynamic_range(gamma=2)

    assert result is processor
    np.testing.assert_allclose(processor.rgb_processing, [[[0, 6.25, 100]]])


def test_save_image_as_tiff_clips_scales_to_uint16(monkeypatch, tmp_path):
    processor = make_processor(tmp_path, np.array([[[-1, 10, 300]]], dtype=float))
    calls = []
    monkeypatch.setattr(
        post_processor.tifffile,
        "imwrite",
        lambda path, image: calls.append((path, image.copy())),
    )

    result = processor.save_image_as_tiff()

    assert result is processor
    assert calls[0][0] == tmp_path / "outputs" / "processed_rgb.tiff"
    np.testing.assert_array_equal(calls[0][1], [[[0, 2570, 65535]]])
    assert calls[0][1].dtype == np.uint16


def test_extract_background_segmentation_creates_three_channel_mask(
    monkeypatch, tmp_path
):
    processor = make_processor(tmp_path, np.ones((40, 40, 3)) * 100)
    calls = {}

    class FakeScaler:
        def fit_transform(self, values):
            calls["features_shape"] = values.shape
            return values

    class FakeHDBSCAN:
        def __init__(self, min_cluster_size, min_samples):
            calls["cluster_params"] = (min_cluster_size, min_samples)

        def fit_predict(self, values):
            calls["fit_shape"] = values.shape
            return np.array([1, 1, 1, 2])

    class FakeHDBSCANModule:
        HDBSCAN = FakeHDBSCAN

    monkeypatch.setattr(post_processor, "StandardScaler", FakeScaler)
    monkeypatch.setattr(post_processor, "hdbscan", FakeHDBSCANModule)
    monkeypatch.setattr(
        processor, "_downsample_with_binning", lambda image, downsample_factor: image[::20, ::20]
    )

    result = processor._extract_background_with_segmentation()

    assert result is processor
    assert calls["features_shape"] == (4, 5)
    assert calls["fit_shape"] == (4, 5)
    assert calls["cluster_params"] == (1, 1)
    assert processor.background_mask.shape == (40, 40, 3)
    assert processor.background_mask.dtype == np.bool_


def test_revert_image_scale_resizes_labels_with_nearest_neighbor(
    monkeypatch, tmp_path
):
    processor = make_processor(tmp_path, np.zeros((4, 6, 3)))
    calls = {}
    expected = np.zeros((4, 6), dtype=np.uint16)
    monkeypatch.setattr(
        post_processor.cv2,
        "resize",
        lambda image, size, interpolation: calls.update(
            image=image, size=size, interpolation=interpolation
        ) or expected,
    )

    result = processor._revert_image_scale(np.array([[0, 1], [2, 3]]))

    assert result is expected
    assert calls["size"] == (6, 4)
    assert calls["interpolation"] == post_processor.cv2.INTER_NEAREST
    assert calls["image"].dtype == np.uint16


@pytest.mark.parametrize(
    ("image", "gamma", "expected"),
    [
        (np.array([0.0, 25.0, 100.0]), 2, np.array([0.0, 6.25, 100.0])),
        (np.zeros((2, 2)), 2, np.zeros((2, 2))),
        (np.array([10.0, 20.0]), 1, np.array([10.0, 20.0])),
    ],
)
def test_adjust_gamma_handles_regular_and_zero_images(image, gamma, expected):
    np.testing.assert_allclose(PostProcessor._adjust_gamma(image, gamma), expected)


def test_downsample_with_binning_averages_blocks_and_crops_remainder():
    image = np.arange(5 * 5, dtype=np.float64).reshape((5, 5, 1))

    result = PostProcessor._downsample_with_binning(image, 2)

    assert result.shape == (2, 2, 1)
    np.testing.assert_allclose(
        result[:, :, 0], [[3.0, 5.0], [13.0, 15.0]]
    )
    assert result.dtype == np.float32


def test_downsample_with_binning_factor_one_returns_original():
    image = np.ones((2, 3, 3))

    assert PostProcessor._downsample_with_binning(image, 1) is image


@pytest.mark.parametrize("factor", [0, -1])
def test_downsample_with_binning_rejects_nonpositive_factor(factor):
    with pytest.raises(ValueError, match="at least 1"):
        PostProcessor._downsample_with_binning(np.ones((2, 2, 3)), factor)


def test_downsample_with_binning_rejects_noninteger_factor():
    with pytest.raises(TypeError, match="must be an integer"):
        PostProcessor._downsample_with_binning(np.ones((2, 2, 3)), 1.5)
