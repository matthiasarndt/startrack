from types import SimpleNamespace

import numpy as np
import pytest

from startrack.integration import engine
from startrack.integration.engine import IntegrationEngine


def make_engine(tmp_path, chunk_size_gb=0):
    return IntegrationEngine(
        data_directory=tmp_path / "output",
        working_directory=tmp_path / "work",
        chunk_size_gb=chunk_size_gb,
    )


def test_stack_size_and_chunk_properties_handle_zero_chunk_size(tmp_path):
    integrator = make_engine(tmp_path, chunk_size_gb=0)
    integrator.frame_stack = SimpleNamespace(
        stack_shape=(2, 1, 5, 4),
        dtype=np.uint16,
        frame_shape=(5, 4),
    )

    assert integrator.stack_size_gb == pytest.approx(80 / 1024**3)
    assert integrator.chunk_width == 1
    assert integrator.n_chunks == 5


def test_chunk_width_is_capped_at_frame_height(tmp_path):
    integrator = make_engine(tmp_path, chunk_size_gb=1)
    integrator.frame_stack = SimpleNamespace(
        stack_shape=(1, 1, 3, 2),
        dtype=np.uint8,
        frame_shape=(3, 2),
    )

    assert integrator.chunk_width == 3
    assert integrator.n_chunks == 1


def test_process_chunk_omits_all_zero_frames_and_integrates_data(tmp_path):
    integrator = make_engine(tmp_path)
    stack = np.array(
        [
            [[[0, 0], [0, 0]]],
            [[[2, 4], [6, 8]]],
            [[[4, 6], [8, 10]]],
        ],
        dtype=np.uint16,
    )
    integrator.frame_stack = SimpleNamespace(memmap=stack)
    received = []

    class FakeIntegrator:
        def apply(self, data):
            received.append(data)
            return data.mean(axis=0)

    result = integrator._process_chunk(0, 2, FakeIntegrator())

    np.testing.assert_array_equal(result, [[[3, 5], [7, 9]]])
    assert received[0].shape[0] == 2
    assert received[0].dtype == np.float32


def test_process_chunk_raises_when_chunk_contains_only_zero_frames(tmp_path):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(
        memmap=np.zeros((2, 1, 2, 3), dtype=np.uint8)
    )

    with pytest.raises(ValueError, match=r"rows 1:2"):
        integrator._process_chunk(1, 2, object())


@pytest.mark.parametrize(
    ("colour", "expected_shape"),
    [
        ("mono", (1, 2, 3)),
        ("rgb+mono", (4, 2, 3)),
        ("rgb", (2, 3, 3)),
    ],
)
def test_preview_data_normalizes_clips_and_reorders_rgb(
    tmp_path, colour, expected_shape
):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(bit_depth=8, colours=colour)
    data = np.array(
        [
            [[-1, 100, 255], [300, 10, 0]],
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8, 9], [10, 11, 12]],
            [[13, 14, 15], [16, 17, 18]],
        ],
        dtype=np.float32,
    )
    if colour == "mono":
        data = data[:1]
    elif colour == "rgb":
        data = data[1:4]

    result = integrator._preview_data(data)

    assert result.shape == expected_shape
    assert result.min() >= 0
    assert result.max() <= 1
    if colour == "rgb":
        np.testing.assert_allclose(result, np.moveaxis(np.clip(data / 255, 0, 1), 0, -1))


def test_save_output_images_writes_mono_tiffs_with_uint16_scaling(
    monkeypatch, tmp_path
):
    integrator = make_engine(tmp_path)
    integrator.config.data_directory.mkdir(parents=True)
    integrator.frame_stack = SimpleNamespace(bit_depth=8, colours="mono")
    calls = []
    monkeypatch.setattr(engine, "imwrite", lambda path, image: calls.append((path, image.copy())))

    integrator._save_output_images(np.array([[[0, 128, 255]]], dtype=np.float32))

    assert [call[0].name for call in calls] == [
        "stacked_frame_mono.tiff",
        "processing_stacked_frame_mono.tiff",
    ]
    np.testing.assert_array_equal(calls[0][1], [[0, 32896, 65535]])
    assert calls[0][1].dtype == np.uint16


def test_save_output_images_writes_rgb_and_mono_for_rgb_mono_stack(
    monkeypatch, tmp_path
):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(bit_depth=16, colours="rgb+mono")
    calls = []
    monkeypatch.setattr(engine, "imwrite", lambda path, image: calls.append((path.name, image.copy())))
    stack_data = np.stack(
        [np.full((2, 2), 1), np.full((2, 2), 2), np.full((2, 2), 3), np.full((2, 2), 4)]
    )

    integrator._save_output_images(stack_data)

    assert [name for name, _ in calls] == [
        "stacked_frame_mono.tiff",
        "processing_stacked_frame_mono.tiff",
        "stacked_frame_rgb.tiff",
        "processing_stacked_frame_rgb.tiff",
    ]
    assert calls[2][1].shape == (2, 2, 3)
    np.testing.assert_array_equal(calls[2][1][0, 0], [2, 3, 4])


def test_process_stack_cleans_up_plot_even_if_chunk_fails(monkeypatch, tmp_path):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(
        frame_shape=(2, 2),
        n_channels=1,
        colours="mono",
        stack_shape=(1, 1, 2, 2),
        dtype=np.uint8,
    )
    monkeypatch.setattr(
        integrator, "_create_preview", lambda array: ("figure", "image")
    )
    monkeypatch.setattr(
        integrator,
        "_process_chunk",
        lambda *args: (_ for _ in ()).throw(RuntimeError("chunk failed")),
    )
    calls = []
    monkeypatch.setattr(engine.plt, "ioff", lambda: calls.append("ioff"))

    with pytest.raises(RuntimeError, match="chunk failed"):
        integrator._process_stack(object())

    assert calls == ["ioff"]


def test_process_stack_processes_partial_last_chunk_and_updates_preview(
    monkeypatch, tmp_path
):
    integrator = make_engine(tmp_path, chunk_size_gb=0)
    integrator.frame_stack = SimpleNamespace(
        frame_shape=(3, 2),
        n_channels=1,
        colours="mono",
        stack_shape=(2, 1, 3, 2),
        dtype=np.uint8,
    )
    chunks = []
    previews = []
    monkeypatch.setattr(
        integrator, "_create_preview", lambda array: ("figure", "image")
    )

    def process_chunk(start, end, method):
        chunks.append((start, end))
        return np.full((1, end - start, 2), start + 1, dtype=np.float32)

    monkeypatch.setattr(integrator, "_process_chunk", process_chunk)
    monkeypatch.setattr(
        integrator,
        "_update_preview",
        lambda fig, image, array: previews.append(array.copy()),
    )
    calls = []
    monkeypatch.setattr(engine.plt, "show", lambda: calls.append("show"))
    monkeypatch.setattr(engine.plt, "ioff", lambda: calls.append("ioff"))

    result = integrator._process_stack(object())

    assert chunks == [(0, 1), (1, 2), (2, 3)]
    assert len(previews) == 3
    np.testing.assert_array_equal(result, [[[1, 1], [2, 2], [3, 3]]])
    assert calls == ["ioff", "show"]


@pytest.mark.parametrize(
    ("colour", "expected_shape"),
    [("mono", (2, 3)), ("rgb+mono", (2, 3)), ("rgb", (2, 3, 3))],
)
def test_create_preview_uses_grayscale_for_mono_channels(
    monkeypatch, tmp_path, colour, expected_shape
):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(bit_depth=8, colours=colour)
    captured = {}
    axes = SimpleNamespace(
        imshow=lambda image, **kwargs: captured.update(image=image, kwargs=kwargs)
        or "image"
    )
    figure = SimpleNamespace(set_size_inches=lambda *args: captured.update(size=args))
    monkeypatch.setattr(engine.plt, "ion", lambda: None)
    monkeypatch.setattr(engine.plt, "subplots", lambda: (figure, axes))
    monkeypatch.setattr(engine.plt, "show", lambda: None)
    data = np.ones((4, 2, 3), dtype=np.float32)
    if colour == "mono":
        data = data[:1]
    elif colour == "rgb":
        data = data[1:]

    result_figure, result_image = integrator._create_preview(data)

    assert result_figure is figure
    assert result_image == "image"
    assert captured["image"].shape == expected_shape
    assert captured["kwargs"]["vmin"] == 0
    assert captured["kwargs"]["vmax"] == 1


def test_update_preview_sends_all_rgb_channels_and_flushes_canvas(tmp_path):
    integrator = make_engine(tmp_path)
    integrator.frame_stack = SimpleNamespace(bit_depth=8, colours="rgb")
    events = []
    fig = SimpleNamespace(
        canvas=SimpleNamespace(
            draw=lambda: events.append("draw"),
            flush_events=lambda: events.append("flush"),
        )
    )
    image = SimpleNamespace(set_data=lambda data: events.append(data.copy()))
    data = np.ones((3, 2, 2), dtype=np.float32) * 255

    integrator._update_preview(fig, image, data)

    np.testing.assert_array_equal(events[0], np.ones((2, 2, 3)))
    assert events[1:] == ["draw", "flush"]


def test_initialise_integration_creates_output_directory_and_opens_stack(
    monkeypatch, tmp_path
):
    integrator = make_engine(tmp_path)
    calls = {}

    class FakeStack:
        @classmethod
        def initialise_with_metadata(cls, working_directory):
            calls["working_directory"] = working_directory
            return cls()

        def open_for_reading(self):
            calls["opened"] = True
            return self

    monkeypatch.setattr(engine, "FrameStack", FakeStack)
    monkeypatch.setattr(
        engine,
        "delete_previous_output",
        lambda **kwargs: calls.update(delete=kwargs),
    )

    integrator._initialise_integration()

    assert integrator.config.data_directory.exists()
    assert calls["working_directory"] == integrator.config.working_directory
    assert calls["opened"] is True
    assert "stacked_frame_mono.tiff" in calls["delete"]["output_list"]


def test_integrate_frames_closes_stack_and_returns_engine(monkeypatch, tmp_path):
    integrator = make_engine(tmp_path)
    calls = []
    fake_stack = SimpleNamespace(close=lambda: calls.append("close"))
    monkeypatch.setattr(integrator, "_initialise_integration", lambda: setattr(integrator, "frame_stack", fake_stack))
    monkeypatch.setattr(integrator, "_process_stack", lambda method: np.ones((1, 2, 2)))
    monkeypatch.setattr(integrator, "_save_output_images", lambda image: calls.append("save"))

    result = integrator.integrate_frames()

    assert result is integrator
    assert calls == ["save", "close"]
