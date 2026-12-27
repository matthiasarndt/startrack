from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from startrack.registration import engine
from startrack.registration.engine import RegistrationEngine


def make_engine(tmp_path, **kwargs):
    settings = {
        "data_directory": tmp_path / "images",
        "working_directory": tmp_path / "work",
    }
    settings.update(kwargs)
    return RegistrationEngine(**settings)


def test_frame_list_and_reference_target_indices(tmp_path, monkeypatch):
    registration = make_engine(
        tmp_path, ref_frame_name="b.nef"
    )
    monkeypatch.setattr(
        engine, "list_data_in_directory", lambda directory: ["a.nef", "b.nef", "c.nef"]
    )

    assert registration.frame_list == ["a.nef", "b.nef", "c.nef"]
    assert registration.i_ref_frame == 1
    assert registration.target_frame_list == ["a.nef", "c.nef"]


def test_reference_defaults_to_first_file_and_missing_name_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(
        engine, "list_data_in_directory", lambda directory: ["a.nef", "b.nef"]
    )
    assert make_engine(tmp_path).i_ref_frame == 0

    missing = make_engine(tmp_path, ref_frame_name="absent.nef")
    with pytest.raises(ValueError):
        _ = missing.i_ref_frame


def test_initialise_registration_requires_two_frames(tmp_path, monkeypatch):
    registration = make_engine(tmp_path)
    monkeypatch.setattr(engine, "list_data_in_directory", lambda directory: ["only.nef"])

    with pytest.raises(ValueError, match="Minimum of 2 frame"):
        registration._initialise_registration()
    assert registration.config.working_directory.exists()


def test_register_reference_frame_uses_saved_tuning_values(
    monkeypatch, tmp_path
):
    registration = make_engine(
        tmp_path, ref_min_pixels=12, target_min_pixels=48
    )
    registration.frame_list = ["ref.nef", "target.nef"]
    fake_ref = SimpleNamespace(
        generate=lambda: fake_ref,
        compute_alignment_vectors=lambda: setattr(
            fake_ref, "alignment_vectors", {"coords": np.array([[1, 2]])}
        ),
    )
    created = []

    def fake_reference_frame(**kwargs):
        created.append(kwargs)
        return fake_ref

    monkeypatch.setattr(engine, "ReferenceFrame", fake_reference_frame)

    result = registration._register_reference_frame()

    assert result is registration
    assert registration.ref_frame is fake_ref
    assert registration.ref_min_pixels == 12
    assert registration.target_min_pixels == 48
    assert created[0]["min_pixels"] == 12
    assert fake_ref.alignment_vectors["coords"].tolist() == [[1, 2]]


def test_register_reference_frame_rejects_only_one_saved_tuning_value(tmp_path):
    registration = make_engine(tmp_path, ref_min_pixels=5)
    registration.frame_list = ["ref.nef", "target.nef"]

    with pytest.raises(ValueError, match="must be provided together"):
        registration._register_reference_frame()


def test_register_reference_frame_tunes_both_settings_when_absent(
    monkeypatch, tmp_path
):
    registration = make_engine(tmp_path, alignment_stars=2, alignment_factor=3)
    registration.frame_list = ["ref.nef", "target.nef"]
    generated_frames = []

    class FakeFrame:
        def __init__(self, **kwargs):
            self.settings = kwargs

        def generate(self):
            self.min_pixels = self.settings["n_alignment_stars"] * 10
            self.shape = (4, 5)
            self.geometry = {}
            self.magnitude_list = np.array([1])
            self.centroid_list = np.array([[0, 0]])
            self.alignment_vectors = None
            self.settings["generated"] = True
            generated_frames.append(self)
            return self

        def compute_alignment_vectors(self):
            self.alignment_vectors = {"coords": []}

    class FakeExecutor:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, function, frames):
            return [function(frame) for frame in frames]

    class FakeReferenceFrame(FakeFrame):
        pass

    class FakeTargetFrame(FakeFrame):
        pass

    monkeypatch.setattr(engine, "ReferenceFrame", FakeReferenceFrame)
    monkeypatch.setattr(engine, "TargetFrame", FakeTargetFrame)
    monkeypatch.setattr(engine, "ProcessPoolExecutor", FakeExecutor)

    registration._register_reference_frame()

    assert registration.ref_min_pixels == 20
    assert registration.target_min_pixels == 60
    assert len(generated_frames) == 2
    assert isinstance(generated_frames[0], FakeReferenceFrame)
    assert isinstance(generated_frames[1], FakeTargetFrame)
    assert generated_frames[0].settings["frame_name"] == "ref.nef"
    assert generated_frames[1].settings["frame_name"] == "ref.nef"


def test_register_target_frames_skips_worker_errors_and_writes_success(
    monkeypatch, tmp_path, capsys
):
    registration = make_engine(
        tmp_path,
        max_cores=2,
        target_min_pixels=8,
        alignment_stars=2,
        alignment_factor=3,
    )
    registration.frame_list = ["a.nef", "b.nef", "c.nef"]
    registration.i_ref_frame
    registration.target_min_pixels = 8
    registration.ref_frame = SimpleNamespace(alignment_vectors={})
    written = []
    registration.frame_stack = SimpleNamespace(
        write_frame=lambda index, data: written.append((index, data))
    )
    results = [
        {"error": "failed", "image_name": "a.nef", "i_layer": 0},
        {"i_layer": 2, "frame_data": np.ones((1, 2, 2))},
    ]

    class FakeExecutor:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, args):
            future = Future()
            future.set_result(results.pop(0))
            return future

    monkeypatch.setattr(engine, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(engine, "as_completed", lambda futures: futures)

    registration._register_target_frames()

    assert len(written) == 1
    assert written[0][0] == 2
    assert "Failed to align a.nef" in capsys.readouterr().out


def test_register_frames_writes_reference_closes_stack_and_returns_none(
    monkeypatch, tmp_path
):
    registration = make_engine(tmp_path)
    registration.frame_list = ["ref.nef", "target.nef"]
    registration.i_ref_frame
    events = []
    reference_data = np.ones((1, 2, 2))
    registration.ref_frame = SimpleNamespace(
        shape=(2, 2),
        load_raw_data=lambda **kwargs: reference_data,
    )

    class FakeStack:
        @classmethod
        def initialise_with_arguments(cls, **kwargs):
            events.append(("init", kwargs))
            return cls()

        def create_for_writing(self):
            events.append("created")
            return self

        def write_frame(self, index, data):
            events.append(("write", index, data))

        def close(self):
            events.append("closed")

    monkeypatch.setattr(engine, "FrameStack", FakeStack)
    monkeypatch.setattr(
        registration, "_initialise_registration", lambda: events.append("initialize")
    )
    monkeypatch.setattr(
        registration, "_register_reference_frame", lambda: events.append("reference")
    )
    monkeypatch.setattr(
        registration, "_register_target_frames", lambda: events.append("targets")
    )

    result = registration.register_frames()

    assert result is None
    assert events[0:2] == ["initialize", "reference"]
    assert ("write", 0, reference_data) in events
    assert events[-2:] == ["targets", "closed"]
