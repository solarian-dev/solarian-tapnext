import json

import numpy as np
import pyarrow as pa
import pytest

from solarian.core.recording.archive import Session, SessionWriter, table_bytes, targets_bytes
from solarian.datasets import Cancelled, run_op
from solarian.datasets import runner
from solarian.datasets.video import VideoEncoder
from solarian_tapnext import op as op_mod
from solarian_tapnext.model import Tracked, iter_track
from solarian_tapnext.op import Prompt, TrackPointOp, collect, square

W, H, N, FPS = 32, 24, 6, 10
CAMERA = "camera0.rgb"


class FakeTracker:
    """Moves the point one pixel right per frame tracked; records what it saw."""

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.device = "cpu"
        self._point = None

    def _reply(self):
        return Tracked(self._point[None].copy(), np.array([True]), np.array([0.75], np.float32))

    def seed(self, frame, points):
        self.calls.append(("seed", int(frame[0, 0, 0]), frame.shape[:2]))
        self._point = np.asarray(points, np.float32).reshape(2).copy()
        return self._reply()

    def track(self, frame):
        self.calls.append(("track", int(frame[0, 0, 0])))
        self._point = self._point + (1.0, 0.0)
        return self._reply()


def _frames(values, h=4, w=16):
    for v in values:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[0, 0, 0] = v
        yield frame


def test_follows_forwards_from_the_prompt_then_backwards_from_it():
    tracker = FakeTracker()
    points, visibility = collect(iter_track(tracker, _frames([1, 2, 3, 4, 5]), 5, 2, (3, 2)), 5)

    assert [c[:2] for c in tracker.calls] == [
        ("seed", 3), ("track", 4), ("track", 5), ("seed", 3), ("track", 2), ("track", 1)]
    assert points[2].tolist() == [3, 2] and points[4].tolist() == [5, 2]
    assert points[1].tolist() == [4, 2] and points[0].tolist() == [5, 2]
    assert visibility.tolist() == [0.75] * 5


def test_the_tracker_sees_the_crop_and_the_points_stay_in_frame_pixels():
    tracker = FakeTracker()
    frames = _frames([1, 2], h=20, w=30)
    points, _ = collect(iter_track(tracker, frames, 2, 0, (12, 9), crop=(10, 5, 30, 15)), 2)

    assert tracker.calls[0][2] == (10, 20)
    assert points.tolist() == [[12, 9], [13, 9]]


def test_a_negative_frame_counts_from_the_end_and_rows_past_the_video_stay_minus_one():
    tracker = FakeTracker()
    points, visibility = collect(iter_track(tracker, _frames([1, 2]), 3, -2, (0, 0)), 3)
    assert tracker.calls[0][:2] == ("seed", 2)
    assert points[2].tolist() == [-1, -1] and visibility[2] == 0


def test_a_cancelled_track_stops_at_the_next_frame():
    seen = []
    with pytest.raises(Cancelled):
        collect(iter_track(FakeTracker(), _frames([1, 2, 3]), 3, 0, (0, 0)), 3,
                on_frame=lambda k, point: seen.append(k), cancelled=lambda: bool(seen))
    assert seen == [0]


def test_a_box_prompt_follows_its_centre_and_the_review_draws_a_square():
    assert Prompt(bbox=(10, 20, 30, 40), point=(0, 0)).xy == (20, 30)
    assert square((20, 30), 10) == [[15, 25, 25, 25, 25, 35, 15, 35]]


def _session(path):
    table = pa.table({"t": pa.array(np.arange(N) / FPS, type=pa.float64())})
    with SessionWriter(path) as writer:
        writer.write_json("session.json", {"fps": FPS, "cameras": {CAMERA: {"width": W, "height": H}},
                                           "schema": {"t": {"dtype": "float64", "unit": None}}})
        encoder = VideoEncoder(writer.scratch / "0.mp4", FPS)
        for _ in range(N):
            encoder.write(np.full((H, W, 3), 128, dtype=np.uint8))
        bbox = np.tile(np.array([[2, 8, 10, 16]], dtype=np.float32), (N, 1))
        writer.add_episode(
            {"index": 0, "n_rows": N, "start_ts": 0.0, "end_ts": N / FPS, "status": "ok", "n_frames": {CAMERA: N},
             "targets": {CAMERA: {"found": N, "frames": N, "op": "track"}}},
            files={
                "episode.parquet": table_bytes(table),
                f"video/{CAMERA}.mp4": encoder.close(),
                f"targets/{CAMERA}.npz": targets_bytes(bbox=bbox),
            },
        )
    return path


def test_the_op_adds_points_next_to_the_box_already_there(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "get_op", lambda name: TrackPointOp)
    monkeypatch.setattr(op_mod, "PointTracker", FakeTracker)
    monkeypatch.delenv("TAPNEXT_URL", raising=False)
    session = _session(tmp_path / "session")
    out = tmp_path / "out"

    run_op("track_point", [session], {"out": out}, {"prompt": {"frame": 1, "point": [5, 6]}, "crop": "none"})

    version = Session(out)
    targets = version.read_targets(0, CAMERA)
    assert set(targets) == {"bbox", "point", "point_visibility"}
    assert targets["point"].shape == (N, 2) and targets["point"][1].tolist() == [5, 6]
    assert targets["point_visibility"].tolist() == pytest.approx([0.75] * N)
    coverage = version.episode_meta(0)["targets"][CAMERA]
    assert coverage["op"] == "track_point" and coverage["found"] == N
    assert json.loads(json.dumps(coverage)) == coverage
