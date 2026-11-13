"""``track_point``: the point prompted in each episode, followed through it with TAPNext++.

The offline face of the same :class:`~solarian_tapnext.model.PointTracker`
the ``tapnext`` service runs live. Adds to ``targets/<camera>.npz``, keeping
what other ops (``track``) wrote there:

* ``point``: (T, 2) float32 x, y in video pixels;
* ``point_visibility``: (T,) float32, TAPNext's probability that the point is visible.

T is the episode's row count. An occluded point keeps TAPNext's estimate of
where it is, so every row has one. An episode is tracked when it has a
prompt, its own or the default one.
"""

from __future__ import annotations

import os
from itertools import islice
from typing import Iterator, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from solarian.core.fisheye import Box, lit_box
from solarian.core.recording.archive import video_member
from solarian.datasets import Cancelled, DatasetOp, Episode, EpisodeOut, OpContext, OpKind, Resources
from solarian.datasets.video import decode
from solarian_tapnext.client import TapNextClient
from solarian_tapnext.model import DEFAULT_RESOLUTION, PATCH, PointTracker, iter_track

#: The server's bearer token, as Solarian Base passes its endpoints' token; unset for an open server.
TOKEN_ENV = "SOLARIAN_BASE_ENDPOINT_TOKEN"
#: Visibility above which a frame counts as the point seen.
VISIBLE = 0.5


class Prompt(BaseModel):
    """The point to follow, on one frame."""

    frame: int = Field(default=0, description="Frame the prompt is on; negative counts from the end.")
    point: tuple[float, float] | None = Field(default=None, description="Pixel x, y of the point.")
    bbox: tuple[float, float, float, float] | None = Field(
        default=None, description="Pixel x0, y0, x1, y1 around the point; its centre is followed. Wins over point.")

    @model_validator(mode="after")
    def _one_of(self) -> Prompt:
        if self.point is None and self.bbox is None:
            raise ValueError("a prompt needs a point or a bbox")
        return self

    @property
    def xy(self) -> tuple[float, float]:
        if self.bbox:
            x0, y0, x1, y1 = self.bbox
            return (x0 + x1) / 2, (y0 + y1) / 2
        return self.point


class TrackPointParams(BaseModel):
    camera: str | None = Field(default=None, description="Camera to track on (default: the session's first).")
    prompt: Prompt | None = Field(default=None, description="The prompt of every episode without its own.")
    prompts: dict[int, Prompt] = Field(
        default_factory=dict, description="Per-episode prompts, by episode index; they win over prompt.")
    resolution: int = Field(
        default=DEFAULT_RESOLUTION, gt=0, multiple_of=PATCH,
        description="Square the frame is resized to; below the checkpoint's 512 the tracks lag the motion.")
    server: str | None = Field(
        default=None,
        description="URL of a `solarian run-service point_tracker` to track on instead of loading TAPNext "
                    "here (default $TAPNEXT_URL, which Solarian Base sets to the project's running tapnext "
                    "endpoint); it must run this resolution.")
    crop: Literal["auto", "none"] | tuple[int, int, int, int] = Field(
        default="auto",
        description="What of the frame TAPNext sees: x0, y0, x1, y1 pixels, `auto` for what is lit in the "
                    "session's first episode (a fisheye's circle), or `none`. Points stay in frame pixels.")
    box_px: int = Field(default=24, gt=0, description="Side of the square the review draws around the point.")


def square(point, side: int) -> list[list[int]]:
    """The ``side`` square centred on ``point`` as one ring, as Solarian Base draws targets."""
    x, y = float(point[0]), float(point[1])
    r = side / 2
    x0, y0, x1, y1 = (int(round(v)) for v in (x - r, y - r, x + r, y + r))
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def collect(
    results: Iterator[tuple[int, np.ndarray, float]], n: int, on_frame=lambda k, point: None,
    cancelled=lambda: False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(points (n, 2), visibility (n,))`` from :func:`iter_track`'s results; rows not reached stay -1 and 0."""
    points = np.full((n, 2), -1.0, dtype=np.float32)
    visibility = np.zeros(n, dtype=np.float32)
    try:
        for k, point, vis in results:
            if cancelled():
                raise Cancelled
            on_frame(k, point)
            points[k] = point
            visibility[k] = vis
    finally:
        results.close()
    return points, visibility


class TrackPointOp(DatasetOp):
    name = "track_point"
    title = "Track a point"
    description = """
    Follow one point per episode with TAPNext++, from a click on one frame,
    forwards to the end and backwards to the start. Writes per-frame points
    as training targets next to any box or mask already there. Give one
    prompt for every episode; to correct some, run again with prompts for
    just those.
    """
    kind = OpKind.MAP
    Params = TrackPointParams
    resources = Resources(gpu=True, gpu_memory_gb=6)
    produces = ("targets/{camera}.npz",)
    service = "tapnext"
    #: One recurrent state on one device.
    parallel = False

    def setup(self, params: TrackPointParams, ctx: OpContext) -> None:
        session = ctx.session
        self.camera = params.camera or session.cameras[0]
        if self.camera not in session.cameras:
            raise ValueError(f"{self.camera!r} is not a camera: {session.cameras}")
        unknown = sorted(set(params.prompts) - set(session.episodes()))
        if unknown:
            raise ValueError(f"prompts for episodes {session.path.name} does not have: {unknown}")
        cam = session.meta["cameras"][self.camera]
        self.width, self.height = int(cam["width"]), int(cam["height"])
        for where, prompt in [("prompt", params.prompt), *((f"prompts[{i}]", p) for i, p in params.prompts.items())]:
            self._check(where, prompt)
        if params.prompt is None and not params.prompts:
            ctx.log("No prompt yet: episodes are tracked as they get one")
        self.crop = self._crop(params, session)
        ctx.log(f"TAPNext sees {self.camera} cropped to {self.crop}" if self.crop else f"TAPNext sees all of {self.camera}")
        self.client = self.tracker = None
        server = params.server or os.environ.get("TAPNEXT_URL")
        if server:
            self.client = TapNextClient(server, timeout=600, token=os.environ.get(TOKEN_ENV))
            info = self.client.info()
            if info.get("resolution") != params.resolution:
                raise ValueError(f"{server} runs TAPNext at {info.get('resolution')}, not {params.resolution}")
            ctx.log(f"TAPNext at {params.resolution} on {server} ({info.get('device')})")
            return
        ctx.log("Loading TAPNext++")
        self.tracker = PointTracker(resolution=params.resolution)
        ctx.log(f"TAPNext++ on {self.tracker.device}")

    def _crop(self, params: TrackPointParams, session) -> Box | None:
        if params.crop == "none":
            return None
        if params.crop == "auto":
            first = session.episodes()[0]
            return lit_box(islice(decode(session, video_member(first, self.camera)), 30))
        x0, y0, x1, y1 = params.crop
        if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
            raise ValueError(f"crop {params.crop} is not inside the {self.width}x{self.height} {self.camera} frame")
        return params.crop

    def _check(self, where: str, prompt: Prompt | None) -> None:
        if prompt is None:
            return
        x, y = prompt.xy
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            raise ValueError(f"{where} is outside the {self.width}x{self.height} {self.camera} frame: {prompt}")

    def map(self, episode: Episode, params: TrackPointParams, ctx: OpContext) -> EpisodeOut | None:
        prompt = params.prompts.get(episode.index, params.prompt)
        if prompt is None:
            return None
        self._check(f"episode {episode.index}'s prompt", prompt)
        n = episode.n_rows
        member = episode.video(self.camera)
        if self.client:
            results = self.client.track_episode(
                episode.session.read_bytes(member), n, {"frame": prompt.frame, "point": list(prompt.xy)}, self.crop)
        else:
            results = iter_track(self.tracker, decode(episode.session, member, n), n, prompt.frame, prompt.xy, self.crop)
        points, visibility = collect(
            results, n,
            on_frame=lambda k, point: ctx.preview({"frame": k, "rings": square(point, params.box_px)}),
            cancelled=ctx.cancelled,
        )
        seen = int((visibility >= VISIBLE).sum())
        ctx.log(f"episode {episode.index}: point seen on {seen}/{n} frames")
        coverage = {"found": seen, "frames": n, "op": self.name, "resolution": params.resolution}
        if self.crop:
            coverage["crop"] = list(self.crop)
        return episode.derive_targets(
            self.camera, {"point": points, "point_visibility": visibility},
            replaces=("point", "point_visibility"), coverage=coverage,
        )
