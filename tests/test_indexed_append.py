"""Tests for writing frames by index (`OMEStream.append(..., index=...)`)."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ome_writers import (
    AcquisitionSettings,
    Dimension,
    _stream,
    create_stream,
    useq_frame_index,
    useq_to_acquisition_settings,
)
from tests._utils import read_array_data

if TYPE_CHECKING:
    from pathlib import Path

BACKEND_TO_EXT = {b.name: f".{b.format.replace('-', '.')}" for b in _stream.BACKENDS}
D = Dimension
FRAME = (16, 16)


def _settings(
    root: Path, backend: str, storage_order: str = "ome"
) -> AcquisitionSettings:
    """t, c, z acquired as t, z, c: indexed frames must still land in TCZYX storage."""
    return AcquisitionSettings(
        root_path=str(root / f"out{BACKEND_TO_EXT[backend]}"),
        dimensions=[
            D(name="t", count=2, type="time"),
            D(name="z", count=3, type="space"),
            D(name="c", count=2, type="channel"),
            D(name="y", count=FRAME[0], chunk_size=FRAME[0], type="space"),
            D(name="x", count=FRAME[1], chunk_size=FRAME[1], type="space"),
        ],
        dtype="uint16",
        format=backend,
        storage_order=storage_order,  # type: ignore[arg-type]
    )


def _frame(t: int, z: int, c: int) -> np.ndarray:
    return np.full(FRAME, 100 * t + 10 * z + c + 1, dtype="uint16")


INDICES = [
    {"t": t, "z": z, "c": c} for t in range(2) for z in range(3) for c in range(2)
]


def test_indexed_append_matches_sequential(tmp_path: Path, any_backend: str) -> None:
    """Frames appended by index in any order are stored as appended in order."""
    sequential, indexed = tmp_path / "sequential", tmp_path / "indexed"
    sequential.mkdir()
    indexed.mkdir()

    with create_stream(_settings(sequential, any_backend)) as stream:
        for i in INDICES:
            stream.append(_frame(**i))

    shuffled = INDICES.copy()
    random.Random(0).shuffle(shuffled)
    with create_stream(_settings(indexed, any_backend)) as stream:
        for i in shuffled:
            stream.append(_frame(**i), index=i)

    expected = read_array_data(sequential / f"out{BACKEND_TO_EXT[any_backend]}")
    got = read_array_data(indexed / f"out{BACKEND_TO_EXT[any_backend]}")
    np.testing.assert_array_equal(got, expected)


def test_skip_by_index_releases_held_frames() -> None:
    """Frames held behind a gap are written as soon as the gap is skipped."""
    settings = AcquisitionSettings(
        dimensions=[
            D(name="t", count=3, type="time"),
            D(name="y", count=4),
            D(name="x", count=4),
        ],
        dtype="uint16",
        format="scratch",
    )
    with create_stream(settings) as stream:
        stream.append(np.full((4, 4), 3, "uint16"), index={"t": 2})
        stream.append(np.full((4, 4), 2, "uint16"), index={"t": 1})
        assert len(stream._pending) == 2
        stream.skip(index={"t": 0})
        assert not stream._pending
        data = np.asarray(stream.view()[:])
    assert list(data[:, 0, 0]) == [0, 2, 3]


def test_skip_by_index_can_ignore_written_frames() -> None:
    """`ignore_written` skips only the frames that were not appended."""
    settings = AcquisitionSettings(
        dimensions=[
            D(name="t", count=3, type="time"),
            D(name="y", count=4),
            D(name="x", count=4),
        ],
        dtype="uint16",
        format="scratch",
    )
    with create_stream(settings) as stream:
        stream.append(np.full((4, 4), 1, "uint16"), index={"t": 0})
        stream.append(np.full((4, 4), 3, "uint16"), index={"t": 2})
        for t in range(3):  # "skip whatever of t=0..2 did not arrive"
            stream.skip(index={"t": t}, ignore_written=True)
        assert not stream._pending
        with pytest.raises(ValueError, match="already appended or skipped"):
            stream.skip(index={"t": 1})
        data = np.asarray(stream.view()[:])
    assert list(data[:, 0, 0]) == [1, 0, 3]


def test_frames_never_appended_are_left_empty_at_close() -> None:
    settings = AcquisitionSettings(
        dimensions=[
            D(name="t", count=4, type="time"),
            D(name="y", count=4),
            D(name="x", count=4),
        ],
        dtype="uint16",
        format="scratch",
    )
    with create_stream(settings) as stream:
        stream.append(np.full((4, 4), 4, "uint16"), index={"t": 3})
        stream.append(np.full((4, 4), 2, "uint16"), index={"t": 1})
    data = np.asarray(stream.view()[:])
    assert list(data[:, 0, 0]) == [0, 2, 0, 4]


def test_indexed_append_errors() -> None:
    settings = AcquisitionSettings(
        dimensions=[
            D(name="t", count=2, type="time"),
            D(name="c", count=2, type="channel"),
            D(name="y", count=4),
            D(name="x", count=4),
        ],
        dtype="uint16",
        format="scratch",
    )
    frame = np.zeros((4, 4), "uint16")
    with create_stream(settings) as stream:
        with pytest.raises(ValueError, match="Unknown dimension"):
            stream.append(frame, index={"t": 0, "c": 0, "q": 0})
        with pytest.raises(ValueError, match="missing dimension 'c'"):
            stream.append(frame, index={"t": 0})
        with pytest.raises(IndexError, match="out of bounds"):
            stream.append(frame, index={"t": 2, "c": 0})
        stream.append(frame, index={"t": 1, "c": 0})
        with pytest.raises(ValueError, match="already appended or skipped"):
            stream.append(frame, index={"t": 1, "c": 0})
        with pytest.raises(RuntimeError, match="without an `index`"):
            stream.append(frame)
        with pytest.raises(ValueError, match="Only one frame"):
            stream.skip(frames=2, index={"t": 0, "c": 0})


def test_unbounded_first_dimension() -> None:
    settings = AcquisitionSettings(
        dimensions=[
            D(name="t", count=None, type="time"),
            D(name="c", count=2, type="channel"),
            D(name="y", count=4),
            D(name="x", count=4),
        ],
        dtype="uint16",
        format="scratch",
    )
    with create_stream(settings) as stream:
        for t, c in [(2, 1), (0, 0), (1, 1), (0, 1), (1, 0), (2, 0)]:
            stream.append(
                np.full((4, 4), 10 * t + c + 1, "uint16"), index={"t": t, "c": c}
            )
        data = np.asarray(stream.view()[:])
    assert data[:, :, 0, 0].tolist() == [[1, 2], [11, 12], [21, 22]]


# ---------------------------------------------------------------------------
# useq_frame_index
# ---------------------------------------------------------------------------

useq = pytest.importorskip("useq")

SEQUENCES = {
    "positions": useq.MDASequence(
        stage_positions=[(0, 0), (10, 0)],
        channels=["DAPI", "FITC"],
        z_plan={"range": 2, "step": 1},
        time_plan={"interval": 0, "loops": 2},
    ),
    "global grid, position-first": useq.MDASequence(
        stage_positions=[(0, 0), (100, 0)],
        grid_plan={"rows": 1, "columns": 2},
        channels=["DAPI"],
    ),
    "global grid, grid-first": useq.MDASequence(
        stage_positions=[(0, 0), (100, 0)],
        grid_plan={"rows": 1, "columns": 2},
        channels=["DAPI"],
        axis_order="tgpcz",
    ),
    "per-position sub-sequence grids": useq.MDASequence(
        stage_positions=[
            {"x": 0, "y": 0, "sequence": {"grid_plan": {"rows": 1, "columns": 3}}},
            {"x": 100, "y": 0},
            {"x": 200, "y": 0, "sequence": {"grid_plan": {"rows": 2, "columns": 1}}},
        ],
        channels=["DAPI"],
    ),
    "grid only": useq.MDASequence(
        grid_plan={"rows": 2, "columns": 2}, channels=["DAPI"]
    ),
    "well plate": useq.MDASequence(
        stage_positions=useq.WellPlatePlan(
            plate="96-well",
            a1_center_xy=(0, 0),
            selected_wells=([0, 1], [0, 1]),
            well_points_plan=useq.GridRowsColumns(rows=1, columns=2),
        ),
        channels=["DAPI"],
    ),
}


@pytest.mark.parametrize("name", SEQUENCES)
def test_useq_frame_index_matches_event_order(name: str) -> None:
    """Every event maps to the frame number it has in acquisition order."""
    seq = SEQUENCES[name]
    settings = AcquisitionSettings(
        **useq_to_acquisition_settings(seq, image_width=4, image_height=4),
        dtype="uint16",
        format="scratch",
    )
    router = _stream.FrameRouter(settings)
    to_index = useq_frame_index(seq)
    frame_numbers = [router.linear_index(to_index(e.index)) for e in seq]
    assert frame_numbers == list(range(len(frame_numbers)))
