from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from typing_extensions import deprecated

from ome_writers._schema import Channel, Dimension, Plate, Position, StandardAxis

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import TypeAlias, TypedDict

    import useq

    class AcquisitionSettingsDict(TypedDict):
        """Return type for useq_to_acquisition_settings."""

        dimensions: list[Dimension]
        plate: Plate | None


# UnitTuple is a tuple of (scale, unit); e.g. (1, "s")
UnitTuple: TypeAlias = tuple[float, str]


@deprecated("Use 'useq_to_acquisition_settings' instead.")
def dims_from_useq(
    seq: useq.MDASequence,
    image_width: int,
    image_height: int,
    *,
    units: Mapping[str, UnitTuple | None] | None = None,
    pixel_size_um: float | None = None,
    chunk_shapes: Mapping[str, int] | None = None,
    shard_shapes: Mapping[str, int] | None = None,
) -> list[Dimension]:
    """Convert a [`useq.MDASequence`][] to a list of [`Dimension`][ome_writers.Dimension].

    !!! warning "Deprecated"
        This function is deprecated and will be removed in a future version.
        Use [`useq_to_acquisition_settings`][ome_writers.useq_to_acquisition_settings]
        instead.  Dimensions can be obtained from the returned dictionary.
    """  # noqa: E501
    warnings.warn(
        "`dims_from_useq` is deprecated and will be removed in a future version. "
        "Use `useq_to_acquisition_settings` instead: dimensions can be obtained "
        "from the returned dictionary.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _dims_from_useq(
        seq=seq,
        image_width=image_width,
        image_height=image_height,
        units=units,
        pixel_size_um=pixel_size_um,
        chunk_shapes=chunk_shapes,
        shard_shapes=shard_shapes,
    )


def _dims_from_useq(
    seq: useq.MDASequence,
    image_width: int,
    image_height: int,
    *,
    units: Mapping[str, UnitTuple | None] | None = None,
    pixel_size_um: float | None = None,
    chunk_shapes: Mapping[str, int] | None = None,
    shard_shapes: Mapping[str, int] | None = None,
) -> list[Dimension]:
    try:
        from useq import Axis, MDASequence
        from useq import Position as _UseqPos
    except ImportError:
        raise ValueError("seq must be a useq.MDASequence") from None

    # useq-schema >=0.9.2 added plate_row/plate_col/grid_row/grid_col to Position
    if "plate_row" not in _UseqPos.model_fields:  # pragma: no cover
        raise ImportError(
            "useq-schema >= 0.9.2 is required (Position must have 'plate_row'). "
            "Please upgrade: pip install 'useq-schema>=0.9.2'"
        )

    if not isinstance(seq, MDASequence):  # pragma: no cover
        raise ValueError("seq must be a useq.MDASequence")

    # validate all of the rules mentioned in the docstring: squareness, etc...
    _validate_sequence(seq)

    units = units or {}
    chunk_shapes = chunk_shapes or {}
    shard_shapes = shard_shapes or {}

    # Compute sizes and used_axes, handling unbounded time plans
    try:
        sizes: dict[str, int | None] = dict(seq.sizes)
        used_axes = seq.used_axes
    except ZeroDivisionError:
        # Unbounded time (e.g., TIntervalDuration with interval=0)
        # NOTE: this logic will change with useq.v2
        stripped = seq.model_copy(update={"time_plan": None})
        sizes = dict(stripped.sizes)
        sizes[Axis.TIME] = None
        used_axes = stripped.used_axes + Axis.TIME

    dims: list[Dimension] = []
    position_dim_added = False

    # Check if we have position-like content even if 'p' is not in used_axes
    # (e.g., grid_plan creates positions but may only show 'g' in used_axes)
    has_positions = (
        Axis.POSITION in used_axes or Axis.GRID in used_axes
        # or bool(seq.stage_positions)
    )

    # Build dimensions in axis_order (slowest to fastest)
    # skipping unused axes, (size=0)
    for ax_name in seq.axis_order:
        if ax_name not in used_axes:
            continue

        if ax_name in (Axis.POSITION, Axis.GRID):
            if not position_dim_added and has_positions:
                if positions := _build_positions(seq):
                    dims.append(StandardAxis.POSITION.to_dimension(coords=positions))
                    position_dim_added = True
            continue

        # Build dimension for t, c, z
        std_axis = StandardAxis(str(ax_name))
        dim = std_axis.to_dimension(
            count=sizes[ax_name],
            scale=1,
            chunk_size=chunk_shapes.get(ax_name),
            shard_size_chunks=shard_shapes.get(ax_name),
        )
        if unit := units.get(str(ax_name)):
            dim.scale, dim.unit = unit
        else:
            # Default units for known axes
            if std_axis == StandardAxis.TIME and seq.time_plan:
                # MultiPhaseTimePlan doesn't have interval attribute
                if hasattr(seq.time_plan, "interval"):
                    dim.scale = seq.time_plan.interval.total_seconds()
                    dim.unit = "second"
            elif std_axis == StandardAxis.Z and seq.z_plan:
                # ZAbsolutePositions/ZRelativePositions don't have step
                dim.unit = "micrometer"
                if hasattr(seq.z_plan, "step"):
                    dim.scale = seq.z_plan.step  # ty: ignore
        if std_axis == StandardAxis.Z and seq.z_plan:
            # first plane visited (respects go_up). For relative plans this is
            # an offset from Position.z_coord; for absolute plans Position.z is
            # ignored (see `_build_positions`), so this is the absolute z.
            if z_positions := list(seq.z_plan):
                dim.translation = z_positions[0]
        if std_axis == StandardAxis.CHANNEL and seq.channels:
            dim.coords = [Channel(name=c.config) for c in seq.channels]
        dims.append(dim)

    if pixel_size_um and pixel_size_um <= 0:  # pragma: no cover
        warnings.warn(
            f"Invalid {pixel_size_um=}. Must be positive. Ignoring pixel size.",
            UserWarning,
            stacklevel=2,
        )
        pixel_size_um = None

    dims.extend(
        [
            StandardAxis.Y.to_dimension(
                count=image_height,
                scale=pixel_size_um,
                chunk_size=chunk_shapes.get("y"),
                shard_size_chunks=shard_shapes.get("y"),
            ),
            StandardAxis.X.to_dimension(
                count=image_width,
                scale=pixel_size_um,
                chunk_size=chunk_shapes.get("x"),
                shard_size_chunks=shard_shapes.get("x"),
            ),
        ]
    )

    return dims


def useq_to_acquisition_settings(
    seq: useq.MDASequence,
    image_width: int,
    image_height: int,
    *,
    units: Mapping[str, UnitTuple | None] | None = None,
    pixel_size_um: float | None = None,
    chunk_shapes: Mapping[str, int] | None = None,
    shard_shapes: Mapping[str, int] | None = None,
) -> AcquisitionSettingsDict:
    """Convert a [`useq.MDASequence`][] to settings for [`AcquisitionSettings`][ome_writers.AcquisitionSettings].

    !!! tip "Important"
        `useq-schema` has a very expressive API that can generate complex,
        irregular multi-dimensional acquisition sequences. However, not all of these
        patterns can be represented in a regular N-dimensional image data structure as
        used by OME-TIFF/OME-NGFF. Sequences that result in ragged dimensions will
        raise `NotImplementedError` when passed to this function.

    The following restrictions apply:

    **Grid and Position handling:**

    - Position and grid axes must be adjacent in axis_order (e.g., `"pgcz"`, not
      `"pcgz"`).
    - Position subsequences may only contain a `grid_plan`, not time/channel/z-plans.
      Different positions *may* have different grid shapes.
    - If `stage_positions` is a `WellPlatePlan`, it cannot be
      combined with an outer `grid_plan`. Use `well_points_plan` on the `WellPlatePlan`
      instead.

    **Channel, Z, and Time handling:**

    - All channels must have the same `do_stack` value when a z_plan is present.
    - All channels must have `acquire_every=1`. Skipping timepoints on some channels
      creates ragged dimensions.
    - Unbounded time plans (duration-based with interval=0) produce a time dimension
      with `count=None`.

    Parameters
    ----------
    seq : useq.MDASequence
        The `useq.MDASequence` to convert.
    image_width : int
        The expected width of the images in the stream.
    image_height : int
        The expected height of the images in the stream.
    units : Mapping[str, UnitTuple | None] | None, optional
        An optional mapping of dimension labels to their units.
    pixel_size_um : float | None, optional
        The size of a pixel in micrometers. If provided, it will be used to set the
        scale for the spatial dimensions.
    chunk_shapes : Mapping[str, int] | None, optional
        An optional mapping of dimension names ("tczyx") to their chunk sizes.
        (In number of pixels per chunk)
    shard_shapes : Mapping[str, int] | None, optional
        An optional mapping of dimension names ("tczyx") to their shard sizes
        (in number of chunks per shard)

    Returns
    -------
    dict
        A dictionary suitable for passing as keyword arguments to
        [`AcquisitionSettings`][ome_writers.AcquisitionSettings].  Currently contains:

        - `dimensions`: A list of [`Dimension`][ome_writers.Dimension] objects.
        - `plate`: An [`Plate`][ome_writers.Plate] object if the sequence includes a
          `WellPlatePlan`, otherwise `None`.

    Raises
    ------
    NotImplementedError
        If the sequence contains any of the unsupported patterns listed above.

    Examples
    --------
    ```python
    import useq
    from ome_writers import useq_to_acquisition_settings, AcquisitionSettings

    seq = useq.MDASequence(time_plan={"interval": 10, "loops": 5})
    settings = AcquisitionSettings(
        root_path="/data/acquisitions/acq1.ome.zarr",
        **useq_to_acquisition_settings(seq, image_width=1024, image_height=1024),
        dtype="uint16",
    )
    ```
    """  # noqa: E501
    dims = _dims_from_useq(
        seq=seq,
        image_width=image_width,
        image_height=image_height,
        units=units,
        pixel_size_um=pixel_size_um,
        chunk_shapes=chunk_shapes,
        shard_shapes=shard_shapes,
    )
    return {"dimensions": dims, "plate": _plate_from_useq(seq)}


def _validate_sequence(seq: useq.MDASequence) -> None:
    """Validate sequence for supported patterns (without iterating events).

    Raises
    ------
    NotImplementedError
        If the sequence contains unsupported patterns.
    """
    from useq import Axis, WellPlatePlan

    # Check P/G adjacency in axis_order
    if Axis.POSITION in seq.axis_order and Axis.GRID in seq.axis_order:
        p_idx = seq.axis_order.index(Axis.POSITION)
        g_idx = seq.axis_order.index(Axis.GRID)
        if abs(p_idx - g_idx) != 1:
            raise NotImplementedError(
                f"Cannot handle axis_order={seq.axis_order} with non-adjacent position "
                "and grid axes. We flatten (p,g) into a single position dimension, "
                "which requires them to be adjacent in iteration order."
            )

    # Check do_stack uniformity when z_plan exists
    if seq.z_plan and seq.channels:
        if any(c.do_stack is False for c in seq.channels):
            raise NotImplementedError(
                "Sequences with Channel.do_stack=False values are not supported. "
                "This creates ragged dimensions where different channels have "
                "different z-stack sizes."
            )

    # Check acquire_every == 1 for all channels
    if seq.channels:
        acquire_every_values = {c.acquire_every for c in seq.channels}
        if acquire_every_values != {1}:
            raise NotImplementedError(
                "Sequences with Channel.acquire_every > 1 are not supported. "
                "This creates ragged dimensions where different channels have "
                "different numbers of timepoints."
            )

    # Check WellPlatePlan + grid_plan (use well_points_plan instead)
    is_well_plate = isinstance(seq.stage_positions, WellPlatePlan)
    if is_well_plate and seq.grid_plan:
        raise NotImplementedError(
            "WellPlatePlan with grid_plan is not supported. "
            "Use well_points_plan on the WellPlatePlan instead."
        )

    # Check position subsequences only contain grid_plan (no t/c/z)
    if not is_well_plate:
        for pos in seq.stage_positions:
            if sub := pos.sequence:
                if sub.time_plan or sub.channels or sub.z_plan:
                    raise NotImplementedError(
                        "Ragged dimensions detected: different positions have "
                        "different dimensionality. Found dimension sizes (t,c,z): "
                        "Position subsequences may only contain grid_plan."
                    )


def _build_positions(seq: useq.MDASequence) -> list[Position]:
    """Build Position list from sequence without iterating events.

    If we've reached this function, we can assume that the sequence has stage_positions
    or grid_plan defined and that they are adjacent in the axis_order.
    """
    from useq import WellPlatePlan

    positions: list[Position]
    # Case 1: WellPlatePlan
    # we've previously asserted that seq.grid_plan is None.
    if isinstance(seq.stage_positions, WellPlatePlan):
        positions = _build_well_plate_positions(seq.stage_positions)

    # Case 2: Stage positions (with optional global grid_plan)
    elif seq.stage_positions:
        positions = _build_stage_positions_plan(seq)

    # Case 3: Grid plan only (no stage_positions)
    elif seq.grid_plan is not None:
        positions = [
            Position(
                name=f"{i:04d}",
                grid_row=gp.grid_row,
                grid_column=gp.grid_col,
                x_coord=gp.x,
                y_coord=gp.y,
                z_coord=gp.z,
            )
            for i, gp in enumerate(seq.grid_plan)
        ]
    else:
        return []  # pragma: no cover

    # useq ignores Position.z entirely when the z_plan is absolute
    if seq.z_plan is not None and not seq.z_plan.is_relative:
        positions = [p.model_copy(update={"z_coord": None}) for p in positions]
    return positions


def useq_frame_index(
    seq: useq.MDASequence,
) -> Callable[[Mapping[str, int]], dict[str, int]]:
    """Return a function mapping a useq event index to an `OMEStream` index.

    The returned function takes the `index` of an event of `seq` (keys like `"t"`,
    `"p"`, `"g"`, `"c"`, `"z"`) and returns the index of that frame in the stream
    created from `useq_to_acquisition_settings(seq)`, for `OMEStream.append(...,
    index=...)` and `OMEStream.skip(index=...)`: the same `t`/`c`/`z` indices, with
    the stage position (`"p"`) and grid position (`"g"`) combined into the single
    position index ome-writers numbers positions by.
    """
    from useq import Axis, WellPlatePlan

    stage_positions = seq.stage_positions
    num_pos = len(stage_positions)
    grid_size = len(list(seq.grid_plan)) if seq.grid_plan is not None else 0
    grid_first = (
        grid_size
        and Axis.GRID in seq.axis_order
        and Axis.POSITION in seq.axis_order
        and seq.axis_order.index(Axis.GRID) < seq.axis_order.index(Axis.POSITION)
    )
    # Position-first: each stage position's FOVs are numbered consecutively, and a
    # position's own sub-sequence grid takes precedence over the global grid.
    offsets: list[int] = []
    if num_pos and not isinstance(stage_positions, WellPlatePlan) and not grid_first:
        total = 0
        for pos in stage_positions:
            offsets.append(total)
            if pos.sequence is not None and pos.sequence.grid_plan is not None:
                total += len(list(pos.sequence.grid_plan))
            else:
                total += grid_size or 1

    def frame_index(event_index: Mapping[str, int]) -> dict[str, int]:
        out = {k: int(v) for k, v in event_index.items() if k not in ("p", "g")}
        if "p" in event_index or "g" in event_index:
            p, g = int(event_index.get("p", 0)), int(event_index.get("g", 0))
            if isinstance(stage_positions, WellPlatePlan):
                out["p"] = p
            elif not num_pos:
                out["p"] = g
            elif grid_first:
                out["p"] = g * num_pos + p
            else:
                out["p"] = offsets[p] + g
        return out

    return frame_index


def _build_well_plate_positions(plate_plan: useq.WellPlatePlan) -> list[Position]:
    """Return Positions in WellPlatePlan in order of visit."""
    from useq import RelativePosition

    # well_points_plan describes how to iterate within each well.
    # We need it for grid_row/grid_col info (not available on the outer positions).
    wpp = plate_plan.well_points_plan
    well_positions = [wpp] if isinstance(wpp, RelativePosition) else list(wpp)
    n_fovs = len(well_positions)

    positions: list[Position] = []
    for i, pos in enumerate(plate_plan):
        fov_idx = i % n_fovs
        well_pos = well_positions[fov_idx]
        positions.append(
            Position(
                name=f"fov{fov_idx}",
                plate_row=_row_idx_to_letter(pos.plate_row),
                plate_column=str((pos.plate_col or 0) + 1),
                grid_row=well_pos.grid_row,
                grid_column=well_pos.grid_col,
                x_coord=pos.x,
                y_coord=pos.y,
            )
        )

    return positions


def _row_idx_to_letter(index: int) -> str:
    """Convert 0-based row index to letter (0->A, 1->B, ..., 25->Z, 26->AA)."""
    name = ""
    while index >= 0:
        name = chr(index % 26 + 65) + name
        index = index // 26 - 1
    return name


def _plate_strs(pos: useq.Position) -> tuple[str | None, str | None]:
    """Convert useq plate_row/plate_col (0-based ints) to ome-writers strings."""
    if pos.plate_row is not None and pos.plate_col is not None:
        return _row_idx_to_letter(pos.plate_row), str(pos.plate_col + 1)
    if (pos.plate_row is None) != (pos.plate_col is None):
        warnings.warn(
            f"Position {pos.name!r} has plate_row={pos.plate_row} but "
            f"plate_col={pos.plate_col}. Both must be set. Ignoring plate info.",
            UserWarning,
            stacklevel=3,
        )
    return None, None


def _grid_position_name(
    pos: useq.Position,
    gp: useq.Position | None = None,
    gp_idx: int = 0,
    pos_idx: int | None = None,
) -> str:
    """Determine the storage name for a position.

    Used for both grid-expanded positions and standalone positions. When called
    without a grid point (gp=None), returns a base name for a single-FOV position.

    Naming priority:
      1. Explicit user name — preserved as-is for regular grids, suffixed for
         RandomPoints (e.g. "mypos" → "mypos_g0000")
      2. Plate positions (plate_row/plate_col set) — "fov{gp_idx}", matching
         the WellPlatePlan convention
      3. Fallback — str(pos_idx), e.g. "0", "1"

    Parameters
    ----------
    pos : useq.Position
        The original stage position (carries name, plate_row, plate_col).
    gp : useq.Position | None
        The grid point being merged. None when there is no grid.
    gp_idx : int
        Index of the grid point within the grid (used in fov and suffix naming).
    pos_idx : int | None
        Index of the stage position. None when there is only one position,
        which simplifies RandomPoints suffixes (omits the p{idx} prefix).
    """
    # 1. Explicit user name
    if pos.name:
        name = pos.name
    # 2. Plate position → fov naming
    elif pos.plate_row is not None and pos.plate_col is not None:
        return f"fov{gp_idx}"
    # 3. Fallback to position index
    else:
        name = str(pos_idx if pos_idx is not None else 0)

    # RandomPoints produce grid points without row/col — append a unique
    # suffix since the name alone can't distinguish sub-positions.
    #   Single position:    "name_g0000", "name_g0001"
    #   Multiple positions: "name_p0000_g0000", "name_p0001_g0000"
    if gp is not None and gp.grid_row is None and gp.grid_col is None:
        if pos_idx is not None:
            suffix = f"p{pos_idx:04d}_g{gp_idx:04d}"
            return f"{name}_{suffix}" if name else suffix
        else:
            return f"{name}_g{gp_idx:04d}" if name else f"{gp_idx:04d}"

    return name


def _pos_with_grid_point(
    name: str,
    pos: useq.Position,
    gp: useq.Position,
) -> Position:
    """Create a Position by combining a stage position with a grid point.

    Handles only coordinate merging — all naming logic lives in the caller
    (_build_stage_positions_plan).
    """
    # If we have an absolute grid plan, the grid point coordinates are used directly.
    # This results from a design flaw in useq where it's possible to combine
    # an absolute grid plan with (absolute) stage positions.  We will likely change
    # that in the future, but is the current v1 semantics.
    if not gp.is_relative:
        x_coord = gp.x
        y_coord = gp.y
    else:
        # relative grid points are offsets from the stage position
        x_coord = (pos.x or 0) + (gp.x or 0)
        y_coord = (pos.y or 0) + (gp.y or 0)

    plate_row, plate_col = _plate_strs(pos)
    return Position(
        name=name,
        grid_row=gp.grid_row,
        grid_column=gp.grid_col,
        plate_row=plate_row,
        plate_column=plate_col,
        x_coord=x_coord,
        y_coord=y_coord,
        z_coord=pos.z,
    )


def _build_stage_positions_plan(seq: useq.MDASequence) -> list[Position]:
    """Build positions from stage_positions with optional grid plans."""
    from useq import Axis

    global_grid = list(seq.grid_plan) if seq.grid_plan else None

    # Detect grid-first ordering (grid before position in axis_order)
    grid_first = (
        global_grid is not None
        and Axis.GRID in seq.axis_order
        and Axis.POSITION in seq.axis_order
        and seq.axis_order.index(Axis.GRID) < seq.axis_order.index(Axis.POSITION)
    )

    positions: list[Position] = []

    if grid_first and global_grid:
        # Grid-first: outer loop is grid points, inner loop is positions
        for gp_idx, gp in enumerate(global_grid):
            for p_idx, pos in enumerate(seq.stage_positions):
                name = _grid_position_name(pos, gp, gp_idx, p_idx)
                positions.append(_pos_with_grid_point(name, pos, gp))
        return positions

    # Position-first (default)
    num_pos = len(seq.stage_positions)
    for p_idx, pos in enumerate(seq.stage_positions):
        # Determine which grid to use for this position
        # Priority: subsequence grid > global grid > no grid
        if pos.sequence and pos.sequence.grid_plan:
            grid = pos.sequence.grid_plan
        else:
            grid = global_grid or None

        if grid:
            for gp_idx, gp in enumerate(grid):
                name = _grid_position_name(
                    pos, gp, gp_idx, p_idx if num_pos > 1 else None
                )
                positions.append(_pos_with_grid_point(name, pos, gp))
        else:
            plate_row, plate_col = _plate_strs(pos)
            name = _grid_position_name(pos, pos_idx=p_idx)
            positions.append(
                Position(
                    name=name,
                    x_coord=pos.x,
                    y_coord=pos.y,
                    z_coord=pos.z,
                    grid_column=pos.grid_col,
                    grid_row=pos.grid_row,
                    plate_row=plate_row,
                    plate_column=plate_col,
                )
            )

    return positions


def _plate_from_useq(seq: useq.MDASequence) -> Plate | None:
    """Convert a useq sequence to an ome-writers Plate.

    Uses WellPlatePlan metadata if available, otherwise infers plate geometry
    from plate_row/plate_col annotations on positions.
    """
    import useq

    useq_plate = seq.stage_positions
    if isinstance(useq_plate, useq.WellPlatePlan):
        plate = useq_plate.plate
        return Plate(
            row_names=[_row_idx_to_letter(i) for i in range(plate.rows)],
            column_names=[str(i + 1) for i in range(plate.columns)],
            name=plate.name or None,
        )

    # Fallback: infer plate from position annotations
    rows: set[int] = set()
    cols: set[int] = set()
    for pos in seq.stage_positions:
        if pos.plate_row is not None and pos.plate_col is not None:
            rows.add(pos.plate_row)
            cols.add(pos.plate_col)

    if rows and cols:
        max_row = max(rows)
        max_col = max(cols)
        return Plate(
            row_names=[_row_idx_to_letter(i) for i in range(max_row + 1)],
            column_names=[str(i + 1) for i in range(max_col + 1)],
        )

    return None
