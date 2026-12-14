"""Deterministic image-space relations between cats and scene polygons."""

from __future__ import annotations

from math import hypot
from typing import Any, Iterable

from .training import TrainingDataError


def _points(value: Iterable[Iterable[float]]) -> list[tuple[float, float]]:
    result = [(float(point[0]), float(point[1])) for point in value]
    if len(result) < 3:
        raise TrainingDataError("场景区域多边形至少需要3个点")
    return result


def point_in_polygon(point: tuple[float, float], polygon: Iterable[Iterable[float]]) -> bool:
    """Return True for points inside or on the boundary of a simple polygon."""
    x, y = point
    vertices = _points(polygon)
    inside = False
    for (x1, y1), (x2, y2) in zip(vertices, vertices[1:] + vertices[:1]):
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-7 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
    return inside


def _point_segment_distance(
    point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]
) -> float:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return hypot(px - x1, py - y1)
    ratio = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return hypot(px - (x1 + ratio * dx), py - (y1 + ratio * dy))


def distance_to_polygon(point: tuple[float, float], polygon: Iterable[Iterable[float]]) -> float:
    vertices = _points(polygon)
    if point_in_polygon(point, vertices):
        return 0.0
    return min(
        _point_segment_distance(point, start, end)
        for start, end in zip(vertices, vertices[1:] + vertices[:1])
    )


def locate_cat(
    *, cat: dict[str, Any], regions: Iterable[dict[str, Any]], near_distance: float = 40.0
) -> dict[str, Any]:
    """Locate one cat using the bottom-center of its box as the contact point."""
    values = [float(value) for value in cat.get("xyxy") or []]
    if len(values) != 4 or not (values[0] < values[2] and values[1] < values[3]):
        raise TrainingDataError("猫位置必须包含有效xyxy矩形框")
    anchor = ((values[0] + values[2]) / 2, values[3])
    matches = []
    for region in regions:
        points = region.get("points") or []
        distance = distance_to_polygon(anchor, points)
        relation = "inside_or_on" if distance == 0 else "near" if distance <= near_distance else "outside"
        region_type = str(region.get("class_name") or region.get("name") or "unknown")
        instance_id = (region.get("attributes") or {}).get("instance_id")
        matches.append(
            {
                "region": str(instance_id or region_type),
                "region_type": region_type,
                "instance_id": instance_id,
                "relation": relation,
                "distance_pixels": round(distance, 3),
            }
        )
    matches.sort(key=lambda item: (item["distance_pixels"], item["region"]))
    relevant = [item for item in matches if item["relation"] != "outside"]
    return {
        "identity": cat.get("identity") or (cat.get("attributes") or {}).get("cat_id") or "uncertain",
        "anchor": [round(anchor[0], 3), round(anchor[1], 3)],
        "locations": relevant,
        "nearest_region": matches[0] if matches else None,
    }

