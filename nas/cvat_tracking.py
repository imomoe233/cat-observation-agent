"""Associate CVAT rectangle tracks across frames using detections and cat identity."""

from math import isfinite

MIN_SEED_IOU = 0.25
MIN_TRACK_IOU = 0.22
AMBIGUOUS_MARGIN = 0.08


def rectangle(points):
    if (not isinstance(points, (list, tuple)) or len(points) != 4
            or not all(isinstance(x, (int, float)) and isfinite(x) for x in points)):
        raise ValueError("Tracking requires four finite rectangle coordinates")
    x1, y1, x2, y2 = points
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Tracking rectangle has no area")
    return list(points)


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = w * h
    if not area:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area / (area_a + area_b - area)


def known_identity(item):
    name = item.get("cat_id")
    return name if name not in (None, "", "unknown", "uncertain") else None


def best_candidate(state, detections, initializing):
    label = state["class_name"]
    identity = state["identity"]
    if label is None and not initializing:
        return None
    ranked = []
    for index, detection in enumerate(detections):
        candidate_identity = known_identity(detection)
        if label is not None and detection["class_name"] != label:
            continue
        if identity and candidate_identity and identity != candidate_identity:
            continue
        iou = overlap(state["points"], detection["xyxy"])
        if iou < (MIN_SEED_IOU if initializing else MIN_TRACK_IOU):
            continue
        if identity and not candidate_identity and iou < 0.45:
            continue
        score = iou + (0.25 if identity and identity == candidate_identity else 0.0)
        ranked.append((score, index))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < AMBIGUOUS_MARGIN:
        return None
    return ranked[0]


def track_rectangles(shapes, states, detections):
    """Keep one state per CVAT object and avoid sharing a detection between tracks."""
    if not isinstance(shapes, list) or not isinstance(states, list):
        raise ValueError("Tracking requires shapes and states arrays")
    initializing = not states
    if not shapes or (not initializing and len(states) != len(shapes)):
        raise ValueError("Tracking shape and state counts do not match")
    previous = []
    for index, shape in enumerate(shapes):
        if initializing or (states[index] is None and shape is not None):
            if not isinstance(shape, dict) or shape.get("type") != "rectangle":
                raise ValueError("Tracking supports rectangles")
            previous.append({
                "points": rectangle(shape.get("points")), "class_name": None, "identity": None,
            })
        else:
            old = states[index]
            if not isinstance(old, dict):
                raise ValueError("Tracking state is missing")
            previous.append({
                "points": rectangle(old.get("points")), "class_name": old.get("class_name"),
                "identity": old.get("identity"),
            })

    proposals = []
    for number, state in enumerate(previous):
        match = best_candidate(state, detections, initializing or states[number] is None)
        if match is not None:
            score, index = match
            proposals.append((score, number, index))
    used = set()
    for _, number, index in sorted(proposals, reverse=True):
        if index in used:
            continue
        used.add(index)
        detection = detections[index]
        state = previous[number]
        state["class_name"] = detection["class_name"]
        state["identity"] = state["identity"] or known_identity(detection)
        if not initializing:
            state["points"] = rectangle(detection["xyxy"])
    # CVAT 2.83 reads shape.points for every object. Keep its last valid points on a miss.
    return {
        "shapes": [{"type": "rectangle", "points": item["points"]} for item in previous],
        "states": previous,
    }
