from collections import Counter
from bisect import bisect_left


def iou(left, right):
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    overlap = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1]))
    union = left_area + right_area - overlap
    return overlap / union if union else 0.0


def errors_for(truth, predictions, match_iou):
    unmatched = set(range(len(truth)))
    hit, extra = Counter(), Counter()
    for box in sorted(predictions, key=lambda box: box["confidence"], reverse=True):
        candidates = [(iou(box["xyxy"], truth[index]["xyxy"]), index)
                      for index in sorted(unmatched) if truth[index]["key"] == box["key"]]
        overlap, index = max(candidates, default=(0, None))
        if overlap >= match_iou and index is not None:
            unmatched.remove(index)
            hit[box["key"]] += 1
        else:
            extra[box["key"]] += 1
    missed = Counter(truth[index]["key"] for index in unmatched)
    return hit, extra, missed


def measure(frames, keys, confidence, match_iou):
    hit, extra, missed, support, absolute = (Counter() for _ in range(5))
    exact = 0
    for _, truth, predictions in frames:
        truth = [box for box in truth if box["key"] in keys]
        predictions = [box for box in predictions if box["key"] in keys and box["confidence"] >= confidence]
        first, second, third = errors_for(truth, predictions, match_iou)
        hit.update(first)
        extra.update(second)
        missed.update(third)
        counts = Counter(box["key"] for box in truth)
        found = Counter(box["key"] for box in predictions)
        support.update(counts)
        exact += counts == found
        absolute.update({key: abs(counts[key] - found[key]) for key in keys})
    count = len(frames)
    assert count > 0
    classes = {}
    for key in keys:
        precision = hit[key] / (hit[key] + extra[key]) if hit[key] + extra[key] else 0.0
        recall = hit[key] / support[key] if support[key] else 0.0
        classes[key] = {"precision": precision, "recall": recall,
                        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                        "mae": absolute[key] / count, "support": support[key],
                        "tp": hit[key], "fp": extra[key], "fn": missed[key]}
    return {"frames": count, "conf": confidence, "match_iou": match_iou, "classes": classes,
            "macro_f1": sum(item["f1"] for item in classes.values()) / len(keys),
            "count_mae": sum(absolute.values()) / (count * len(keys)),
            "total_absolute_count_error_per_frame": sum(absolute.values()) / count,
            "exact_count_rate": exact / count}


def choose_threshold(frames, keys, thresholds, match_iou):
    reports = [measure(frames, keys, threshold, match_iou) for threshold in thresholds]
    return max(reports, key=lambda row: (row["exact_count_rate"], -row["count_mae"],
                                        row["macro_f1"], row["conf"])), reports


def average_precision(frames, keys, confidence_floor):
    per_class = {}
    for key in keys:
        class_frames = [[box["xyxy"] for box in truth if box["key"] == key]
                        for _, truth, _ in frames]
        support = sum(map(len, class_frames))
        if not support:
            per_class[key] = None
            continue
        ranked = [(box["confidence"], index, box["xyxy"])
                  for index, (_, _, predictions) in enumerate(frames) for box in predictions
                  if box["key"] == key and box["confidence"] >= confidence_floor]
        ranked.sort(key=lambda row: -row[0])
        aps = []
        for step in range(50, 100, 5):
            remaining = [set(range(len(truth))) for truth in class_frames]
            precision, recall = [], []
            matched = 0
            for rank, (_, frame, box) in enumerate(ranked, 1):
                overlap, index = max(((iou(box, class_frames[frame][index]), index)
                                      for index in remaining[frame]), default=(0, None))
                if overlap >= step / 100 and index is not None:
                    remaining[frame].remove(index)
                    matched += 1
                precision.append(matched / rank)
                recall.append(matched / support)
            for index in range(len(precision) - 2, -1, -1):
                precision[index] = max(precision[index], precision[index + 1])
            precision.append(0.0)
            aps.append(sum(precision[bisect_left(recall, point / 100)]
                           for point in range(101)) / 101)
        per_class[key] = {"ap50": aps[0], "ap50_95": sum(aps) / len(aps), "support": support}
    supported = [row for row in per_class.values() if row]
    return {"conf_floor": confidence_floor, "interpolation_points": 101, "by_class": per_class,
            "map50": sum(row["ap50"] for row in supported) / len(supported) if supported else None,
            "map50_95": sum(row["ap50_95"] for row in supported) / len(supported) if supported else None}
