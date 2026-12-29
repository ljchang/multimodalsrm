"""What each participant's recordings contain, and whether they suffice for GPAlign."""

import numpy as np


def _slots(data):
    """Samples that each run's clock has per modality: (run, modality) to a count."""
    times = {}
    for runs in data.values():
        for run, views in runs.items():
            for m, y in views.items():
                times.setdefault((run, m), []).append(y.times)
    out = {}
    for key, clocks in times.items():
        step = min((np.min(np.diff(t)) for t in clocks if len(t) > 1), default=1.0)
        span = max(t[-1] for t in clocks) - min(t[0] for t in clocks)
        out[key] = int(round(span / step)) + 1
    return out


def coverage(data):
    """Participants with each modality, and the share of its samples that is missing.

    A sample is missing when it is masked or when its time is left out. Runs
    that a participant does not have at all do not count.
    """
    slots, people, seen, total = _slots(data), {}, {}, {}
    for person, runs in data.items():
        for run, views in runs.items():
            for m, y in views.items():
                people.setdefault(m, set()).add(person)
                seen[m] = seen.get(m, 0) + int(np.sum(y.mask))
                total[m] = total.get(m, 0) + slots[run, m] * y.values.shape[1]
    return {m: dict(people=len(who), missing=1 - seen[m] / total[m]) for m, who in people.items()}


def _overlap(views, person, run):
    spans = {}
    for m, y in views.items():
        seen = y.times[np.any(y.mask, axis=1)]
        spans[m] = seen[0], seen[-1]
    if len(spans) > 1 and max(a for a, _ in spans.values()) >= min(b for _, b in spans.values()):
        raise ValueError(f"modalities must overlap in time: {person}, run {run}")


def require_complete(data, responses, reason):
    """Reject recordings in which anything is missing."""
    runs = set(next(iter(data.values())))
    for person, own in data.items():
        if not runs or set(own) != runs:
            raise ValueError(f"all participants must have the same runs with {reason}")
        for run, views in own.items():
            if views.keys() != responses.keys():
                raise ValueError(f"all participants need every modality in each run with {reason}")
            _overlap(views, person, run)
    if any(row["missing"] for row in coverage(data).values()):
        raise ValueError(f"{reason} requires complete recordings without missing samples")


def check_recordings(data, responses):
    """Reject recordings that leave a delay undetermined."""
    recorded, linked = {}, {m: {m} for m in responses}
    for person, runs in data.items():
        together = False
        for run, views in runs.items():
            if unknown := views.keys() - responses.keys():
                raise ValueError(f"no response given for {', '.join(sorted(unknown))}")
            _overlap(views, person, run)
            recorded.setdefault(run, set()).update(views)
            together |= len(views) > 1
            group = set().union(*(linked[m] for m in views))
            for m in group:
                linked[m] = group
        if not together:
            raise ValueError(
                f"{person} needs two or more modalities recorded together in at least one run"
            )
    for run, views in recorded.items():
        if absent := [m for m in responses if m not in views]:
            raise ValueError(f"nobody has {', '.join(absent)} in run {run}")
    if len(next(iter(linked.values()))) < len(responses):
        raise ValueError(
            "the modalities fall into groups that nobody has together, which leaves the "
            "delays between the groups undetermined"
        )
