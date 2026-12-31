"""What each participant's recordings contain, and whether they suffice for GPAlign."""

import numpy as np

from .data import TimeSeries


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


def _bridge(y, start, step, count):
    """One series on its run's whole clock, and the times at which it was recorded."""
    first = int(round((y.times[0] - start) / step))
    index = first + np.rint((y.times - y.times[0]) / step).astype(int)
    count = max(count, index[-1] + 1)
    seen = np.zeros(count, bool)
    if len(index) == count and np.all(y.mask):
        return y, ~seen
    values = np.zeros((count, y.values.shape[1]))
    grid = np.arange(count)
    for j, (x, kept) in enumerate(zip(y.values.T, y.mask.T)):
        if kept.any():
            mean = x[kept].mean()
            values[:, j] = np.interp(grid, index[kept], x[kept], left=mean, right=mean)
    # One lost channel of many leaves the others to say what happened then.
    seen[index] = 2 * y.mask.sum(1) > y.mask.shape[1]
    times = y.times[0] + step * (grid - first)
    times[index] = y.times
    return TimeSeries(values, times), seen


def bridged(data):
    """The recordings with their gaps bridged, and when each view was recorded.

    Spatial maps are learned from Fourier coefficients, which need every
    sample. A gap is crossed by a straight line, and a missing start or end
    holds the feature's mean. Only the maps see these values: the timing is
    fitted to the samples that were recorded. Complete recordings come back
    as they are, and modalities and runs that a person lacks stay absent.
    """
    clocks = {}
    for runs in data.values():
        for run, views in runs.items():
            for m, y in views.items():
                clocks.setdefault((run, m), []).append(y.times)
    for key, times in clocks.items():
        step = min((np.min(np.diff(t)) for t in times if len(t) > 1), default=1.0)
        start = min(t[0] for t in times)
        last = max(round((t[0] - start) / step) + round((t[-1] - t[0]) / step) for t in times)
        clocks[key] = start, step, int(last) + 1
    out, seen = {}, {}
    for person, runs in data.items():
        out[person], seen[person] = {}, {}
        for run, views in runs.items():
            pairs = {m: _bridge(y, *clocks[run, m]) for m, y in views.items()}
            out[person][run] = {m: y for m, (y, _) in pairs.items()}
            seen[person][run] = {m: s for m, (_, s) in pairs.items()}
    return out, seen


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
        if not together and len(responses) > 1:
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
