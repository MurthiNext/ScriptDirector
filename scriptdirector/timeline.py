from __future__ import annotations

from typing import Optional

from .types import Subtitle


def normalize_timeline(
    subtitles: list[Subtitle],
    total_duration: Optional[float] = None,
    min_duration: float = 0.2,
) -> list[Subtitle]:
    result: list[Subtitle] = []
    previous_end = 0.0

    for subtitle in subtitles:
        text = subtitle.text.strip()
        if not text:
            continue
        start = max(0.0, subtitle.start)
        if total_duration and total_duration > 0 and start > total_duration:
            start = max(0.0, total_duration - min_duration)
        if start < previous_end:
            start = previous_end
        end = max(subtitle.end, start + min_duration)
        if total_duration and total_duration > 0:
            end = min(end, total_duration)
            if end <= start:
                end = total_duration
        if end <= start:
            end = start + min_duration
        result.append(Subtitle(text=text, start=start, end=end))
        previous_end = end

    return result


def interpolate_times(
    times: dict[int, tuple[float, float]],
    total_sentences: int,
    total_duration: Optional[float] = None,
    default_duration: float = 5.0,
    min_duration: float = 0.2,
) -> list[tuple[int, float, float]]:
    if total_sentences <= 0:
        return []

    previous_match: list[Optional[int]] = [None] * total_sentences
    next_match: list[Optional[int]] = [None] * total_sentences

    last = None
    for index in range(total_sentences):
        if index in times:
            last = index
        previous_match[index] = last

    upcoming = None
    for index in range(total_sentences - 1, -1, -1):
        if index in times:
            upcoming = index
        next_match[index] = upcoming

    result: list[tuple[int, float, float]] = []
    for index in range(total_sentences):
        if index in times:
            start, end = times[index]
        else:
            previous_index = previous_match[index]
            next_index = next_match[index]
            if previous_index is not None and next_index is not None:
                previous_start, previous_end = times[previous_index]
                next_start, _ = times[next_index]
                gap = next_start - previous_end
                count = next_index - previous_index
                if gap > 0 and count > 0:
                    segment = gap / count
                    offset = index - previous_index
                    start = previous_end + segment * (offset - 1)
                    end = start + segment
                elif gap > 0:
                    start = previous_end
                    end = next_start
                else:
                    start = previous_end
                    end = start + default_duration
            elif previous_index is not None:
                _, previous_end = times[previous_index]
                start = previous_end
                end = start + default_duration
            elif next_index is not None:
                next_start, next_end = times[next_index]
                duration = max(next_end - next_start, default_duration)
                end = next_start
                start = max(0.0, end - duration)
            else:
                start = 0.0
                end = default_duration

        start = max(0.0, start)
        if total_duration and total_duration > 0:
            start = min(start, max(0.0, total_duration - min_duration))
        end = max(end, start + min_duration)
        if total_duration and total_duration > 0:
            end = min(end, total_duration)
            if end <= start:
                end = min(total_duration, start + min_duration)
        result.append((index, start, end))

    return result
