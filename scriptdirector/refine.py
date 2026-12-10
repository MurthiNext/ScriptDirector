from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from .config import Settings
from .types import ScriptLine


@dataclass
class _LocalAsr:
    chars: list[str]
    segment_of_char: list[int]
    original_of_char: list[int]
    segment_offsets: dict[int, tuple[int, int]]
    text: str


def build_local_asr(asr, segment_positions: list[int]) -> _LocalAsr:
    chars: list[str] = []
    segment_of_char: list[int] = []
    original_of_char: list[int] = []
    offsets: dict[int, tuple[int, int]] = {}

    for position in segment_positions:
        start, end = asr.segment_offsets[position]
        local_start = len(chars)
        chars.extend(asr.chars[start:end])
        segment_of_char.extend([position] * (end - start))
        original_of_char.extend(asr.original_of_char[start:end])
        offsets[position] = (local_start, len(chars))

    return _LocalAsr(
        chars=chars,
        segment_of_char=segment_of_char,
        original_of_char=original_of_char,
        segment_offsets=offsets,
        text="".join(chars),
    )


def correct_component(
    script,
    asr_local: _LocalAsr,
    segments,
    settings: Settings,
    snap_position,
    display_for_range,
    join_text_parts,
    clean_output,
    line_by_index: dict[int, ScriptLine],
) -> dict[int, str]:
    if not script.text or not asr_local.text:
        return {}

    opcodes = [
        {
            "tag": opcode.tag,
            "src_start": opcode.src_start,
            "src_end": opcode.src_end,
            "dest_start": opcode.dest_start,
            "dest_end": opcode.dest_end,
        }
        for opcode in Levenshtein.opcodes(script.text, asr_local.text)
    ]

    source_to_dest: list[int | None] = [None] * len(script.text)

    for opcode in opcodes:
        if opcode["tag"] not in ("equal", "replace"):
            continue
        source_length = opcode["src_end"] - opcode["src_start"]
        dest_length = opcode["dest_end"] - opcode["dest_start"]
        for source_position in range(opcode["src_start"], opcode["src_end"]):
            if source_length > 0:
                relative = source_position - opcode["src_start"]
                source_to_dest[source_position] = opcode["dest_start"] + min(
                    dest_length - 1, relative * dest_length // source_length
                )

    pieces: dict[int, list[tuple[int, int, str]]] = {
        position: [] for position in asr_local.segment_offsets
    }

    for opcode_index, opcode in enumerate(opcodes):
        if opcode["tag"] in ("equal", "replace"):
            source_length = opcode["src_end"] - opcode["src_start"]
            dest_length = opcode["dest_end"] - opcode["dest_start"]
            overlaps: list[tuple[int, int, int]] = []
            for position, (
                segment_start,
                segment_end,
            ) in asr_local.segment_offsets.items():
                overlap_start = max(opcode["dest_start"], segment_start)
                overlap_end = min(opcode["dest_end"], segment_end)
                if overlap_end > overlap_start:
                    overlaps.append((overlap_start, overlap_end, position))
            overlaps.sort()

            if not overlaps:
                continue
            if len(overlaps) == 1:
                piece_ranges = [
                    (opcode["src_start"], opcode["src_end"], overlaps[0][2])
                ]
            else:
                boundaries = [opcode["src_start"]]
                for index in range(len(overlaps) - 1):
                    boundary = overlaps[index][1]
                    if dest_length > 0:
                        raw_boundary = opcode["src_start"] + (
                            (boundary - opcode["dest_start"])
                            * source_length
                            // dest_length
                        )
                    else:
                        raw_boundary = opcode["src_start"]
                    snapped = snap_position(
                        raw_boundary,
                        opcode["src_start"],
                        opcode["src_end"],
                        script.boundaries,
                        settings.boundary_snap_chars,
                    )
                    boundaries.append(snapped)
                boundaries.append(opcode["src_end"])

                for index in range(1, len(boundaries) - 1):
                    minimum = boundaries[index - 1]
                    maximum = max(
                        minimum, opcode["src_end"] - (len(boundaries) - 1 - index)
                    )
                    boundaries[index] = min(max(boundaries[index], minimum), maximum)

                piece_ranges = [
                    (
                        boundaries[index],
                        boundaries[index + 1],
                        overlaps[index][2],
                    )
                    for index in range(len(overlaps))
                ]

            for sub_source_start, sub_source_end, position in piece_ranges:
                if sub_source_end <= sub_source_start:
                    continue
                pieces[position].append(
                    (
                        opcode["dest_start"],
                        0,
                        display_for_range(
                            script,
                            line_by_index,
                            sub_source_start,
                            sub_source_end,
                        ),
                    )
                )
        elif opcode["tag"] == "insert":
            previous_opcode = None
            cursor = opcode_index - 1
            while cursor >= 0:
                if opcodes[cursor]["tag"] in ("equal", "replace"):
                    previous_opcode = opcodes[cursor]
                    break
                cursor -= 1
            next_opcode = None
            cursor = opcode_index + 1
            while cursor < len(opcodes):
                if opcodes[cursor]["tag"] in ("equal", "replace"):
                    next_opcode = opcodes[cursor]
                    break
                cursor += 1
            previous_line = (
                script.line_of_char[previous_opcode["src_end"] - 1]
                if previous_opcode is not None
                else None
            )
            next_line = (
                script.line_of_char[next_opcode["src_start"]]
                if next_opcode is not None
                else None
            )
            insert_length = opcode["dest_end"] - opcode["dest_start"]
            if (
                previous_line is not None
                and next_line is not None
                and previous_line == next_line
            ):
                continue
            if insert_length <= 8 and (
                previous_line is not None or next_line is not None
            ):
                continue
            for position, (
                segment_start,
                segment_end,
            ) in asr_local.segment_offsets.items():
                overlap_start = max(opcode["dest_start"], segment_start)
                overlap_end = min(opcode["dest_end"], segment_end)
                if overlap_end <= overlap_start:
                    continue
                original_start = asr_local.original_of_char[overlap_start]
                original_end = asr_local.original_of_char[overlap_end - 1] + 1
                pieces[position].append(
                    (
                        overlap_start,
                        1,
                        segments[position].text[original_start:original_end],
                    )
                )
        elif opcode["tag"] == "delete":
            if opcode["src_end"] - opcode["src_start"] > settings.max_insert_chars:
                continue
            lines_in_delete = {
                script.line_of_char[position]
                for position in range(opcode["src_start"], opcode["src_end"])
            }
            if len(lines_in_delete) != 1:
                continue
            line_index = next(iter(lines_in_delete))

            previous_source = None
            cursor = opcode_index - 1
            while cursor >= 0:
                if opcodes[cursor]["tag"] in ("equal", "replace"):
                    previous_source = opcodes[cursor]["src_end"] - 1
                    break
                cursor -= 1

            next_source = None
            cursor = opcode_index + 1
            while cursor < len(opcodes):
                if opcodes[cursor]["tag"] in ("equal", "replace"):
                    next_source = opcodes[cursor]["src_start"]
                    break
                cursor += 1

            next_same_line = (
                next_source is not None
                and script.line_of_char[next_source] == line_index
            )
            previous_same_line = (
                previous_source is not None
                and script.line_of_char[previous_source] == line_index
            )

            if previous_same_line and previous_source is not None:
                previous_dest = source_to_dest[previous_source]
                segment_position = (
                    asr_local.segment_of_char[previous_dest]
                    if previous_dest is not None
                    else None
                )
                order = previous_dest + 1 if previous_dest is not None else None
            elif next_same_line and next_source is not None:
                dest_position = source_to_dest[next_source]
                segment_position = (
                    asr_local.segment_of_char[dest_position]
                    if dest_position is not None
                    else None
                )
                order = dest_position
            else:
                continue

            if segment_position is None or order is None:
                continue
            inserted = display_for_range(
                script,
                line_by_index,
                opcode["src_start"],
                opcode["src_end"],
            )
            if inserted.strip():
                pieces[segment_position].append((order, -1, inserted))

    corrected: dict[int, str] = {}
    for position, segment_pieces in pieces.items():
        ordered = sorted(segment_pieces, key=lambda item: (item[0], item[1]))
        text = clean_output(join_text_parts([piece[2] for piece in ordered]))
        if text:
            corrected[position] = text
    return corrected
