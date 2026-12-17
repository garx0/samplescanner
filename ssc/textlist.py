"""The format of a text file that lists paths: reading one, and writing one.

It lives apart from ssc.inputs because the window writes these lists as well,
and importing ssc.inputs there would load numpy and scipy into the window (see
samplescanner_gui: it is a tkinter window before anything else).
"""

from __future__ import annotations

from typing import List


def read_source_list(path: str) -> List[str]:
    """
    Reads a text file that lists what to search: folders, files and glob
    patterns, one per line. Blank lines and lines starting with '#' are ignored,
    and everything after a '#' on a line is treated as a comment — so a path
    that really contains '#' has to be quoted with double quotes.

    A relative entry counts from the folder of this file, not from wherever the
    program happens to be started — see _against in ssc.inputs.
    """
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            raw = f.read()
    except OSError as exc:
        raise FileNotFoundError(f"Could not read the list {path}: {exc}")
    out: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if len(line) > 1 and line[0] in "\"'" and line[-1] == line[0]:
            line = line[1:-1].strip()          # a quoted path may contain '#'
        elif "#" in line:
            line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def list_line(entry: str) -> str:
    """
    One entry as a line of a text list, such that read_source_list returns the
    entry unchanged.

    A '#' would start a comment and is quoted away, and an entry that is itself
    wrapped in a pair of quotes would have them stripped, so it is quoted as
    well. Double quotes are the usual choice; a path that holds one — legal
    outside Windows, where a path may hold anything — gets single quotes. A path
    holding both cannot be written unambiguously and is left as it is.
    """
    quoted = len(entry) > 1 and entry[0] in "\"'" and entry[-1] == entry[0]
    if "#" not in entry and entry == entry.strip() and not quoted:
        return entry
    if '"' not in entry:
        return f'"{entry}"'
    if "'" not in entry:
        return f"'{entry}'"
    return entry


def write_source_list(path: str, entries: List[str]) -> None:
    """
    Writes a list that read_source_list reads back as the same entries, one per
    line.

    UTF-8 without a BOM, and '\\n' rather than the line ending of the system: it
    is read with utf-8-sig, so it reads back either way, and a list written on
    one system and read on another still has one entry per line.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for entry in entries:
            f.write(list_line(entry) + "\n")
