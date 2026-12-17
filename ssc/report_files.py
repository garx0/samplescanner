"""
The files a run leaves behind besides the log and the fragments.

There are two of them, and they answer two different questions.

The first one is written ALWAYS, whatever the run was asked for: every
candidate the search found, ranked, with the numbers the verdict was made of.
The console shows five of them; a collection that holds the same recording
several times hides the second copy behind the first, and a person who wants
to see it has nothing to look at unless the rest was written down as well.

The second one is written when --report asks for it: a file of its own for
every query, with the whole story — every pitch separately, every candidate of
that pitch, and what the coarse search made of every file. It is for the person
who has to decide whether the numbers the program works with are the right
ones: whether a sample can be found at the coarse stage at all, and whether the
constant that says how many candidates a file may offer there is set right.

Both are written from the same data — the reports of the pitches of a query —
and neither of them changes what the search finds.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from io import StringIO
from typing import Dict, List, Optional, Sequence, Tuple

from ssc.audio import source_start_of_query
from ssc import config
from ssc.config import (CONF_MARGIN, CONF_SIM,
                        CONF_SUPPORT, DECISIVE_MARGIN, DECISIVE_SIM,
                        EXPORT_MIN_MARGIN, EXPORT_MIN_SIM, HOP, SAMPLE_RATE)
from ssc.export import unique_path
from ssc.format import fmt_time, safe_stem
from ssc.pitch import fmt_semitones
from ssc.report import Report
from ssc.search import Candidate, margin_score
from ssc.version import version_line


@dataclass
class PitchBlock:
    """
    What one pitch of one query found.

    `rep` holds the verdict of that pitch and the candidates of it, and
    `rep.coarse` what the coarse search over the index made of the files those
    candidates are in — which is what says whether a sample could have been
    found at that stage at all.
    """
    pitch: float
    rep: Report


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def full_path(base: str, name: str) -> str:
    """
    The path of a source file as a person would open it.

    The names in a report are relative to the search folder, which is what
    keeps them short enough to be read; the file itself is found by joining
    them. A name that is already absolute (files on different drives have no
    common folder) is left alone — os.path.join does that by itself.
    """
    return os.path.join(base, name) if base else name


def _position(c: Candidate, trim_shift: float, pitch: float) -> str:
    """Where the candidate sits in the source, the way the console prints it."""
    return fmt_time(source_start_of_query(c.best_frame * HOP / SAMPLE_RATE,
                                          trim_shift, pitch))


def _dedup(candidates: Sequence[Tuple[Candidate, float, Report]]
           ) -> List[Tuple[Candidate, float, Report]]:
    """
    The candidates of several pitches, one of each place.

    The same moment of the same file is found at more than one pitch often
    enough — a shift of a semitone moves the position a little, and the same
    fragment answers at both — and it is one place, not two. The one that
    matched best is the one that is kept.

    The report of the pitch a candidate came from travels with it: the numbers
    of the coarse search belong to the pitch that made them, and reading them
    off another pitch's report would be wrong.
    """
    best: Dict[Tuple[str, float], Tuple[Candidate, float, Report]] = {}
    for c, pitch, rep in candidates:
        key = (c.file_name, round(c.exact_frame * HOP / SAMPLE_RATE, 3))
        old = best.get(key)
        if old is None or c.similarity > old[0].similarity:
            best[key] = (c, pitch, rep)
    return sorted(best.values(), key=lambda t: -t[0].similarity)


def _coarse_rank(rep: Report, c: Candidate) -> Optional[int]:
    """
    Where this candidate stood among the ones the coarse search picked.

    The rank is counted from the best, so 1 is the best candidate the coarse
    search picked in that file - or None when the coarse search did not pick this
    moment at all, which would mean the sample was not found at that stage and
    something else in the same file had to carry it to the precise pass.
    """
    peaks = rep.coarse.per_file.get(c.file_name)
    if not peaks:
        return None
    for i, (t, _z) in enumerate(peaks, 1):
        if abs(t - c.coarse_time) < 1e-6:
            return i
    return None


def _cand_line(rank: int, c: Candidate, pitch: float, trim_shift: float,
               rep: Report, base: str, mark: str = "",
               lead: str = "") -> str:
    """
    One candidate, with every number the decision was made of.

    r is the similarity, frames the share of the query that is really there,
    z the score of the coarse search that picked the moment, and score the two
    folded into one — the number the verdict actually compares (see
    margin_score). The position is where the moment sits in the source.
    """
    found = _coarse_rank(rep, c)
    wide = ""
    if found is not None:
        of = len(rep.coarse.per_file.get(c.file_name, []))
        wide = f"  coarse {found} of {of}"
    return (f"  {rank:>4}  {lead}r={c.similarity:.3f}  "
            f"frames={c.frame_support*100:3.0f}%  z={c.fused_z:6.2f}  "
            f"score={margin_score(c.similarity, c.frame_support):.3f}{wide}  "
            f"pos={_position(c, trim_shift, pitch):>10s}  "
            f"{full_path(base, c.file_name)}{mark}")


# --------------------------------------------------------------------------- #
# The files of a run
# --------------------------------------------------------------------------- #

class RunReports:
    """
    The files of a run that are written besides the log and the fragments.

    The candidate list is always written; a run that found nothing and left no
    record of what it saw is the one a person comes back to. It is rewritten
    after every pitch, so a long sweep can be read while it is still running:
    a query still in progress has a SEARCHING section, which its verdict
    replaces when the query is done. The detailed report of every query is
    written only when --report asks for it, because it is a working document
    for the person who has to look at the numbers, and not something a user of
    the program needs.
    """

    def __init__(self, run_dir: str, suffix: str, search_base: str,
                 detailed: bool = False) -> None:
        self.run_dir = run_dir
        self.search_base = search_base
        self.want_detailed = detailed
        self.candidates_path = os.path.join(run_dir, f"candidates_{suffix}.txt")
        self.fh = open(self.candidates_path, "w", encoding="utf-8",
                       errors="replace", newline="\n")
        self._started = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        # the sections of the queries that are finished, in the order they were
        # reported, and the section of every query whose sweep is still going
        self._done: List[str] = []
        self._partials: Dict[str, str] = {}
        self._warned = False
        self._render()

    def _make_header(self) -> str:
        return (
            "Every candidate of every query of this run, ranked.\n"
            "\n"
            f"program   : {version_line()}\n"
            f"started   : {self._started}\n"
            f"updated   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"run       : {self.run_dir}\n"
            f"collection: {self.search_base}\n"
            "\n"
            "The console prints five candidates per query; this file has all of\n"
            "them, with the full path of the file each one is in. The numbers are\n"
            "the ones the verdict was made of: r is the similarity, frames are the\n"
            "share of the query that is really there, z is the score of the coarse\n"
            "search (coarse pass) that picked the moment, score is r and frames folded\n"
            "into the number the verdict compares, and 'coarse N of M' is where the\n"
            "candidate stood among the ones the coarse search picked in its own file.\n"
            "\n"
            "The file is rewritten as the search goes: a query whose sweep is\n"
            "still running is marked SEARCHING, and its section is replaced by\n"
            "the verdict when the query is done.\n"
            "\n"
            + "=" * 78 + "\n")

    def _render(self) -> None:
        """
        Writes the whole list out again.

        The file is a live view: a query still being swept has a SEARCHING
        section, which the verdict of the same query replaces when the sweep is
        over. Rewriting rather than appending is what keeps one section per
        query - an appended update would leave every earlier state of it above
        the current one.
        """
        try:
            self.fh.seek(0)
            self.fh.truncate()
            self.fh.write(self._make_header())
            for section in self._done:
                self.fh.write(section)
            for section in self._partials.values():
                self.fh.write(section)
            self.fh.flush()
        except OSError as exc:
            # A viewer holding the file open must not kill the search: the
            # sections are kept in memory and the next update tries again.
            if not self._warned:
                self._warned = True
                print(f"  WARNING: the candidate list could not be updated "
                      f"({exc}); it will be written again when the file is "
                      f"free", flush=True)

    # -- the always-written file ------------------------------------------- #

    def query(self, label: str, blocks: Sequence[PitchBlock],
              best: Optional[Report], why: str = "") -> None:
        """
        Writes what one query found: its verdict, and every candidate of it.

        The candidates of every pitch are merged into one list, because a
        person looking for a second copy of a track does not care which pitch
        found it — only that it was found. This section replaces the SEARCHING
        one the same query got while its sweep was still going.
        """
        out = StringIO()
        out.write("\n" + "=" * 78 + "\n")
        out.write(f"QUERY : {label}\n")
        if best is None:
            out.write(f"  ERROR : {why or 'no result'}\n")
        else:
            # NOT FOUND means nothing was found. Naming a source for it would
            # be describing a moment the program itself says is not the sample
            # — the console does not, and neither does this. The candidates
            # below are still written: they are what the search actually saw.
            found_any = not best.verdict_text.startswith("NOT FOUND")
            if found_any:
                out.write(f"  SOURCE   : {best.best.file_name}\n")
                out.write(f"  FULLPATH : "
                          f"{full_path(self.search_base, best.best.file_name)}\n")
                out.write(f"  OFFSET   : {fmt_time(best.offset)}\n")
                out.write(f"  PITCH    : {fmt_semitones(best.pitch)}\n")
                out.write(f"  SIMILARITY: r={best.best.similarity:.3f}   "
                          f"frame support={best.best.frame_support*100:.0f}%\n")
                if best.looping or best.duplicated:
                    why_m = ("repeats within the file" if best.looping
                             else "equivalent copies of the same recording")
                    out.write(f"  MARGIN   : to the best non-equivalent moment "
                              f"{best.margin_file:+.3f} ({why_m} do not count)\n")
                else:
                    out.write(f"  MARGIN   : to the best moment in the same "
                              f"file {best.margin_local:+.3f}, to the best in "
                              f"other files {best.margin_file:+.3f}\n")
            else:
                out.write("  NOTE     : nothing was found; the candidates "
                          "below are what the search saw, best first\n")
            out.write(f"  VERDICT  : {best.verdict_text}\n")
            if best.equivalents and len(best.equivalents) > 1:
                out.write(f"  EQUIVALENT: {len(best.equivalents)} files hold "
                          f"the same recording\n")
            if best.best.occurrences and len(best.best.occurrences) > 1:
                out.write(f"  REPEAT   : {len(best.best.occurrences)} "
                          f"equal-quality occurrences, every ~"
                          f"{best.best.period:.2f} s apart\n")
            merged = self._merged(blocks)
            out.write(f"  CANDIDATES ({len(merged)}, ranked by r):\n")
            if not merged:
                out.write("    (none)\n")
            for i, (c, pitch, rep) in enumerate(merged, 1):
                out.write(_cand_line(i, c, pitch, rep.trim_shift, rep,
                                     self.search_base,
                                     lead=f"{fmt_semitones(pitch):>6} st  ")
                          + "\n")
        self._partials.pop(label, None)
        self._done.append(out.getvalue())
        self._render()

    def partial(self, label: str, blocks: Sequence[PitchBlock]) -> None:
        """
        Writes the candidates of a query whose sweep is still going.

        Called after every pitch is searched, so the file carries the list as
        it stands at that moment instead of only the verdict at the end of the
        query. The final `query()` replaces this section, so a candidate is
        never listed twice.
        """
        merged = self._merged(blocks)
        out = StringIO()
        out.write("\n" + "=" * 78 + "\n")
        out.write(f"QUERY : {label}\n")
        out.write(f"  SEARCHING : {len(blocks)} pitch(es) searched so far, "
                  f"no verdict yet\n")
        out.write(f"  CANDIDATES ({len(merged)}, ranked by r):\n")
        if not merged:
            out.write("    (none)\n")
        for i, (c, pitch, rep) in enumerate(merged, 1):
            out.write(_cand_line(i, c, pitch, rep.trim_shift, rep,
                                 self.search_base,
                                 lead=f"{fmt_semitones(pitch):>6} st  ")
                      + "\n")
        self._partials[label] = out.getvalue()
        self._render()

    def _merged(self, blocks: Sequence[PitchBlock]
                ) -> List[Tuple[Candidate, float, Report]]:
        """Every candidate of every pitch of a query, merged and ranked."""
        all_c: List[Tuple[Candidate, float, Report]] = []
        for b in blocks:
            for c in b.rep.final:
                all_c.append((c, b.pitch, b.rep))
        return _dedup(all_c)

    # -- the detailed report of one query ---------------------------------- #

    def write_detailed(self, label: str, blocks: Sequence[PitchBlock],
                       best: Optional[Report], why: str = "") -> Optional[str]:
        """
        Writes the detailed report of one query into a file of its own.

        The name carries the name of the query, and a second query with the
        same name gets a second file rather than overwriting the first.
        """
        if not self.want_detailed:
            return None
        stem = safe_stem(os.path.basename(label), 60)
        path = unique_path(self.run_dir, f"report_{stem}", ".txt")
        try:
            with open(path, "w", encoding="utf-8", errors="replace",
                      newline="\n") as fh:
                self._detailed_body(fh, label, blocks, best, why)
        except OSError:
            return None
        return path

    def _detailed_body(self, fh, label: str, blocks: Sequence[PitchBlock],
                       best: Optional[Report], why: str) -> None:
        fh.write("DETAILED SEARCH REPORT\n")
        fh.write("=" * 78 + "\n")
        fh.write(f"query      : {label}\n")
        fh.write(f"collection : {self.search_base}\n")
        fh.write(f"program    : {version_line()}\n")
        fh.write(f"written    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if best is not None:
            fh.write(f"length     : {best.raw_duration:.3f} s "
                     f"({best.kept_duration:.3f} s after trimming, "
                     f"{best.n_frames} frames)\n")
        fh.write("\n")
        if best is None:
            fh.write(f"ERROR : {why or 'no result'}\n")
            return

        # ---- the verdict, and every number it was made of ---------------- #
        found_any = not best.verdict_text.startswith("NOT FOUND")
        fh.write("-" * 78 + "\n")
        fh.write("THE VERDICT\n")
        if not found_any:
            fh.write("  (nothing was found; the candidate below is the "
                     "closest one the search saw)\n")
        fh.write(f"  source    : {best.best.file_name}\n")
        fh.write(f"  full path : "
                 f"{full_path(self.search_base, best.best.file_name)}\n")
        fh.write(f"  offset    : {fmt_time(best.offset)}\n")
        fh.write(f"  pitch     : {fmt_semitones(best.pitch)}\n")
        fh.write(f"  r         : {best.best.similarity:.3f}\n")
        fh.write(f"  frames    : {best.best.frame_support*100:.0f}%\n")
        fh.write(f"  z (coarse)  : {best.best.fused_z:.3f}\n")
        fh.write(f"  margin    : {best.margin_local:+.3f} to the best moment in "
                 f"the same file, {best.margin_file:+.3f} to the best in other "
                 f"files\n")
        fh.write(f"  verdict   : {best.verdict_text}\n")
        fh.write(f"  exported  : {best.exportable} ({best.export_reason})\n")
        fh.write("\n  the thresholds the verdict was read against:\n")
        fh.write(f"    confident   : r>={CONF_SIM:.2f} and margin>={CONF_MARGIN:.2f}"
                 f" and frames>={CONF_SUPPORT*100:.0f}%\n")
        fh.write(f"    or decisive : margin>={DECISIVE_MARGIN:.2f} and "
                 f"r>={DECISIVE_SIM:.2f}\n")
        fh.write(f"    export      : r>={EXPORT_MIN_SIM:.2f} and "
                 f"margin>={EXPORT_MIN_MARGIN:.2f}\n")
        if best.equivalents and len(best.equivalents) > 1:
            fh.write(f"\n  {len(best.equivalents)} files hold the same "
                     f"recording, so they do not compete with each other:\n")
            for i, c in enumerate(best.equivalents):
                fh.write(f"    {i+1}. {full_path(self.search_base, c.file_name)}"
                         f"  r={c.similarity:.3f}\n")
        if best.best.occurrences and len(best.best.occurrences) > 1:
            fh.write(f"\n  the fragment repeats {len(best.best.occurrences)} "
                     f"times, every ~{best.best.period:.2f} s:\n")
            for t, r in best.best.occurrences:
                fh.write(f"    {fmt_time(t):>10s}  r={r:.3f}\n")
        fh.write("\n")

        # ---- every pitch on its own --------------------------------------- #
        for b in blocks:
            self._pitch_section(fh, b)

        # ---- every pitch together ---------------------------------------- #
        fh.write("-" * 78 + "\n")
        fh.write("ALL PITCHES TOGETHER - ranked by r, not grouped by pitch\n")
        fh.write("-" * 78 + "\n")
        merged = self._merged(blocks)
        if not merged:
            fh.write("  (no candidates)\n")
        for i, (c, pitch, rep) in enumerate(merged, 1):
            fh.write(_cand_line(i, c, pitch, rep.trim_shift, rep,
                                self.search_base,
                                lead=f"{fmt_semitones(pitch):>6} st  ")
                     + "\n")
        fh.write("\n")

    def _pitch_section(self, fh, b: PitchBlock) -> None:
        """One pitch: what it found, and what the coarse search made of it."""
        rep = b.rep
        coarse = rep.coarse
        fh.write("-" * 78 + "\n")
        fh.write(f"PITCH {fmt_semitones(b.pitch)}\n")
        fh.write("-" * 78 + "\n")
        if coarse.total:
            kept = sum(len(v) for v in coarse.per_file.values())
            fh.write(f"  the coarse search over the index picked {coarse.total} "
                     f"candidate(s) across the collection; {kept} of them are in "
                     f"the {coarse.files} of {coarse.files_scanned} file(s) that "
                     f"reached the precise stage\n")
            fh.write(f"  the shortlist keeps the strongest peaks the coarse "
                     f"search offered: {config.FINE_BUDGET_FRACTION:.0%} of "
                     f"them, but at least {config.FINE_BUDGET_MIN}"
                     + (", filled one peak per file at a time (--roundrobin)"
                        if config.ROUND_ROBIN else "")
                     + ", and only that shortlist goes to the precise stage\n")
            fh.write("  'coarse N of M' is where a candidate stood among the "
                     "ones the coarse search picked in its own file, best first\n")
            fh.write("  - rank 1 means that file offered it first, and a rank "
                     "near the end of the list means fewer peaks per file would "
                     "have lost it\n")
        else:
            fh.write("  no on-disk index: the candidates were not taken from a "
                     "coarse search over one\n")
        fh.write(f"  {len(rep.final)} candidate(s) reached the precise stage\n")
        fh.write("\n")
        if not rep.final:
            fh.write("  (none)\n\n")
            return
        for i, c in enumerate(rep.final, 1):
            mark = "  <- the best of this pitch" if i == 1 else ""
            fh.write(_cand_line(i, c, b.pitch, rep.trim_shift, rep,
                                self.search_base, mark) + "\n")
        # what the coarse search made of every file that reached this stage:
        # this is what says whether fewer candidates per file would still have
        # found the sample
        if coarse.per_file:
            fh.write("\n  the candidates the coarse search picked in each of "
                     "these files, best first:\n")
            for name in sorted(coarse.per_file,
                               key=lambda n: -coarse.per_file[n][0][1]
                               if coarse.per_file[n] else 0.0):
                peaks = coarse.per_file[name]
                fh.write(f"    {full_path(self.search_base, name)}  "
                         f"({len(peaks)} candidate(s))\n")
                for j, (t, z) in enumerate(peaks, 1):
                    fh.write(f"       {j}. z={z:6.2f}  pos={fmt_time(t):>10s}\n")
        fh.write("\n")

    # -- closing ------------------------------------------------------------ #

    def close(self) -> None:
        """Closes the candidate list; a run that died halfway keeps what it had."""
        # one last try, in case the file was held open during the run and the
        # viewer has let go of it by now
        self._render()
        try:
            self.fh.flush()
            self.fh.close()
        except OSError:
            pass
