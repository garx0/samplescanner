#!/usr/bin/env python3
"""
Graphical front end for samplescanner.py — a front door, not a replacement.

One file, three ways to run it:

  SampleScanner.exe                      the window
  SampleScanner.exe -q ... -s ... -v     the program, exactly as in a terminal
  SampleScanner.exe --convert-caches     the converter of the old indexes
  python samplescanner_gui.py             the same split, from a source checkout

The window picks the arguments, builds exactly the command line a user would
type in a terminal and runs it in a separate process, streaming the output as
it arrives. The searching itself is done by samplescanner.py alone, so anything
that can be done from a command line can still be done — the GUI only builds
the command line, which is printed in the run window and can be copied out of
it and used as it is. The conversion of the indexes left over from an older
version is a program of its own (convert_caches_1to2.py, reached by that one
argument in a build) and is run in the same window the same way, because it is
the same kind of job: minutes of work the window must survive.

Only tkinter is used: it comes with python itself, nothing to install.
"""
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if not getattr(sys, "frozen", False):
    # frozen into an exe, the program lives next to the exe: __file__ then
    # points into the unpack folder, which is not where anything may be written
    if HERE not in sys.path:
        sys.path.insert(0, HERE)


def hide_own_console() -> None:
    """
    The exe is a CONSOLE program, on purpose: a windowed one is not waited for
    by the shell that started it, and Ctrl+C does not reach it — the command
    would return at once and the report would keep running in the background,
    unstoppable. A console program fixes both.

    Started from Explorer, though, it is handed a console nobody asked for, and
    that one sits behind the window for as long as the window is open. The
    giveaway is who owns the console window: a console that was created FOR this
    process belongs to this process, and there is nobody to hide it from — while
    a console the parent shell already had belongs to the shell, and that is the
    user's own terminal, to be left alone.
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        window = ctypes.windll.kernel32.GetConsoleWindow()
        if not window:
            return
        owner = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(window, ctypes.byref(owner))
        if owner.value == os.getpid():
            ctypes.windll.user32.ShowWindow(window, 0)        # SW_HIDE
    except Exception:
        pass


# One file, two ways to run it: with arguments it is the program itself — the
# same main() that python samplescanner.py calls — and without them it is the
# window that builds the arguments for it. The converter is a third thing the
# same launcher can be, reached by the one argument that says so, so that a build
# of this program ships the converter without a second exe next to the first.
if len(sys.argv) > 1:
    from ssc.launcher import CONVERT_FLAG, UPDATE_FLAG       # noqa: E402
    if sys.argv[1] == CONVERT_FLAG:
        from convert_caches_1to2 import main                # noqa: E402
        sys.exit(main(sys.argv[2:]))
    if sys.argv[1] == UPDATE_FLAG:
        # the second copy of the program, the one that puts a downloaded
        # version in place while this one is being closed
        hide_own_console()
        from ssc.update import apply_update_main             # noqa: E402
        sys.exit(apply_update_main(sys.argv[2:]))
    from samplescanner import main                         # noqa: E402
    sys.exit(main(sys.argv[1:]))
hide_own_console()

# mirrors AUDIO_EXTENSIONS of ssc.config; a copy rather than an import,
# because loading samplescanner here would pull numpy and scipy into the window
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac",
                    ".opus", ".wma", ".aiff", ".aif", ".ape", ".mp4", ".wv")

PITCH_MIN, PITCH_MAX = -24, 24
PITCH_STEPS = ("1", "0.5", "0.25", "0.125", "0.0625")
PITCH_ORDERS = ("finer", "symm")      # "finer" tries whole semitones first

# The checkbox that stands for the order which bundles the walks, under the name
# and with the explanation of whichever order it is offering. Keyed by whether
# --nonlazy is on: with it off there are three orders and this is `dynamic`,
# with it on `dynamic` IS `all` and the box simply says so.
#
# The two explanations are the same words today. They are held apart anyway,
# because the day they are not this is the only place that changes.
BUNDLE_LABEL = {False: "Enable dynamic pitch batches",
                True: "Enable pitch batches"}
BUNDLE_TIP = {False:
              "Off = updates results as frequently as possible, but usually "
              "slower to complete the whole search (could be faster though if "
              "the samples are present in the collection at one of the first "
              "checked pitches).\n"
              "On = might update results less frequently, but usually "
              "completes the whole seach faster.",
              True:
              "Off = updates results as frequently as possible, but usually "
              "slower to complete the whole search (could be faster though if "
              "the samples are present in the collection at one of the first "
              "checked pitches).\n"
              "On = might update results less frequently, but usually "
              "completes the whole seach faster."}

# How wide a line of the hint under a picker may grow. What may be picked is a
# whole paragraph, so it goes under the title and wraps instead of running off
# the edge of a narrow screen. It has to stay well under the 780 pixels
# _fit_to_screen insists on: the width of the window follows the widest thing in
# it, and a hint that wrapped at 900 would make every window 940 wide.
HINT_WRAP = 600

# The shifts themselves are described by the search itself, not by a second
# copy here: ssc.pitch is pure python (the resampling lives in ssc.audio), so
# this costs nothing and the lines under the sliders cannot drift away from what
# the search will really try.
from ssc.config import DEFAULT_BATCH, FINE_DEPTH                          # noqa: E402
from ssc.format import exe_name, fmt_elapsed, fmt_size
from ssc.launcher import (converter_argv, launcher_argv,         # noqa: E402
                          launcher_dir, launcher_exe)
from ssc.update import (UPDATE_TEMP_ENV, clean_update_archives as update_clean_update_archives,  # noqa: E402
                         clean_update_folders as update_clean_update_folders,  # noqa: E402
                         clean_update_temp as update_clean_update_temp,  # noqa: E402
                         download_update, find_update, remove_update_temp,  # noqa: E402
                         spawn_updater)
from ssc.pitch import (count_pitches, describe_pitch_order,          # noqa: E402
                       describe_pitch_set)
from ssc.status import is_status, plain
from ssc.textlist import write_source_list
from ssc.version import version_line
from ssc import winui                                                  # noqa: E402

MONO = "Consolas" if os.name == "nt" else "DejaVu Sans Mono"


# The first word of the line the program prints when it wants an answer from
# the window that started it. Must match CONFIRM_MARKER in samplescanner.py.
CONFIRM_MARKER = "CONFIRM    :"

FFMPEG_HELP = (
    "The program needs ffmpeg AND ffprobe to read audio files, and neither "
    "was found.\n"
    "\n"
    "  1. Download both from https://ffmpeg.org/download.html\n"
    + ("     (on Windows the gyan.dev builds are the painless ones — they\n"
       f"      contain {exe_name('ffmpeg')} and {exe_name('ffprobe')} in one\n"
       "      bin folder)\n"
       if os.name == "nt" else
       "     (on macOS: brew install ffmpeg. On Linux: apt install ffmpeg,\n"
       "      or a static build from the same page)\n")
    + f"  2. Unpack the archive and put BOTH {exe_name('ffmpeg')} AND "
      f"{exe_name('ffprobe')}\n"
      "     NEXT TO THIS PROGRAM — in the same folder as the program file —\n"
      "     or add the bin folder of the archive to PATH.\n"
    "\n"
    "Nothing else has to be installed. When both are in place, press "
    "\"New search\" again.")

# ffmpeg decodes the audio, ffprobe reads what a file declares about itself.
# Without it the search still runs, but the fragments it cuts out can come out
# wrong — so it is worth one question before a long search starts.
FFPROBE_QUESTION = (
    "ffprobe was not found, only ffmpeg.\n"
    "\n"
    "Without ffprobe the found samples may be exported incorrectly.\n"
    "\n"
    f"Put {exe_name('ffprobe')} next to the program file (it comes with "
    "ffmpeg) and press\n"
    "\"New search\" again to search now.\n"
    "\n"
    "Start the search without ffprobe anyway?")

WRITE_HELP = (
    "The program cannot write into the folder it is in:\n\n"
    "{path}\n\n"
    "Its results and its index go there, so it cannot work from where it is "
    "now.\n\nMove the whole program folder somewhere you own — your Documents, "
    "for example — and start it again.")

HELP_TEXT = """\
Start a search by pressing "New search" on the main window, then

- pick "the query" — what to look for: file(s) and/or folder(s). Subfolders are
  read too, and anything that is not audio is skipped. You can also pick text
  file(s) with a list of files and folders (or glob patterns, or other text files),
  one per line — switch the file type in the dialog from "Audio" to "Text".
- pick "the sources" — where to look: the same way, files, folders, glob
  patterns or text file(s) with a list of them.
- keep either list with "Save collection" — a text file in the `collections`
  folder next to the program — and bring it back with "Load collection", which
  adds the file to the list.
- set the pitch range with the two handles on the scale, pick the step and pick
  the order. If you leave both handles at 0, the query is searched as it is.
  Otherwise every query is repitched by the values from <MIN> to <MAX>
  semitones, <STEP> apart. (An alternative way to specify pitch range is to type
  in --pitch <MIN>:<MAX>:<STEP> into "extra options" field, for example,
  --pitch -0.5:0.5:0.25)

A relative path in a text list counts from the folder that list is in, so a list
of a collection can be moved around together with it. Text files inside specified
folders are ignored however, if they are not selected among individual files.

Audio is recognised by extension — .wav, .mp3, .flac, .ogg/.oga, .opus, .m4a,
.aac, .wma, .aiff/.aif, .ape, .mp4, .wv — and decoded by ffmpeg.

The line at the bottom of the form is the command that will be run.

Everything typed in the "extra options" field goes into the command line as it
is, for anything that has no field of its own.

The search shows what it has found as it finds it: with one query at a time the
table of pitches searched is printed after every pitch. Ticking "I'm going AFK"
folds away two options that trade that for finishing sooner - a bigger batch of
queries per pass, and the pitches of the rest bundled together once the searches
are not coming back early anyway (these only affect the time the search takes,
not the results).

By default, if a confident match is found at one of the pitches, the next pitches
will be skipped, saving search time ("lazy" search). To turn off this behavior,
use non-lazy mode (may be useful if the library contains different tracks using
same sample, for example).

Depth value specifies how many candidates from 5 minutes of a file are selected
at coarse pass (checking through coarse index) to go to verification stage
(checking through actual audio). Increasing it should increase the chances of the
sample not being missed (but make verification stage slower), though default
value should be enough for most cases.

When you start a new search, the opened window streams the full report of the
search; it can be stopped and scrolled (it is automatically saved in results/
folder). The line VERDICT says how convincing the answer is: FOUND (confident) —
the fragment was found; FOUND (probable) — found, but something similar was
almost as good; WEAK MATCH / NOT FOUND — likely / probably not it (worth
listening to what it cut out though).

Confident and non-confident results for each query can be found as audio
files in `results/<query>__<sources>__<date and time>` folder and its
subfolders (the weak ones in `unsure`). The button "Open results folder" in
the search window shows this folder.

The program needs ffmpeg AND ffprobe to read audio files (they come together,
search up how to download them). If they are not found, this window says so
before anything has to be filled in — put ffmpeg AND ffprobe next to the
program or add their folder to PATH, then press "New search" again. If ffmpeg is
there but ffprobe is not, the window asks whether to search anyway: without
ffprobe the found samples may be exported incorrectly.

First search on a sources folder will take extra time to make an index from it
(aka fingerprints), which will occupy extra space on disk (less than the audio
files themselves, 4 kb per second) in `cache` folder next to the program. Next
searches in the same sources folder will be faster as long as the corresponding
directory on disk exists (otherwise it will be slow again). If you don't need
these folders inside `cache` folder anymore, remove them with "Clear the cache"
on the main window — or manually.

Source audio for searching is converted to 22050 hz with both channels mixed
to mono.

Order of pitches: by default ("finer" order) it circles around 0st, first with
1st step, then with twice smaller step, and so on, up to the chosen step.
The "symm" order just circles around 0 with the chosen step.

You can also run the exe file in command line instead of using the GUI:

  SampleScanner.exe -q "<queries>" -s "<sources>" --pitch=<MIN>:<MAX>:<STEP> -v

The folder this program is in must be writable: `cache` and `results` are
created in it, and `collections` and `temp` when the window needs them. If it
is not, the program says so before a search starts and asks to be moved
somewhere you own.

Nothing is uploaded anywhere: the search runs on this computer only.
"""


def program_dir() -> str:
    """
    The folder the program writes into: the folder of the launcher when the
    program was packed into one — a portable program unpacked anywhere keeps its
    cache and its results next to itself — and the folder of the script otherwise.
    """
    return launcher_dir() or HERE


# What the window itself ships with, as opposed to what it writes: the logo on
# the first screen is the only thing here, and it is kept out of the folder of
# the source images so that a build only carries the one file it uses.
GUI_ASSETS_DIR = "gui_assets"
LOGO_FILE = "logo.png"


def asset_path(name: str) -> str:
    """
    Where a file shipped with the window lives.

    Three layouts have to work: a source checkout (`HERE`), a PyInstaller
    one-folder build (the data lands beside the modules in `_MEIPASS`) and a
    Nuitka one (the data is put next to the exe, which is `program_dir()`).
    """
    roots = []
    bundled = getattr(sys, "_MEIPASS", None)
    if bundled:
        roots.append(bundled)
    roots.extend((HERE, program_dir()))
    for root in roots:
        path = os.path.join(root, GUI_ASSETS_DIR, name)
        if os.path.isfile(path):
            return path
    return os.path.join(HERE, GUI_ASSETS_DIR, name)


def is_writable(path: str) -> bool:
    try:
        return os.path.isdir(path) and os.access(path, os.W_OK)
    except OSError:
        return False


# Where a list of picked paths is written when it does not fit in one command
# line, and where the lists saved with "Save collection" live. Both are folders
# of the program, next to `cache` and `results`, and both are made when first
# needed - a search that never needs them leaves neither behind.
TEMP_DIR = "temp"
COLLECTIONS_DIR = "collections"

# How long the command line the window hands to the system may be. Windows stops
# at 32767 characters and refuses the whole command with "The filename or
# extension is too long" (WinError 206); 24000 leaves room for the path of the
# program itself, the options that are not paths, and a pair of quotes around
# every path.
ARGV_LIMIT = 24000


def temp_dir() -> str:
    """Where the lists of an over-long command line are written."""
    return os.path.join(program_dir(), TEMP_DIR)


def collections_dir() -> str:
    """Where "Save collection" puts the lists, and "Load collection" looks."""
    return os.path.join(program_dir(), COLLECTIONS_DIR)


def find_ffmpeg():
    """
    The same places samplescanner.py looks for ffmpeg, without importing it (that
    would load numpy and scipy into the window). Returns the path, or None.

    The names looked for beside the program are the ones this system gives them
    — ffmpeg.exe on Windows, plain ffmpeg on macOS and Linux — so a build
    unpacked next to the program is found on all three. Looking only for the
    .exe would have the window claim that ffmpeg is missing while it stands
    right beside it, and there is no worse first impression than that.
    """
    found = shutil.which("ffmpeg")
    if found:
        return found
    name = exe_name("ffmpeg")
    for root in (program_dir(), HERE):
        for cand in (os.path.join(root, "ffmpeg", "bin", name),
                     os.path.join(root, name)):
            if os.path.isfile(cand):
                return cand
    return None


def find_ffprobe():
    """
    ffprobe next to the ffmpeg that was found, in the same places. Both come
    from the same archive and sit side by side, so looking beside ffmpeg is
    enough — and it is the same rule the program itself uses (ffprobe_bin).
    Returns the path, or None.
    """
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        beside = os.path.join(os.path.dirname(ffmpeg), exe_name("ffprobe"))
        if os.path.isfile(beside):
            return beside
    return shutil.which("ffprobe")


def fmt_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} GB"


def open_in_explorer(path: str) -> None:
    """Shows a folder in the file manager of the system."""
    if not os.path.exists(path):
        messagebox.showinfo("Not there",
                            f"{path}\n\nThis folder does not exist.")
        return
    try:
        if os.name == "nt":
            os.startfile(path)                          # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError as exc:
        messagebox.showwarning("Cannot open", f"{path}\n\n{exc}")


def child_argv() -> list:
    """
    The command that runs the program in a separate process, the way the window
    has always run it: a search is minutes of solid work, and in its own
    process the window keeps answering, and the "Stop" button really stops it.
    Packed into one launcher the launcher itself is both the window and the
    program, and its arguments decide which of the two this run is.
    """
    return launcher_argv()


def converter_child_argv() -> list:
    """The command that converts the old indexes — a program of its own, run the
    same separate way a search is, so that the window keeps answering while it
    copies and its Stop button really stops it."""
    return converter_argv()


OLD_INDEX_VERSION = 1


def old_cache_folders(work_dir: str) -> list:
    """
    The cache folders in `work_dir` that are in an index version this build no
    longer reads, and the user could convert.

    Read here rather than imported, on purpose: this runs in the window, before
    anything has been picked, and it must stay cheap. Asking ssc.cache would pull
    numpy into the window for the sake of a number in one small file, so the two
    things that are actually needed — where the cache is and what its manifests
    say — are read straight from the disk instead.

    The old folders are not removed by converting them (that is the user's
    command to give), so this keeps answering yes for as long as they are there.
    That is the honest answer to ask: the folders really are still unreadable,
    and only the user can decide whether to keep them or convert them again.
    """
    base = os.path.join(work_dir, "cache")
    out = []
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return out
    for name in names:
        mpath = os.path.join(base, name, "manifest.json")
        if not os.path.isfile(mpath):
            continue
        try:
            with open(mpath, "r", encoding="utf-8") as fh:
                if json.load(fh).get("version") == OLD_INDEX_VERSION:
                    out.append(os.path.join(base, name))
        except (OSError, ValueError):
            continue
    return out


def show_argv(argv: list) -> str:
    """
    The command as a person would type it, for the line at the top of the run
    window and the preview under the form.

    Quoting is the quoting of the machine the window runs on: list2cmdline for
    Windows, shlex.join everywhere else. The line is there to be read — and
    copied out and used as it is, which the module docstring promises — and a
    command written for one shell and pasted into the other is a command that
    does not do what it says.
    """
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    import shlex
    return shlex.join(argv)


def without_picks(argv: list) -> list:
    """
    The command with `-q` and `-s` taken out, and everything after them: the
    switches themselves and the paths that follow, since a preview showing
    `-q` with nothing after it is worse than one that never mentioned it.

    Both take any number of items, so there is no counting: the values of one
    run until a token that begins with a dash, which is where the next option
    starts.
    """
    out: list = []
    skipping = False
    for arg in argv:
        if skipping:
            if not arg.startswith("-"):
                continue
            skipping = False
        if arg in ("-q", "--query", "-s", "--search"):
            skipping = True
            continue
        out.append(arg)
    return out


def preview_argv(argv: list, width: int = 76) -> str:
    """
    The command as a person would type it, for the preview under the form:
    wrapped over as many lines as it needs, and without the picked items.

    The picks are left out on purpose. Someone who selects forty files gets a
    line of paths forty names long, and every option after it is pushed off the
    right edge of the window — which is exactly the part the preview exists to
    show. What is left is short, and what is left is what the form decides.

    Only the preview is treated this way: the line at the top of the run window
    is the command as it is run, whole and copyable.
    """
    lines: list = []
    current = ""
    for arg in without_picks(argv):
        if not current:
            current = arg
        elif len(current) + 1 + len(arg) <= width:
            current += " " + arg
        else:
            lines.append(current)
            current = arg
    if current:
        lines.append(current)
    return "\n".join(lines)


def elide_path(path: str, limit: int = 56) -> str:
    """A long path shown on one line: the beginning and the end, which is where
    the drive and the program folder are, and no more than `limit` characters."""
    if len(path) <= limit:
        return path
    keep = limit - 3
    return path[:keep // 2] + "..." + path[-(keep - keep // 2):]


# The columns of the cache listing, and how wide each of them is.
#
# The widths are fixed, and a name that does not fit in its column is shortened
# to fit: a name of any length has to leave the numbers where they can be
# compared with each other, and a name that pushes the size column to the right
# makes two rows impossible to read together. The name gets the most room,
# because it is the only column nobody can read off the numbers.
CACHE_NAME_W = 44
CACHE_SIZE_W = 10
CACHE_FILES_W = 7
CACHE_WHEN_W = 16


def cache_header() -> str:
    """The line above the listing that says what each column is."""
    return (f"{'folder':<{CACHE_NAME_W}} {'size':>{CACHE_SIZE_W}} "
            f"{'files':>{CACHE_FILES_W}} {'last used':>{CACHE_WHEN_W}}")


def cache_row(name: str, size: int, count: int, when: str) -> str:
    """One line of the listing, in the same columns as the header."""
    return (f"{elide_path(name, CACHE_NAME_W):<{CACHE_NAME_W}} "
            f"{fmt_size(size):>{CACHE_SIZE_W}} "
            f"{count:>{CACHE_FILES_W}} "
            f"{when:>{CACHE_WHEN_W}}")



# --------------------------------------------------------------------------- #
# The run window: the output of the search as it arrives
# --------------------------------------------------------------------------- #


class RunWindow(tk.Toplevel):
    """
    Shows stdout of the search while it runs. The lines are read in a thread and
    handed over through a queue — tkinter may only be touched from the thread it
    was started in.

    The same window runs the index conversion, so it is told what the run is
    rather than assuming: the title, the wording of the questions, and which of
    the buttons have anything to offer all depend on that. `on_done` is called
    once the run has finished, with its exit code, so the caller can ask the
    question that belongs to the result.
    """
    def __init__(self, master, argv, cwd, title=None, what="the search",
                 has_results=True, on_done=None):
        super().__init__(master)
        self.title(title or f"Search running — {version_line()}")
        self.geometry("1000x640")
        self.minsize(640, 400)
        self.proc = None
        self.queue: queue.Queue = queue.Queue()
        self.results_dir = None
        self.finished = False
        self.silent = 0
        self.what = what
        self.on_done = on_done

        top = ttk.Frame(self, padding=(8, 6))
        top.pack(fill=tk.X)
        ttk.Label(top, text="Command:").pack(side=tk.LEFT)
        cmd = ttk.Entry(top)
        cmd.insert(0, show_argv(argv))
        cmd.configure(state="readonly")
        cmd.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        bar = ttk.Frame(self, padding=(8, 4))
        bar.pack(fill=tk.X)
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop)
        self.stop_btn.pack(side=tk.LEFT)
        self.open_btn = None
        if has_results:
            self.open_btn = ttk.Button(
                bar, text="Open results folder",
                command=lambda: open_in_explorer(self.results_dir or ""),
                state="disabled")
            self.open_btn.pack(side=tk.LEFT, padx=6)
        ttk.Button(bar, text="Save output…",
                   command=self.save).pack(side=tk.LEFT)
        self.follow = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Follow the output",
                        variable=self.follow).pack(side=tk.LEFT, padx=12)
        ttk.Button(bar, text="Close", command=self.on_close).pack(side=tk.RIGHT)

        wrap = ttk.Frame(self, padding=(8, 0, 8, 8))
        wrap.pack(fill=tk.BOTH, expand=True)
        self.text = tk.Text(wrap, wrap="none", font=(MONO, 9),
                            state="disabled", bg="#101418", fg="#dfe6ec",
                            insertbackground="#dfe6ec")
        vs = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=self.text.yview)
        hs = ttk.Scrollbar(wrap, orient=tk.HORIZONTAL, command=self.text.xview)
        self.text.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        wrap.rowconfigure(0, weight=1)
        wrap.columnconfigure(0, weight=1)
        self.text.tag_configure("good", foreground="#7ee08a")
        self.text.tag_configure("ok", foreground="#d7e37a")
        self.text.tag_configure("weak", foreground="#ffb454")
        self.text.tag_configure("bad", foreground="#ff7b72")
        self.text.tag_configure("head", foreground="#79c0ff")

        self.status = tk.StringVar(value="starting…")
        ttk.Label(self, textvariable=self.status, relief=tk.SUNKEN,
                  anchor=tk.W, padding=(6, 3)).pack(fill=tk.X, side=tk.BOTTOM)

        # What the status line shows while the search runs: how long it has been
        # going, and what it is doing now. The second part is NOT guessed here
        # from the text of the report — the program says it, by sending a status
        # line (ssc.status.flash), and all this window does is show whatever
        # arrived last. A line that only ever says "starting…" tells a person
        # nothing for the minutes a big collection takes, which is exactly when
        # they want to know it is alive.
        self._flash = ""
        self._lines = 0
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._start(argv, cwd)
        self.after(60, self._poll)
        self.after(1000, self._tick)

    def _tick(self):
        if self.finished:
            return
        secs = fmt_elapsed(time.perf_counter() - self.t0)
        what = self._flash
        self.status.set(f"running · {secs} · {self._lines} lines"
                        + (f" · {what}" if what else ""))
        self.after(1000, self._tick)

    # ---------- the process ----------

    def _start(self, argv, cwd):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" \
            else 0
        try:
            self.proc = subprocess.Popen(
                argv, cwd=cwd, env=env,
                stdin=subprocess.PIPE,      # the only way back in: see _confirm
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=flags)
        except OSError as exc:
            self._put(f"Error: cannot start the search: {exc}", "bad")
            self._done(1)
            return
        self.t0 = time.perf_counter()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        proc = self.proc
        try:
            for line in proc.stdout:
                self.queue.put(line.rstrip("\n"))
        except (ValueError, OSError):
            pass
        finally:
            try:
                proc.wait()
            except OSError:
                pass
            self.queue.put(None)              # end of the stream

    def _poll(self):
        while True:
            try:
                line = self.queue.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self._done()
                return
            if is_status(line):
                # what the program is doing NOW: it goes to the status line and
                # not into the report, where it would only be something to
                # scroll past once the moment it describes is over
                self._flash = plain(line)
                continue
            self._put(line, self._tag_for(line))
            self._lines += 1
            if line.startswith(CONFIRM_MARKER):
                self._answer_confirmation(line)
            if self.open_btn is not None and line.startswith("RESULTS   :"):
                # the line says "not written" when nothing is to be cut —
                # only a folder that is really there may be opened
                path = line.split(":", 1)[1].strip()
                if os.path.isdir(path):
                    self.results_dir = path
                    self.open_btn.configure(state="normal")
        # the process is gone; if the stream has said nothing for half a second
        # more it never will, so the run is over either way
        if self.proc is not None and self.proc.poll() is not None:
            self.silent += 1
            if self.silent > 5:
                self._done()
                return
        else:
            self.silent = 0
        self.after(120, self._poll)

    def _answer_confirmation(self, line: str):
        """
        The program stopped and asked something — so far only how large the
        index of the collection may be. The question goes into a dialog here,
        and the answer goes back the one way there is to the program: a line on
        its stdin.
        """
        question = line.split(":", 1)[1].strip()
        question = question.split(" [y/N]")[0].strip()
        yes = messagebox.askyesno("A large index", question + "\n\n"
                                  "Building it will take a while and the disk "
                                  "space. Build it anyway?",
                                  parent=self)
        self._write_answer("y" if yes else "n")

    def _write_answer(self, answer: str):
        try:
            if self.proc and self.proc.stdin:
                self.proc.stdin.write(answer + "\n")
                self.proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def _tag_for(self, line: str) -> str:
        if line.lstrip().startswith("VERDICT"):
            if "confident" in line:
                return "good"
            if "probable" in line:
                return "ok"
            return "weak"
        if "WEAK MATCH" in line or line.lstrip().startswith("NOT FOUND"):
            return "weak"
        if line.startswith("Error:") or " ERROR " in line:
            return "bad"
        # The name of the query in the REPORT is coloured; the one printed
        # while the search is still running is not — that one is a step of a
        # longer process, and colouring it the same would mark it as an answer.
        if line.startswith(("QUERY  :", "SOURCE  :", "INDEX", "Pitch", "=====",
                            "Summary", "TOTAL")):
            return "head"
        return ""

    def _put(self, line: str, tag: str = ""):
        self.text.configure(state="normal")
        self.text.insert(tk.END, line + "\n", tag or ())
        self.text.configure(state="disabled")
        if self.follow.get():
            self.text.see(tk.END)

    def _done(self, code=None):
        if self.finished:
            return
        self.finished = True
        if code is None and self.proc is not None:
            code = self.proc.poll()
        self.stop_btn.configure(state="disabled")
        secs = time.perf_counter() - getattr(self, "t0", time.perf_counter())
        self._put("")
        # the same form the program itself writes a time in, so that a number
        # here and a number in the log beside it are written one way: "50s",
        # "4m2s", "1h55m20s", "0.01s"
        self.status.set(f"finished in {fmt_elapsed(secs)}"
                        + (f", exit code {code}" if code else ""))
        if self.results_dir:
            self._put(f"\nThe fragments are in {self.results_dir}",
                      "head")
        # what happens now depends on WHAT ran: a finished search needs nothing,
        # a finished conversion has a question of its own to ask. Left to the
        # caller, which is the only one that knows the answer.
        if self.on_done is not None:
            self.on_done(code or 0)

    # ---------- buttons ----------

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self._put(f"\n{self.what} stopped by the user", "bad")
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def save(self):
        path = filedialog.asksaveasfilename(
            parent=self, title="Save the output", defaultextension=".txt",
            initialfile="samplescanner_log.txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.text.get("1.0", tk.END))
        except OSError as exc:
            messagebox.showwarning("Cannot save", str(exc))

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno(
                    f"{self.what.capitalize()} is still running",
                    f"Stop the {self.what} and close?"):
                return
            self.stop()
        self.destroy()


# --------------------------------------------------------------------------- #
# The search window: what to look for, where, and at which pitches
# --------------------------------------------------------------------------- #


class Tip:
    """
    The explanation of a control, shown while the pointer rests on it.

    A window of its own, not text under the control: what these options have to
    say is several lines long, and printed in the form it would take more room
    than the control it belongs to. The pointer is over a small "?" next to it,
    which is why the text is not in the form at all.

    Several tips may be attached to the same control: they share one window and
    only one of them is ever shown.
    """
    _live: Optional["Tip"] = None

    def __init__(self, widgets: list, text: str) -> None:
        self.text = text
        self.win: Optional[tk.Toplevel] = None
        for w in widgets:
            w.bind("<Enter>", self._enter, add="+")
            w.bind("<Leave>", self._leave, add="+")
            w.bind("<ButtonPress>", self._leave, add="+")

    def attach(self, *widgets) -> "Tip":
        for w in widgets:
            w.bind("<Enter>", self._enter, add="+")
            w.bind("<Leave>", self._leave, add="+")
            w.bind("<ButtonPress>", self._leave, add="+")
        return self

    def _enter(self, event) -> None:
        # the pointer crossing from the control onto its own "?" must not close
        # the window it just opened
        if self.win is not None and self.win.winfo_exists():
            return
        Tip._live = self
        x = event.widget.winfo_rootx() + 16
        y = event.widget.winfo_rooty() + event.widget.winfo_height() + 6
        self.win = tk.Toplevel()
        self.win.wm_overrideredirect(True)
        try:
            self.win.attributes("-topmost", True)
        except tk.TclError:
            pass
        ttk.Label(self.win, text=self.text, justify=tk.LEFT, padding=8,
                  wraplength=430, background="#fffbe8", foreground="#222",
                  relief="solid", borderwidth=1).pack()
        self.win.update_idletasks()
        w, h = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        screen_w, screen_h = self.win.winfo_screenwidth(), \
            self.win.winfo_screenheight()
        x = min(x, max(8, screen_w - w - 12))
        # below the control when there is room, above it when there is not
        if y + h > screen_h - 12:
            y = max(8, event.widget.winfo_rooty() - h - 6)
        self.win.geometry(f"+{x}+{y}")

    def _leave(self, _event) -> None:
        if Tip._live is not self:
            return
        if self.win is not None:
            self.win.destroy()
            self.win = None
        Tip._live = None


def tip_mark(parent) -> ttk.Label:
    """
    The small "?" an explanation hangs on. It is created, not placed: a frame
    inside another one is packed and a bare child is gridded, and the caller
    knows which of the two it is dealing with.
    """
    return ttk.Label(parent, text=" ?", foreground="#06c", cursor="hand2",
                     font=(None, 9, "bold"))


class ScrollFrame(ttk.Frame):
    """
    A frame whose content scrolls when the window is made smaller than it.

    The content is put on a canvas, so the window may shrink below the natural
    height of everything inside it instead of cutting the bottom off — the
    buttons that start the search then stay reachable at any size.
    """
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.bar = ttk.Scrollbar(self, orient=tk.VERTICAL,
                                 command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self._on_scroll_set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.bar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner = ttk.Frame(self.canvas)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner,
                                                  anchor="nw")
        self.inner.bind("<Configure>", self._on_inner)
        self.canvas.bind("<Configure>", self._on_canvas)
        self._bind_wheel()

    def _on_inner(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self._sync_bar()

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self.window_id, width=event.width)
        self._sync_bar()

    def _on_scroll_set(self, first, last):
        self.bar.set(first, last)
        self._sync_bar()

    def _sync_bar(self):
        """
        The bar is shown while the content is TALLER THAN THE WINDOW, and that
        is the only thing it looks at.

        It used to ask the scroll position instead — "is the bottom of the
        content on screen?" — which is wrong: Tk reports `last` as exactly 1.0
        whenever the view is scrolled to the end, however much content there
        still is below the top edge. So the bar disappeared the moment the
        wheel reached the bottom, and with the width freed by the hidden bar the
        content could fit after all, and then nothing brought it back.
        """
        region = self.canvas.cget("scrollregion").split()
        try:
            top, bottom = float(region[1]), float(region[3])
        except (IndexError, ValueError):
            return
        needed = bottom - top > self.canvas.winfo_height() + 1
        if needed and not self.bar.winfo_ismapped():
            self.bar.grid()
        elif not needed and self.bar.winfo_ismapped():
            self.bar.grid_remove()

    def _bind_wheel(self, widget=None):
        """The wheel over any part of the content scrolls the content."""
        (widget or self).bind("<MouseWheel>", self._wheel)
        for child in (widget or self).winfo_children():
            self._bind_wheel(child)

    def _wheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        while widget is not None and widget is not self:
            widget = getattr(widget, "master", None)
        if widget is self:
            self.canvas.yview_scroll(-1 * (event.delta // 120), "units")


# Where the dialog of each list was left last, one entry per list. Each of the
# two asks a different question, and the shell's own memory of the last folder
# is one folder for the whole process: without this, adding sources would open
# where the queries were picked from a moment ago.
PICK_DIR: dict = {}


class PathPicker(ttk.Frame):
    """
    A list of picked files/folders with the buttons that change it.

    `role` says which of the two lists this is: the file dialog of each list
    opens where that list's dialog was left last, not where the other one was.
    The last two buttons keep the list in `collections` and bring it back; a
    saved list is a text file, and the program reads one as readily as a path.
    """

    def __init__(self, master, title, hint="", on_change=None, role="query"):
        super().__init__(master, padding=(0, 4, 0, 0))
        self.paths: list = []
        self.role = role
        # what to call after the list changed: the window below shows the whole
        # command line, and a preview that still reads "-q -s -v" while a file
        # sits in the list says nothing about what is about to be searched
        self.on_change = on_change
        head = ttk.Frame(self)
        head.pack(fill=tk.X)
        ttk.Label(head, text=title).pack(side=tk.LEFT)
        if hint:
            # What may be picked is a whole paragraph, and a paragraph does not
            # go next to the title: side by side it pushes the edge of the
            # window out to wherever the text ends. Under the title it wraps,
            # and the window stays the size it has always been.
            self.hint = ttk.Label(self, text=hint, foreground="#666",
                                  anchor=tk.W, justify=tk.LEFT,
                                  wraplength=HINT_WRAP)
            self.hint.pack(fill=tk.X, pady=(1, 0))
            self.bind("<Configure>", self._rewrap)
        box = ttk.Frame(self)
        box.pack(fill=tk.BOTH, expand=True, pady=(3, 3))
        self.listbox = tk.Listbox(box, height=3, selectmode=tk.EXTENDED,
                                  font=(MONO, 9), activestyle="none")
        sb = ttk.Scrollbar(box, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        btns = ttk.Frame(self)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Add files…",
                   command=self.add_files).pack(side=tk.LEFT)
        ttk.Button(btns, text="Add folders…",
                   command=self.add_folders).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Remove",
                   command=self.remove).pack(side=tk.LEFT)
        ttk.Button(btns, text="Clear", command=self.clear).pack(side=tk.LEFT,
                                                                 padx=4)
        ttk.Button(btns, text="Save collection…",
                   command=self.save_collection).pack(side=tk.LEFT,
                                                      padx=(12, 0))
        ttk.Button(btns, text="Load collection…",
                   command=self.load_collection).pack(side=tk.LEFT, padx=4)

    def _add(self, items):
        changed = False
        for item in items:
            if item not in self.paths:
                self.paths.append(item)
                self.listbox.insert(tk.END, item)
                changed = True
        if changed and self.on_change:
            self.on_change()

    def _rewrap(self, _event=None):
        """
        Narrows the hint when the picker has become narrower than the line in
        it, so the last words are never cut off on a small screen.

        It only ever narrows. Letting it widen as well would be a loop: the
        width of the window follows the width of its widest part, so a hint that
        asks for more room than it has gets the room and then asks for more.
        """
        width = self.winfo_width()
        if width > 80 and self.hint.cget("wraplength") > width + 8:
            self.hint.configure(wraplength=width)

    def _start_dir(self) -> str:
        """Where this list's dialog opens: where it was left last."""
        remembered = PICK_DIR.get(self.role)
        if remembered and os.path.isdir(remembered):
            return remembered
        for path in reversed(self.paths):
            folder = path if os.path.isdir(path) else os.path.dirname(path)
            if folder and os.path.isdir(folder):
                return folder
        return program_dir()

    def _remember(self, chosen) -> None:
        """
        The folder the dialog was left in, for the next time this list asks.

        For a folder that is its parent, not the folder itself: the next folder
        is usually its neighbour, and starting inside the one just added would
        mean climbing out every time.
        """
        folder = os.path.dirname(chosen[0])
        if folder and os.path.isdir(folder):
            PICK_DIR[self.role] = folder

    def add_files(self):
        types = [("Audio", " ".join(f"*{e}" for e in AUDIO_EXTENSIONS)),
                 ("Text", " ".join(f"*{e}" for e in [".txt"])),
                 ("All files", "*.*")]
        chosen = filedialog.askopenfilenames(
            parent=self.winfo_toplevel(),
            initialdir=self._start_dir(),
            # the title of the dialog is the last place a person looks before
            # giving up on the "Text" filter, and it is the one that is read
            title="Pick audio files — or a .txt file with a list of them",
            filetypes=types)
        if chosen:
            chosen = list(chosen)
            self._remember(chosen)
            self._add(chosen)

    def add_folders(self):
        # Several folders in one dialog where the system can offer it (see
        # ssc.winui); elsewhere the one-folder dialog, opened again for the next
        # one, and the list takes them all the same.
        chosen = winui.pick_folders(self.winfo_toplevel(), self._start_dir())
        if chosen is None:
            picked = filedialog.askdirectory(
                parent=self.winfo_toplevel(), title="Pick a folder",
                initialdir=self._start_dir(), mustexist=True)
            chosen = [picked] if picked else []
        if chosen:
            self._remember(chosen)
            self._add(chosen)

    def add_dropped(self, paths) -> None:
        """Paths dropped from the file manager are added like picked ones."""
        self._remember(paths)
        self._add(list(paths))

    def save_collection(self):
        """
        Writes this list into `collections`, one path per line.

        Every way of adding a path to the list produces an absolute one, so the
        list works from wherever it is loaded later. The format is the one the
        program reads (ssc.textlist): a '#' inside a path is quoted away, and a
        collection can be opened and edited in a text editor like any other
        list of paths.
        """
        if not self.paths:
            messagebox.showinfo("Nothing to save",
                                "This list is empty.", parent=self)
            return
        folder = collections_dir()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            messagebox.showerror(
                "Cannot make the collections folder",
                f"{folder}\n\n{exc}", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self.winfo_toplevel(), initialdir=folder,
            initialfile="my collection.txt", defaultextension=".txt",
            filetypes=[("Text list", "*.txt"), ("All files", "*.*")],
            title="Save this list as a collection")
        if not path:
            return
        try:
            write_source_list(path, self.paths)
        except OSError as exc:
            messagebox.showerror("Cannot save the collection",
                                 f"{path}\n\n{exc}", parent=self)

    def load_collection(self):
        """
        Adds text lists from `collections` to this list.

        The files are added as they are, exactly like "Add files" adds one: what
        is inside is read by the program, which takes a text list wherever it
        takes a path — a collection that names another list included.
        """
        folder = collections_dir()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            messagebox.showerror(
                "Cannot make the collections folder",
                f"{folder}\n\n{exc}", parent=self)
            return
        chosen = filedialog.askopenfilenames(
            parent=self.winfo_toplevel(), initialdir=folder,
            title="Load a collection",
            filetypes=[("Text list", "*.txt"), ("All files", "*.*")])
        if chosen:
            self._add(list(chosen))

    def remove(self):
        picked = list(reversed(self.listbox.curselection()))
        for i in picked:
            del self.paths[i]
            self.listbox.delete(i)
        if picked and self.on_change:
            self.on_change()

    def clear(self):
        if not self.paths:
            return
        self.paths.clear()
        self.listbox.delete(0, tk.END)
        if self.on_change:
            self.on_change()

    def __bool__(self):
        return bool(self.paths)


class SearchDialog(tk.Toplevel):
    """
    Collects the arguments of one search and then starts it.

    The content is inside a ScrollFrame and the buttons live outside it, so a
    short screen or a small window costs a scrollbar and never a button that
    cannot be reached.
    """

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.title("New search")
        self.transient(master)

        scroll = ScrollFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 0))
        self.scroll = scroll
        body = scroll.inner

        # What may be picked is one paragraph under each title: the Ctrl/Shift
        # answer, and the drop, which only a system that has it offers (see
        # ssc.winui) - saying it where there is no drop would be a promise the
        # window does not keep.
        hint = ("files or folders (or text file with list of files/folders/glob "
                "patterns, one per line); Ctrl and Shift pick several")
        if winui.DROPS_AVAILABLE:
            hint += "; anything dropped here from the file manager is added too"
        self.q_pick = PathPicker(
            body, "1.  What to look for  (the query)", hint,
            on_change=self._refresh_cmdline, role="query")
        self.q_pick.pack(fill=tk.X)
        self.s_pick = PathPicker(
            body, "2.  Where to look  (the sources)", hint,
            on_change=self._refresh_cmdline, role="search")
        self.s_pick.pack(fill=tk.X)

        pitch = ttk.LabelFrame(body, text="3.  Pitch range, in semitones "
                               "(0 = as it is)", padding=6)
        pitch.pack(fill=tk.X, pady=(8, 0))
        # two handles, one scale: the same range and the same ticks under both
        self.sliders: list = []
        self.low = self._slider(pitch, "from", 1)
        self.high = self._slider(pitch, "to", 2)
        ticks = ttk.Frame(pitch)
        ticks.grid(row=3, column=0, columnspan=3, sticky="ew")
        for i in range(13):
            ticks.columnconfigure(i, weight=1)
            ttk.Label(ticks, text=f"{4 * i + PITCH_MIN:+d}",
                      foreground="#666").grid(row=0, column=i)
        row = ttk.Frame(pitch)
        row.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ttk.Label(row, text="step:").pack(side=tk.LEFT)
        self.step_var = tk.StringVar(value="1")
        self.step = ttk.Combobox(row, textvariable=self.step_var,
                                 values=list(PITCH_STEPS), width=7,
                                 state="readonly")
        self.step.pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(row, text="order:").pack(side=tk.LEFT)
        self.order_var = tk.StringVar(value="finer")
        self.order = ttk.Combobox(row, textvariable=self.order_var,
                                  values=list(PITCH_ORDERS), width=7,
                                  state="readonly")
        self.order.pack(side=tk.LEFT, padx=(4, 12))
        # the shifts themselves: the set first, then the pattern they are tried in —
        # the pattern belongs to the step alone, so it never moves with the ends
        self.pitch_label = ttk.Label(pitch, text="", foreground="#0a5",
                                     anchor=tk.W)
        self.pitch_label.grid(row=5, column=0, columnspan=3, sticky="w",
                              pady=(4, 0))
        self.order_label = ttk.Label(pitch, foreground="#0a5", anchor=tk.W)
        self.order_label.grid(row=6, column=0, columnspan=3, sticky="w",
                               pady=(2, 0))
        # the callbacks of the widgets, not variable traces: several traces on
        # variables of one window can end up sharing one name inside tkinter and
        # overwrite each other, which silently kills all but the last one
        self.step.bind("<<ComboboxSelected>>",
                       lambda e: self._update_pitch())
        self.order.bind("<<ComboboxSelected>>",
                        lambda e: self._update_pitch())

        opts = ttk.LabelFrame(body, text="Options", padding=6)
        opts.pack(fill=tk.X, pady=(8, 0))
        self.nonlazy = tk.BooleanVar()
        self.noexport = tk.BooleanVar()
        self.batch = tk.IntVar(value=DEFAULT_BATCH)
        self.afk = tk.BooleanVar()
        # the second walking order, under whichever name it is being offered
        self.bundled = tk.BooleanVar()
        # a string, not a number: the arrows offer whole candidates, but a
        # fractional depth is a value the search itself accepts and a person
        # may have a reason to type
        self.depth = tk.StringVar(value=f"{FINE_DEPTH:g}")

        # The first row is the one option that is not about walking away: how
        # many candidates each file may offer. It uses the same kind of spinbox
        # as the batch size, so the arrows behave the same way.
        depth_row = ttk.Frame(opts)
        depth_row.grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(depth_row, text="Depth:").pack(side=tk.LEFT)
        self.depth_spin = ttk.Spinbox(
            depth_row, from_=1, to=999, width=5, textvariable=self.depth,
            command=self._refresh_cmdline)
        self.depth_spin.pack(side=tk.LEFT, padx=(4, 0))
        self.depth_spin.bind("<KeyRelease>",
                             lambda e: self._refresh_cmdline())
        mark = tip_mark(depth_row)
        mark.pack(side=tk.LEFT, padx=(2, 0))
        Tip([depth_row, self.depth_spin, mark],
            "How many candidates to save per ~5 minutes of one file.")

        # How the collection is walked is three decisions, and what each of them
        # costs is more than fits here: they hang off the small "?" and come on
        # hover - the control itself answers to the pointer as well.
        #
        # Two of them only exist for someone who is leaving the machine alone,
        # so they stay folded away until the checkbox above them is ticked. A
        # search started without them says what it found as it finds it, which
        # is what a person sitting in front of the screen wants; the ones for
        # walking away trade that for finishing sooner.
        afk_row = ttk.Frame(opts)
        afk_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.afk_check = ttk.Checkbutton(
            afk_row, variable=self.afk, command=self._toggle_afk,
            text="I'm going AFK and want the search to finish faster but "
                 "update the intermediate results less frequently")
        self.afk_check.pack(side=tk.LEFT)

        self.batch_row = ttk.Frame(opts)
        self.batch_row.grid(row=2, column=0, columnspan=2, sticky="w",
                            pady=(6, 0))
        ttk.Label(self.batch_row, text="Number of queries in batch:").pack(
            side=tk.LEFT)
        self.batch_spin = ttk.Spinbox(
            self.batch_row, from_=1, to=99, width=5, textvariable=self.batch,
            command=self._refresh_cmdline)
        self.batch_spin.pack(side=tk.LEFT, padx=(4, 0))
        mark = tip_mark(self.batch_row)
        mark.pack(side=tk.LEFT, padx=(2, 0))
        Tip([self.batch_row, self.batch_spin, mark],
            "Process queries in batches. Runs faster in total, but intermediate "
            "results report will be updated less frequently (you'll see results "
            "for individual queries only after the whole batch is processed). To "
            "monitor all results (both weak and confident) for each pitch in "
            "real time, set to 1, and uncheck Enable dynamic pitch batches "
            "option")

        # The one box that stands for "the order that bundles the walks", named
        # for whichever of the two orders it is offering at the moment. With lazy
        # stopping on there are three orders and this is `dynamic`: bundling only
        # once the rounds stop paying. With --nonlazy the cap it would wait for
        # never has anything to notice, so `dynamic` is the `all` order already,
        # and what is worth asking about becomes simply whether to bundle at
        # all. Same box, same state, different word - and the two explanations
        # are the same text today, kept in one place so that the day they are
        # not, only this constant has to change.
        self.dyn_row = ttk.Frame(opts)
        self.dyn_row.grid(row=3, column=0, columnspan=2, sticky="w",
                          pady=(6, 0))
        self.dyn_check = ttk.Checkbutton(
            self.dyn_row, variable=self.bundled,
            text=BUNDLE_LABEL[False], command=self._refresh_cmdline)
        self.dyn_check.pack(side=tk.LEFT)
        mark = tip_mark(self.dyn_row)
        mark.pack(side=tk.LEFT, padx=(2, 0))
        self.dyn_tip = Tip([self.dyn_row, self.dyn_check, mark],
                           BUNDLE_TIP[False])

        lazy_row = ttk.Frame(opts)
        lazy_row.grid(row=4, column=0, sticky="w", pady=(6, 0))
        self.lazymode = ttk.Checkbutton(
            lazy_row, command=self._toggle_afk,
            text="Non-lazy mode: try every pitch shift, even after a "
                 "confident one", variable=self.nonlazy)
        self.lazymode.pack(side=tk.LEFT)
        mark = tip_mark(lazy_row)
        mark.pack(side=tk.LEFT, padx=(2, 0))
        Tip([self.lazymode, lazy_row, mark],
            "Useful if the library may contain different songs using the sample in question")
        noexport_row = ttk.Frame(opts)
        noexport_row.grid(row=4, column=1, sticky="w", pady=(6, 0))
        self.noexport_check = ttk.Checkbutton(
            noexport_row, command=self._refresh_cmdline,
            text="do not cut the fragments to files", variable=self.noexport)
        self.noexport_check.pack(side=tk.LEFT)
        opts.columnconfigure(1, weight=1)

        ttk.Label(opts, text="extra options:").grid(row=5, column=0, sticky="w",
                                                    pady=(6, 0))
        self.extra = ttk.Entry(opts, font=(MONO, 9))
        self.extra.grid(row=5, column=1, sticky="ew", pady=(6, 0), padx=(6, 0))

        bottom = ttk.Frame(self, padding=(8, 8, 8, 8))
        bottom.pack(fill=tk.X, side=tk.BOTTOM)
        self.bottom = bottom
        self.cmdline = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.cmdline, font=(MONO, 8),
                  foreground="#666", anchor=tk.W).pack(fill=tk.X, pady=(0, 6))
        btns = ttk.Frame(bottom)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Start the search",
                   command=self.start).pack(side=tk.RIGHT)
        ttk.Button(btns, text="Cancel",
                   command=self.destroy).pack(side=tk.RIGHT, padx=6)

        self._toggle_afk()
        self._update_pitch()
        self.bind("<Return>", lambda e: self.start())
        self._fit_to_screen()
        # The hook is a window procedure the system calls straight into Python,
        # so the object that holds it has to live as long as the window does.
        self.drop = winui.enable_file_drop(self, self._drop_target)

    def _drop_target(self, x: int, y: int):
        """
        Which of the two lists a drop landed on.

        The whole picker is the target - its title, its hint, its list and its
        buttons - and the point is tried against its frame as screen
        coordinates rather than through "winfo containing", which on Windows is
        not reliable inside a window: Tk draws every widget of a toplevel into
        one system window, and that call can answer None even for a listbox.
        """
        for picker in (self.q_pick, self.s_pick):
            left = picker.winfo_rootx()
            top = picker.winfo_rooty()
            if (left <= x < left + picker.winfo_width()
                    and top <= y < top + picker.winfo_height()):
                return picker.add_dropped
        return None

    def _toggle_afk(self):
        """
        Folds the two walking options away unless the box above them says the
        person is leaving the machine alone, renames the second of them to suit
        the order it is offering at the moment, and rebuilds the command line
        either way - what the search runs with is not the same command as the one
        it ran with a moment ago.
        """
        afk = self.afk.get()
        nonlazy = self.nonlazy.get()
        self._pack_row(self.batch_row, afk)
        self._pack_row(self.dyn_row, afk)
        self.dyn_check.configure(text=BUNDLE_LABEL[nonlazy])
        self.dyn_tip.text = BUNDLE_TIP[nonlazy]
        self._refresh_cmdline()

    @staticmethod
    def _pack_row(row, packed: bool):
        """A row that is out of the way takes no space at all, not none it sees."""
        if packed:
            row.grid()
        else:
            row.grid_remove()

    def _fit_to_screen(self):
        """
        As tall as it wants to be, but never taller than the screen: at a 150 %
        scaling a 1080-pixel screen is 720 points, and a window that does not
        fit cannot be closed with its own buttons. What does not fit is
        scrolled instead — see ScrollFrame.
        """
        self.update_idletasks()
        width = max(self.scroll.inner.winfo_reqwidth(), 780) + 40
        height = (self.scroll.inner.winfo_reqheight()
                  + self.bottom.winfo_reqheight() + 60)
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        self.minsize(min(620, screen_w - 40), min(360, screen_h - 80))
        self.geometry(f"{min(width, screen_w - 40)}"
                      f"x{min(height, screen_h - 80)}")

    def _slider(self, parent, label, row):
        var = tk.IntVar(value=0)
        parent.columnconfigure(1, weight=1)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                           padx=(0, 6))
        sc = tk.Scale(parent, from_=PITCH_MIN, to=PITCH_MAX, resolution=1,
                      orient=tk.HORIZONTAL, variable=var, showvalue=True,
                      digits=0, tickinterval=0, length=440,
                      command=lambda value: self._update_pitch())
        sc.grid(row=row, column=1, sticky="ew")
        ttk.Label(parent, text="st").grid(row=row, column=2, sticky="w",
                                          padx=(6, 0))
        self.sliders.append(sc)
        return var

    # ---------- the command line ----------

    def pitch_range(self):
        lo, hi = sorted((self.low.get(), self.high.get()))
        step = float(self.step.get())
        return lo, hi, step

    def _update_pitch(self):
        lo, hi, step = self.pitch_range()
        # the count belongs to this line: it is how many query/shift pairs one
        # run has to answer, and that is what decides the time a run takes - a
        # person moves the handles and has to be able to see what the range now
        # costs
        n = count_pitches(lo, hi, step)
        self.pitch_label.configure(
            text=f"pitches set: {describe_pitch_set(lo, hi, step)}"
                 f" ({n} pitch{'' if n == 1 else 'es'})")
        # a range of 0 to 0 is the query as it is: there is no order to talk
        # about, and a line describing one would only be in the way
        self.order_label.configure(
            text="" if lo == hi == 0 else
            f"pitches order: {describe_pitch_order(step, self.order.get())}")
        self._refresh_cmdline()

    def _refresh_cmdline(self):
        """
        Puts the whole command line below the form, as it would be typed. It is
        the only place the person can see what the picked items turn into — in
        particular that a .txt list is handed over as it is, whole, and not
        opened here.

        The picks are not in it (see preview_argv) and it takes as many lines as
        it needs, so the window is resized to fit: a preview that pushes its own
        options out of sight has stopped saying what it is for.

        A command line too long for the system is not shown in full — it cannot
        be, it is exactly the line that cannot be passed — but the line says
        what will be passed instead, so that the two paths in the run window
        later read as the lists they are.
        """
        argv = self.build_argv()
        text = preview_argv(argv)
        if len(show_argv(child_argv() + argv)) > ARGV_LIMIT:
            text += ("\n(the paths are too many for one command line: they go "
                     f"into {TEMP_DIR}\\ as two text lists, one for -q and one "
                     "for -s)")
        self.cmdline.set(text)
        self._fit_to_screen()

    def build_argv(self, query_paths=None, search_paths=None):
        """
        The arguments of the run. `query_paths` and `search_paths` default to
        what the two pickers hold; they are given when the lists had to be
        written to files instead (see _argv_for_run).
        """
        lo, hi, step = self.pitch_range()
        query = self.q_pick.paths if query_paths is None else query_paths
        search = self.s_pick.paths if search_paths is None else search_paths
        argv = ["-q", *query, "-s", *search, "-v"]
        argv.append(f"--pitch={lo}" if lo == hi
                    else f"--pitch={lo}:{hi}:{self.step.get()}")
        argv.append(f"--pitchorder={self.order.get()}")
        # Always passed: the box starts at the program's own default, and a
        # fractional value typed by hand is a value the option accepts.
        argv.append(f"--depth={self.depth.get().strip() or f'{FINE_DEPTH:g}'}")
        if self.nonlazy.get():
            argv.append("--nonlazy")
        # Neither of the two walking options is passed on unless the person
        # said they are leaving the machine alone: with the box off, single
        # shifts at a batch of one is already the default, so saying it would
        # only make the command line under the form longer than the search it
        # describes.
        #
        # The second box is the order that bundles the walks, and which of the
        # two that is depends on non-lazy: `dynamic` with lazy stopping on, `all`
        # with it off - where `dynamic` would be `all` anyway, since nothing
        # ever finishes early for its cap to notice.
        if self.afk.get():
            argv.append(f"--batch={max(1, self.batch.get())}")
            if self.bundled.get():
                argv.append("--pitchbatch=all" if self.nonlazy.get()
                            else "--pitchbatch=dynamic")
        if self.noexport.get():
            argv.append("--no-export")
        extra = self.extra.get().split()          # no quote handling, by design
        argv.extend(extra)
        return argv

    def _write_list(self, kind: str, paths) -> str:
        """Writes one list into `temp` and returns the path to pass to -q/-s."""
        folder = temp_dir()
        os.makedirs(folder, exist_ok=True)
        # The name is unique per list rather than fixed: a search that was just
        # started may not have read its own lists yet when the next one is
        # prepared, and two windows must not write over each other's.
        path = os.path.join(folder, f"{kind}_{time.time_ns()}.txt")
        write_source_list(path, paths)
        return path

    def argv_for_run(self):
        """
        The arguments to run with: the picked paths, or - when they would not
        fit in one command line - two text files holding them.

        Windows refuses a command line over 32767 characters outright ("The
        filename or extension is too long", WinError 206), and a library picked
        file by file gets there long before it is big. -q and -s take a text
        file exactly where they take a path, so the two lists are written into
        `temp` and one file is passed instead of each. The program reads them at
        its start; the folder is cleared out when a new search is made.

        Both lists are written whenever either of them makes the command too
        long: they share one command line, so it is their sum that has to fit.
        """
        argv = self.build_argv()
        if len(show_argv(child_argv() + argv)) <= ARGV_LIMIT:
            return argv
        query = self._write_list("query", self.q_pick.paths)
        search = self._write_list("search", self.s_pick.paths)
        return self.build_argv([query], [search])

    def start(self):
        if not self.q_pick.paths:
            messagebox.showwarning("Nothing to look for",
                                   "Add at least one query file or folder.",
                                   parent=self)
            return
        if not self.s_pick.paths:
            messagebox.showwarning("Nowhere to look",
                                   "Add at least one search file or folder.",
                                   parent=self)
            return
        missing = [p for p in self.q_pick.paths + self.s_pick.paths
                   if not os.path.exists(p)]
        if missing:
            messagebox.showwarning("Not there",
                                   "These paths do not exist:\n\n"
                                   + "\n".join(missing[:8]), parent=self)
            return
        depth_text = self.depth.get().strip()
        try:
            depth = float(depth_text) if depth_text else FINE_DEPTH
        except ValueError:
            depth = 0.0
        if not math.isfinite(depth) or depth <= 0:
            messagebox.showwarning(
                "Depth must be positive",
                "Depth must be a positive number, for example 1 or 1.5.",
                parent=self)
            return
        # the working folder is the folder of the program: there is no field for
        # it any more, and the main window shows where it is
        work = os.path.abspath(self.app.work_dir.get().strip() or HERE)
        try:
            os.makedirs(work, exist_ok=True)
        except OSError as exc:
            messagebox.showwarning("Cannot use that folder", str(exc),
                                   parent=self)
            return
        self.app.work_dir.set(work)
        try:
            argv = self.argv_for_run()
        except OSError as exc:
            messagebox.showerror(
                "Cannot prepare the search",
                "The picked paths do not fit in one command line, and writing "
                f"them to text files in {temp_dir()} failed:\n\n{exc}",
                parent=self)
            return
        self.app.open_run_window(argv, work)
        self.destroy()


# --------------------------------------------------------------------------- #
# The cache window
# --------------------------------------------------------------------------- #


class CacheWindow(tk.Toplevel):
    """
    Shows what the cache holds and how much of it is worth deleting.

    Counting it means a stat of every file in it, and the cache of a large library
    is hundreds of thousands of files: on a spinning disk or a network share that
    is not a moment but a minute or more. Doing it on the thread that draws the
    window is what made this window look frozen, and it was the one place in the
    program where a user could not get at their own cache - so the walk and the
    removal are both done in worker threads, and the window says what it is
    waiting for instead of sitting there looking broken.

    The lines come back through a queue rather than being written by the thread,
    because tkinter may only be touched from the thread it was started in.

    The cache is two levels deep - a collection folder with a folder per library
    inside it - so the window goes into a collection and offers the folders
    inside it exactly as it offers the collections themselves.
    """

    def __init__(self, master, work_dir):
        super().__init__(master)
        self.work_dir = work_dir
        self.title("Cache")
        self.geometry("880x430")
        self.transient(master)
        self.rows: list = []           # what the list shows, so deleting need
        self.busy = False              # not walk the whole cache a second time
        self.queue: queue.Queue = queue.Queue()
        self.alive = True
        self.note = ""                 # what to add under the next listing
        self.cwd = ""                  # where inside the cache we are looking

        wrap = ttk.Frame(self, padding=8)
        wrap.pack(fill=tk.BOTH, expand=True)

        # The heading is a listbox of its own, one line high, of the same font
        # and in the same column as the list under it: two widgets of the same
        # kind with the same font put their text at the same place, so the names
        # stand above the numbers that belong to them without a line of
        # measuring. It takes a click and gives it back, so it cannot be picked
        # for deleting.
        self.head = tk.Listbox(wrap, font=(MONO, 9), height=1)
        self.head.insert(tk.END, cache_header())
        self.head.bind("<Button-1>", lambda e: "break")
        self.head.grid(row=0, column=0, sticky="ew")

        self.listbox = tk.Listbox(wrap, font=(MONO, 9), activestyle="none",
                                  selectmode="extended")
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.grid(row=1, column=0, sticky="nsew")
        sb.grid(row=1, column=1, sticky="ns")
        wrap.rowconfigure(1, weight=1)
        wrap.columnconfigure(0, weight=1)

        self.summary = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.summary, wraplength=860,
                  justify=tk.LEFT, padding=(8, 4)).pack(fill=tk.X)

        bar = ttk.Frame(self, padding=(8, 4, 8, 8))
        bar.pack(fill=tk.X)
        self.refresh_btn = ttk.Button(bar, text="Refresh", command=self.refresh)
        self.refresh_btn.pack(side=tk.LEFT)
        self.sel_btn = ttk.Button(bar, text="Delete the selected",
                                  command=self.delete_selected)
        self.sel_btn.pack(side=tk.LEFT, padx=4)
        self.all_btn = ttk.Button(bar, text="Delete all", command=self.delete_all)
        self.all_btn.pack(side=tk.LEFT)
        self.up_btn = ttk.Button(bar, text="Go up", command=self.go_up)
        self.up_btn.pack(side=tk.LEFT, padx=(12, 4))
        ttk.Button(bar, text="Open this folder",
                   command=lambda: open_in_explorer(self.listing_dir())).pack(
            side=tk.RIGHT)
        self.bind("<Delete>", lambda e: self.delete_selected())
        self.listbox.bind("<Double-Button-1>", lambda e: self.enter_selected())
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(80, self._poll)
        self.refresh()

    # ---------- where we are ----------

    def cache_dir(self):
        return os.path.join(self.work_dir.get(), "cache")

    def listing_dir(self) -> str:
        """The folder the list is about: the cache itself, or one inside it."""
        return self.cwd or self.cache_dir()

    def go_up(self) -> None:
        """One level up, as long as there is a level to go up to."""
        if not self.cwd:
            return
        parent = os.path.dirname(self.cwd)
        root = os.path.abspath(self.cache_dir())
        self.cwd = "" if os.path.normcase(parent) == os.path.normcase(root) \
            else parent
        self.refresh()

    def enter_selected(self) -> None:
        """
        Into the folder that is selected - the cache is two levels deep, and a
        collection holds a folder per library inside it, which is what a person
        with a big cache wants to get at: the whole of a collection is rarely
        the thing to delete, one library inside it is.
        """
        rows = self._selected()
        if len(rows) != 1:
            return
        self.cwd = rows[0][4]
        self.refresh()

    def _selected(self) -> list:
        """The rows that are ticked, in the order they are shown."""
        return [self.rows[i] for i in self.listbox.curselection()
                if 0 <= i < len(self.rows)]

    # ---------- the listing ----------

    def folders(self, base: str):
        """One line per folder: size, file count, when it was last used.

        Touches nothing but the disk, and only reads it - which is what lets it
        run in a worker thread. The folder it is about is passed in rather than
        asked for here: reading it means reading a tkinter variable, and that
        may only happen in the thread the window was made in.
        """
        if not os.path.isdir(base):
            return []
        out = []
        for name in sorted(os.listdir(base), key=str.lower):
            path = os.path.join(base, name)
            if not os.path.isdir(path):
                continue
            size = count = 0
            newest = 0.0
            for dirpath, _dirs, files in os.walk(path):
                for f in files:
                    try:
                        st = os.stat(os.path.join(dirpath, f))
                    except OSError:
                        continue
                    size += st.st_size
                    count += 1
                    newest = max(newest, st.st_mtime)
            when = time.strftime("%d.%m.%Y %H:%M",
                                 time.localtime(newest)) if newest else "-"
            out.append((name, size, count, when, path))
        return out

    # ---------- the worker ----------

    def _set_busy(self, busy: bool):
        """Greyed out while something is being counted or removed: a second
        request would ask the worker to do the same walk twice."""
        self.busy = busy
        self._update_buttons()

    def _update_buttons(self):
        """
        Which buttons can be pressed now.

        The button that goes up is apart from the others: it is out of place at
        the top of the cache, where there is nothing above to go to, and it stays
        out of place whether the window is busy or not.
        """
        state = "disabled" if self.busy else "normal"
        for btn in (self.refresh_btn, self.sel_btn, self.all_btn):
            btn.configure(state=state)
        self.up_btn.configure(state="normal" if (self.cwd and not self.busy)
                              else "disabled")

    def _start(self, what: str, work, *args):
        self._set_busy(True)
        self.summary.set(what)
        threading.Thread(target=self._run, args=(work, args),
                         daemon=True).start()

    def _run(self, work, args):
        try:
            self.queue.put((work.__name__, work(*args)))
        except Exception as exc:                     # noqa: BLE001 - reported
            self.queue.put((work.__name__, exc))

    def _poll(self):
        if not self.alive:
            return                     # closed while a worker was still running
        try:
            what, payload = self.queue.get_nowait()
        except queue.Empty:
            pass
        else:
            self._show(what, payload)
            self._set_busy(False)
            if what == "_remove":
                # the folder the window was inside may be the one that was just
                # deleted: there is nowhere left to be
                if self.cwd and not os.path.isdir(self.cwd):
                    self.cwd = ""
                # the list still holds the folders that were just deleted, so
                # the counting starts again by itself rather than leaving the
                # window showing something that is no longer there
                self.refresh()
        try:
            self.after(120, self._poll)
        except tk.TclError:            # closed between the check and the call
            self.alive = False

    def _show(self, what: str, payload):
        if isinstance(payload, Exception):
            what_happened = ("The cache could not be read"
                             if what == "_count"
                             else "The folders could not be deleted")
            self.summary.set(f"{what_happened}: {payload}")
            return
        if what == "_count":
            self.rows = payload
            self.listbox.delete(0, tk.END)
            for name, size, count, when, _p in payload:
                self.listbox.insert(tk.END, cache_row(name, size, count, when))
            where = self.listing_dir()
            if not payload:
                text = (f"{where} does not exist yet - the cache appears after "
                        f"the first search." if not self.cwd else
                        f"There are no folders inside {where}.")
            else:
                total = sum(r[1] for r in payload)
                text = (f"{len(payload)} folder(s), {fmt_size(total)} total, in "
                        f"{where}. Click one to go into it, Ctrl or Shift to "
                        f"tick several for deleting. Deleting costs time, not "
                        f"data: the index of a folder is built again at its "
                        f"next search. You can do the same by deleting folders "
                        f"by hand in a file explorer.")
            self.summary.set(f"{text}  {self.note}".strip() if self.note else text)
            self.note = ""
            self._update_buttons()
        elif what == "_remove":
            # kept for under the listing that follows it, rather than shown for a
            # moment and then counted over
            self.note = (f"Deleted {len(payload)} folder(s).")

    def refresh(self):
        if self.busy:
            return
        # the folder is named here, in the thread of the window, and handed to
        # the worker: naming it there would mean reading a tkinter variable
        # from a thread that may not touch one
        self._start("Counting the cache - a large one takes a while...",
                    self._count, self.listing_dir())

    def _count(self, base):
        return self.folders(base)

    def _remove(self, rows):
        gone = []
        for _n, _s, _c, _w, path in rows:
            shutil.rmtree(path, ignore_errors=True)
            gone.append(path)
        return gone

    # ---------- deleting ----------

    def _delete(self, rows):
        if not rows:
            messagebox.showinfo("Nothing selected",
                                "Tick the folders to delete with Ctrl "
                                "or Shift.", parent=self)
            return
        what = "\n".join(f"  {n}  ({fmt_size(s)})" for n, s, _c, _w, _p in rows)
        total = sum(r[1] for r in rows)
        if not messagebox.askyesno(
                "Delete from the cache?",
                f"{what}\n\n{fmt_size(total)} will be freed. The "
                f"next search over them is slower - the index is built again. "
                f"\n\nDelete?", parent=self):
            return
        self._start("Deleting...", self._remove, rows)

    def delete_selected(self):
        self._delete(self._selected())

    def delete_all(self):
        self._delete(list(self.rows))

    def destroy(self):
        self.alive = False
        super().destroy()


# --------------------------------------------------------------------------- #
# Help and the main window
# --------------------------------------------------------------------------- #


class HelpWindow(tk.Toplevel):
    """
    The short guide, in the same spirit as README_tldr.md: what to press, what
    to fill in, what comes out of it. The full README is one button away.
    """

    def __init__(self, master):
        super().__init__(master)
        self.title("Help")
        self.geometry("860x680")
        self.minsize(560, 400)
        self.transient(master)
        wrap = ttk.Frame(self, padding=8)
        wrap.pack(fill=tk.BOTH, expand=True)
        text = tk.Text(wrap, wrap=tk.WORD, font=(MONO, 9), padx=14, pady=10,
                       spacing1=2, spacing3=2)
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL, command=text.yview)
        text.configure(yscrollcommand=sb.set)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        # the version is the first line of the help as well: somebody comparing
        # two builds asks exactly that, and the window title is not where they
        # will look for an answer they can copy into a message
        help_text = f"{version_line()}\n\n{HELP_TEXT}"
        text.insert("1.0", help_text)
        text.tag_configure("b", font=(MONO, 9, "bold"))
        for i, line in enumerate(help_text.splitlines(), start=1):
            if line.strip().startswith("python samplescanner.py"):
                text.tag_add("b", f"{i}.0", f"{i}.end")
        text.configure(state="disabled")
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill=tk.X)
        # README.md is the only documentation that travels with the program:
        # the developer one (README_all.md) is not shipped, so it is not looked
        # for here either — the button is there only where a file can be opened
        readme = os.path.join(HERE, "README.md")
        if os.path.exists(readme):
            ttk.Button(bar, text="Open the full documentation",
                       command=lambda: open_in_explorer(readme)).pack(
                           side=tk.LEFT)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Label(bar, text="The same program runs from a terminal: "
                   "python samplescanner.py --help", foreground="#666").pack(
            side=tk.LEFT, padx=10)


class UpdateWindow(tk.Toplevel):
    """
    Says that the new version is being fetched, and how far it has got.

    Sixty megabytes over a slow line takes a while, and a window that says
    nothing while it does is a window the person has already stopped looking
    at.
    """

    def __init__(self, master, tag):
        super().__init__(master)
        self.title("Updating")
        self.geometry("460x130")
        self.resizable(False, False)
        self.transient(master)
        ttk.Label(self, text=f"Downloading SampleScanner {tag}...",
                  padding=(16, 12)).pack(anchor=tk.W)
        self.bar = ttk.Progressbar(self, mode="determinate", length=428)
        self.bar.pack(padx=16, fill=tk.X)
        self.text = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.text, padding=(16, 8),
                  foreground="#555").pack(anchor=tk.W)

    def progress(self, done: int, total: int):
        """How far the download has got, in bytes and in words."""
        if total:
            self.bar.configure(maximum=total, mode="determinate",
                               value=done)
            self.text.set(f"{fmt_size(done)} of {fmt_size(total)}")
        else:
            # the server did not say how big the file is: the bar can only spin
            self.bar.configure(mode="indeterminate")
            self.bar.start(10)
            self.text.set(f"{fmt_size(done)} so far")


class App(tk.Tk):
    """The first window: what to do."""

    def __init__(self):
        super().__init__()
        self.title(version_line())
        self.geometry("620x380")
        self.resizable(False, False)
        # a portable program keeps everything in the folder it was unpacked
        # into, next to the exe — never in the working directory of whoever
        # started it
        self.work_dir = tk.StringVar(value=program_dir())
        # the window of a running conversion, so that its result can be acted on
        # and the window closed; None when none is running
        self._converter_win = None
        # what is known about a new version, and the window that says it is
        # being fetched
        self._update_queue: queue.Queue = queue.Queue()
        self._update_win: Optional[UpdateWindow] = None

        head = ttk.Frame(self, padding=(24, 22, 24, 6))
        head.pack(fill=tk.X)
        # The text and the logo share one row: the logo's right edge then lands
        # on the same vertical line as the right edges of the buttons below,
        # because both frames have the same 24-pixel right padding.
        head.columnconfigure(0, weight=1)
        titles = ttk.Frame(head)
        titles.grid(row=0, column=0, sticky="nw")
        title = ttk.Label(titles, text=version_line(),
                          font=("", 16, "bold"))
        title.pack(anchor=tk.W)
        subtitle = ttk.Label(titles, text="Find out which track of your "
                             "collection a short audio fragment came from.",
                             foreground="#555")
        subtitle.pack(anchor=tk.W, pady=(6, 0))
        try:
            self._logo = tk.PhotoImage(file=asset_path(LOGO_FILE))
        except tk.TclError:
            # A missing image must not keep the window from opening; the title
            # is still there and says the same thing.
            self._logo = None
        else:
            self.update_idletasks()
            # Keep the top and bottom of the logo on the top of the title and
            # the bottom of the subtitle. The file is made at the height the
            # two lines have at the usual scaling; this also absorbs a small
            # difference in the font metrics.
            gap = max(0, self._logo.height()
                      - title.winfo_reqheight() - subtitle.winfo_reqheight())
            subtitle.pack_configure(pady=(gap, 0))
            # A ttk.Label reserves a couple of pixels around an image, which
            # would pull the picture away from the right edge and from the two
            # text lines it has to meet. A plain tk.Label with no border and no
            # padding is exactly the size of the image.
            logo_bg = (ttk.Style(self).lookup("TFrame", "background")
                       or self.cget("background"))
            self._logo_label = tk.Label(
                head, image=self._logo, bd=0, highlightthickness=0,
                padx=0, pady=0, background=logo_bg)
            self._logo_label.grid(row=0, column=1, sticky="ne", padx=(16, 0))

        menu = ttk.Frame(self, padding=(24, 12, 24, 12))
        menu.pack(fill=tk.BOTH, expand=True)
        for text, cmd, hint in (
                ("New search", self.new_search,
                 "pick the fragment and the collection to search"),
                ("Help", self.show_help,
                 "how to search, where the results go, etc"),
                ("Clear the cache", self.show_cache,
                 "free the disk space the index of the collections takes (choose folders to delete)")):
            b = ttk.Button(menu, text=text, command=cmd)
            b.pack(fill=tk.X, pady=4)
            ttk.Label(menu, text="      " + hint,
                      foreground="#666").pack(anchor=tk.W, pady=(0, 4))

        foot = ttk.Frame(self, padding=(24, 0, 24, 18))
        foot.pack(fill=tk.X)
        ttk.Label(foot, text=elide_path(self.work_dir.get()),
                  foreground="#888", font=(MONO, 8),
                  anchor=tk.W).pack(anchor=tk.W)
        ttk.Label(foot, text="Results and cache live in this folder; "
                  "you can run the program from a terminal too.",
                  foreground="#888", wraplength=560,
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        if not is_writable(program_dir()):
            # a portable program in a folder it may not write to cannot work;
            # this is the one thing to say before the user types anything
            self.after(200, self._no_write_rights)
        self._start_update_check()

    # ---------- a new version ----------

    def _start_update_check(self):
        """
        Asks, once, whether there is a version above the one running.

        The question is asked in a thread and answered here, in the thread of
        the window: a window that waits for a network is a window that looks
        broken.

        It is not asked at all when there is no exe to replace - that is, when
        the program is run from sources. Somebody working on the code has the
        code, not a build of it, and an archive of a binary written over their
        sources would be worse than no update at all.
        """
        if launcher_exe() is None:
            return
        # the temporary copy of the program that the last update ran from: the
        # copy holds the exe the updater was running from, and the updater could
        # not delete it, so this program does it now
        threading.Thread(target=self._clean_update_copies, daemon=True).start()
        threading.Thread(target=self._look_for_update, daemon=True).start()
        self.after(300, self._poll_update)

    @staticmethod
    def _clean_update_copies():
        """
        Removes what the last update left behind, a moment after the program
        starts - the updater is still leaving when the program it put in place
        begins, and a copy that is still held cannot be deleted.

        What belongs to an update that is going on right now is not touched:
        the copy is named after the process that made it, and that process is
        still alive while the update runs.
        """
        for attempt in range(3):
            time.sleep(2 if attempt else 1)
            try:
                update_clean_update_temp()
                update_clean_update_folders()
                update_clean_update_archives()
            except Exception:                       # noqa: BLE001 - not shown
                return

    def _look_for_update(self):
        """
        The question, asked in a thread.

        Nothing is shown if there is no new version, and nothing is shown if the
        question cannot be answered: a program that complains about the network
        every time it is started is a program nobody starts.
        """
        try:
            update = find_update()
        except Exception:                           # noqa: BLE001 - not shown
            return
        if update is not None:
            self._update_queue.put(("newer", update))

    def _poll_update(self):
        """
        Takes what the thread has found and acts on it, in this thread.

        The whole queue is taken, not one thing from it: a download of sixty
        megabytes sends a message about every chunk it has read, and taking one
        of them per tick would let the queue grow faster than it is emptied and
        put the news that the download is over behind hundreds of lines about
        how far along it is.
        """
        while True:
            try:
                kind, payload = self._update_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "newer":
                self._offer_update(payload)
            elif kind == "progress":
                if self._update_win is not None:
                    self._update_win.progress(*payload)
            elif kind == "downloaded":
                self._put_update_in_place(payload)
            elif kind == "failed":
                self._update_failed(payload)
        self.after(300, self._poll_update)

    def _offer_update(self, update):
        """
        The question, and the answer is forgotten if it is no.

        Nothing is remembered about it: the next start of the program asks
        again and asks again, which is what was asked for - a version that is
        quietly ignored is a version that is never taken.
        """
        tag = update.tag
        if not messagebox.askyesno(
                "A new version has been released",
                f"A new version of SampleScanner is out: {tag}.\n\n"
                f"Update now?",
                parent=self):
            return
        self._update_win = UpdateWindow(self, tag)
        threading.Thread(target=self._fetch_update, args=(update,),
                         daemon=True).start()

    def _fetch_update(self, update):
        """Fetches the archive of that version, saying how far it has got."""
        try:
            # the progress is said a few times a second, not once per chunk: a
            # bar that is redrawn a thousand times a second is not a bar, it is
            # a queue of messages waiting to be taken
            last = [0.0]

            def report(done, total):
                now = time.perf_counter()
                if now - last[0] < 0.2 and total and done < total:
                    return
                last[0] = now
                self._update_queue.put(("progress", (done, total)))

            dest = download_update(update, progress=report)
        except Exception as exc:                     # noqa: BLE001 - shown
            self._update_queue.put(("failed", str(exc)))
            return
        self._update_queue.put(("downloaded", (update, dest)))

    def _put_update_in_place(self, payload):
        """
        Hands the archive over to the new version and leaves.

        The archive is unpacked into a private temporary folder and the exe
        from inside it is started as the updater: it waits for this window to
        close, writes the new files over this folder and starts the new
        program again. The new procedure's temporary folders are cleaned by the
        program that is started afterwards.
        """
        _update, zip_path = payload
        if self._update_win is not None:
            self._update_win.destroy()
            self._update_win = None
        exe = launcher_exe()
        if exe is None:
            # There is no exe to replace: the program is being run from
            # sources, and an archive of a binary has no business being written
            # over somebody's code. The check does not even start in that case;
            # this is here so that it still cannot happen if that changes.
            messagebox.showerror(
                "This is not a build of the program",
                "The program is running from sources, so there is nothing to "
                "update. Download the portable build to get a new version.",
                parent=self)
            return
        try:
            spawn_updater(zip_path, program_dir(), exe, os.getpid())
        except Exception as exc:                     # noqa: BLE001 - shown
            messagebox.showerror("Could not start the update", str(exc),
                                 parent=self)
            return
        self.destroy()

    def _update_failed(self, message):
        """The download did not make it: say so and carry on as before."""
        if self._update_win is not None:
            self._update_win.destroy()
            self._update_win = None
        messagebox.showerror("The update could not be downloaded", message,
                             parent=self)

    def _no_write_rights(self):
        messagebox.showerror(
            "Cannot write into this folder",
            WRITE_HELP.format(path=program_dir()), parent=self)

    def clean_temp_lists(self):
        """
        Clears out the lists written for a command line that was too long.

        Called when a new search is made, which is when the lists of the
        previous one have done their work. A search still running is left
        alone: it has its own command line already, but the program it started
        may only just have got to reading the files, and deleting them under it
        would fail the search it was asked for. The next new search clears them
        then.
        """
        running = any(isinstance(w, RunWindow) and not w.finished
                      for w in self.winfo_children())
        if not running:
            shutil.rmtree(temp_dir(), ignore_errors=True)

    def new_search(self):
        self.clean_temp_lists()
        # ffmpeg and ffprobe are checked HERE, before anything is picked:
        # without ffmpeg the search cannot read a single file, and a user who
        # only finds that out after filling the whole form has wasted their
        # time. ffprobe is only needed for the export, so its absence is a
        # question rather than a wall — with the consequence spelled out.
        if not find_ffmpeg():
            messagebox.showerror("ffmpeg and ffprobe are needed", FFMPEG_HELP,
                                 parent=self)
            return
        if not find_ffprobe() and not messagebox.askyesno(
                "ffprobe was not found", FFPROBE_QUESTION, parent=self,
                default=messagebox.NO):
            return
        if not self.offer_conversion():
            return
        SearchDialog(self, self)

    # ---------- the old indexes ----------

    def offer_conversion(self):
        """
        Offers to convert the indexes of an older format, and returns whether the
        search may go ahead either way.

        The question is asked here, before anything is picked, because it is about
        what is already on the disk and not about this search: the answer changes
        how long the search that follows takes, not what it finds. It is asked on
        every New search while such a folder is still there, since the conversion
        does not remove it — that is left to Clear the cache, so that a user who
        wants to go back to the previous version of the program still can.

        Saying no is not a wall: the search goes on, and the indexes of that old
        folder are simply not read, so they will be built again if and when that
        collection is searched.
        """
        work = self.work_dir.get().strip() or program_dir()
        old = old_cache_folders(work)
        if not old:
            return True
        names = ", ".join(os.path.basename(p) for p in old[:6])
        if len(old) > 6:
            names += f" and {len(old) - 6} more"
        yes = messagebox.askyesno(
            "Indexes of an older format",
            f"You have library indexes (cache) saved before SampleScanner "
            f"v0.2.3:\n\n{names}\n\n"
            f"You should convert them to new format to be able to read them "
            f"in current version of SampleScanner. Otherwise they will be "
            f"ignored, and when you search in these libraries again, you'll "
            f"have to wait for new indexes (cache) to be rebuilt from "
            f"scratch.\n\nConvert?",
            parent=self, default=messagebox.YES)
        if not yes:
            return True
        self.open_converter()
        # the search itself waits for the answer to the conversion: either the
        # form opens from the run window's own dialog, or the user stays here
        return False

    def open_converter(self):
        """
        Runs the conversion in its own window, the way a search is run, so that
        the copy of a large index is minutes of solid work the window survives.

        Whether the search form opens afterwards is decided by the answer to the
        question the run window asks when it is over, and not here: the point of
        promising "create a new search?" on success is only kept if the decision
        is taken with the result in front of the user.
        """
        work = os.path.abspath(self.work_dir.get().strip() or program_dir())
        self._converter_win = RunWindow(
            self, converter_child_argv(), work,
            title=f"Converting the indexes — {version_line()}",
            what="the conversion", has_results=False,
            on_done=self.conversion_finished)

    def conversion_finished(self, code: int):
        """
        What the conversion being over means for the search that was promised.

        Whichever way the question below is answered, the run window closes: it
        has said all it had to say, and leaving it open would put a window that
        finished several minutes ago between the user and the search.

        A conversion that failed does not ask at all. There is nothing new to
        search with — the old indexes are still unreadable — so offering a form
        would only produce a search that rebuilds exactly what was just asked
        about; the user presses New search again and decides for themselves.
        """
        win = self._converter_win
        self._converter_win = None
        go_on = False
        if code == 0:
            go_on = messagebox.askyesno(
                "The indexes were converted",
                "The old indexes were converted successfully, you'll be able "
                "to reuse them in new searches now.\n\n"
                "Old-format indexes were moved to cache_todelete folder and are "
                "no longer read. Delete them by hand, or leave them as a backup "
                "in case the new-format indexes won't work properly (they haven't "
                "been tested exhaustively yet).\n\nCreate new search?",
                parent=self, default=messagebox.YES)
        if win is not None:
            win.destroy()
        if go_on:
            SearchDialog(self, self)

    def show_help(self):
        HelpWindow(self)

    def show_cache(self):
        CacheWindow(self, self.work_dir)

    def open_run_window(self, argv, work):
        argv = child_argv() + argv
        RunWindow(self, argv, work)

    def on_close(self):
        # a search still running must be stopped the same way as through its
        # own window, with the same question asked first
        for win in [w for w in self.winfo_children()
                    if isinstance(w, RunWindow)]:
            win.on_close()
        self.destroy()


def _remove_update_copy():
    """
    Removes the temporary copy of the program that a 0.3 update ran from.

    The copy is made in the temporary folder of the system, and the program
    that is put in place is told where it is through the environment. Nobody
    else can delete it: the copy holds the exe the updater is running from, and
    a file that is being run cannot be removed.

    So it is this program that does it, now, at its start - a hundred and
    seventy megabytes that would otherwise stay in the temporary folder of the
    system for ever. Newer updates use the private update folder instead and
    are cleaned by clean_update_temp.

    The path is only used when it is a copy of THIS program: the name of a
    temporary folder is not a secret, the temporary folder belongs to the
    system, and a folder of ours that merely has a similar name is not ours.
    """
    path = os.environ.pop(UPDATE_TEMP_ENV, "") or ""
    if not path:
        return
    try:
        remove_update_temp(path)
    except OSError:
        return                              # held: an update is going on


def main():
    _remove_update_copy()
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
