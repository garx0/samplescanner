"""
Is there a newer version out, and how does it get put in place?

The releases live on GitHub, one archive per version, named after the tag it
belongs to. The question this module answers is asked once per start of the
window, from a thread, and the answer is either a version to offer or nothing:
the program never waits for the network, and a network that is not there is not
something the user should ever be shown.

The putting in place is the part with teeth. A running exe on Windows cannot be
overwritten, so the work is done by a second copy of the program. From 0.4 on
that second copy is the NEW version itself: the downloaded archive is unpacked
into a private folder of the temporary directory and the exe from inside it is
started as the updater. The running window hands over the archive and leaves,
the new version waits for it to be gone and then writes itself into the folder
the person is using. That is the ordinary way of doing it on this system, and
the reason the window closes and comes back.

An update started by 0.3 still uses 0.3's own copy of the program as the
updater, because that is the code that is running there. The program that is
put in place finishes that update by removing the temporary copy named in
SAMPLESCANNER_UPDATE_TEMP, the same way 0.3 did.

The user's own cache and results and collections are never touched. Not because
the archive happens to carry empty ones - it does, but that is a promise about
today's archive and not about the code - but because the update does not go near
those folders at all: they are written by the program and belong to the person
using it, and the only thing an update may do about them is leave them be.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from ssc.version import VERSION

# Where the releases live. The repository can be pointed elsewhere with the
# environment variable, which is what a fork or a mirror needs, and what the
# tests use to talk to a public repository instead of a private one.
REPO = os.environ.get("SAMPLESCANNER_UPDATE_REPO", "garx0/samplescanner")

# Developer-only switch: when true, an update is also looked for in the local
# `dummy_update` folder next to the program. It is deliberately a constant in
# the code rather than a command line option, so that a shipped build cannot be
# talked into reading an archive from the user's disk.
dummy_update = False
DUMMY_DIR = "dummy_update"

# The folders the program writes into. They belong to the user, and an update
# leaves them exactly as they are.
KEEP_DIRS = ("cache", "results", "collections")

# Names Windows treats as devices rather than files; an archive entry with one
# of these must never be opened.
_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _is_keep_name(part: str, keep: Sequence[str] = KEEP_DIRS) -> bool:
    """Whether a path component names one of the user's folders."""
    return part.rstrip(" .").lower() in {name.lower() for name in keep}


def _check_part(part: str, entry: str) -> None:
    """Refuses path components Windows would reinterpret or map to a device."""
    if os.name != "nt":
        return
    if ":" in part or part != part.rstrip(" ."):
        raise ValueError(f"the archive holds an unsafe name: {entry}")
    if part.split(".", 1)[0].lower() in _WINDOWS_RESERVED:
        raise ValueError(f"the archive holds a device name: {entry}")


# The environment variable that tells the program that has just been put in
# place where the temporary copy of 0.3's updater is, so that it can remove it.
# Only the legacy 0.3 update procedure sets it.
UPDATE_TEMP_ENV = "SAMPLESCANNER_UPDATE_TEMP"

# The mark inside a temporary copy of the program made by the older procedure.
# Without it the cleanup would remove any folder in the temporary directory
# whose name begins like one of ours - and the temporary directory belongs to
# the system, not to us.
COPY_MARK = ".samplescanner-update-copy"

# Everything the new updater writes in the temporary directory lives under this
# one folder, so the cleanup only ever looks at things that are ours.
TEMP_ROOT_NAME = "SampleScanner"

# The folder inside the archive that holds the program, and the name of the
# archive itself, which carries the version it belongs to.
ARCHIVE_DIR = "SampleScanner"
ARCHIVE_NAME = "SampleScanner-{tag}-windows-portable.zip"

# How long to wait for the network, in seconds. The window does not wait at all
# - it carries on being a window - but the thread that asks must not hang about
# for ever either, or it would keep a connection open for the whole run.
CHECK_TIMEOUT = 8.0
DOWNLOAD_TIMEOUT = 120.0

# Bounds on what an update may download and unpack. A release is around sixty
# megabytes compressed and a few hundred unpacked; these are deliberately
# generous and only there to stop a broken or hostile archive filling a disk.
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_EXTRACT_BYTES = 4 * 1024 * 1024 * 1024
MAX_CHECKSUM_BYTES = 1 * 1024 * 1024
MAX_PATH_PARTS = 64

# The process access right used to ask whether a pid is still running.
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
ERROR_ACCESS_DENIED = 5
ERROR_INVALID_PARAMETER = 87
FILE_ATTRIBUTE_REPARSE_POINT = 0x400

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class Update:
    """A version that is newer than the one running and where to get it."""

    tag: str
    source: str                 # https URL, or a local archive in developer mode
    checksum: Optional[str] = None   # lowercase hex sha256, when known


# --------------------------------------------------------------------------- #
# The numbers
# --------------------------------------------------------------------------- #

def parse_version(text: str) -> Optional[Tuple[int, ...]]:
    """The number in a tag or a version string: 'v0.2.7' -> (0, 2, 7)."""
    m = re.search(r"(\d+(?:\.\d+)*)", text or "")
    if not m:
        return None
    try:
        return tuple(int(part) for part in m.group(1).split("."))
    except ValueError:
        return None


def is_newer(tag: str, current: str = VERSION) -> bool:
    """
    Whether the tag is a version above the one running.

    '0.3' and '0.3.0' are the same version, so the shorter one is padded with
    zeros before the comparison - otherwise a release called v0.3 would look
    older than the v0.2.7 it follows.
    """
    a, b = parse_version(tag), parse_version(current)
    if a is None or b is None:
        return False
    length = max(len(a), len(b))
    a = a + (0,) * (length - len(a))
    b = b + (0,) * (length - len(b))
    return a > b


def _compare_tags(one: str, two: str) -> int:
    """
    Compares two tags the way is_newer() does: padded to the longer number.

    Returns -1, 0 or 1. A tag that is not a number sorts below a real one.
    """
    a = parse_version(one) or ()
    b = parse_version(two) or ()
    length = max(len(a), len(b))
    a = a + (0,) * (length - len(a))
    b = b + (0,) * (length - len(b))
    return (a > b) - (a < b)


# --------------------------------------------------------------------------- #
# The releases
# --------------------------------------------------------------------------- #

def api_url(repo: str = REPO) -> str:
    return f"https://api.github.com/repos/{repo}/releases/latest"


def releases_url(repo: str = REPO) -> str:
    return f"https://github.com/{repo}/releases"


def asset_name(tag: str) -> str:
    """The name of the archive of that version."""
    return ARCHIVE_NAME.format(tag=tag)


def download_url(tag: str, repo: str = REPO) -> str:
    """Where the archive of that version is."""
    return (f"https://github.com/{repo}/releases/download/{tag}/"
            f"{asset_name(tag)}")


def _get_json(url: str, timeout: float):
    """Asks the GitHub API; None on any failure, because none is fatal here."""
    request = urllib.request.Request(url, headers={
        "User-Agent": f"SampleScanner/{VERSION}",
        "Accept": "application/vnd.github+json",
    })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            body = answer.read().decode("utf-8", "replace")
        return json.loads(body)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError,
            ValueError, TimeoutError):
        return None


def _github_release(repo: str = REPO,
                    timeout: float = CHECK_TIMEOUT) -> Optional[dict]:
    """
    The newest release that is not marked as a prerelease, or None.

    The `latest` endpoint answers 404 when every release is a prerelease, and
    the caller then asks for the whole list instead.
    """
    data = _get_json(api_url(repo), timeout)
    return data if isinstance(data, dict) else None


def _github_all_releases(repo: str = REPO,
                         timeout: float = CHECK_TIMEOUT) -> List[dict]:
    """All releases of the repository, newest first, or an empty list."""
    data = _get_json(
        f"https://api.github.com/repos/{repo}/releases?per_page=100", timeout)
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def latest_tag(repo: str = REPO,
               timeout: float = CHECK_TIMEOUT) -> Optional[str]:
    """
    The tag of the newest release, or None when it cannot be told.

    The API has two ways to ask, and they do not answer the same question. The
    `latest` one gives the newest release that is NOT marked as a prerelease -
    which is the right answer for most repositories and the wrong one for a
    repository whose releases are all prereleases: there is no such release, the
    API answers 404, and the program would sit quietly for ever while a newer
    version waits on the page. So when the plain answer is not there, the whole
    list is asked for and the newest of them is taken.
    """
    release = _github_release(repo, timeout)
    if release is not None:
        tag = str(release.get("tag_name") or "").strip()
        if tag:
            return tag
    best: Optional[str] = None
    best_version: Optional[tuple] = None
    for release in _github_all_releases(repo, timeout):
        tag = str(release.get("tag_name") or "").strip()
        if not tag:
            continue
        version = parse_version(tag)
        if version is None:
            continue
        if best_version is None or version > best_version:
            best, best_version = tag, version
    return best


def _require_github_url(url: str) -> None:
    """Refuses to fetch an update from anywhere but GitHub over https."""
    parsed = urllib.parse.urlparse(url or "")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host != "github.com" or not _https_port(parsed):
        raise ValueError(f"refusing to download an update from {url!r}")


def _https_port(parsed) -> bool:
    """Whether the URL uses the normal https port (or none is written)."""
    try:
        return parsed.port in (None, 443)
    except ValueError:
        return False


def _require_github_response(url: str) -> None:
    """Allows only the hosts GitHub itself redirects release downloads to."""
    parsed = urllib.parse.urlparse(url or "")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not _https_port(parsed) or not (
            host == "github.com" or host.endswith(".githubusercontent.com")):
        raise ValueError(f"the update download was redirected to {url!r}")


def _fetch_text(url: str, timeout: float,
                limit: int = MAX_CHECKSUM_BYTES) -> str:
    """Fetches a small text file, such as a checksum list, from a release."""
    _require_github_url(url)
    request = urllib.request.Request(url, headers={
        "User-Agent": f"SampleScanner/{VERSION}",
    })
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        _require_github_response(answer.geturl() or url)
        data = answer.read(limit + 1)
    if len(data) > limit:
        raise RuntimeError("the checksum file is too large")
    return data.decode("utf-8-sig", "replace")


def parse_checksum(text: str, filename: str) -> Optional[str]:
    """
    Finds the sha256 of `filename` in the text of a checksum file.

    Accepts the usual forms - a bare hash, `hash  file`, `hash *file`, with
    Windows or POSIX path separators - and ignores comments and blank lines.
    A bare hash is only trusted when there is exactly one of them, because
    with several there is no way to tell which file it belongs to.
    """
    bare: List[str] = []
    named = False
    wanted = os.path.basename(filename).lower()
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        digest = parts[0].lower()
        if not _HEX64.match(digest):
            continue
        if len(parts) == 1:
            bare.append(digest)
            continue
        named = True
        name = parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        if name == wanted:
            return digest
    if len(bare) == 1 and not named:
        return bare[0]
    return None


def read_checksum_beside(archive: str) -> Optional[str]:
    """Reads checksum.txt / SHA256SUMS sitting beside an archive, if any."""
    folder = os.path.dirname(os.path.abspath(archive))
    filename = os.path.basename(archive)
    for name in ("checksum.txt", "SHA256SUMS", "sha256sums.txt",
                 filename + ".sha256"):
        path = os.path.join(folder, name)
        try:
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as fh:
                data = fh.read(MAX_CHECKSUM_BYTES)
            digest = parse_checksum(
                data.decode("utf-8-sig", "replace"), filename)
            if digest:
                return digest
        except OSError:
            continue
    return None


def _checksum_from_release(release: dict, tag: str,
                           timeout: float) -> Optional[str]:
    """
    The sha256 published for the archive: the asset's digest when GitHub has
    it, otherwise a checksum.txt / SHA256SUMS asset of the same release.
    """
    filename = asset_name(tag)
    assets = [item for item in (release.get("assets") or [])
              if isinstance(item, dict)]
    for item in assets:
        if str(item.get("name") or "").lower() != filename.lower():
            continue
        digest = str(item.get("digest") or "").strip().lower()
        if digest.startswith("sha256:"):
            value = digest[len("sha256:"):]
            if _HEX64.match(value):
                return value
    for item in assets:
        name = str(item.get("name") or "").lower()
        if name not in ("checksum.txt", "sha256sums", "sha256sums.txt"):
            continue
        url = str(item.get("browser_download_url") or "").strip()
        if not url:
            continue
        try:
            text = _fetch_text(url, timeout)
        except (OSError, ValueError, RuntimeError, urllib.error.URLError,
                TimeoutError):
            continue
        digest = parse_checksum(text, filename)
        if digest:
            return digest
    return None


def _update_from_release(release: dict, repo: str,
                         timeout: float) -> Optional[Update]:
    """The Update a GitHub release describes, or None if it cannot be trusted."""
    tag = str(release.get("tag_name") or "").strip()
    if not tag or parse_version(tag) is None:
        return None
    url = ""
    for item in release.get("assets") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("name") or "").lower() != asset_name(tag).lower():
            continue
        url = str(item.get("browser_download_url") or "").strip()
        if url:
            break
    if not url:
        url = download_url(tag, repo)
    checksum = _checksum_from_release(release, tag, timeout)
    if not checksum:
        # A network update is not offered without something to check it
        # against: a self-updater must be able to tell that what it downloaded
        # is what was published.
        return None
    return Update(tag, url, checksum)


def _find_github_update(repo: str = REPO,
                        timeout: float = CHECK_TIMEOUT) -> Optional[Update]:
    release = _github_release(repo, timeout)
    if release is not None:
        return _update_from_release(release, repo, timeout)
    # The latest endpoint answered 404 (every release is a prerelease) or the
    # network failed; the list settles the first and is harmlessly empty for
    # the second.
    best: Optional[dict] = None
    best_version: Optional[tuple] = None
    for item in _github_all_releases(repo, timeout):
        tag = str(item.get("tag_name") or "").strip()
        version = parse_version(tag)
        if version is None:
            continue
        if best_version is None or version > best_version:
            best, best_version = item, version
    if best is None:
        return None
    return _update_from_release(best, repo, timeout)


def dummy_dir(base: Optional[str] = None) -> str:
    """The developer-only local update folder next to the program."""
    if base is not None:
        return base
    from ssc.paths import program_dir
    return os.path.join(program_dir(), DUMMY_DIR)


def find_dummy_update(base: Optional[str] = None) -> Optional[Update]:
    """
    Looks for a local archive in the `dummy_update` folder.

    The archive is named exactly like the GitHub asset, and checksum.txt (or
    SHA256SUMS) may sit beside it. The checksum is optional here: this source
    only exists in a developer build with the code switch turned on, and the
    archive is a file the developer put there.
    """
    folder = dummy_dir(base)
    if not os.path.isdir(folder):
        return None
    pattern = re.compile(
        r"^SampleScanner-(.+)-windows-portable\.zip$", re.IGNORECASE)
    best: Optional[Update] = None
    try:
        names = os.listdir(folder)
    except OSError:
        return None
    for name in names:
        match = pattern.match(name)
        if not match:
            continue
        tag = match.group(1).strip()
        if not tag or not is_newer(tag):
            continue
        if best is not None and _compare_tags(tag, best.tag) <= 0:
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        best = Update(tag, path, read_checksum_beside(path))
    return best


def find_update(repo: str = REPO, timeout: float = CHECK_TIMEOUT,
                include_dummy: Optional[bool] = None) -> Optional[Update]:
    """
    The newest newer version, from GitHub and - in developer mode - locally.

    Nothing here raises: a network that is not there is an ordinary answer, and
    the caller treats it as "nothing to offer".
    """
    if include_dummy is None:
        include_dummy = dummy_update
    candidates: List[Tuple[int, Update]] = []
    # if include_dummy:
    #     local = find_dummy_update()
    #     if local is not None and is_newer(local.tag):
    #         candidates.append((1, local))
    remote = _find_github_update(repo, timeout)
    if remote is not None and is_newer(remote.tag):
        candidates.append((0, remote))
    best: Optional[Update] = None
    best_priority = -1
    for priority, candidate in candidates:
        order = 0 if best is None else _compare_tags(candidate.tag, best.tag)
        # The local candidate wins a tie: in developer mode it is there
        # precisely to be tested in place of the published one.
        if best is None or order > 0 or (order == 0 and priority > best_priority):
            best, best_priority = candidate, priority
    return best


def sha256_file(path: str) -> str:
    """The sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: str, timeout: float = DOWNLOAD_TIMEOUT,
             progress: Optional[Callable[[int, int], None]] = None) -> str:
    """
    Fetches a release archive from GitHub to `dest`, saying how far it has got.

    The URL must be GitHub over https and the final redirect must stay on
    GitHub or its release CDN. The size is not always known - a server may
    answer without it - and then the progress is counted without a total, which
    the caller shows as a bar that cannot say how much is left. When the size
    is known the download is checked against it, so a connection that drops
    halfway is a failure rather than a truncated archive.
    """
    _require_github_url(url)
    request = urllib.request.Request(url, headers={
        "User-Agent": f"SampleScanner/{VERSION}",
    })
    done = 0
    total = 0
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        _require_github_response(answer.geturl() or url)
        total = int(answer.headers.get("Content-Length") or 0)
        if total > MAX_ARCHIVE_BYTES:
            raise RuntimeError(
                f"the update is too large: {total} bytes")
        with open(dest, "wb") as out:
            while True:
                chunk = answer.read(1 << 16)
                if not chunk:
                    break
                done += len(chunk)
                if done > MAX_ARCHIVE_BYTES:
                    raise RuntimeError("the update is too large")
                out.write(chunk)
                if progress is not None:
                    progress(done, total)
    if total and done != total:
        raise RuntimeError(f"download incomplete: {done} of {total} bytes")
    if done == 0:
        raise RuntimeError("the download was empty")
    return dest


def _copy_local(source: str, dest: str,
                progress: Optional[Callable[[int, int], None]] = None) -> str:
    """Copies a local developer archive to the update folder."""
    if _is_reparse(source):
        raise ValueError(f"the local update archive is a link: {source}")
    if not os.path.isfile(source):
        raise FileNotFoundError(f"the local update archive is missing: {source}")
    size = os.path.getsize(source)
    if size > MAX_ARCHIVE_BYTES:
        raise RuntimeError(f"the update is too large: {size} bytes")
    done = 0
    with open(source, "rb") as src, open(dest, "wb") as out:
        while True:
            chunk = src.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, size)
    if done != size:
        raise RuntimeError(f"copy incomplete: {done} of {size} bytes")
    return dest


def update_archive_path(tag: str, root: Optional[str] = None) -> str:
    """Where a download of that tag is written, inside our temp folder."""
    root = root or temp_root()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", tag) or "update"
    return os.path.join(root, f"download-{os.getpid()}-{safe}.zip")


def download_update(update: Update, dest: Optional[str] = None,
                    timeout: float = DOWNLOAD_TIMEOUT,
                    progress: Optional[Callable[[int, int], None]] = None
                    ) -> str:
    """
    Fetches (or copies) the archive of an update, checks it, and returns its path.

    The archive always ends up inside our private temporary folder, even the
    local developer one, so the updater only ever has to accept an archive from
    there. A bad checksum removes the file and fails the update.
    """
    root = temp_root()
    dest = os.path.abspath(dest or update_archive_path(update.tag, root))
    if not _inside(dest, root):
        raise ValueError("the update archive must be inside the update folder")
    if os.path.lexists(dest):
        try:
            os.remove(dest)
        except OSError:
            pass
    try:
        source = update.source
        if source.lower().startswith(("http://", "https://")):
            download(source, dest, timeout=timeout, progress=progress)
        else:
            _copy_local(source, dest, progress=progress)
        if not zipfile.is_zipfile(dest):
            raise RuntimeError("the downloaded file is not a valid archive")
        if update.checksum:
            actual = sha256_file(dest)
            if actual.lower() != update.checksum.lower():
                raise RuntimeError(
                    "the update archive does not match its checksum "
                    f"(expected {update.checksum}, got {actual})")
    except Exception:
        try:
            if os.path.isfile(dest) and not _is_reparse(dest):
                os.remove(dest)
        except OSError:
            pass
        raise
    return dest


# --------------------------------------------------------------------------- #
# The private temporary folder
# --------------------------------------------------------------------------- #

def temp_root() -> str:
    """
    The one folder under the system temporary directory that belongs to us.

    Everything an update downloads or unpacks lives inside it, and the cleanup
    never looks anywhere else. If something that is not a plain folder already
    stands at that path - a symlink, a junction, a file - the update refuses to
    use it rather than write through somebody else's link.
    """
    root = os.path.join(tempfile.gettempdir(), TEMP_ROOT_NAME)
    try:
        os.mkdir(root)
    except FileExistsError:
        pass
    except OSError as exc:
        raise RuntimeError(
            f"the update temporary path cannot be created: {root}") from exc
    if _is_reparse(root) or not os.path.isdir(root):
        raise RuntimeError(
            f"the update temporary path is not a plain folder: {root}")
    return root


def _new_temp_dir(prefix: str, root: Optional[str] = None) -> str:
    """A fresh uniquely named folder inside the update temporary folder."""
    root = root or temp_root()
    pid = os.getpid()
    for counter in range(1000):
        name = f"{prefix}-{pid}" + (f"-{counter}" if counter else "")
        path = os.path.join(root, name)
        if os.path.lexists(path):
            continue
        try:
            os.mkdir(path)
        except FileExistsError:
            continue
        return path
    raise RuntimeError("could not create a temporary update folder")


def _is_reparse(path: str) -> bool:
    """Whether the path is a symlink, junction or other reparse point."""
    try:
        if os.path.islink(path):
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return False


def _real(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _inside(path: str, root: str) -> bool:
    """Whether `path` is strictly inside `root`, after resolving links."""
    child = os.path.normcase(_real(path))
    parent = os.path.normcase(_real(root))
    return child.startswith(parent + os.sep) and child != parent


def _unlink_file(path: str) -> bool:
    try:
        os.unlink(path)
        return True
    except OSError:
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            os.unlink(path)
            return True
        except OSError:
            return False


def _remove_link(path: str) -> bool:
    """Removes a link itself, never what it points to."""
    try:
        if os.name == "nt" and os.path.isdir(path):
            os.rmdir(path)
        else:
            os.unlink(path)
        return True
    except OSError:
        try:
            os.unlink(path)
            return True
        except OSError:
            return False


def _remove_tree(path: str) -> bool:
    """
    Removes a folder tree without ever following a link out of it.

    shutil.rmtree on Windows can walk into a junction, so the tree is walked
    here: a reparse point is unlinked as a link, a real directory is entered,
    and a file is unlinked. The walk is iterative, so a deeply nested tree
    cannot exhaust the recursion limit.
    """
    if not os.path.lexists(path):
        return True
    if _is_reparse(path):
        return _remove_link(path)
    stack: List[Tuple[str, bool]] = [(path, False)]
    ok = True
    while stack:
        current, visited = stack.pop()
        if visited:
            try:
                os.rmdir(current)
            except OSError:
                ok = False
            continue
        try:
            with os.scandir(current) as scan:
                entries = list(scan)
        except OSError:
            ok = False
            continue
        stack.append((current, True))
        for entry in entries:
            child = entry.path
            try:
                is_link = entry.is_symlink()
            except OSError:
                is_link = True            # cannot tell: do not descend
            if _is_reparse(child) or is_link:
                if not _remove_link(child):
                    ok = False
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                is_dir = False
            if is_dir:
                stack.append((child, False))
            elif not _unlink_file(child):
                ok = False
    return ok


def _safe_rmtree(path: str, root: str) -> bool:
    """Removes a tree only when it is inside `root` and is not a link."""
    path = os.path.abspath(path)
    if not _inside(path, root) or _is_reparse(path):
        return False
    return _remove_tree(path)


def _write_owner_pid(folder: str, pid: int) -> None:
    try:
        with open(os.path.join(folder, "owner.pid"), "w",
                  encoding="ascii") as fh:
            fh.write(str(int(pid)))
    except OSError:
        pass


def _owner_alive(folder: str, fallback_pid: int) -> bool:
    pid = fallback_pid
    try:
        with open(os.path.join(folder, "owner.pid"),
                  encoding="ascii") as fh:
            text = fh.read(32).strip()
        if text.isdigit():
            pid = int(text)
    except OSError:
        pass
    return pid > 0 and _process_alive(pid)


def clean_update_temp(root: Optional[str] = None) -> int:
    """
    Removes what finished or interrupted updates left in our own temp folder.

    Only entries with our own names are touched: downloaded archives named
    `download-<pid>-<tag>.zip` and staging folders named `update-<pid>` or
    `apply-<pid>`. A staging folder belongs to the updater process that wrote
    its owner.pid; while that process is alive the folder is left alone. A
    download belongs to the process that fetched it and is left alone while
    that process is alive.
    """
    root = root or os.path.join(tempfile.gettempdir(), TEMP_ROOT_NAME)
    if _is_reparse(root) or not os.path.isdir(root):
        return 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    # A download is removed by the updater that used it when the update is over.
    # While an update is actually running - its staging folder has a live owner
    # - leave downloads alone too, in case a second copy of the program starts
    # and cleans while the updater has not opened its archive yet.
    active = False
    for name in names:
        staging = re.match(r"^(update|apply)-(\d+)(?:-\d+)?$", name)
        if not staging:
            continue
        path = os.path.join(root, name)
        if _is_reparse(path) or not os.path.isdir(path):
            continue
        if _owner_alive(path, int(staging.group(2))):
            active = True
            break
    removed = 0
    for name in names:
        path = os.path.join(root, name)
        download = re.match(r"^download-(\d+)-.+\.zip$", name, re.IGNORECASE)
        if download:
            if active:
                continue
            pid = int(download.group(1))
            if _process_alive(pid):
                continue
            if _is_reparse(path) or not os.path.isfile(path):
                continue
            if _unlink_file(path):
                removed += 1
            continue
        staging = re.match(r"^(update|apply)-(\d+)(?:-\d+)?$", name)
        if not staging:
            continue
        if _is_reparse(path) or not os.path.isdir(path):
            continue
        if _owner_alive(path, int(staging.group(2))):
            continue
        if _safe_rmtree(path, root):
            removed += 1
    try:
        os.rmdir(root)                 # only succeeds when it is empty
    except OSError:
        pass
    return removed


# --------------------------------------------------------------------------- #
# The archive
# --------------------------------------------------------------------------- #

def extract(zip_path: str, target: str,
            keep: Sequence[str] = KEEP_DIRS) -> List[str]:
    """
    The contents of the archive into the folder, and what was written.

    Only the part of the archive under the program's own folder is taken, and
    the folders in `keep` are left alone whatever the archive holds: they
    are the user's, not the program's.

    A path that climbs out of the folder, an absolute or drive-qualified path,
    and a symlink entry are refused or skipped rather than written: an archive
    is a stranger's writing until it has been looked at.
    """
    target = os.path.abspath(target)
    os.makedirs(target, exist_ok=True)
    real_target = _real(target)
    written: List[str] = []
    total = 0
    written_bytes = 0
    prefix = ARCHIVE_DIR + "/"
    with zipfile.ZipFile(zip_path) as archive:
        # Check every entry before writing anything: a bad path near the end
        # must not leave half an archive unpacked.
        plans: List[Tuple[zipfile.ZipInfo, List[str], bool]] = []
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix):]
            if not rel:
                continue
            if info.flag_bits & 0x1:
                raise ValueError(f"the archive is encrypted: {name}")
            if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
                raise ValueError(f"the archive holds an absolute path: {name}")
            parts = [part for part in rel.split("/")
                     if part not in ("", ".")]
            if ".." in parts:
                raise ValueError(f"the archive holds a path outside itself: {name}")
            if not parts:
                continue
            if len(parts) > MAX_PATH_PARTS:
                raise ValueError(f"the archive path is too deep: {name}")
            for part in parts:
                _check_part(part, name)
            if _is_keep_name(parts[0], keep):
                continue
            mode = info.external_attr >> 16
            if mode and stat.S_ISLNK(mode):
                continue                  # a link is not a file to write
            if mode:
                kind = stat.S_IFMT(mode)
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                    continue              # device, socket, fifo: not a file
            dest = os.path.join(target, *parts)
            if not _inside(dest, real_target):
                raise ValueError(f"the archive holds a path outside itself: {name}")
            is_dir = rel.endswith("/") or info.is_dir()
            if not is_dir:
                total += info.file_size
                if total > MAX_EXTRACT_BYTES:
                    raise RuntimeError("the archive is too large to unpack")
            plans.append((info, parts, is_dir))
        for info, parts, is_dir in plans:
            dest = os.path.join(target, *parts)
            if is_dir:
                os.makedirs(dest, exist_ok=True)
                continue
            if os.path.lexists(dest) and _is_reparse(dest):
                raise ValueError(
                    f"the archive would write through a link: {info.filename}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                with archive.open(info) as source, open(dest, "wb") as out:
                    # Read until EOF and count the bytes actually produced:
                    # the size in the zip directory can lie, and reading to
                    # the end is also what makes ZipExtFile check the CRC.
                    while True:
                        chunk = source.read(1 << 16)
                        if not chunk:
                            break
                        written_bytes += len(chunk)
                        if written_bytes > MAX_EXTRACT_BYTES:
                            raise RuntimeError(
                                "the archive unpacks to too much data")
                        out.write(chunk)
            except Exception:
                try:
                    os.remove(dest)
                except OSError:
                    pass
                raise
            written.append("/".join(parts))
    return written


# --------------------------------------------------------------------------- #
# Processes
# --------------------------------------------------------------------------- #

_kernel32 = None


def _load_kernel32():
    """The three kernel32 calls we need, with their argument types set."""
    from ctypes import wintypes
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.OpenProcess.argtypes = [
        wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.OpenProcess.restype = wintypes.HANDLE
    lib.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    lib.GetExitCodeProcess.restype = wintypes.BOOL
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    lib.CloseHandle.restype = wintypes.BOOL
    return lib


def _kernel32_lib():
    """The kernel32 handle, loaded once at import on Windows."""
    global _kernel32
    if _kernel32 is None:
        _kernel32 = _load_kernel32()
    return _kernel32


if os.name == "nt":
    _kernel32 = _load_kernel32()


def _process_alive(pid: int) -> bool:
    """
    Whether a process with that number is still running.

    Anything that cannot be checked is treated as alive, so that cleanup
    leaves a folder alone rather than deleting one an update may be using.
    """
    if pid <= 0 or os.name != "nt":
        return False
    try:
        from ctypes import wintypes
        kernel = _kernel32_lib()
        handle = kernel.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            if err == ERROR_INVALID_PARAMETER:
                return False
            return True               # access denied or unknown: be careful
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    except Exception:
        return True


def _wait_for_process(pid: int, timeout: float = 120.0) -> bool:
    """
    Waits until the process with that number is gone.

    The program that starts the update is still running while the update waits
    for it: it has the files of the program folder open, and they cannot be
    written over while it holds them. So the wait is not a courtesy, it is the
    whole point - without it the update writes over an exe that is running.

    Returns True only when the process is known to be gone. A timeout or a
    failure to check is False, and the caller must not apply the update then:
    writing over a running program is worse than not updating.
    """
    if pid <= 0 or os.name != "nt":
        return True
    try:
        from ctypes import wintypes
        end = time.monotonic() + timeout
        while True:
            try:
                kernel = _kernel32_lib()
                handle = kernel.OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if not handle:
                    err = ctypes.get_last_error()
                    if err == ERROR_INVALID_PARAMETER:
                        return True   # no such process: it is gone
                    if err == ERROR_ACCESS_DENIED:
                        return False  # cannot tell: do not update
                    return False
                try:
                    code = wintypes.DWORD()
                    if not kernel.GetExitCodeProcess(
                            handle, ctypes.byref(code)):
                        return False
                    if code.value != STILL_ACTIVE:
                        return True   # it has ended
                finally:
                    kernel.CloseHandle(handle)
            except Exception:
                return False
            if time.monotonic() >= end:
                return False
            time.sleep(0.2)
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Putting it in place
# --------------------------------------------------------------------------- #

def _same_file(one: str, two: str) -> bool:
    """Whether the two files are the same, so that the one on disk can be left."""
    try:
        if os.path.getsize(one) != os.path.getsize(two):
            return False
        with open(one, "rb") as a, open(two, "rb") as b:
            while True:
                x, y = a.read(1 << 20), b.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def _put_file(source: str, dest: str, target: str) -> bool:
    """
    Writes the new file over the old one atomically.

    The file is copied to a temporary name in the same folder and then moved
    over the old one with os.replace: if the copy fails halfway, the old file
    is still whole. The destination is checked to be inside the target folder
    again here, so a path that somehow got past extraction cannot escape.
    """
    dest = os.path.abspath(dest)
    if not _inside(dest, target):
        raise ValueError("the archive path leaves the program folder")
    rel = os.path.relpath(dest, os.path.abspath(target))
    if not rel or rel.startswith("..") or _is_keep_name(
            rel.replace("\\", "/").split("/")[0]):
        raise ValueError("the archive path targets a user folder")
    parent = os.path.dirname(dest)
    os.makedirs(parent, exist_ok=True)
    if not _inside(dest, target):
        raise ValueError("the archive path leaves the program folder")
    fd, tmp = tempfile.mkstemp(
        prefix=os.path.basename(dest) + ".new-", dir=parent)
    os.close(fd)
    try:
        shutil.copy2(source, tmp)
        _replace_file(tmp, dest)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return True


def _replace_file(source: str, dest: str, timeout: float = 5.0) -> None:
    """
    os.replace with a short retry: an antivirus may hold the old file open
    for a second or two. If it is still held at the end, the update fails
    cleanly rather than writing over a running program.
    """
    end = time.monotonic() + timeout
    while True:
        try:
            os.replace(source, dest)
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if not isinstance(exc, PermissionError) and winerror not in (5, 32):
                raise
            if time.monotonic() >= end:
                raise
            time.sleep(0.2)


def _validate_target(target: str, exe_path: str) -> str:
    """Checks that the target is a program folder and the exe is inside it."""
    target = os.path.abspath(target)
    if not os.path.isdir(target):
        raise ValueError(f"the update target is not a folder: {target}")
    if _is_reparse(target):
        raise ValueError(f"the update target is a link: {target}")
    exe = os.path.abspath(exe_path)
    if _is_reparse(exe):
        raise ValueError(f"the program exe is a link: {exe}")
    if not _inside(exe, target):
        raise ValueError("the program exe is outside the update target")
    if not os.path.isfile(exe):
        raise ValueError(f"the program exe does not exist: {exe}")
    return target


def _validate_archive(zip_path: str) -> str:
    """Checks that the archive is a zip in our private temporary folder."""
    path = os.path.abspath(zip_path)
    root = os.path.join(tempfile.gettempdir(), TEMP_ROOT_NAME)
    if not os.path.isfile(path):
        raise ValueError(f"the update archive does not exist: {path}")
    if not _inside(path, root):
        raise ValueError("the update archive is outside the update folder")
    if not path.lower().endswith(".zip"):
        raise ValueError("the update archive is not a zip file")
    if _is_reparse(path):
        raise ValueError("the update archive is a link")
    return path


def apply_update(zip_path: str, target: str, exe_path: str,
                 restart: bool = True) -> str:
    """
    Put the archive in place over the program that is running.

    Everything is unpacked into a folder of its own in our temporary folder
    first, so that a download that turns out to be broken leaves the program as
    it was rather than half replaced. A file that is already the right one is
    left alone: most of the hundred and something files of a build are the same
    libraries in every version, and a file that does not have to be written
    does not have to be moved aside either.

    Files that were there before and are not in the new archive are left alone.
    The program does not know what a person has put next to the exe - ffmpeg
    is the one that matters - and a file it cannot recognise is not its to
    delete.

    The version that was put in place is read out of the archive and returned:
    the number the program is running is not the number that was just written,
    and saying the wrong one would be the last thing it says.
    """
    target = _validate_target(target, exe_path)
    exe_path = os.path.abspath(exe_path)
    zip_path = _validate_archive(zip_path)
    root = temp_root()
    staging = _new_temp_dir("apply", root)
    version = "unknown"
    try:
        written = extract(zip_path, staging)
        if not written:
            raise RuntimeError("the archive holds nothing of the program")
        if os.path.basename(exe_path) not in written:
            raise RuntimeError("the archive does not hold the program exe")
        version = _version_of(staging)
        for rel in written:
            parts = rel.split("/")
            if not parts or _is_keep_name(parts[0]):
                continue
            source = os.path.join(staging, *parts)
            dest = os.path.join(target, *parts)
            if os.path.isfile(dest) and _same_file(source, dest):
                continue                     # already the right file
            _put_file(source, dest, target)
    finally:
        _safe_rmtree(staging, root)
    # the folders the program writes into are the user's: they are made if they
    # are not there, and are never emptied
    for name in KEEP_DIRS:
        os.makedirs(os.path.join(target, name), exist_ok=True)
    if restart:
        _start(exe_path, target)
    return version


def _version_of(folder: str) -> str:
    """The version the archive put in place, as its own VERSION.txt says it."""
    try:
        with open(os.path.join(folder, "VERSION.txt"), encoding="utf-8-sig") as f:
            return f.read().strip()
    except OSError:
        return "unknown"


def _start(exe: str, target: str) -> None:
    """
    Starts the program again, with a window of its own.

    In the new procedure the temporary folder is cleaned by scanning our own
    temp folder, so nothing needs to be passed through the environment. The
    old 0.3 variable is still cleared, so a stale value from a legacy update
    cannot make the new program remove the wrong thing.
    """
    flags = 0
    if os.name == "nt":
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP
                 | subprocess.DETACHED_PROCESS)
    env = dict(os.environ)
    env.pop(UPDATE_TEMP_ENV, None)
    subprocess.Popen([exe], cwd=target, env=env, creationflags=flags,
                     close_fds=True)


def spawn_updater(zip_path: str, target: str, exe_path: str,
                  wait_pid: int = 0) -> None:
    """
    Starts the NEW version from the archive as the updater.

    The archive is unpacked into a private folder in our temporary folder, and
    the exe inside it is started with the flag that says it is the updater and
    no window of its own: the person using the program is about to see the
    window close and come back, and a black console blinking in between is
    noise. That exe is the new version, so the writing is done by the new
    update procedure even though the window that started it is older.

    The archive and the target are checked here as well as in the updater: an
    update must not even start with an archive from outside our temp folder or
    a target that is not a program folder.
    """
    from ssc.launcher import UPDATE_FLAG
    root = temp_root()
    zip_path = _validate_archive(zip_path)
    target = _validate_target(target, exe_path)
    exe_path = os.path.abspath(exe_path)
    if wait_pid < 0:
        raise ValueError("invalid process id")
    staging = _new_temp_dir("update", root)
    try:
        written = extract(zip_path, staging)
        if not written:
            raise RuntimeError("the archive holds nothing of the program")
        updater_exe = os.path.join(staging, os.path.basename(exe_path))
        if not os.path.isfile(updater_exe):
            raise RuntimeError(
                "the archive does not hold the program exe "
                f"({os.path.basename(exe_path)})")
        command = [updater_exe, UPDATE_FLAG, zip_path, target, exe_path,
                   str(int(wait_pid))]
        env = dict(os.environ)
        env.pop(UPDATE_TEMP_ENV, None)
        flags = 0
        if os.name == "nt":
            flags = (subprocess.CREATE_NEW_PROCESS_GROUP
                     | subprocess.CREATE_NO_WINDOW)
        process = subprocess.Popen(
            command, cwd=staging, env=env, creationflags=flags,
            close_fds=True)
        _write_owner_pid(staging, process.pid)
    except Exception:
        _safe_rmtree(staging, root)
        raise


def apply_update_main(argv: Sequence[str]) -> int:
    """
    The entry point of the updater: it puts the archive in place and starts
    the program again.

    It answers with a number, as every entry point of this program does, and
    says what it did on the console - there is no window to say it in.

    The arguments are checked before anything is touched: the archive must be
    a zip inside our own temporary folder, the target must be a program folder,
    and the exe must be inside that target. The old 0.3 procedure passed the
    same first four arguments to its own updater copy, so the same form stays
    accepted.
    """
    if len(argv) < 3:
        print("usage: --apply-update <archive> <folder> <exe> [pid]")
        return 2
    zip_path, target, exe_path = argv[0], argv[1], argv[2]
    wait_pid = 0
    if len(argv) > 3:
        pid_text = str(argv[3])
        if not re.fullmatch(r"[0-9]+", pid_text):
            print("update failed: invalid process id")
            return 2
        wait_pid = int(pid_text)
    try:
        zip_path = _validate_archive(zip_path)
        target = _validate_target(target, exe_path)
        exe_path = os.path.abspath(exe_path)
    except Exception as exc:                         # noqa: BLE001 - reported
        print(f"update failed: {exc}")
        return 2
    if wait_pid and not _wait_for_process(wait_pid):
        print("update aborted: the previous process is still running")
        return 1
    try:
        version = apply_update(zip_path, target, exe_path)
    except Exception as exc:                         # noqa: BLE001 - reported
        print(f"update failed: {exc}")
        return 1
    finally:
        # The archive has been read and unpacked, and it is sixty megabytes of
        # somebody's disk. It was a temporary file and it goes back to being one.
        try:
            if os.path.isfile(zip_path) and not _is_reparse(zip_path):
                os.remove(zip_path)
        except OSError:
            pass
    print(f"updated to {version}")
    return 0


# --------------------------------------------------------------------------- #
# Cleanup of what older versions left behind
# --------------------------------------------------------------------------- #

def _is_our_copy(path: str, exe_name: str = "SampleScanner.exe") -> bool:
    """
    Whether a folder in the temporary directory is a copy of this program.

    The copy carries a mark inside it when it was made by a version that knew
    about marks; an older 0.3 copy carries no mark but holds the program exe
    itself. A folder that is neither is somebody else's and is left alone: the
    temporary directory belongs to the system, not to us.
    """
    if os.path.isfile(os.path.join(path, COPY_MARK)):
        return True
    try:
        names = os.listdir(path)
    except OSError:
        return False
    wanted = exe_name.lower()
    return any(name.lower() == wanted for name in names)


def clean_update_folders(base: Optional[str] = None,
                         exe_name: str = "SampleScanner.exe") -> int:
    """
    Removes temporary copies of the program left by the 0.3 update procedure.

    A copy whose update is going on RIGHT NOW is left alone: the folder is
    named after the process that made it, and that process is still alive while
    the update runs. A folder that is not a copy of this program is left alone
    as well.
    """
    base = base or tempfile.gettempdir()
    removed = 0
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    for name in names:
        if not name.startswith("sssc-update-"):
            continue
        path = os.path.join(base, name)
        if _is_reparse(path) or not os.path.isdir(path):
            continue
        pid = name[len("sssc-update-"):].split("-")[0]
        if pid.isdigit() and _process_alive(int(pid)):
            continue                    # an update is going on right now
        if not _is_our_copy(path, exe_name):
            continue                    # not ours: somebody else's folder
        if _safe_rmtree(path, base):
            removed += 1
    return removed


def clean_update_archives(base: Optional[str] = None) -> int:
    """
    Removes archives left in the temporary directory by the 0.3 procedure.

    Only the old naming pattern `SampleScanner-<tag>-update-<pid>.zip` is
    touched; the new procedure keeps its archives inside its own folder.
    """
    base = base or tempfile.gettempdir()
    removed = 0
    try:
        names = os.listdir(base)
    except OSError:
        return 0
    for name in names:
        match = re.match(
            r"^SampleScanner-(.+)-update-(\d+)\.zip$", name, re.IGNORECASE)
        if not match:
            continue
        if _process_alive(int(match.group(2))):
            continue                # a download is going on right now
        path = os.path.join(base, name)
        if _is_reparse(path) or not os.path.isfile(path):
            continue
        if _unlink_file(path):
            removed += 1
    return removed


def remove_update_temp(path: str) -> bool:
    """
    Removes the temporary copy named by a 0.3 update through the environment.

    The path is only used when it is a `sssc-update-<pid>` folder directly in
    the system temporary directory and holds this program's exe (or the mark
    older 0.4 copies carried). Anything else is left alone.
    """
    if not path:
        return False
    base = tempfile.gettempdir()
    target = os.path.abspath(path)
    if not _inside(target, base):
        return False
    name = os.path.basename(target.rstrip("\\/"))
    if not re.match(r"^sssc-update-\d+(?:-\d+)?$", name):
        return False
    if _is_reparse(target) or not os.path.isdir(target):
        return False
    if not _is_our_copy(target, "SampleScanner.exe"):
        return False
    return _safe_rmtree(target, base)
