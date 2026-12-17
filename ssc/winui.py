"""
The two things the window asks the system for that tkinter cannot do itself:
picking several folders in one dialog, and accepting files and folders dropped
from the file manager.

Both are Windows-only, and both are written against the system interfaces with
ctypes, so nothing is added to requirements.txt: on another system the folder
picker returns None (the caller falls back to the one-folder dialog it has
always had) and the window simply does not accept drops.

Why a dialog of its own for folders: tkinter's askdirectory opens the shell's
"select folder" dialog, which stops at one folder, while the same shell dialog
opened with FOS_ALLOWMULTISELECT hands back a list. Why WM_DROPFILES for the
drop: Tk on Windows has one window per toplevel, so a drop anywhere in the form
arrives at that one window, and the caller is told where it landed and decides
which list the paths belong to.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Callable, List, Optional

# Whether this build can accept files dropped on its window. The window says so
# under the lists only when it can.
DROPS_AVAILABLE = sys.platform == "win32"

if sys.platform == "win32":
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    _ole32 = ctypes.WinDLL("ole32", use_last_error=True)

    _LRESULT = ctypes.c_ssize_t
    _HRESULT = ctypes.c_long

    # Every call below passes window handles and pointers, and those are wider
    # than an int: the prototypes are told once, here, so that no call can
    # quietly cut one of them in half.
    _user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    _user32.GetAncestor.restype = ctypes.c_void_p
    _user32.ClientToScreen.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(wintypes.POINT)]
    _user32.ClientToScreen.restype = wintypes.BOOL
    _user32.CallWindowProcW.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_uint, ctypes.c_size_t,
                                        ctypes.c_ssize_t]
    _user32.CallWindowProcW.restype = _LRESULT

    # 32-bit Windows has no SetWindowLongPtrW: the pointer-sized call is the
    # plain one there, and the argument types stay the same
    _set_window_proc = (getattr(_user32, "SetWindowLongPtrW", None)
                        or _user32.SetWindowLongW)
    _set_window_proc.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p]
    _set_window_proc.restype = ctypes.c_void_p

    _shell32.DragAcceptFiles.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    _shell32.DragAcceptFiles.restype = None
    _shell32.DragQueryFileW.argtypes = [wintypes.HANDLE, wintypes.UINT,
                                        wintypes.LPWSTR, wintypes.UINT]
    _shell32.DragQueryFileW.restype = wintypes.UINT
    _shell32.DragQueryPoint.argtypes = [wintypes.HANDLE,
                                        ctypes.POINTER(wintypes.POINT)]
    _shell32.DragQueryPoint.restype = wintypes.BOOL
    _shell32.DragFinish.argtypes = [wintypes.HANDLE]
    _shell32.DragFinish.restype = None
    _ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    _ole32.CoTaskMemFree.restype = None

    # IFileDialog, after the three IUnknown entries
    _SHOW = 3
    _SET_OPTIONS = 9
    _GET_OPTIONS = 10
    _SET_FOLDER = 12
    _SET_TITLE = 17
    _RELEASE = 2

    # IFileOpenDialog, after the IFileDialog entries
    _GET_RESULTS = 27

    # IShellItemArray, after IUnknown
    _GET_COUNT = 7
    _GET_ITEM_AT = 8

    # IShellItem, after IUnknown
    _GET_DISPLAY_NAME = 5

    _CLSID_FILE_OPEN_DIALOG = "{DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}"
    _IID_FILE_OPEN_DIALOG = "{D57C7288-D4AD-4768-BE02-9D969532D960}"
    _IID_SHELL_ITEM = "{43826D1E-E718-42EE-BC55-A1E261C37BFE}"

    _SIGDN_FILESYSPATH = 0x80058000
    _CLSCTX_INPROC_SERVER = 1
    _S_OK = 0
    _CANCELLED = 0x800704C7

    _FOS_PICKFOLDERS = 0x20
    _FOS_FORCEFILESYSTEM = 0x40
    _FOS_ALLOWMULTISELECT = 0x200
    _FOS_PATHMUSTEXIST = 0x800

    _FOLDER_TITLE = "Pick one or more folders"

    _WM_DROPFILES = 0x0233
    _GWL_WNDPROC = -4
    _GA_ROOT = 2

    _WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, ctypes.c_void_p, ctypes.c_uint,
                                  ctypes.c_size_t, ctypes.c_ssize_t)


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text: str) -> "_GUID":
    value = _GUID()
    if _ole32.CLSIDFromString(ctypes.c_wchar_p(text),
                              ctypes.byref(value)) < 0:
        raise OSError("cannot read a GUID")
    return value


def _method(ptr, index: int, restype, *argtypes):
    """One entry of a COM interface, as the callable that calls it."""
    table = ctypes.cast(ptr,
                        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))
                        ).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(table[index])


def _release(ptr) -> None:
    if ptr and ptr.value:
        _method(ptr, _RELEASE, ctypes.c_ulong)(ptr)


class _ComApartment:
    """
    COM for the time of one dialog.

    The window's thread is not guaranteed to have COM set up, and a dialog
    created without it fails in a way that says nothing. S_FALSE means somebody
    else owns the setup, and then uninitialising here would be taking it away.
    """

    def __init__(self) -> None:
        code = _ole32.CoInitialize(None)
        if code < 0:
            raise OSError("COM is not available")
        self.owned = code == _S_OK

    def __enter__(self) -> "_ComApartment":
        return self

    def __exit__(self, *_exc) -> bool:
        if self.owned:
            _ole32.CoUninitialize()
        return False


def _window_handle(widget) -> ctypes.c_void_p:
    """The window the system knows a toplevel by, not Tk's inner one."""
    handle = ctypes.c_void_p(int(widget.winfo_id()))
    root = _user32.GetAncestor(handle, _GA_ROOT)
    return ctypes.c_void_p(root or handle.value)


def _shell_item(path: str):
    item = ctypes.c_void_p()
    code = _shell32.SHCreateItemFromParsingName(
        ctypes.c_wchar_p(path), None,
        ctypes.byref(_guid(_IID_SHELL_ITEM)), ctypes.byref(item))
    if code < 0 or not item.value:
        return None
    return item


def _configure(dialog, initialdir: str) -> None:
    options = ctypes.c_uint32()
    if _method(dialog, _GET_OPTIONS, _HRESULT,
               ctypes.POINTER(ctypes.c_uint32))(
                   dialog, ctypes.byref(options)) < 0:
        raise OSError("cannot read the dialog options")
    flags = (options.value | _FOS_PICKFOLDERS | _FOS_ALLOWMULTISELECT
             | _FOS_FORCEFILESYSTEM | _FOS_PATHMUSTEXIST)
    if _method(dialog, _SET_OPTIONS, _HRESULT, ctypes.c_uint32)(
            dialog, flags) < 0:
        raise OSError("cannot set the dialog options")
    _method(dialog, _SET_TITLE, _HRESULT, ctypes.c_wchar_p)(
        dialog, _FOLDER_TITLE)
    folder = _shell_item(initialdir) if initialdir else None
    if folder is not None:
        try:
            _method(dialog, _SET_FOLDER, _HRESULT, ctypes.c_void_p)(
                dialog, folder)
        finally:
            _release(folder)


def _display_name(item) -> str:
    text = ctypes.c_wchar_p()
    code = _method(item, _GET_DISPLAY_NAME, _HRESULT, ctypes.c_uint32,
                   ctypes.POINTER(ctypes.c_wchar_p))(
                       item, _SIGDN_FILESYSPATH, ctypes.byref(text))
    if code < 0:
        return ""
    try:
        return text.value or ""
    finally:
        _ole32.CoTaskMemFree(ctypes.cast(text, ctypes.c_void_p))


def _picked_paths(dialog) -> List[str]:
    results = ctypes.c_void_p()
    if _method(dialog, _GET_RESULTS, _HRESULT,
               ctypes.POINTER(ctypes.c_void_p))(
                   dialog, ctypes.byref(results)) < 0:
        raise OSError("the dialog returned nothing")
    try:
        count = ctypes.c_uint32()
        if _method(results, _GET_COUNT, _HRESULT,
                   ctypes.POINTER(ctypes.c_uint32))(
                       results, ctypes.byref(count)) < 0:
            raise OSError("cannot count the picked folders")
        paths: List[str] = []
        for index in range(count.value):
            item = ctypes.c_void_p()
            if _method(results, _GET_ITEM_AT, _HRESULT, ctypes.c_uint32,
                       ctypes.POINTER(ctypes.c_void_p))(
                           results, index, ctypes.byref(item)) < 0:
                continue
            try:
                name = _display_name(item)
                if name:
                    paths.append(name)
            finally:
                _release(item)
        return paths
    finally:
        _release(results)


def _pick_folders_windows(parent, initialdir: str) -> Optional[List[str]]:
    with _ComApartment():
        dialog = ctypes.c_void_p()
        code = _ole32.CoCreateInstance(
            ctypes.byref(_guid(_CLSID_FILE_OPEN_DIALOG)), None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(_guid(_IID_FILE_OPEN_DIALOG)),
            ctypes.byref(dialog))
        if code < 0 or not dialog.value:
            raise OSError("cannot create the folder dialog")
        try:
            _configure(dialog, initialdir)
            result = _method(dialog, _SHOW, _HRESULT, ctypes.c_void_p)(
                dialog, _window_handle(parent))
            if result < 0:
                if (result & 0xFFFFFFFF) == _CANCELLED:
                    return []
                raise OSError("the folder dialog failed")
            return _picked_paths(dialog)
        finally:
            _release(dialog)


def pick_folders(parent, initialdir: str = "") -> Optional[List[str]]:
    """
    Asks for folders and returns the paths picked, as many as the person chose.

    None means this system cannot offer a folder dialog with several folders in
    it (or it failed): the caller then falls back to the one-folder dialog.
    Cancelling is an empty list, not None.
    """
    if sys.platform != "win32":
        return None
    try:
        return _pick_folders_windows(parent, initialdir)
    except Exception:
        return None


class _DropTarget:
    """
    Files and folders dropped on one window.

    Windows sends WM_DROPFILES only to a window that asked for drops, and it
    sends it with the point of the drop in that window's client area. `resolve`
    turns those screen coordinates into whatever should receive the paths (or
    None to refuse the drop); the window itself is not divided into child
    windows by Tk, so this is the only thing that can tell the lists apart.
    """

    def __init__(self, toplevel,
                 resolve: Callable[[int, int], Optional[Callable]]):
        self.handle = _window_handle(toplevel)
        self.resolve = resolve
        # the callback must outlive this object, and the old proc must be kept:
        # every other message still belongs to Tk
        self._proc = _WNDPROC(self._message)
        self._old = _set_window_proc(self.handle, _GWL_WNDPROC,
                                     ctypes.cast(self._proc,
                                                 ctypes.c_void_p))
        if not self._old:
            raise OSError("cannot hook the window")
        _shell32.DragAcceptFiles(self.handle, True)

    def _message(self, hwnd, message, wparam, lparam):
        if message == _WM_DROPFILES:
            try:
                self._dropped(wparam)
            except Exception:
                pass
            return 0
        return _user32.CallWindowProcW(self._old, hwnd, message, wparam,
                                       lparam)

    def _dropped(self, hdrop) -> None:
        paths: List[str] = []
        count = _shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
        for index in range(count):
            length = _shell32.DragQueryFileW(hdrop, index, None, 0)
            buffer = ctypes.create_unicode_buffer(length + 1)
            _shell32.DragQueryFileW(hdrop, index, buffer, length + 1)
            paths.append(buffer.value)
        point = wintypes.POINT()
        _shell32.DragQueryPoint(hdrop, ctypes.byref(point))
        _shell32.DragFinish(hdrop)
        _user32.ClientToScreen(self.handle, ctypes.byref(point))
        target = self.resolve(point.x, point.y)
        if target is not None and paths:
            target(paths)


def enable_file_drop(
        toplevel,
        resolve: Callable[[int, int], Optional[Callable]]) -> Optional[object]:
    """
    Makes a window accept files and folders dropped on it, Windows only.

    Returns the object that holds the hook, or None when drops are not
    available here - the caller does not have to care which.
    """
    if sys.platform != "win32":
        return None
    try:
        return _DropTarget(toplevel, resolve)
    except Exception:
        return None

