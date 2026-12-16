"""重拍 shot3（去弹窗），并跑完整 verify.py 拿 5 个 PASS 的 shot4。

为什么单独做：
  - shot3 上一版右下角混进了一个 IM 弹窗 → 重拍一次即可。
  - shot4 要跑完整 verify（真的调 LLM 重放两次，受限流影响约 4-6 分钟），
    而 make_screenshots 的等待只有 7 秒。这里改成「轮询缓冲区，等到 5 个 PASS
    出现再截图」。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as _wt
import subprocess
import sys
import time
from pathlib import Path

import win32con
import win32gui
import win32process
from PIL import ImageGrab

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_screenshots as M  # noqa: E402

ROOT = M.ROOT
OUT = M.OUT


class _RECT(ctypes.Structure):
    _fields_ = [("Left", ctypes.c_long), ("Top", ctypes.c_long),
                ("Right", ctypes.c_long), ("Bottom", ctypes.c_long)]
class _COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]
class _CSBI(ctypes.Structure):
    _fields_ = [("dwSize", _COORD), ("dwCursorPosition", _COORD),
                ("wAttributes", _wt.WORD), ("srWindow", _RECT),
                ("dwMaximumWindowSize", _COORD)]
class _SMALL_RECT(ctypes.Structure):
    _fields_ = [("Left", ctypes.c_short), ("Top", ctypes.c_short),
                ("Right", ctypes.c_short), ("Bottom", ctypes.c_short)]


def read_buffer_lines(pid: int) -> list[str]:
    """读出该控制台缓冲区所有内容行。"""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.AttachConsole.argtypes = [_wt.DWORD]; k32.AttachConsole.restype = _wt.BOOL
    k32.CreateFileW.argtypes = [_wt.LPCWSTR, _wt.DWORD, _wt.DWORD, ctypes.c_void_p,
                                _wt.DWORD, _wt.DWORD, _wt.HANDLE]
    k32.CreateFileW.restype = _wt.HANDLE
    k32.GetConsoleScreenBufferInfo.argtypes = [_wt.HANDLE, ctypes.c_void_p]
    k32.GetConsoleScreenBufferInfo.restype = _wt.BOOL
    k32.ReadConsoleOutputCharacterW.argtypes = [_wt.HANDLE, _wt.LPWSTR, _wt.DWORD,
                                                _COORD, ctypes.POINTER(_wt.DWORD)]
    k32.ReadConsoleOutputCharacterW.restype = _wt.BOOL
    k32.CloseHandle.argtypes = [_wt.HANDLE]; k32.FreeConsole.restype = _wt.BOOL

    k32.FreeConsole()
    if not k32.AttachConsole(pid):
        return []
    h = k32.CreateFileW("CONOUT$", 0xC0000000, 3, None, 3, 0, None)
    info = _CSBI()
    if not k32.GetConsoleScreenBufferInfo(h, ctypes.byref(info)):
        k32.CloseHandle(h); k32.FreeConsole(); return []
    buf = ctypes.create_unicode_buffer(info.dwSize.X + 1)
    lines = []
    for y in range(info.dwSize.Y):
        n = _wt.DWORD(0)
        ok = k32.ReadConsoleOutputCharacterW(h, buf, info.dwSize.X, _COORD(0, y), ctypes.byref(n))
        if ok and buf.value.strip():
            lines.append(buf.value)
    k32.CloseHandle(h); k32.FreeConsole()
    return lines


def shot3_retake() -> None:
    """重拍 bench（去弹窗）。"""
    name, title, cmd, lines = M.SHOTS[2]
    bat = M.make_bat(title, cmd, lines)
    p = subprocess.Popen(["cmd.exe", "/k", str(bat)], creationflags=subprocess.CREATE_NEW_CONSOLE)
    time.sleep(7)
    hwnd = M.find_window(title)
    if not hwnd:
        print("  shot3: no window"); return
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    M.set_console_font(pid, 12)
    win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 5, 5, 1600, 1050, win32con.SWP_SHOWWINDOW)
    time.sleep(1.5)
    M.scroll_to_top(pid)
    time.sleep(0.5)
    r = win32gui.GetWindowRect(hwnd)
    ImageGrab.grab(bbox=r).save(OUT / f"{name}.png")
    print(f"  [OK] {name}.png retaken")
    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    p.kill(); time.sleep(1)


def shot4_full() -> None:
    """跑完整 verify.py，等 5 个 PASS 出现再截图。"""
    title = "faultline_shot4"
    bat = M.make_bat(title, r"python live/verify.py", 48)
    p = subprocess.Popen(["cmd.exe", "/k", str(bat)], creationflags=subprocess.CREATE_NEW_CONSOLE)

    hwnd = 0
    for _ in range(30):
        time.sleep(2)
        hwnd = M.find_window(title)
        if hwnd:
            break
    if not hwnd:
        print("  shot4: no window"); return

    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    M.set_console_font(pid, 12)
    win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 5, 5, 1600, 1050, win32con.SWP_SHOWWINDOW)
    time.sleep(1.5)

    deadline = time.time() + 900
    pass_count = 0
    while time.time() < deadline:
        lines = read_buffer_lines(pid)
        text = "\n".join(lines)
        pass_count = text.count("PASS ")
        print(f"    ... {len(lines)} 行, PASS×{pass_count}")
        if pass_count >= 5:
            break
        time.sleep(20)

    if pass_count < 5:
        print("  shot4: 超时，只见到", pass_count, "个 PASS")

    M.scroll_to_top(pid)
    time.sleep(0.5)
    r = win32gui.GetWindowRect(hwnd)
    ImageGrab.grab(bbox=r).save(OUT / "shot4_verify.png")
    print("  [OK] shot4_verify.png  PASS×", pass_count)
    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    p.kill()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "3"):
        shot3_retake()
    if which in ("all", "4"):
        shot4_full()
