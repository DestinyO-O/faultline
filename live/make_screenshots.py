"""生成真实运行截图（Windows 控制台窗口真抓图）。

做法：
  1. 写一个 .bat，设置 UTF-8、窗口尺寸、标题，然后跑 faultline 命令
  2. subprocess 以 CREATE_NEW_CONSOLE 启动一个真实 cmd 窗口
  3. 找到这个窗口，调整位置大小，置前
  4. 用 PIL.ImageGrab 抓屏幕上的窗口区域

这是真正的屏幕抓图（不是把 stdout 画成终端样式）。

本脚本生成 shot1 / shot2 / shot3 / shot5 / shot6 / shot7 / shot8 七张；
shot4 需要跑完整 verify.py（约 5 分钟，受限流影响），由 live/make_screenshot_verify.py
轮询到 5 个 PASS 后抓取。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import ctypes
import ctypes.wintypes as _wt

import win32con
import win32gui
from PIL import ImageGrab

# 这台机器是 150% DPI 缩放（逻辑分辨率 1280x720，物理 1920x1080）。
# 不声明 DPI 感知的话，GetWindowRect 返回逻辑坐标，而 ImageGrab 按物理像素截，
# 结果就是只抓到窗口左上角一块（实测图像被切掉一半）。
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)   # PER_MONITOR_AWARE
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class _COORD(ctypes.Structure):
    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]


class _CONSOLE_FONT_INFOEX(ctypes.Structure):
    _fields_ = [
        ("cbSize", _wt.ULONG),
        ("nFont", _wt.DWORD),
        ("dwFontSize", _COORD),
        ("FontFamily", _wt.UINT),
        ("FontWeight", _wt.UINT),
        ("FaceName", _wt.WCHAR * 32),
    ]


ROOT = Path(__file__).resolve().parent.parent          # faultline/
OUT = ROOT.parent / "00-投稿材料-Faultline-文章" / "figures" / "png"
OUT.mkdir(parents=True, exist_ok=True)


def _attach_console(k32, pid):
    """Attach 到 pid 的控制台并返回 CONOUT$ 句柄（失败返回 None）。"""
    k32.AttachConsole.argtypes = [ctypes.wintypes.DWORD]
    k32.AttachConsole.restype = ctypes.wintypes.BOOL
    k32.CreateFileW.argtypes = [
        ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
        ctypes.c_void_p, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
        ctypes.wintypes.HANDLE,
    ]
    k32.CreateFileW.restype = ctypes.wintypes.HANDLE
    k32.FreeConsole.restype = ctypes.wintypes.BOOL
    k32.FreeConsole()
    if not k32.AttachConsole(pid):
        return None
    return k32.CreateFileW("CONOUT$", 0xC0000000, 3, None, 3, 0, None)


def set_console_font(pid: int, height: int = 13) -> bool:
    """把新开的 cmd 窗口字号调小，让 47 行输出能装进窗口。

    这台机器逻辑分辨率 1280x720（150% DPI），窗口默认字号下只能显示约 30 行。
    字号调成 13px 后可以显示 60+ 行。

    注意：AttachConsole 之后必须用 CreateFileW("CONOUT$") 拿句柄，
    GetStdHandle 在这里返回的是旧句柄（SetCurrentConsoleFontEx 报 err 6）。
    另外 ctypes 必须显式设置 restype，否则 64 位 HANDLE 会被截成 32 位。
    """
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetCurrentConsoleFontEx.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.BOOL, ctypes.c_void_p]
    k32.SetCurrentConsoleFontEx.restype = ctypes.wintypes.BOOL

    handle = _attach_console(k32, pid)
    if handle is None:
        return False
    info = _CONSOLE_FONT_INFOEX()
    info.cbSize = ctypes.sizeof(info)
    info.dwFontSize.X = 0
    info.dwFontSize.Y = height
    info.FontFamily = 0x36
    info.FontWeight = 400
    info.FaceName = "Consolas"
    ok = k32.SetCurrentConsoleFontEx(handle, False, ctypes.byref(info))
    k32.CloseHandle(handle)
    k32.FreeConsole()
    return bool(ok)


def scroll_to_top(pid: int) -> bool:
    """把控制台视图滚到「第一行有内容的位置」。

    命令跑完后控制台停在底部（输出 47 行，窗口约 60 行时可以看到全部；
    但缓冲区 200 行里内容从第 0 行开始，窗口却在最底下）。
    必须先找到第一行非空文本，再把窗口的 Top 设成它，否则：
      - 不滚动：顶部 9 行（事故动作）看不到
      - 滚到第 0 行：若内容不在第 0 行，整个窗口是黑的（实测踩过这个坑）
    """
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetConsoleScreenBufferInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.c_void_p]
    k32.GetConsoleScreenBufferInfo.restype = ctypes.wintypes.BOOL
    k32.SetConsoleWindowInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.BOOL, ctypes.c_void_p]
    k32.SetConsoleWindowInfo.restype = ctypes.wintypes.BOOL

    class SMALL_RECT(ctypes.Structure):
        _fields_ = [("Left", ctypes.c_short), ("Top", ctypes.c_short),
                    ("Right", ctypes.c_short), ("Bottom", ctypes.c_short)]
    class COORD(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]
    class CSBI(ctypes.Structure):
        _fields_ = [("dwSize", COORD), ("dwCursorPosition", COORD),
                    ("wAttributes", ctypes.wintypes.WORD),
                    ("srWindow", SMALL_RECT), ("dwMaximumWindowSize", COORD)]

    k32.ReadConsoleOutputCharacterW.argtypes = [
        ctypes.wintypes.HANDLE, ctypes.wintypes.LPWSTR, ctypes.wintypes.DWORD,
        COORD, ctypes.POINTER(ctypes.wintypes.DWORD),
    ]
    k32.ReadConsoleOutputCharacterW.restype = ctypes.wintypes.BOOL

    handle = _attach_console(k32, pid)
    if handle is None:
        return False

    info = CSBI()
    if not k32.GetConsoleScreenBufferInfo(handle, ctypes.byref(info)):
        k32.CloseHandle(handle); k32.FreeConsole(); return False

    buf = ctypes.create_unicode_buffer(info.dwSize.X + 1)
    first = None
    for y in range(info.dwSize.Y):
        n = ctypes.wintypes.DWORD(0)
        ok = k32.ReadConsoleOutputCharacterW(
            handle, buf, info.dwSize.X, COORD(0, y), ctypes.byref(n)
        )
        if ok and buf.value.strip():
            first = y
            break

    ok2 = False
    if first is not None:
        sr = info.srWindow
        height = sr.Bottom - sr.Top
        top = min(first, max(0, info.dwSize.Y - height - 1))
        sr.Top = top
        sr.Bottom = top + height
        ok2 = bool(k32.SetConsoleWindowInfo(handle, True, ctypes.byref(sr)))

    k32.CloseHandle(handle)
    k32.FreeConsole()
    return ok2


SHOTS = [
    ("shot1_attr_poisoned", "faultline_shot1",
     r'python -m faultline.cli attribute live/trace_live_poisoned.jsonl --no-color', 60),
    ("shot2_attr_clean", "faultline_shot2",
     r'python -m faultline.cli attribute live/trace_live_clean.jsonl --no-color' + chr(10) + 'echo exit=%ERRORLEVEL%', 60),
    ("shot3_bench", "faultline_shot3",
     r'python -m faultline.cli bench --per-layer 10 --seed 1', 48),
    ("shot5_layers", "faultline_shot5",
     r'python -m faultline.cli layers', 40),
    ("shot6_trace_poisoned", "faultline_shot6",
     r'python live/show_trace.py live/trace_live_poisoned.jsonl', 60),
    ("shot7_trace_clean", "faultline_shot7",
     r'python live/show_trace.py live/trace_live_clean.jsonl', 60),
    ("shot8_impact_table", "faultline_shot8",
     r'python live/impact_stats.py', 60),
]


def make_bat(title: str, cmd: str, lines: int) -> Path:
    bat = ROOT / f"_{title}.bat"
    content = (
        "@echo off\r\n"
        "chcp 65001>nul\r\n"
        f"title {title}\r\n"
        "mode con cols=130 lines=200\r\n"
        f"cd /d {ROOT}\r\n"
        + cmd.replace("\n", "\r\n") + "\r\n"
    )
    bat.write_text(content, encoding="utf-8")
    return bat


def find_window(title: str) -> int:
    hits: list[int] = []

    def cb(hwnd, acc):
        if not win32gui.IsWindowVisible(hwnd):
            return
        if win32gui.GetClassName(hwnd) != "ConsoleWindowClass":
            return
        if title in win32gui.GetWindowText(hwnd):
            acc.append(hwnd)

    win32gui.EnumWindows(cb, hits)
    return hits[0] if hits else 0


def capture(name: str, title: str, cmd: str, lines: int) -> bool:
    bat = make_bat(title, cmd, lines)
    proc = subprocess.Popen(
        ["cmd.exe", "/k", str(bat)],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    # 等命令跑完（faultline 纯本地，一般 <3s；留足余量）
    time.sleep(7)

    hwnd = find_window(title)
    if not hwnd:
        print(f"  [FAIL] {name}: 没找到窗口")
        proc.kill()
        return False

    # 把字号调小，否则 47 行装不下（逻辑屏幕只有 1280x720）
    try:
        import win32process
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        set_console_font(pid, 12)
    except Exception as exc:
        print("    set_console_font 失败:", exc)

    # 置顶（HWND_TOPMOST）+ 固定位置尺寸，避免被别的窗口挡住
    win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 5, 5, 1600, 1050, win32con.SWP_SHOWWINDOW)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(1.5)

    # 滚到顶部，否则前 9 行（事故动作）会被滚出视野
    try:
        _, pid2 = win32process.GetWindowThreadProcessId(hwnd)
        scroll_to_top(pid2)
    except Exception as exc:
        print("    scroll_to_top 失败:", exc)
    time.sleep(0.5)

    rect = win32gui.GetWindowRect(hwnd)
    img = ImageGrab.grab(bbox=rect)
    out = OUT / f"{name}.png"
    img.save(out)
    print(f"  [OK] {name}.png  {img.size}")

    # 取消置顶
    try:
        win32gui.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0,
                              win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
    except Exception:
        pass

    # 关掉这个窗口
    try:
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except Exception:
        pass
    proc.kill()
    # 删掉临时 bat
    try:
        bat.unlink()
    except OSError:
        pass
    time.sleep(1.0)
    return True


def main() -> int:
    ok = 0
    for name, title, cmd, lines in SHOTS:
        if capture(name, title, cmd, lines):
            ok += 1
    print(f"\n{ok}/{len(SHOTS)} 张")
    return 0 if ok == len(SHOTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
