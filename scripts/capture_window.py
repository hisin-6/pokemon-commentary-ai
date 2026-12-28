"""タイトルを指定した窓だけを画像に保存する（WSL から GUI の表示を確認する用）。

使い方（WSL のプロジェクト直下から。Windows の Python で動かす）:
    venv/Scripts/python.exe -X utf8 scripts/capture_window.py --title 試合ランチャー --out logs/launcher.png

- 画面全体は撮らない。ほかの窓に隠れていても、その窓の中身だけを撮る
- 窓が出るまで --wait 秒待つ。見つからなければ終了コード1、撮影に失敗したら2
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

from PIL import Image

_PW_RENDERFULLCONTENT = 2


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


def _load_api():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                                ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
    return user32, gdi32


def capture(user32, gdi32, hwnd) -> Image.Image | None:
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    screen_dc = user32.GetDC(None)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bitmap = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
    previous = gdi32.SelectObject(mem_dc, bitmap)
    try:
        printed = user32.PrintWindow(hwnd, mem_dc, _PW_RENDERFULLCONTENT)
        gdi32.SelectObject(mem_dc, previous)
        header = _BitmapInfoHeader(ctypes.sizeof(_BitmapInfoHeader), width, -height, 1, 32)
        buffer = ctypes.create_string_buffer(width * height * 4)
        lines = gdi32.GetDIBits(mem_dc, bitmap, 0, height, buffer, ctypes.byref(header), 0)
        if not printed or lines != height:
            return None
        return Image.frombuffer("RGB", (width, height), buffer, "raw", "BGRX", 0, 1).copy()
    finally:
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(None, screen_dc)


def main() -> int:
    parser = argparse.ArgumentParser(description="タイトルを指定した窓だけを画像に保存する")
    parser.add_argument("--title", required=True, help="窓のタイトル（完全一致）")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--wait", type=float, default=15.0, help="窓が出るまで待つ秒数")
    args = parser.parse_args()

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    user32, gdi32 = _load_api()
    deadline = time.monotonic() + args.wait
    while not (hwnd := user32.FindWindowW(None, args.title)):
        if time.monotonic() >= deadline:
            print(f"窓が見つかりません: {args.title}", file=sys.stderr)
            return 1
        time.sleep(0.3)
    if user32.IsIconic(hwnd):
        print("窓が最小化されています。元に戻してから撮ってください", file=sys.stderr)
        return 2
    image = capture(user32, gdi32, hwnd)
    if image is None:
        print("撮影に失敗しました", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"保存: {args.out} {image.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
