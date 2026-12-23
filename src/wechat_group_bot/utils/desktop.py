"""检测 Windows 桌面当前能否接收发送操作（屏幕开着、会话没锁屏）。

熄屏或锁屏时：往微信输入框粘贴会失败（UIA 读回为空）、按坐标点击会点到锁屏界面（不属于微信进程）、
截图会报 screen grab failed。这三条都在 the wechatauto 库内部发生，异常传到接入层时已经变成
send_failed。这里在发送前先检查，发送流程可以等桌面恢复后再发，而不是丢一条回复。
"""
from __future__ import annotations

import sys

# 非 Windows（或在别处运行）不做检查：这些能力只有 Windows 上的微信客户端才有
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _user32.OpenInputDesktop.restype = wintypes.HANDLE
    _user32.CloseDesktop.argtypes = [wintypes.HANDLE]
    _user32.CloseDesktop.restype = wintypes.BOOL
    _user32.GetUserObjectInformationW.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    _user32.GetUserObjectInformationW.restype = wintypes.BOOL

    _UOI_NAME = 2
    _DESKTOP_READOBJECTS = 0x0001


def _input_desktop_is_default() -> bool:
    """当前接收输入的桌面是不是交互桌面「Default」。

    锁屏时输入桌面是「Winlogon」（或别的桌面），此时往微信窗口发送会被锁屏挡住；
    取不到输入桌面（进程没有桌面访问权限、会话已断开）也按不可用处理。
    """
    desktop = _user32.OpenInputDesktop(0, False, _DESKTOP_READOBJECTS)
    if not desktop:
        return False
    try:
        buffer = ctypes.create_unicode_buffer(256)
        needed = wintypes.DWORD(0)
        if not _user32.GetUserObjectInformationW(desktop, _UOI_NAME, buffer, ctypes.sizeof(buffer), ctypes.byref(needed)):
            return False
        return buffer.value.lower() == "default"
    finally:
        _user32.CloseDesktop(desktop)


def _screen_grab_works() -> bool:
    """能否截到屏幕：熄屏时 PIL 的 ImageGrab 会抛 OSError（screen grab failed）。"""
    try:
        from PIL import ImageGrab

        ImageGrab.grab(bbox=(0, 0, 8, 8))
    except Exception:
        return False
    return True


def desktop_ready() -> bool:
    """桌面现在是否可用于发送（未锁屏、屏幕处于点亮状态）；非 Windows 恒为 True。"""
    if sys.platform != "win32":
        return True
    try:
        return _input_desktop_is_default() and _screen_grab_works()
    except Exception:
        # 检查本身出错（缺 DLL、用户对象 API 异常等）时按不可用处理，让发送流程等待而不是贸然发送
        return False
