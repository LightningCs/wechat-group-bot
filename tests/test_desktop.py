from wechat_group_bot.utils import desktop


def test_desktop_ready_requires_an_unlocked_default_desktop(monkeypatch):
    # 锁屏/别的桌面（Winlogon 等）时不能发送：即使还能截屏，也判定桌面不可用
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "_input_desktop_is_default", lambda: False)
    monkeypatch.setattr(desktop, "_screen_grab_works", lambda: True)
    assert desktop.desktop_ready() is False


def test_desktop_ready_requires_screen_grab_to_work(monkeypatch):
    # 熄屏时输入桌面仍是 Default，但 PIL 截屏会失败：同样判定不可用
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "_input_desktop_is_default", lambda: True)
    monkeypatch.setattr(desktop, "_screen_grab_works", lambda: False)
    assert desktop.desktop_ready() is False


def test_desktop_ready_is_true_when_unlocked_and_screen_is_on(monkeypatch):
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "_input_desktop_is_default", lambda: True)
    monkeypatch.setattr(desktop, "_screen_grab_works", lambda: True)
    assert desktop.desktop_ready() is True


def test_desktop_ready_is_true_on_non_windows(monkeypatch):
    # 没有 Windows 桌面能力的平台不做检查（进程本来也不会调用 Windows 微信）
    monkeypatch.setattr(desktop.sys, "platform", "linux")
    assert desktop.desktop_ready() is True


def test_desktop_ready_treats_a_failing_check_as_unavailable(monkeypatch):
    # 检查本身抛异常时按不可用处理，让发送流程等待桌面恢复，而不是把异常冒到主循环
    monkeypatch.setattr(desktop.sys, "platform", "win32")

    def boom():
        raise OSError("user32 unavailable")

    monkeypatch.setattr(desktop, "_input_desktop_is_default", boom)
    assert desktop.desktop_ready() is False
