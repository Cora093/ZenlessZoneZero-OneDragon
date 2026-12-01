"""【临时验证脚本】在真实主程序里走一遍统一更新弹窗的插件更新日志。

只替换两处，其余全走正式代码：
- PluginUpdateProvider.check_update：假定贝果计划已安装 0.5.0、knock knock 已安装 0.1.3，
  市场数据用真实的插件市场（与正式流程同一个 market_service）。
- ResourceUpdateCoordinator._enqueue_selected_specs：改成只打印，不入队、不下载、不安装。

自动操作：等更新弹窗出现 → 截图 → 点贝果「更新日志」→ 截图 → 返回 → 点 knock knock「更新日志」
→ 截图 → 返回 → 点「稍后」→ 退出。截图与记录写到 OUT_DIR。

运行（主仓根目录）：
    $env:PYTHONPATH='src'; $env:CHECK_THEME='LIGHT'; uv run --env-file .env python .debug/temp/live_check_changelog.py
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import HyperlinkButton, Theme

import zzz_od.gui.app as app_mod
from one_dragon.base.operation.application.plugin_info import PluginInfo
from one_dragon_qt.services.plugin_update_provider import PluginUpdateProvider
from one_dragon_qt.services.resource_update_coordinator import ResourceUpdateCoordinator
from one_dragon_qt.widgets.resource_changelog_dialog import ResourceChangelogDialog
from one_dragon_qt.widgets.resource_download_dialog import ResourceUpdateDialog

THEME = os.environ.get('CHECK_THEME', 'LIGHT').upper()
OUT_DIR = Path(os.environ['CHECK_OUT_DIR'])
OUT_DIR.mkdir(parents=True, exist_ok=True)
FAKE_INSTALLED = (('bagel', '0.5.0'), ('knock_knock', '0.1.3'))
LOG: list[str] = []


def log(msg: str) -> None:
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    LOG.append(line)
    print(line, flush=True)
    (OUT_DIR / f'record_{THEME}.txt').write_text('\n'.join(LOG) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 替换点


def fake_check_update(self: PluginUpdateProvider) -> bool:
    snapshot = self.market_service.load()
    self._market_snapshot = snapshot
    pending = []
    for plugin_id, installed in FAKE_INSTALLED:
        entry = snapshot.get(plugin_id)
        if entry is None:
            log(f'市场里没有 {plugin_id}')
            continue
        info = PluginInfo(app_id=plugin_id, app_name=entry.name, default_group=False, version=installed)
        pending.append((entry, info))
    self._pending = pending
    log(f'假定待更新插件: {[(e.plugin_id, i.version, e.latest_version) for e, i in pending]}')
    return bool(pending)


def fake_enqueue(self: ResourceUpdateCoordinator, specs, ocr_request, remember_choice) -> None:
    log(f'入队已拦截: {[s.task_key for s in specs]}')


PluginUpdateProvider.check_update = fake_check_update
ResourceUpdateCoordinator._enqueue_selected_specs = fake_enqueue
_orig_set_theme = app_mod.setTheme
app_mod.setTheme = lambda _theme, *a, **k: _orig_set_theme(Theme[THEME], *a, **k)

# ---------------------------------------------------------------- 自动操作


def find_visible(cls: type) -> QWidget | None:
    for widget in QApplication.allWidgets():
        if isinstance(widget, cls) and widget.isVisible():
            return widget
    return None


def main_window() -> QWidget:
    return next(w for w in QApplication.topLevelWidgets() if isinstance(w, app_mod.AppWindow))


def shot(name: str) -> None:
    g = main_window().frameGeometry()
    pix = QGuiApplication.primaryScreen().grabWindow(0, g.x(), g.y(), g.width(), g.height())
    path = OUT_DIR / f'{THEME.lower()}_{name}.png'
    pix.save(str(path))
    log(f'截图 {path.name}')


def changelog_links(dialog: ResourceUpdateDialog) -> list[HyperlinkButton]:
    links = [b for b in dialog.findChildren(HyperlinkButton) if b.text() == '更新日志']
    return sorted(links, key=lambda b: b.mapToGlobal(b.rect().topLeft()).y())


def describe_update_dialog(dialog: ResourceUpdateDialog) -> None:
    rows = [(s.title, s.current_version, s.target_version, [e.version for e in s.changelog]) for s in dialog.specs]
    log(f'更新弹窗条目: {rows}')
    log(f'日志链接数: {len(changelog_links(dialog))}，卡片宽度: {dialog.widget.width()}')
    log(f'勾选: {[c.isChecked() for c in dialog._checks.values()]}')


def describe_changelog_dialog() -> None:
    dialog = find_visible(ResourceChangelogDialog)
    if dialog is None:
        log('未找到日志弹窗')
        return
    from one_dragon_qt.widgets.resource_changelog_dialog import _AutoHeightScrollArea
    scroll = dialog.findChild(_AutoHeightScrollArea)
    content_h = scroll.widget().layout().sizeHint().height()
    win = main_window().geometry()
    log(
        f'日志弹窗: 位置 {dialog.geometry().getRect()} 主窗口 {win.getRect()} '
        f'卡片 {dialog.widget.size().toTuple()} 内容区高 {scroll.height()} 内容实际高 {content_h}'
    )


STEPS: list[tuple[int, Callable[[], None]]] = []
state: dict[str, QWidget] = {}


def step(delay: int):
    def deco(fn: Callable[[], None]) -> Callable[[], None]:
        STEPS.append((delay, fn))
        return fn
    return deco


def run_steps(index: int = 0) -> None:
    if index >= len(STEPS):
        return
    delay, fn = STEPS[index]

    def fire() -> None:
        # 先排下一步再执行：点击链接会进入日志弹窗的 exec 嵌套循环
        QTimer.singleShot(0, lambda: run_steps(index + 1))
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            log(f'步骤 {fn.__name__} 异常: {exc!r}')

    QTimer.singleShot(delay, fire)


@step(1000)
def s1_update_dialog() -> None:
    dialog = find_visible(ResourceUpdateDialog)
    state['dialog'] = dialog
    describe_update_dialog(dialog)
    shot('01_update_dialog')


@step(200)
def s2_open_bagel() -> None:
    changelog_links(state['dialog'])[0].click()


@step(1200)
def s3_bagel_shot() -> None:
    describe_changelog_dialog()
    shot('02_bagel_changelog')


@step(200)
def s4_back() -> None:
    find_visible(ResourceChangelogDialog).yesButton.click()


@step(900)
def s5_back_shot() -> None:
    log(f'返回后日志弹窗仍可见: {find_visible(ResourceChangelogDialog) is not None}')
    describe_update_dialog(state['dialog'])
    shot('03_back_to_update')


@step(200)
def s6_open_knock() -> None:
    changelog_links(state['dialog'])[1].click()


@step(1200)
def s7_knock_shot() -> None:
    describe_changelog_dialog()
    shot('04_knock_changelog')


@step(200)
def s8_back() -> None:
    find_visible(ResourceChangelogDialog).yesButton.click()


@step(900)
def s9_later() -> None:
    state['dialog'].cancelButton.click()


@step(1200)
def s10_quit() -> None:
    log(f'点稍后后更新弹窗仍可见: {find_visible(ResourceUpdateDialog) is not None}')
    log('完成')
    QApplication.quit()


def wait_for_dialog(started: float) -> None:
    if find_visible(ResourceUpdateDialog) is not None:
        log('更新弹窗已出现')
        run_steps()
        return
    if time.monotonic() - started > 150:
        log('超时：更新弹窗没有出现')
        shot('timeout')
        QApplication.quit()
        return
    QTimer.singleShot(500, lambda: wait_for_dialog(started))


_orig_exec = QApplication.exec


def patched_exec(*args, **kwargs) -> int:
    started = time.monotonic()
    QTimer.singleShot(2000, lambda: wait_for_dialog(started))
    return _orig_exec()


QApplication.exec = patched_exec

if __name__ == '__main__':
    log(f'主题 {THEME}')
    app_mod.main()
