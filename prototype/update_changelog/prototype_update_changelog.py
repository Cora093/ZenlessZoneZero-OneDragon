"""【原型，用完即删】统一更新弹窗加「更新日志」入口：现状与改后对比（亮色）。

问题：插件更新行怎样展示本次（跨版本区间）的更新日志。
- 左窗：现状，直接用主仓 ResourceUpdateDialog。
- 右窗：改后，底部切换条 ← → 在两种方案间切换：
  A 链接 + 弹出小窗：行尾「更新日志」链接，点开独立的日志小窗。
  B 行内展开：行尾「更新日志 ▾」，在该行下方展开限高的日志面板。
日志数据取本机 config/plugin_market_cache.json 的真实 releases；已安装版本为模拟值。
不写任何配置：下载源与队列都是假对象。

运行（主仓根目录）：
    PYTHONPATH=src uv run python .debug/temp/prototype_update_changelog.py
    加 --shot 自动截图到 .debug/temp/ 后退出。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    HyperlinkButton,
    MessageBoxBase,
    SingleDirectionScrollArea,
    StrongBodyLabel,
    SubtitleLabel,
    Theme,
    setTheme,
)

from one_dragon.base.operation.application.plugin_market import (
    MarketPlugin,
    MarketRelease,
    parse_market_payload,
)
from one_dragon.envs.repo_config import RepoConfig
from one_dragon_qt.services.download_queue_service import ResourceDownloadSpec
from one_dragon_qt.view.plugin.plugin_detail_dialog import HtmlView
from one_dragon_qt.view.plugin.plugin_operation_mixin import PluginOperationMixin
from one_dragon_qt.widgets.combo_box import ComboBox
from one_dragon_qt.widgets.resource_download_dialog import (
    ResourceUpdateDialog,
    build_resource_source_options,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / '.debug' / 'temp'

# ---------------------------------------------------------------- 假数据 / 桩


class FakeEnv:
    """只读的下载源配置，不落盘。"""

    def __init__(self) -> None:
        self.repo_config = RepoConfig()
        self.last_resource_source = ''
        self.resource_source = RepoConfig.AUTO_RESOURCE_SOURCE_VALUE

    def get_recommended_resource_source(self) -> str:
        return ''


class FakeCtx:
    def __init__(self) -> None:
        self.env_config = FakeEnv()


class FakeQueue:
    def get_task(self, key: str) -> None:
        return None


def load_market() -> dict[str, MarketPlugin]:
    raw = json.loads((ROOT / 'config' / 'plugin_market_cache.json').read_text(encoding='utf-8'))
    return {p.plugin_id: p for p in parse_market_payload(raw['plugins'])}


def releases_between(entry: MarketPlugin, installed: str) -> list[MarketRelease]:
    """已安装 < v ≤ 最新 的发布，新版本在前。即正式实现里要放进 mixin 的区间函数。"""
    latest = entry.latest_version
    picked = [
        r for r in entry.releases
        if PluginOperationMixin._is_newer(r.version, installed)
        and not PluginOperationMixin._is_newer(r.version, latest)
    ]
    if not picked and entry.latest is not None:
        picked = [entry.latest]
    return picked


def build_specs(market: dict[str, MarketPlugin]) -> tuple[list[ResourceDownloadSpec], dict[str, list[MarketRelease]]]:
    def noop():
        return None

    specs = [
        ResourceDownloadSpec('launcher_full', 'launcher', '启动器', 'v2.3.1', 'v2.4.0', noop, note='启动器更新'),
        ResourceDownloadSpec('flash_classifier', 'model', '闪光识别模型', 'yolov8n-736-flash-0127', 'yolov8n-736-flash-1120', noop, note='推荐版本更新'),
    ]
    changelogs: dict[str, list[MarketRelease]] = {}
    for plugin_id, installed in (('bagel', '0.5.0'), ('deadly_assault', '1.1.0'), ('knock_knock', '0.1.3')):
        entry = market[plugin_id]
        spec = ResourceDownloadSpec(
            f'plugin:{plugin_id}', 'plugin', entry.name, installed, entry.latest_version, noop,
            note='第三方插件更新，未经官方审查',
        )
        specs.append(spec)
        changelogs[spec.task_key] = releases_between(entry, installed)
    return specs, changelogs


def embed(dlg: QWidget, host: QWidget) -> None:
    """把遮罩弹窗嵌成宿主的子控件，避免多个顶层透明窗口叠放出错。"""
    dlg.setWindowFlags(Qt.WindowType.Widget)
    dlg.setGeometry(host.rect())
    dlg.show()
    dlg.raise_()


# ---------------------------------------------------------------- 日志内容


def build_changelog_body(releases: list[MarketRelease], parent: QWidget) -> QWidget:
    """按版本从新到旧堆叠：小标题「v版本 · 日期」+ 只读富文本。"""
    content = QWidget(parent)
    content.setStyleSheet('background-color: transparent;')
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 12, 0)
    layout.setSpacing(10)
    for release in releases:
        head = StrongBodyLabel(content)
        date = release.published_at[:10]
        head.setText(f'v{release.version}' + (f' · {date}' if date else ''))
        layout.addWidget(head)
        if release.changelog_html:
            view = HtmlView(content)
            view.set_html(release.changelog_html)
            layout.addWidget(view)
        else:
            tip = CaptionLabel('该版本没有更新说明', content)
            tip.setTextColor('#8a8a8a', '#9a9a9a')
            layout.addWidget(tip)
    layout.addStretch(1)
    return content


class AutoHeightScroll(SingleDirectionScrollArea):
    """高度随内容变化，最高 max_height，超出后滚动。"""

    def __init__(self, body: QWidget, parent: QWidget, max_height: int) -> None:
        super().__init__(parent, orient=Qt.Orientation.Vertical)
        self.max_height = max_height
        self.setWidgetResizable(True)
        self.enableTransparentBackground()
        self.setWidget(body)
        body.installEventFilter(self)
        self.fit()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.widget() and event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            self.fit()
        return super().eventFilter(obj, event)

    def fit(self) -> None:
        content = self.widget().layout().sizeHint().height()
        self.setFixedHeight(max(40, min(content, self.max_height)))


def wrap_scroll(body: QWidget, parent: QWidget, height: int, auto: bool = False) -> SingleDirectionScrollArea:
    if auto:
        return AutoHeightScroll(body, parent, height)
    scroll = SingleDirectionScrollArea(parent, orient=Qt.Orientation.Vertical)
    scroll.setWidgetResizable(True)
    scroll.enableTransparentBackground()
    scroll.setWidget(body)
    scroll.setFixedHeight(height)
    return scroll


def range_text(spec: ResourceDownloadSpec, releases: list[MarketRelease]) -> str:
    return f'{spec.current_version} → {spec.target_version}，共 {len(releases)} 个版本'


class ChangelogDialog(MessageBoxBase):
    """方案 A 的日志小窗。"""

    def __init__(self, spec: ResourceDownloadSpec, releases: list[MarketRelease], parent: QWidget) -> None:
        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel(f'{spec.title} · 更新日志'))
        cap = CaptionLabel(range_text(spec, releases))
        cap.setTextColor('#6b6b6b', '#9a9a9a')
        self.viewLayout.addWidget(cap)
        self.viewLayout.addSpacing(4)
        self.viewLayout.addWidget(wrap_scroll(build_changelog_body(releases, self.widget), self.widget, 380, auto=True))
        self.yesButton.setText('返回')
        self.cancelButton.hide()
        self.widget.setFixedWidth(620)


# ---------------------------------------------------------------- 改后弹窗


class ProtoUpdateDialog(MessageBoxBase):
    """ResourceUpdateDialog 的改后版本。除行尾入口外与现状逐行一致。"""

    def __init__(self, ctx, queue, specs, changelogs, variant: str, host: QWidget) -> None:
        super().__init__(host)
        self.host = host
        self.variant = variant
        self.changelogs = changelogs
        self.panels: dict[str, tuple[QWidget, HyperlinkButton]] = {}
        self.yesButton.setText('下载选中项')
        self.cancelButton.setText('稍后')
        self.viewLayout.addWidget(SubtitleLabel('发现可下载资源'))
        self.viewLayout.addSpacing(8)

        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 2)
        grid.setVerticalSpacing(6)
        for index, spec in enumerate(specs):
            row = index * 2
            check = CheckBox(spec.title)
            check.setChecked(True)
            grid.addWidget(check, row, 0)
            detail = QWidget()
            dl = QHBoxLayout(detail)
            dl.setContentsMargins(0, 0, 0, 0)
            dl.addWidget(BodyLabel(f'{spec.current_version or "未安装"} → {spec.target_version}'))
            dl.addStretch(1)
            dl.addWidget(CaptionLabel(spec.note or '缺失或有新版本'))
            releases = changelogs.get(spec.task_key)
            if releases:
                link = HyperlinkButton('', '更新日志' if variant == 'A' else '更新日志 ▾', detail)
                link.setUrl('')
                link.clicked.disconnect()
                link.setFixedHeight(24)
                dl.addWidget(link)
                if variant == 'A':
                    link.clicked.connect(lambda _=False, s=spec: self.open_popup(s))
                else:
                    panel = self.build_inline_panel(spec, releases)
                    panel.hide()
                    grid.addWidget(panel, row + 1, 0, 1, 2)
                    self.panels[spec.task_key] = (panel, link)
                    link.clicked.connect(lambda _=False, k=spec.task_key: self.toggle(k))
            grid.addWidget(detail, row, 1)
        self.viewLayout.addLayout(grid)

        source_row = QHBoxLayout()
        source_row.addWidget(BodyLabel('下载源'))
        combo = ComboBox()
        for option in build_resource_source_options(ctx.env_config):
            combo.addItem(option.label, userData=option.value)
        source_row.addWidget(combo, 1)
        self.viewLayout.addSpacing(8)
        self.viewLayout.addLayout(source_row)
        self.widget.setMinimumWidth(640)

    def open_popup(self, spec: ResourceDownloadSpec) -> None:
        dlg = ChangelogDialog(spec, self.changelogs[spec.task_key], self.host)
        dlg.yesButton.clicked.connect(dlg.hide)
        embed(dlg, self.host)
        self.host.popup = dlg

    def build_inline_panel(self, spec: ResourceDownloadSpec, releases: list[MarketRelease]) -> QWidget:
        panel = QFrame(self.widget)
        panel.setObjectName('changelogPanel')
        panel.setStyleSheet(
            '#changelogPanel { background: #f7f7f7; border: 1px solid #e3e3e3; border-radius: 6px; }'
        )
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 8, 4, 8)
        lay.setSpacing(4)
        cap = CaptionLabel(range_text(spec, releases), panel)
        cap.setTextColor('#6b6b6b', '#9a9a9a')
        lay.addWidget(cap)
        lay.addWidget(wrap_scroll(build_changelog_body(releases, panel), panel, 220))
        return panel

    def toggle(self, key: str) -> None:
        panel, link = self.panels[key]
        visible = not panel.isVisible()
        panel.setVisible(visible)
        link.setText('收起 ▴' if visible else '更新日志 ▾')


# ---------------------------------------------------------------- 宿主与切换条

VARIANTS = [('A', '链接 + 弹出小窗'), ('B', '行内展开')]


class Host(QWidget):
    """模拟主窗口的浅色背景，弹窗盖在它上面。"""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.popup = None
        self.setWindowTitle(title)
        self.setStyleSheet('Host { background: #f3f3f3; }')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 16, 24, 16)
        head = QLabel('一条龙 · 主界面（原型背景）')
        head.setStyleSheet('font-size: 18px; color: #333;')
        lay.addWidget(head)
        lay.addStretch(1)


class Pill(QWidget):
    """高对比的悬浮标签/切换条，不属于被评估的设计。"""

    def __init__(self, text: str, switchable: bool, on_step=None) -> None:
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        frame = QFrame(self)
        frame.setStyleSheet('QFrame { background: #1f1f1f; border-radius: 16px; } QLabel { color: white; font-size: 14px; }')
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(16, 6, 16, 6)
        self.label = QLabel(text)
        if switchable:
            left, right = QLabel('←'), QLabel('→')
            left.mousePressEvent = lambda e: on_step(-1)
            right.mousePressEvent = lambda e: on_step(1)
            lay.addWidget(left)
            lay.addSpacing(12)
            lay.addWidget(self.label)
            lay.addSpacing(12)
            lay.addWidget(right)
        else:
            lay.addWidget(self.label)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)


class App:
    def __init__(self) -> None:
        self.ctx = FakeCtx()
        self.queue = FakeQueue()
        self.specs, self.changelogs = build_specs(load_market())
        avail = QGuiApplication.primaryScreen().availableGeometry()
        w = min(900, (avail.width() - 60) // 2)
        h = min(780, avail.height() - 140)
        x0, y0 = avail.x() + 20, avail.y() + 40

        self.left = Host('现状')
        self.right = Host('改后')
        self.left.setGeometry(x0, y0, w, h)
        self.right.setGeometry(x0 + w + 20, y0, w, h)
        self.left.show()
        self.right.show()

        self.before = ResourceUpdateDialog(self.ctx, self.queue, self.specs, title='发现可下载资源', parent=self.left)
        embed(self.before, self.left)

        self.pill_left = Pill('现状', False)
        self.pill_right = Pill('', True, self.step)
        self.index = 0
        self.after: ProtoUpdateDialog | None = None
        self.render()
        for pill, host in ((self.pill_left, self.left), (self.pill_right, self.right)):
            pill.adjustSize()
            g = host.geometry()
            pill.move(g.x() + (g.width() - pill.width()) // 2, g.bottom() + 12)
            pill.show()
        for key, delta in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            sc = QShortcut(QKeySequence(key), self.pill_right)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(lambda d=delta: self.step(d))

    def step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(VARIANTS)
        self.render()

    def render(self) -> None:
        if self.right.popup is not None:
            self.right.popup.hide()
            self.right.popup.deleteLater()
            self.right.popup = None
        if self.after is not None:
            self.after.hide()
            self.after.deleteLater()
        key, name = VARIANTS[self.index]
        self.after = ProtoUpdateDialog(self.ctx, self.queue, self.specs, self.changelogs, key, self.right)
        embed(self.after, self.right)
        self.pill_right.label.setText(f'改后 · 方案 {key}（{name}）  {self.index + 1}/{len(VARIANTS)}')
        self.pill_right.adjustSize()
        g = self.right.geometry()
        self.pill_right.move(g.x() + (g.width() - self.pill_right.width()) // 2, g.bottom() + 12)

    def grab(self, name: str, *hosts: QWidget) -> None:
        """只渲染宿主窗口本身（弹窗已嵌为子控件），并排拼接并加标题，不带桌面。"""
        from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
        captions = {id(self.left): '现状', id(self.right): f'改后 · 方案 {VARIANTS[self.index][0]}（{VARIANTS[self.index][1]}）'}
        pixes = [h.grab() for h in hosts]
        dpr = pixes[0].devicePixelRatio()
        gap, head = 16, 44
        w = sum(px.width() / dpr for px in pixes) + gap * (len(pixes) - 1)
        h = max(px.height() / dpr for px in pixes) + head
        out = QPixmap(int(w * dpr), int(h * dpr))
        out.setDevicePixelRatio(dpr)
        out.fill(QColor('#ffffff'))
        painter = QPainter(out)
        font = QFont('Microsoft YaHei', 13)
        font.setBold(True)
        painter.setFont(font)
        x = 0.0
        for host, px in zip(hosts, pixes):
            painter.setPen(QColor('#222222'))
            painter.drawText(int(x) + 12, 30, captions[id(host)])
            painter.drawPixmap(int(x), head, px)
            x += px.width() / dpr + gap
        painter.end()
        out.save(str(OUT_DIR / f'proto_{name}.png'))

    def shot_sequence(self) -> None:
        plugin_key = next(k for k in self.changelogs if k.startswith('plugin:bagel'))
        bagel = next(s for s in self.specs if s.task_key == plugin_key)
        steps = [
            (900, lambda: self.grab('compare_A', self.left, self.right)),
            (100, lambda: self.after.open_popup(bagel)),
            (700, lambda: self.grab('A_popup', self.right)),
            (100, lambda: self.right.popup.hide()),
            (100, lambda: self.after.open_popup(next(s for s in self.specs if s.task_key.startswith('plugin:deadly')))),
            (700, lambda: self.grab('A_popup_mid', self.right)),
            (100, lambda: self.right.popup.hide()),
            (100, lambda: self.after.open_popup(next(s for s in self.specs if s.task_key.startswith('plugin:knock')))),
            (700, lambda: self.grab('A_popup_short', self.right)),
            (100, lambda: self.right.popup.hide()),
            (100, lambda: self.step(1)),
            (500, lambda: self.after.toggle(plugin_key)),
            (700, lambda: self.grab('compare_B', self.left, self.right)),
            (100, QApplication.quit),
        ]
        delay = 0
        for wait, fn in steps:
            delay += wait
            QTimer.singleShot(delay, fn)


def main() -> None:
    app = QApplication(sys.argv)
    setTheme(Theme.LIGHT)
    proto = App()
    if '--shot' in sys.argv:
        proto.shot_sequence()
    app.exec()


if __name__ == '__main__':
    main()
