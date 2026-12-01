"""离线检查 update_changelog 的区间与边界（临时脚本）。"""
import json
from dataclasses import replace
from pathlib import Path

from one_dragon.base.operation.application.plugin_market import parse_market_payload
from one_dragon_qt.view.plugin.plugin_operation_mixin import PluginOperationMixin

raw = json.loads(Path('config/plugin_market_cache.json').read_text(encoding='utf-8'))
market = {p.plugin_id: p for p in parse_market_payload(raw['plugins'])}
f = PluginOperationMixin.update_changelog
bagel = market['bagel']

def vs(entries):
    return [e.version for e in entries]

cases = {
    '0.5.0 -> 跨两版': (vs(f(bagel, '0.5.0')), ['0.6.1', '0.6.0']),
    '0.6.0 -> 一版': (vs(f(bagel, '0.6.0')), ['0.6.1']),
    '已是最新': (vs(f(bagel, '0.6.1')), []),
    '已安装更高': (vs(f(bagel, '9.0.0')), []),
    '历史缺最新': (vs(f(replace(bagel, releases=[r for r in bagel.releases if r.version != '0.6.1']), '0.5.0')), ['0.6.1', '0.6.0']),
    '历史为空': (vs(f(replace(bagel, releases=[]), '0.5.0')), ['0.6.1']),
    '历史乱序': (vs(f(replace(bagel, releases=list(reversed(bagel.releases))), '0.5.0')), ['0.6.1', '0.6.0']),
    '全无正文': (vs(f(replace(bagel, latest=replace(bagel.latest, changelog_html=''), releases=[replace(r, changelog_html='') for r in bagel.releases]), '0.5.0')), []),
    '无 latest': (vs(f(replace(bagel, latest=None), '0.5.0')), []),
    '非法版本号': (vs(f(bagel, 'abc')), []),
}
ok = True
for name, (got, want) in cases.items():
    flag = 'OK ' if got == want else 'BAD'
    ok &= got == want
    print(flag, name, got)
e = f(bagel, '0.5.0')[0]
print('首项', e.version, e.published_at, len(e.html))
print('ALL OK' if ok else 'FAILED')
