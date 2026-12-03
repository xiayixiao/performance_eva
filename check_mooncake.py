#!/usr/bin/env python3
"""Read-only Mooncake Store diagnostics; stdlib only, no inference or GPU calls.

Run inside the deployment container. Exit codes: 0 = enablement checks passed,
1 = failure, 2 = incomplete evidence. --require-reuse also requires successful
Store PUT and GET evidence from the existing workload's cumulative metrics.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'code'))
from deploy_common import output_roots


STORE = 'MooncakeStoreConnector'
PREFIX = 'vllm:mooncake_store_operation_'
SAMPLE = re.compile(r'^([\w:]+)(?:\{(.*)\})?\s+([^\s]+)(?:\s+.*)?$')
LABEL = re.compile(r'(\w+)="((?:\\.|[^"\\])*)"')


class Report:
    def __init__(self):
        self.levels = []

    def say(self, level, message):
        self.levels.append(level)
        print(f'[{level}] {message}', flush=True)

    def check(self, condition, message):
        self.say('PASS' if condition else 'FAIL', message)
        return condition


def http_get(url, timeout):
    # Ignore proxy environment variables for container-local diagnostics.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError(f'HTTP {response.status}: {url}')
        data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError(f'HTTP response exceeds 16 MiB: {url}')
        return data.decode('utf-8')


def connector_names(config):
    if not isinstance(config, dict):
        return []
    names = [config.get('kv_connector')]
    for child in config.get('kv_connector_extra_config', {}).get('connectors', []):
        names.extend(connector_names(child))
    return names


def owned_listening_ports(pid):
    """Inspect this master and its children; do not open its RPC socket."""
    pending, visited, inodes = [int(pid)], set(), set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        proc = Path(f'/proc/{current}')
        try:
            pending.extend(int(p) for p in
                           (proc / f'task/{current}/children').read_text().split())
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if target.startswith('socket:['):
                        inodes.add(target[8:-1])
                except FileNotFoundError:
                    pass
        except FileNotFoundError:
            continue
    ports = set()
    for table in ('tcp', 'tcp6'):
        path = Path(f'/proc/net/{table}')
        if not path.exists():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == '0A' and fields[9] in inodes:
                ports.add(int(fields[1].rsplit(':', 1)[1], 16))
    return ports


def check_master(cfg, root, timeout, report):
    store = cfg['mooncake_store']
    try:
        pid = int(store['master_pid'])
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ')
        if not report.check(b'mooncake.cli' in cmdline or b'mooncake_master' in cmdline,
                            f'master PID={pid} 对应 Mooncake 进程'):
            return
        ports = owned_listening_ports(pid)
        report.check(int(store['master_port']) in ports,
                     f"本次 master 持有 RPC 监听端口 {store['master_port']}")
    except (OSError, ValueError, KeyError) as exc:
        report.say('FAIL', f'master 进程检查失败：{exc}；请在部署所在容器内运行')
        return
    try:
        log = (root / 'mooncake/master.log').read_text(errors='replace')
        matches = re.findall(r'(?:HTTP metrics server|Master admin server) started on port (\d+)', log)
        if not matches:
            report.say('WARN', 'master 日志未提供 HTTP 端口，无法核对已注册缓存池')
            return
        port = int(matches[-1])
        if not report.check(port in ports, f'HTTP 端口 {port} 属于本次 master'):
            return
        url = f'http://127.0.0.1:{port}'
        health = http_get(url + '/health', timeout).strip()
        healthy = health == 'OK' or (health.startswith('{') and json.loads(health).get('status') == 'ok')
        if not report.check(healthy, 'master HTTP /health 正常'):
            return
        segments = set(http_get(url + '/get_all_segments', timeout).splitlines()) - {''}
        expected = int(store['worker_count'])
        report.check(bool(segments), f'Store 已注册 {len(segments)} 个内存 segment')
        if len(segments) < expected:
            report.say('WARN', f'配置有 {expected} 个接入 worker，segment 数量尚不足')
        used = capacity = 0
        for segment in sorted(segments):
            query = urllib.parse.urlencode({'segment': segment}, safe=':')
            body = http_get(url + '/query_segment?' + query, timeout)
            sizes = re.search(r'Used\(bytes\):\s*(\d+)\s+Capacity\(bytes\)\s*:\s*(\d+)', body)
            if not sizes:
                raise ValueError(f'无法解析 segment 容量：{segment}')
            used += int(sizes[1])
            capacity += int(sizes[2])
        planned = int(store['total_segment_bytes'])
        report.say('PASS' if capacity >= planned else 'WARN',
                   f'共享缓存池 {capacity / 1024**3:.2f} GiB，'
                   f'配置 {planned / 1024**3:.2f} GiB，已分配 {used / 1024**2:.2f} MiB')
    except (OSError, ValueError) as exc:
        report.say('WARN', f'master HTTP/缓存池检查未完成：{exc}')


def metric_samples(body):
    rows = []
    for line in body.splitlines():
        if not line.startswith(('vllm:mooncake_store_', 'vllm:external_prefix_cache_')):
            continue
        match = SAMPLE.fullmatch(line)
        if not match:
            raise ValueError('无法解析 Store/外部缓存指标行')
        labels = {key: json.loads('"' + value + '"')
                  for key, value in LABEL.findall(match[2] or '')}
        value = float(match[3])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'指标值无效：{match[1]}={match[3]}')
        rows.append((match[1], labels, value))
    return rows


def total(rows, name, **labels):
    values = [value for metric, tags, value in rows if metric == name and
              all(tags.get(key) == wanted for key, wanted in labels.items())]
    return sum(values) if values else None


def check_metrics(body, role, require_reuse, report):
    if not re.search(r'(?m)^(?:# (?:HELP|TYPE) )?vllm:mooncake_store_', body):
        report.say('WARN', f'{role} 未暴露 Mooncake Store 专属指标，无法确认运行时接入')
        return
    report.say('PASS', f'{role} 已暴露 Mooncake Store 专属指标')
    rows = metric_samples(body)
    successful = {}
    for operation in ('lookup_exists', 'save_put', 'load_get'):
        calls = total(rows, PREFIX + 'total', operation=operation, status='ok')
        keys = total(rows, PREFIX + 'keys_total', operation=operation, status='ok')
        size = total(rows, PREFIX + 'bytes_total', operation=operation, status='ok')
        successful[operation] = bool(calls and keys)
        display = lambda value: '未上报' if value is None else f'{value:g}'
        report.say('INFO', f'{role} {operation}: 成功调用={display(calls)}, '
                   f'成功涉及 keys={display(keys)}, bytes={display(size)}')
    errors = sum(value for name, tags, value in rows
                 if name == PREFIX + 'total' and tags.get('status') in ('error', 'partial_failure'))
    failed_keys = total(rows, PREFIX + 'failed_keys_total')
    if errors or failed_keys:
        report.say('WARN', f'{role} 累计失败/部分失败调用={errors:g}，'
                   f'失败 keys={failed_keys or 0:g}；请查看对应 server.log')
    hits = total(rows, 'vllm:external_prefix_cache_hits_total')
    report.say('INFO', f'{role} 外部前缀命中 token={hits if hits is not None else "未上报"}；'
               'PD 的外部命中也可能来自 P/D 传输，不能单独证明 Store 命中')
    if successful['save_put'] and successful['load_get']:
        report.say('PASS', f'{role} 已有 Store 成功写入和读取证据（自服务启动以来累计）')
    else:
        report.say('WARN' if require_reuse else 'INFO',
                   f'{role} Store 写入/读取证据尚不完整；无负载或 GPU 本地命中均可能导致此结果')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', type=Path, help='deployment.json 或其所在目录')
    parser.add_argument('--mode', choices=('aggre', 'pd'), help='自动选择该模式的最新部署')
    parser.add_argument('--output-root', type=Path, help='指定部署记录的根目录')
    parser.add_argument('--timeout', type=float, default=3, help='单次 HTTP 超时秒数，默认 3')
    parser.add_argument('--require-reuse', action='store_true', help='同时要求已有成功 Store PUT/GET 指标')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout 必须为有限正数')
    report = Report()
    try:
        path = args.deployment
        if path is None:
            roots = (args.output_root,) if args.output_root is not None else output_roots(BASE)
            pattern = f'{args.mode or "*"}/*/deployment.json'
            candidates = (path for root in roots for path in (root / 'deployments').glob(pattern))
            path = max(candidates, key=lambda p: p.parent.name, default=None)
            if path is None:
                raise ValueError('未找到 deployment.json；请用 --deployment 指定本次部署目录')
        if path.is_dir():
            path = path / 'deployment.json'
        path = path.resolve()
        cfg = json.loads(path.read_text())
        root = path.parent
        report.say('INFO', f'部署记录：{path}')
        report.say('INFO', '只读取进程、配置和 HTTP 状态/指标；不发推理请求、不清缓存')
        if args.mode and cfg.get('deployment_mode', cfg.get('mode')) != args.mode:
            raise ValueError('--mode 与指定部署不匹配')
        if cfg.get('status') == 'ready':
            report.say('PASS', '部署记录状态 ready（仍需以下实时检查）')
        else:
            report.say('WARN' if cfg.get('status') == 'starting' else 'FAIL',
                       f"部署记录状态 {cfg.get('status')}；{cfg.get('error', '')}")
        store = cfg.get('mooncake_store', {})
        if not report.check(store.get('enabled') is True, '本次部署启用 Mooncake Store'):
            return 1
        actual_config = json.loads(Path(store['config_path']).read_text())
        report.check(actual_config == store['config'], 'Store 配置文件与部署记录一致')
        report.check(actual_config.get('mode') == 'embedded', 'Store 使用 embedded 模式')
        report.say('INFO', f"Store 数据协议={actual_config.get('protocol')}，"
                   f"master 地址={actual_config.get('master_server_address')}")
        check_master(cfg, root, args.timeout, report)
        servers = cfg['servers']
        expected_roles = {'aggre'} if cfg['mode'] == 'aggre' else {'prefill', 'decode'}
        report.check({s['role'] for s in servers} == expected_roles, '部署包含预期的模型端')
        for server in servers:
            role = server['role']
            attached = role in ('aggre', 'prefill')
            names = connector_names(server.get('kv_transfer_config'))
            report.check((STORE in names) == attached,
                         f'{role} connector={names}；预期 Store={attached}')
            if attached:
                command = server['command']
                report.check(f"MOONCAKE_CONFIG_PATH={store['config_path']}" in command,
                             f'{role} 启动命令指定本次 Store 配置文件')
                try:
                    configured = json.loads(command[command.index('--kv-transfer-config') + 1])
                    report.check(configured == server['kv_transfer_config'],
                                 f'{role} 启动命令的 connector 与部署记录一致')
                except (ValueError, IndexError):
                    report.say('FAIL', f'{role} 启动命令缺少有效 --kv-transfer-config')
            if role in ('prefill', 'decode'):
                report.check(cfg['kv_connector'] in names, f'{role} 保留原 P/D 传输 connector')
            url = (cfg['url'] if role == 'aggre' else server['url']).rstrip('/')
            try:
                http_get(url + '/health', args.timeout)
                report.say('PASS', f'{role} /health 可访问：{url}')
            except (OSError, ValueError) as exc:
                report.say('FAIL', f'{role} /health 不可用：{exc}；日志 {root / role / "server.log"}')
                continue
            if attached:
                try:
                    check_metrics(http_get(url + '/metrics', args.timeout), role,
                                  args.require_reuse, report)
                except (OSError, ValueError) as exc:
                    report.say('WARN', f'{role} 指标检查未完成：{exc}')
        code = 1 if 'FAIL' in report.levels else 2 if 'WARN' in report.levels else 0
        report.say('INFO', {0: '基础接入检查通过；缓存复用结论见上方 PUT/GET 证据。',
                            1: '存在失败项，请提供以上输出及对应服务日志。',
                            2: '证据不完整或存在历史异常，请查看 WARN；不能判定全部通过。'}[code])
        return code
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report.say('FAIL', f'无法完成检查：{exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
