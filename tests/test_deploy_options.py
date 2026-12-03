"""Deployment option contracts: no GPU or vLLM imports required."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

BASE = Path(__file__).resolve().parents[1]


def preview(mode, entry=None, **options):
    env = {key: value for key, value in os.environ.items()
           if key in ('PATH', 'HOME', 'LANG', 'LD_LIBRARY_PATH')}
    env.update(DRY_RUN='1', PYTHON_BIN=sys.executable)
    env.update(options)
    result = subprocess.run(['bash', str(entry or BASE / f'deploy_{mode}.sh')],
                            env=env, text=True, capture_output=True, timeout=30)
    cfg = json.loads(result.stdout) if result.returncode == 0 else None
    return result, cfg


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
def test_default_switches(mode):
    result, cfg = preview(mode)
    assert result.returncode == 0, result.stderr
    budget, seqs = {'aggre': (8192, 128), 'pd': (8192, 512), 'pd_6p2d': (1024, 32)}[mode]
    assert (cfg['max_num_batched_tokens'], cfg['max_num_seqs']) == (budget, seqs)
    assert cfg['prefix_caching'] is True
    assert cfg['reset_prefix_cache_enabled'] is True
    model_path = '/mnt/qjh000/models/MiMo-V2.6-Flash-MOPD'
    assert cfg['model_path'] == model_path
    for server in cfg['servers']:
        cmd = server['command']
        assert cmd[cmd.index('--max-num-batched-tokens') + 1] == str(budget)
        assert cmd[cmd.index('--max-num-seqs') + 1] == str(seqs)
        assert '--enable-prefix-caching' in cmd
        assert '--no-enable-prefix-caching' not in cmd
        assert server['ep'] and server['eplb']
        assert '--enable-expert-parallel' in cmd
        assert '--enable-eplb' in cmd
        assert server['speculative_config']['method'] == 'dflash'
        assert server['speculative_config']['model'] == f'{model_path}/dflash'
        assert server['speculative_config']['synthetic_acceptance_length'] == 4.2


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
@pytest.mark.parametrize('method', ['mtp', 'dflash'])
def test_speculative_forwarding(mode, method):
    extra = dict(DRAFT_MODEL_PATH='/models/draft with spaces' if method == 'dflash' else '')
    result, cfg = preview(mode, SPECULATIVE_METHOD=method, NUM_SPECULATIVE_TOKENS='7',
                          SPECULATIVE_CONFIG=json.dumps({'rejection_sample_method': 'synthetic',
                                                         'synthetic_acceptance_length': 4.2}), **extra)
    assert result.returncode == 0, result.stderr
    expected = dict(method=method, num_speculative_tokens=7, rejection_sample_method='synthetic',
                    synthetic_acceptance_length=4.2)
    if method == 'dflash':
        expected['model'] = extra['DRAFT_MODEL_PATH']
    assert cfg['speculative_config'] == expected
    for server in cfg['servers']:
        cmd = server['command']
        assert cmd.count('--speculative-config') == 1
        assert json.loads(cmd[cmd.index('--speculative-config') + 1]) == expected
        assert server['speculative_config'] == expected


def test_speculative_json_override():
    result, cfg = preview('aggre', SPECULATIVE_METHOD='mtp', NUM_SPECULATIVE_TOKENS='7',
                          SPECULATIVE_CONFIG='{"num_speculative_tokens":3,"model":"/draft"}')
    assert result.returncode == 0, result.stderr
    assert cfg['speculative_config'] == {'method': 'mtp', 'num_speculative_tokens': 3, 'model': '/draft'}


@pytest.mark.parametrize('mode', ['pd', 'pd_6p2d'])
@pytest.mark.parametrize('ep,eplb', [('0', '0'), ('1', '0'), ('1', '1')])
def test_independent_pd_switches(mode, ep, eplb):
    result, cfg = preview(mode, ENABLE_EP='0', ENABLE_EPLB='0',
                          P_ENABLE_EP='0', P_ENABLE_EPLB='0', D_ENABLE_EP=ep, D_ENABLE_EPLB=eplb)
    assert result.returncode == 0, result.stderr
    p, d = cfg['servers']
    assert cfg['ep'] is (ep == '1') and cfg['eplb'] is (eplb == '1')
    assert not p['ep'] and not p['eplb']
    assert '--enable-expert-parallel' not in p['command'] and '--enable-eplb' not in p['command']
    assert d['ep'] is (ep == '1') and d['eplb'] is (eplb == '1')
    assert ('--enable-expert-parallel' in d['command']) is (ep == '1')
    assert ('--enable-eplb' in d['command']) is (eplb == '1')


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
def test_global_switch_compatibility(mode):
    result, cfg = preview(mode, ENABLE_EP='1', ENABLE_EPLB='1', EPLB_WINDOW_SIZE='16')
    assert result.returncode == 0, result.stderr
    for server in cfg['servers']:
        assert server['ep'] and server['eplb']
        assert server['eplb_config']['window_size'] == 16


@pytest.mark.parametrize('options', [
    {'SPECULATIVE_METHOD': 'invalid'},
    {'SPECULATIVE_METHOD': 'none', 'SPECULATIVE_CONFIG': '{}'},
    {'SPECULATIVE_METHOD': 'dflash', 'DRAFT_MODEL_PATH': ''},
    {'SPECULATIVE_METHOD': 'mtp', 'NUM_SPECULATIVE_TOKENS': '0'},
    {'SPECULATIVE_METHOD': 'mtp', 'SPECULATIVE_CONFIG': '[]'},
    {'SPECULATIVE_METHOD': 'mtp', 'SPECULATIVE_CONFIG': 'not json'},
    {'SPECULATIVE_METHOD': 'mtp', 'SPECULATIVE_CONFIG': '{"method":"dflash"}'},
    {'SPECULATIVE_METHOD': 'mtp', 'SPECULATIVE_CONFIG': '{"num_speculative_tokens":true}'},
    {'P_ENABLE_EP': '0', 'P_ENABLE_EPLB': '1'},
    {'D_ENABLE_EP': '0', 'D_ENABLE_EPLB': '1'},
])
def test_invalid_options_rejected(options):
    result, cfg = preview('pd_6p2d', **options)
    assert result.returncode != 0 and cfg is None


def test_tp_dp_override():
    result, cfg = preview('pd', P_TP='1', P_DP='4', D_TP='2', D_DP='2')
    assert result.returncode == 0, result.stderr
    assert [(s['tp'], s['dp']) for s in cfg['servers']] == [(1, 4), (2, 2)]
    for server in cfg['servers']:
        cmd = server['command']
        assert cmd[cmd.index('--tensor-parallel-size') + 1] == str(server['tp'])
        assert cmd[cmd.index('--data-parallel-size') + 1] == str(server['dp'])


def test_6p2d_does_not_source_pd(tmp_path):
    entry = tmp_path / 'deploy_pd_6p2d.sh'
    shutil.copyfile(BASE / entry.name, entry)
    (tmp_path / 'deploy_pd.sh').write_text('exit 97\n')
    (tmp_path / 'code').symlink_to(BASE / 'code', target_is_directory=True)
    result, cfg = preview('pd_6p2d', entry=entry, ENABLE_EP='1', ENABLE_EPLB='1', SPECULATIVE_METHOD='mtp')
    assert result.returncode == 0, result.stderr
    assert cfg['deployment_mode'] == 'pd_6p2d'
    assert cfg['port'] == 19200
    assert [(s['tp'], s['dp']) for s in cfg['servers']] == [(2, 3), (2, 1)]


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
@pytest.mark.parametrize('value', ['0', '1'])
def test_prefix_caching_switch(mode, value):
    result, cfg = preview(mode, ENABLE_PREFIX_CACHING=value)
    assert result.returncode == 0, result.stderr
    assert cfg['prefix_caching'] is (value == '1')
    assert cfg['environment']['ENABLE_PREFIX_CACHING'] == value
    for server in cfg['servers']:
        assert server['prefix_caching'] is (value == '1')
        assert ('--enable-prefix-caching' in server['command']) is (value == '1')
        assert ('--no-enable-prefix-caching' in server['command']) is (value == '0')


def test_invalid_prefix_caching_switch():
    result, cfg = preview('aggre', ENABLE_PREFIX_CACHING='yes')
    assert result.returncode != 0 and cfg is None
    assert 'ENABLE_PREFIX_CACHING must be 0 or 1' in result.stderr


@pytest.mark.parametrize('mode,bootstrap_port', [('pd', 6500), ('pd_6p2d', 6600)])
@pytest.mark.parametrize('connector', ['NixlConnector', 'MooncakeConnector'])
def test_pd_connector_commands(mode, bootstrap_port, connector):
    result, cfg = preview(mode, KV_CONNECTOR=connector, ENABLE_MOONCAKE_STORE='0',
                          SPECULATIVE_METHOD='dflash', SPECULATIVE_CONFIG='',
                          KV_EXTRA_CONFIG='{"mooncake_protocol":"rdma"}' if connector == 'MooncakeConnector' else '{}')
    assert result.returncode == 0, result.stderr
    assert cfg['kv_connector'] == connector
    assert cfg['speculative_config']['method'] == 'dflash'
    assert 'rejection_sample_method' not in cfg['speculative_config']
    assert cfg['proxy_command'][cfg['proxy_command'].index('--kv-connector') + 1] == connector
    for server in cfg['servers']:
        cmd = server['command']
        transfer = json.loads(cmd[cmd.index('--kv-transfer-config') + 1])
        assert transfer['kv_connector'] == connector
        assert transfer['kv_load_failure_policy'] == 'fail'
        if connector == 'MooncakeConnector':
            assert transfer['kv_role'] == ('kv_producer' if server['role'] == 'prefill' else 'kv_consumer')
            assert transfer['kv_connector_extra_config']['mooncake_protocol'] == 'rdma'
            assert not any('NIXL' in arg for arg in cmd)
            assert 'VLLM_HOST_IP=127.0.0.1' in cmd
            assert (f'VLLM_MOONCAKE_BOOTSTRAP_PORT={bootstrap_port}' in cmd) == (server['role'] == 'prefill')
        else:
            assert transfer['kv_role'] == 'kv_both'
            assert f"VLLM_NIXL_SIDE_CHANNEL_PORT={server['nixl_port']}" in cmd
    if connector == 'MooncakeConnector':
        assert cfg['ports'].count(bootstrap_port) == 1
        assert cfg['mooncake_bootstrap_url'] in cfg['proxy_command']
        assert cfg['proxy_command'][cfg['proxy_command'].index('--prefill-dp-size') + 1] == str(cfg['servers'][0]['dp'])
        assert cfg['proxy_command'][cfg['proxy_command'].index('--prefill-tp-size') + 1] == str(cfg['servers'][0]['tp'])


@pytest.mark.parametrize('options,error', [
    ({'P_MOONCAKE_BOOTSTRAP_PORT': '19210'}, 'disjoint'),
    ({'KV_CONNECTOR': 'UnknownConnector'}, 'KV_CONNECTOR'),
    ({'KV_EXTRA_CONFIG': '{"backends":["UCX"]}'}, 'mooncake_protocol'),
    ({'KV_EXTRA_CONFIG': '{"bootstrap_addr":"http://external:8998"}'}, 'P_MOONCAKE_BOOTSTRAP_PORT'),
])
def test_mooncake_rejects_conflicting_configuration(options, error):
    result, cfg = preview('pd_6p2d', **dict({'KV_CONNECTOR': 'MooncakeConnector'}, **options))
    assert cfg is None and result.returncode != 0
    assert error in result.stderr


def test_mooncake_options_and_speculation_can_be_overridden():
    result, cfg = preview('pd_6p2d', KV_CONNECTOR='MooncakeConnector',
                          P_MOONCAKE_BOOTSTRAP_PORT='6650', SPECULATIVE_METHOD='none',
                          KV_EXTRA_CONFIG='{"mooncake_protocol":"tcp","num_workers":4}')
    assert result.returncode == 0, result.stderr
    assert cfg['speculative_config'] is None
    assert cfg['kv_extra_config'] == {'mooncake_protocol': 'tcp', 'num_workers': 4}
    assert cfg['mooncake_bootstrap_url'] == 'http://127.0.0.1:6650'
    assert [(s['tp'], s['dp']) for s in cfg['servers']] == [(2, 3), (2, 1)]


def test_container_transport_and_backend_defaults():
    result, cfg = preview('pd')
    assert result.returncode == 0, result.stderr
    assert cfg['kv_connector'] == 'MooncakeConnector'
    assert cfg['kv_extra_config'] == {'mooncake_protocol': 'rdma', 'device_name': 'mlx5_1'}
    for server in cfg['servers']:
        cmd = server['command']
        assert '--moe-backend' not in cmd
    result, cfg = preview('aggre', MOE_BACKEND='marlin')
    assert result.returncode == 0, result.stderr
    cmd = cfg['servers'][0]['command']
    assert cmd[cmd.index('--moe-backend') + 1] == 'marlin'


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
def test_installed_package_ignores_external_python_paths(mode, tmp_path):
    # A caller's Python search path must not shadow the installed package or stdlib.
    (tmp_path / 'json.py').write_text("raise RuntimeError('external module loaded')")
    result, cfg = preview(mode, PYTHONPATH=str(tmp_path), PYTHONHOME=str(tmp_path))
    assert result.returncode == 0, result.stderr
    for server in cfg['servers']:
        cmd = server['command']
        assert not any(arg.startswith('PYTHONPATH=') for arg in cmd)
        module_flag = cmd.index('-m')
        assert cmd[module_flag - 2:module_flag + 2] == ['-I', '-u', '-m', 'vllm.entrypoints.cli.main']
    if mode != 'aggre':
        assert cfg['proxy_command'][1] == '-I'


def test_check_mooncake_discovers_latest_deployment_in_state_directory(monkeypatch, tmp_path, capsys):
    repo = tmp_path / 'repo'
    home = tmp_path / 'user'
    state = home / '.local/state/performance_eva'
    older = repo / 'deployments/pd/20261203-080000/deployment.json'
    latest = state / 'deployments/pd/20261203-090000/deployment.json'
    for path in (older, latest):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(mode='pd', status='ready')))

    monkeypatch.syspath_prepend(str(BASE / 'code'))
    spec = importlib.util.spec_from_file_location('check_mooncake', BASE / 'check_mooncake.py')
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    monkeypatch.setattr(check, 'BASE', repo)
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.delenv('OUTPUT_ROOT', raising=False)
    monkeypatch.setattr(sys, 'argv', ['check_mooncake.py', '--mode', 'pd'])

    check.main()
    assert f'部署记录：{latest}' in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
def test_disable_reset_prefix_cache(mode):
    result, cfg = preview(mode, ENABLE_RESET_PREFIX_CACHE='0')
    assert result.returncode == 0, result.stderr
    assert cfg['reset_prefix_cache_enabled'] is False


@pytest.mark.parametrize('mode,workers,port', [('aggre', 8, 50051), ('pd', 4, 50052), ('pd_6p2d', 6, 50052)])
def test_store_defaults_are_embedded_and_scoped_to_prefill(mode, workers, port, tmp_path):
    result, cfg = preview(mode, OUTPUT_ROOT=str(tmp_path))
    assert result.returncode == 0, result.stderr
    store = cfg['mooncake_store']
    assert store['enabled'] and store['worker_count'] == workers
    assert store['config']['mode'] == 'embedded'
    assert store['config']['metadata_server'] == 'P2PHANDSHAKE'
    assert store['config']['enable_offload'] is False
    assert store['total_segment_bytes'] == workers * 4 * 1024**3
    assert store['total_local_buffer_bytes'] == workers * 1024**3
    assert store['master_port'] == port and cfg['ports'].count(port) == 1
    assert store['master_command'][0] == 'mooncake_master'
    assert not list(tmp_path.iterdir()), 'A preview must not create a Store or deployment files'
    for server in cfg['servers']:
        uses_store = server['role'] != 'decode'
        assert ('mooncake_store_connector' in server) is uses_store
        assert any(arg.startswith('MOONCAKE_CONFIG_PATH=') for arg in server['command']) is uses_store
        if uses_store:
            assert server['command'].count('--kv-transfer-config') == 1
            assert server['mooncake_store_connector']['kv_role'] == 'kv_both'


def _model_arguments(command):
    args = command[command.index('-m'):]
    if '--kv-transfer-config' in args:
        index = args.index('--kv-transfer-config')
        args = args[:index] + args[index + 2:]
    return args


@pytest.mark.parametrize('mode,connector', [
    ('aggre', 'NixlConnector'), ('pd', 'NixlConnector'), ('pd', 'MooncakeConnector'),
])
def test_store_preserves_model_arguments_decode_and_proxy(mode, connector):
    options = dict(KV_CONNECTOR=connector,
                   MODEL_PATH='/mnt/pfs/models/custom model',
                   DRAFT_MODEL_PATH='/mnt/pfs/models/custom draft',
                   MAX_MODEL_LEN='1000000', EPLB_WINDOW_SIZE='1000', EPLB_STEP_INTERVAL='3000',
                   KV_EXTRA_CONFIG='{"mooncake_protocol":"tcp","num_workers":4}'
                   if connector == 'MooncakeConnector' else '{"backends":["UCX"]}')
    off_result, off = preview(mode, ENABLE_MOONCAKE_STORE='0', **options)
    on_result, on = preview(mode, ENABLE_MOONCAKE_STORE='1', **options)
    assert off_result.returncode == on_result.returncode == 0, off_result.stderr + on_result.stderr
    for before, after in zip(off['servers'], on['servers']):
        assert _model_arguments(before['command']) == _model_arguments(after['command'])
        assert before['speculative_config'] == after['speculative_config']
        assert before['gpus'] == after['gpus'] and before['tp'] == after['tp'] and before['dp'] == after['dp']
        if after['role'] == 'decode':
            assert before['command'] == after['command']
        elif mode == 'pd':
            combined = after['kv_transfer_config']
            children = combined['kv_connector_extra_config']['connectors']
            assert combined['kv_connector'] == 'MultiConnector'
            assert combined['kv_role'] == before['kv_transfer_config']['kv_role']
            assert children[0] == before['kv_transfer_config']
            assert children[1] == after['mooncake_store_connector']
            # Preserve transport environment settings, including bootstrap/side channel.
            old_env = before['command'][1:before['command'].index(sys.executable)]
            new_env = after['command'][1:after['command'].index(sys.executable)]
            assert [arg for arg in new_env if not arg.startswith('MOONCAKE_CONFIG_PATH=')] == old_env
        else:
            assert after['kv_transfer_config']['kv_connector'] == 'MooncakeStoreConnector'
    if mode == 'pd':
        # Trace paths contain a run ID; all proxy protocol options must be identical.
        def proxy_args(cfg):
            args = cfg['proxy_command'][:]
            if '--trace-path' in args:
                index = args.index('--trace-path')
                del args[index:index + 2]
            return args
        assert proxy_args(off) == proxy_args(on)


def test_store_capacity_overrides_and_dp_namespace(tmp_path):
    options = dict(ENABLE_MOONCAKE_STORE='1', MOONCAKE_STORE_SEGMENT_SIZE='2GiB', MOONCAKE_STORE_LOCAL_BUFFER_SIZE='512MB',
                   MOONCAKE_STORE_PROTOCOL='tcp', MOONCAKE_STORE_DEVICE_NAME='mlx5_2',
                   MOONCAKE_STORE_LOOKUP_ASYNC='1', MOONCAKE_STORE_CACHE_PREFIX='test-cache',
                   MOONCAKE_STORE_MASTER_PORT='50123', OUTPUT_ROOT=str(tmp_path / 'with spaces'))
    first_result, first = preview('aggre', **options)
    second_result, second = preview('aggre', **options)
    assert first_result.returncode == second_result.returncode == 0
    store = first['mooncake_store']
    assert store['total_segment_bytes'] == 8 * 2 * 1024**3
    assert store['config']['local_buffer_size'] == 512 * 1024**2
    assert store['config']['protocol'] == 'tcp' and store['config']['device_name'] == 'mlx5_2'
    extra = first['servers'][0]['mooncake_store_connector']['kv_connector_extra_config']
    assert extra['lookup_async'] is True and extra['load_async'] is True
    assert extra == second['servers'][0]['mooncake_store_connector']['kv_connector_extra_config']
    assert extra['cache_prefix'].startswith('test-cache:')
    assert f"MOONCAKE_CONFIG_PATH={store['config_path']}" in first['servers'][0]['command']
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('options,error', [
    ({'ENABLE_MOONCAKE_STORE': 'yes'}, 'ENABLE_MOONCAKE_STORE'),
    ({'MOONCAKE_STORE_MASTER_PORT': '19000'}, 'disjoint'),
    ({'MOONCAKE_STORE_MASTER_PORT': '70000'}, 'MOONCAKE_STORE_MASTER_PORT'),
    ({'MOONCAKE_STORE_SEGMENT_SIZE': '0'}, 'MOONCAKE_STORE_SEGMENT_SIZE'),
    ({'MOONCAKE_STORE_LOCAL_BUFFER_SIZE': '-1GB'}, 'MOONCAKE_STORE_LOCAL_BUFFER_SIZE'),
    ({'MOONCAKE_STORE_PROTOCOL': 'invalid'}, 'MOONCAKE_STORE_PROTOCOL'),
    ({'MOONCAKE_STORE_LOOKUP_ASYNC': 'true'}, 'MOONCAKE_STORE_LOOKUP_ASYNC'),
    ({'MOONCAKE_STORE_CACHE_PREFIX': ' '}, 'MOONCAKE_STORE_CACHE_PREFIX'),
    ({'MOONCAKE_STORE_STARTUP_TIMEOUT': '0'}, 'MOONCAKE_STORE_STARTUP_TIMEOUT'),
])
def test_invalid_store_options_fail_before_launch(options, error):
    options.setdefault('ENABLE_MOONCAKE_STORE', '1')
    result, cfg = preview('aggre', **options)
    assert result.returncode != 0 and cfg is None
    assert error in result.stderr


@pytest.mark.parametrize('mode', ['aggre', 'pd', 'pd_6p2d'])
def test_store_disabled(mode):
    result, cfg = preview(mode, ENABLE_MOONCAKE_STORE='0')
    assert result.returncode == 0, result.stderr
    assert cfg['mooncake_store'] == {'enabled': False}
    assert all('mooncake_store_connector' not in server for server in cfg['servers'])


@pytest.mark.parametrize('failure', [None, 'master', 'model'])
def test_owned_master_lifecycle_without_starting_processes(monkeypatch, tmp_path, failure):
    """The real deploy entry point orders startup and always cleans up its master."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    result, cfg = preview('aggre', ENABLE_MOONCAKE_STORE='1', OUTPUT_ROOT=str(tmp_path), ENABLE_METRICS='0')
    assert result.returncode == 0, result.stderr
    monkeypatch.syspath_prepend(str(BASE / 'code'))
    spec = importlib.util.spec_from_file_location('store_deployment_lifecycle', BASE / 'code/deploy.py')
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    monkeypatch.setenv('DRY_RUN', '0')
    monkeypatch.setenv('PREFLIGHT_ONLY', '0')
    monkeypatch.setattr(deploy, 'configuration', lambda: cfg)
    monkeypatch.setattr(deploy, 'prepare_environment', lambda _: None)
    master_binary = '/image/site-packages/mooncake/mooncake_master'
    monkeypatch.setattr(deploy, 'preflight', lambda _: {'mooncake_store': {'master_binary': master_binary}})
    monkeypatch.setattr(deploy.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(deploy.socket, 'socket', lambda *args, **kw: nullcontext(
        SimpleNamespace(bind=lambda address: None)))
    monkeypatch.setattr(deploy.urllib.request, 'urlopen', lambda *args, **kw: nullcontext(
        SimpleNamespace(status=200)))
    monkeypatch.setattr(deploy, 'server_children', lambda _: [])
    events, processes, stopped = [], [], []

    def launch(command, log):
        name = 'master' if command[0] == master_binary else 'model'
        events.append(name)
        if name == 'model' and failure == 'model':
            raise RuntimeError('model startup failed')
        process = SimpleNamespace(pid=1000 + len(processes), poll=lambda: None)
        processes.append(process)
        return process

    def wait_ready(store, process):
        events.append('master-ready')
        assert process is processes[0]
        assert Path(store['config_path']).is_file()
        if failure == 'master':
            raise TimeoutError('master startup failed')

    def stop_loop(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(deploy, 'launch', launch)
    monkeypatch.setattr(deploy.mooncake_store, 'wait_ready', wait_ready)
    monkeypatch.setattr(deploy.time, 'sleep', stop_loop)
    monkeypatch.setattr(deploy, 'terminate_all', lambda jobs, groups=(): stopped.append(list(jobs)))
    if failure:
        with pytest.raises((RuntimeError, TimeoutError), match='startup failed'):
            deploy.main()
    else:
        deploy.main()
    assert events == (['master', 'master-ready'] if failure == 'master'
                      else ['master', 'master-ready', 'model'])
    assert stopped == [processes[1:], [processes[0]]]
    saved = json.loads((Path(cfg['root']) / 'deployment.json').read_text())
    assert saved['status'] == ('failed' if failure else 'stopped')
    assert saved['mooncake_store']['master_pid'] == processes[0].pid


def test_aggregate_defaults_to_existing_shared_store():
    result, cfg = preview('aggre')
    assert result.returncode == 0, result.stderr
    store = cfg['mooncake_store']
    assert store['enabled'] and store['config']['protocol'] == 'rdma'
    assert store['config']['device_name'] == 'mlx5_1'
    assert cfg['servers'][0]['kv_transfer_config']['kv_connector'] == 'MooncakeStoreConnector'
