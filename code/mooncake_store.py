"""Embedded Mooncake Store configuration and owned-master lifecycle.

Configuration is stdlib-only so deployment previews do not import vLLM or
Mooncake, write files, allocate Store memory, or start processes.
"""
import hashlib
import importlib.metadata
import json
import os
from decimal import Decimal
from pathlib import Path
import re
import shlex
import socket
import time


def _switch(env, name, default):
    value = env.get(name, default)
    if value not in ('0', '1'):
        raise ValueError(f'{name} must be 0 or 1')
    return value == '1'


def _size_bytes(value, name):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|KIB|MIB|GIB)?', value.strip().upper())
    if not match:
        raise ValueError(f'{name} must be positive bytes or a size such as 4GB')
    unit = (match[2] or 'B').replace('IB', 'B')
    size = int(Decimal(match[1]) * {'B': 1, 'KB': 1024, 'MB': 1024**2, 'GB': 1024**3}[unit])
    if size <= 0:
        raise ValueError(f'{name} must be greater than zero')
    return size


def configure(cfg, env):
    """Add the Store plan without changing any existing model settings."""
    enabled = _switch(env, 'ENABLE_MOONCAKE_STORE', '0')
    cfg['mooncake_store'] = dict(enabled=enabled)
    if not enabled:
        return
    port = int(env.get('MOONCAKE_STORE_MASTER_PORT', '50051' if cfg['mode'] == 'aggre' else '50052'))
    if not 0 < port < 65536:
        raise ValueError('MOONCAKE_STORE_MASTER_PORT must be in 1..65535')
    timeout = int(env.get('MOONCAKE_STORE_STARTUP_TIMEOUT', '60'))
    if timeout <= 0:
        raise ValueError('MOONCAKE_STORE_STARTUP_TIMEOUT must be greater than zero')
    protocol = env.get('MOONCAKE_STORE_PROTOCOL', 'rdma')
    if protocol not in ('rdma', 'tcp'):
        raise ValueError('MOONCAKE_STORE_PROTOCOL must be rdma or tcp')
    segment = _size_bytes(env.get('MOONCAKE_STORE_SEGMENT_SIZE', '4GB'), 'MOONCAKE_STORE_SEGMENT_SIZE')
    buffer = _size_bytes(env.get('MOONCAKE_STORE_LOCAL_BUFFER_SIZE', '1GB'), 'MOONCAKE_STORE_LOCAL_BUFFER_SIZE')
    lookup_async = _switch(env, 'MOONCAKE_STORE_LOOKUP_ASYNC', '0')
    prefix = env.get('MOONCAKE_STORE_CACHE_PREFIX', 'performance-eva').strip()
    if not prefix:
        raise ValueError('MOONCAKE_STORE_CACHE_PREFIX must not be empty')
    folder = Path(cfg['root']) / 'mooncake'
    config_path = str(folder / 'config.json')
    config = dict(mode='embedded', metadata_server='P2PHANDSHAKE',
                  master_server_address=f'127.0.0.1:{port}',
                  global_segment_size=segment, local_buffer_size=buffer,
                  protocol=protocol, device_name=env.get('MOONCAKE_STORE_DEVICE_NAME', ''),
                  enable_offload=False)
    # Launch through the selected image interpreter, not a PATH-selected CLI.
    command = [env['PYTHON_BIN'], '-I', '-m', 'mooncake.cli',
               f'--rpc_port={port}', '--rpc_address=127.0.0.1',
               '--enable_offload=false', '--enable_ha=false',
               '--enable_http_metadata_server=false', '--enable_metric_reporting=false']
    workers = 0
    for server in cfg['servers']:
        if server['role'] not in ('aggre', 'prefill'):
            continue
        workers += len(server['gpus'])
        # DP rank is deliberately absent: compatible DP replicas share keys.
        identity = dict(model=cfg['model_path'], tp=server['tp'], pp=1,
                        dtype='bfloat16', kv_dtype='auto', block_size=cfg['kv_block_size'],
                        layout=env['KV_CACHE_LAYOUT'], attention_backend=env.get('ATTENTION_BACKEND', ''),
                        speculative_config=cfg['speculative_config'])
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        server['mooncake_store_connector'] = dict(
            kv_connector='MooncakeStoreConnector', kv_role='kv_both',
            kv_load_failure_policy='fail',
            kv_connector_extra_config=dict(cache_prefix=f'{prefix}:{digest}',
                                           load_async=True, lookup_async=lookup_async,
                                           save_decode_cache=False))
    cfg['mooncake_store'].update(
        config=config, config_path=config_path, directory=str(folder),
        master_command=command, master_port=port, startup_timeout=timeout,
        worker_count=workers, total_segment_bytes=workers * segment,
        total_local_buffer_bytes=workers * buffer)
    cfg['ports'].append(port)


def preflight(store):
    """Check installed image APIs without constructing a Store or engine."""
    import mooncake.cli
    import mooncake.store
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.mooncake_store import MooncakeStoreConfig

    config = MooncakeStoreConfig(**store['config'])
    if config.mode != 'embedded':
        raise RuntimeError('The image does not support embedded Mooncake Store')
    required = ('setup', 'register_buffer', 'batch_is_exist',
                'batch_put_from_multi_buffers', 'batch_get_into_multi_buffers', 'close')
    cls = getattr(mooncake.store, 'MooncakeDistributedStore', None)
    missing = [name for name in required if not callable(getattr(cls, name, None))]
    if missing or not hasattr(mooncake.store, 'ReplicateConfig'):
        raise RuntimeError(f'Image Mooncake Store API is incompatible: missing {missing}; '
                           'ReplicateConfig is also required. No packages were installed.')
    connector = KVConnectorFactory.get_connector_class(
        KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both'))
    binary = Path(mooncake.cli.__file__).resolve().with_name('mooncake_master')
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f'Image Mooncake master is not executable: {binary}')
    versions = {}
    for name in ('mooncake-transfer-engine', 'mooncake-transfer-engine-cu13',
                 'mooncake-transfer-engine-cuda13'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return dict(status='passed', module=mooncake.store.__file__, master_binary=str(binary),
                connector_module=connector.__module__, distribution_versions=versions,
                note='Image imports/API only; Store allocation and GPU transfers are not checked.')


def write_config(store):
    """Persist the exact config and master command belonging to this run."""
    folder = Path(store['directory'])
    folder.mkdir()
    Path(store['config_path']).write_text(json.dumps(store['config'], indent=2) + '\n')
    (folder / 'command.txt').write_text(shlex.join(store['master_command']) + '\n')


def wait_ready(store, process):
    """Wait for this owned master's RPC listener, before any model is launched."""
    deadline = time.monotonic() + store['startup_timeout']
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Mooncake master exited; inspect {store['directory']}/master.log")
        try:
            with socket.create_connection(('127.0.0.1', store['master_port']), timeout=1):
                if process.poll() is not None:
                    raise RuntimeError('Mooncake master exited during startup')
                return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"Mooncake master RPC startup timed out; inspect {store['directory']}/master.log")
