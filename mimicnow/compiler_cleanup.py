"""Bounded teardown of this process's completed Torch 2.11 compiler pools.

Called after training/checkpoint completion. It never changes compilation or
training work. Linux pidfds prevent signaling a recycled process identifier.
Unsupported pool implementations retain Torch's ordinary exit handling.
"""
import os
from pathlib import Path
import select
import signal
import threading
import time


def owned_worker_handles(managers):
    """Snapshot only live compiler managers and their identifiable descendants."""
    own_pid = os.getpid()
    handles = []
    roots = {}
    try:
        for manager in managers:
            if manager.poll() is not None:
                continue
            pid = manager.pid
            fd = os.pidfd_open(pid)
            try:
                proc = Path(f'/proc/{pid}')
                # comm is parenthesized and may contain spaces or parentheses.
                fields = proc.joinpath('stat').read_text().rpartition(') ')[2].split()
                argv = proc.joinpath('cmdline').read_bytes().split(b'\0')
                if (int(fields[1]) != own_pid or len(argv) < 2 or
                        not argv[1].endswith(b'/compile_worker/__main__.py') or
                        f'--parent={own_pid}'.encode() not in argv):
                    raise ValueError('Compiler manager ownership could not be established')
                roots[pid] = argv[1]
                handles.append((pid, fields[19], fd))
            except BaseException:
                os.close(fd)
                raise
        for proc in Path('/proc').iterdir():
            if not proc.name.isdecimal() or int(proc.name) in roots:
                continue
            fd = None
            try:
                fd = os.pidfd_open(int(proc.name))
                fields = proc.joinpath('stat').read_text().rpartition(') ')[2].split()
                argv = proc.joinpath('cmdline').read_bytes().split(b'\0')
                # Fork pool workers share their manager's argv. Require a direct
                # parent in the verified roots as well as that exact command.
                parent = int(fields[1])
                if (parent in roots and len(argv) > 1 and argv[1] == roots[parent]
                        and f'--parent={own_pid}'.encode() in argv):
                    handles.append((int(proc.name), fields[19], fd))
                    fd = None
            except (ProcessLookupError, FileNotFoundError, PermissionError):
                pass
            finally:
                if fd is not None:
                    os.close(fd)
        return handles
    except BaseException:
        for _, _, fd in handles:
            os.close(fd)
        raise


def finish_owned_pools(managers, shutdown, grace_s=5., terminate_s=2.):
    """Try official shutdown; reap only snapshotted workers if they remain."""
    start = time.monotonic()
    handles = owned_worker_handles(managers)
    errors = []
    signals = []

    def close():
        try:
            shutdown()
        except BaseException as exc:
            errors.append(f'{type(exc).__name__}: {exc}')

    worker = threading.Thread(target=close, name='compiler-teardown', daemon=True)
    worker.start()
    try:
        worker.join(grace_s)

        def remaining():
            return [(pid, ticks, fd) for pid, ticks, fd in handles
                    if not select.select([fd], [], [], 0)[0]]

        for sig, timeout in ((signal.SIGTERM, terminate_s), (signal.SIGKILL, 1.)):
            alive = remaining()
            if not alive:
                break
            for pid, ticks, fd in alive:
                try:
                    signal.pidfd_send_signal(fd, sig)
                    signals.append({'pid': pid, 'start_ticks': ticks, 'signal': sig.name})
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + timeout
            while remaining() and time.monotonic() < deadline:
                time.sleep(.01)
        worker.join(1.)
        result = {'elapsed_s': time.monotonic() - start,
                  'snapshot_workers': len(handles), 'signals': signals,
                  'remaining_workers': [pid for pid, _, _ in remaining()],
                  'shutdown_thread_finished': not worker.is_alive(), 'errors': errors}
        result['passed'] = not (result['remaining_workers'] or errors or worker.is_alive())
        return result
    finally:
        for _, _, fd in handles:
            os.close(fd)


def shutdown_inductor_workers():
    import torch
    if not torch.__version__.startswith('2.11.') or not hasattr(os, 'pidfd_open'):
        return {'status': 'unsupported; retaining ordinary Torch exit handling'}
    from torch._inductor import async_compile
    from torch._inductor.compile_worker.subproc_pool import SubprocPool
    pools = list(async_compile._pool_set)
    if any(not isinstance(pool, SubprocPool) for pool in pools):
        return {'status': 'unsupported pool; retaining ordinary Torch exit handling'}
    if not pools:
        return {'status': 'no compiler pools', 'passed': True, 'elapsed_s': 0.}
    # No incomplete compile task may be terminated, even after a training error.
    for pool in pools:
        with pool.futures_lock:
            if pool.pending_futures:
                return {'status': 'pending compilation; retaining ordinary Torch exit handling'}
    return finish_owned_pools([p.process for p in pools], async_compile.shutdown_compile_workers)
