"""
Logging, crash capture and shareable problem reports.

The app previously had none of this. When a 16384 bake died reading its own
biomes.png back, the user got a one-line dialog, 615 MB of half-written world
left on disk, and nothing to send anybody. Everything here exists so that a
failure produces one file that fully explains itself.
"""
import getpass
import io
import logging
import logging.handlers
import os
import platform
import shutil
import sys
import threading
import time
import traceback
from contextlib import contextmanager

import paths

LOGGER_NAME = "hydrogen"
_log = logging.getLogger(LOGGER_NAME)

# Kept in memory so a report can include recent history even when the log file
# is unwritable (read-only install, locked file, permissions).
_RING = None
_RING_CAPACITY = 4000

_session_started = time.time()
_current_stage = None
_stage_history = []


class _RingHandler(logging.Handler):
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.records = []

    def emit(self, record):
        try:
            self.records.append(self.format(record))
            if len(self.records) > self.capacity:
                del self.records[: len(self.records) - self.capacity]
        except Exception:
            pass


def peak_rss_mb():
    """Peak resident memory in MB, or None where it cannot be determined."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KB, macOS reports bytes.
        return usage / 1024.0 if sys.platform != "darwin" else usage / 1048576.0
    except Exception:
        pass
    try:
        import ctypes
        import ctypes.wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.wintypes.DWORD),
                        ("PageFaultCount", ctypes.wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = PMC()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / 1048576.0
    except Exception:
        pass
    return None


def setup_logging(level=logging.INFO, console=True):
    """
    Installs file + ring + optional console logging. Safe to call more than once.
    Returns the log file path, or None if no file could be opened.
    """
    global _RING
    if getattr(setup_logging, "_done", False):
        return getattr(setup_logging, "_path", None)

    _log.setLevel(logging.DEBUG)
    _log.propagate = False
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")

    _RING = _RingHandler(_RING_CAPACITY)
    _RING.setFormatter(fmt)
    _RING.setLevel(logging.DEBUG)
    _log.addHandler(_RING)

    path = None
    try:
        os.makedirs(paths.log_dir(), exist_ok=True)
        path = os.path.join(paths.log_dir(), "hydrogen.log")
        fh = logging.handlers.RotatingFileHandler(
            path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        _log.addHandler(fh)
    except Exception as exc:
        path = None
        sys.stderr.write(f"Could not open a log file: {exc}\n")

    if console and sys.stderr is not None:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(fmt)
        ch.setLevel(level)
        _log.addHandler(ch)

    setup_logging._done = True
    setup_logging._path = path
    _log.info("=" * 60)
    _log.info("Hydrogen 2026 session start")
    for line in describe_environment_lines():
        _log.info("  %s", line)
    return path


def log_path():
    return getattr(setup_logging, "_path", None)


def get_logger(name=None):
    return _log.getChild(name) if name else _log


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def describe_environment_lines():
    lines = [
        f"python      {sys.version.split()[0]} ({platform.python_implementation()})",
        f"platform    {platform.platform()}",
        f"executable  {sys.executable}",
        f"frozen      {getattr(sys, 'frozen', False)}",
        f"cwd         {os.getcwd()}",
    ]
    for mod in ("numpy", "PIL", "PyQt6.QtCore", "gi"):
        try:
            if mod == "PIL":
                import PIL
                lines.append(f"Pillow      {PIL.__version__}")
            elif mod == "numpy":
                import numpy
                lines.append(f"numpy       {numpy.__version__}")
            elif mod == "PyQt6.QtCore":
                from PyQt6.QtCore import QT_VERSION_STR, PYQT_VERSION_STR
                lines.append(f"Qt          {QT_VERSION_STR} / PyQt {PYQT_VERSION_STR}")
            else:
                import gi
                lines.append(f"PyGObject   {gi.__version__}")
        except Exception:
            lines.append(f"{mod:11s} not available")

    try:
        env = paths.describe_environment()
        lines.append(f"game_dir    {env['game_dir']}")
        lines.append(f"worlds_dir  {env['worlds_dir']}")
        lines.append(f"mods        {len(env['mods'])}")
    except Exception as exc:
        lines.append(f"path discovery failed: {exc}")

    try:
        total, used, free = shutil.disk_usage(paths.generated_worlds_dir()
                                              if os.path.isdir(paths.generated_worlds_dir())
                                              else os.path.expanduser("~"))
        lines.append(f"disk free   {free / 2**30:.1f} GB of {total / 2**30:.1f} GB")
    except Exception:
        pass

    mem = _total_ram_gb()
    if mem:
        lines.append(f"system RAM  {mem:.1f} GB")
    return lines


def _total_ram_gb():
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Stage instrumentation
# ---------------------------------------------------------------------------

@contextmanager
def stage(name, **context):
    """
    Wraps one pipeline stage: logs entry with context, times it, records peak
    memory, and on failure attaches the stage and its context to the exception
    so the report says which step died and what it was working on.
    """
    global _current_stage
    previous = _current_stage
    _current_stage = name
    ctx = " ".join(f"{k}={v}" for k, v in context.items())
    _log.info("stage start: %s%s", name, f"  [{ctx}]" if ctx else "")
    t0 = time.time()
    try:
        yield
    except Exception as exc:
        elapsed = time.time() - t0
        _stage_history.append((name, elapsed, "FAILED", dict(context)))
        _log.error("stage FAILED: %s after %.2fs -- %s: %s",
                   name, elapsed, type(exc).__name__, exc)
        _log.debug("%s", traceback.format_exc())
        if not hasattr(exc, "hydrogen_stage"):
            exc.hydrogen_stage = name
            exc.hydrogen_context = dict(context)
        raise
    else:
        elapsed = time.time() - t0
        rss = peak_rss_mb()
        _stage_history.append((name, elapsed, "ok", dict(context)))
        _log.info("stage done:  %s in %.2fs%s", name, elapsed,
                  f"  peak RSS {rss:.0f} MB" if rss else "")
    finally:
        _current_stage = previous


def stage_history():
    return list(_stage_history)


def reset_stages():
    _stage_history.clear()


# ---------------------------------------------------------------------------
# Crash capture
# ---------------------------------------------------------------------------

_crash_callbacks = []


def on_crash(callback):
    """Register a callback(exc_type, exc, tb, report_path) for unhandled errors."""
    _crash_callbacks.append(callback)


def install_excepthooks():
    """
    Routes unhandled exceptions -- on the main thread AND on worker threads --
    into the log and a report file. Without the threading hook a crash inside a
    bake thread vanished completely.
    """
    if getattr(install_excepthooks, "_done", False):
        return
    prev_hook = sys.excepthook

    def handle(exc_type, exc, tb, thread_name="MainThread"):
        if issubclass(exc_type, KeyboardInterrupt):
            prev_hook(exc_type, exc, tb)
            return
        _log.critical("UNHANDLED EXCEPTION on %s", thread_name, exc_info=(exc_type, exc, tb))
        try:
            report = write_report(exc=exc, tb=tb)
        except Exception:
            report = None
        for cb in list(_crash_callbacks):
            try:
                cb(exc_type, exc, tb, report)
            except Exception:
                pass

    sys.excepthook = lambda t, e, tb: handle(t, e, tb)

    def thread_hook(args):
        if args.exc_type is SystemExit:
            return
        handle(args.exc_type, args.exc_value, args.exc_traceback,
               getattr(args.thread, "name", "worker"))

    threading.excepthook = thread_hook
    install_excepthooks._done = True


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def build_report(exc=None, tb=None, settings=None, extra=None, world_dir=None):
    """Returns the full report text. Safe to call at any time."""
    out = io.StringIO()
    w = out.write
    w("Hydrogen 2026 diagnostic report\n")
    w("=" * 60 + "\n")
    w(f"generated   {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    w(f"session up  {time.time() - _session_started:.0f}s\n")
    rss = peak_rss_mb()
    if rss:
        w(f"peak memory {rss:.0f} MB\n")
    w("\n-- environment --\n")
    for line in describe_environment_lines():
        w(f"  {line}\n")

    if settings is not None:
        w("\n-- settings --\n")
        for k in sorted(vars(settings)):
            w(f"  {k:16s} {getattr(settings, k)!r}\n")

    if _stage_history:
        w("\n-- stages --\n")
        for name, elapsed, status, ctx in _stage_history:
            c = " ".join(f"{k}={v}" for k, v in ctx.items())
            w(f"  {status:7s} {elapsed:7.2f}s  {name}{'  [' + c + ']' if c else ''}\n")

    if exc is not None:
        w("\n-- failure --\n")
        w(f"  stage     {getattr(exc, 'hydrogen_stage', _current_stage or 'unknown')}\n")
        ctx = getattr(exc, "hydrogen_context", None)
        if ctx:
            w(f"  context   {ctx}\n")
        w(f"  type      {type(exc).__name__}\n")
        w(f"  message   {exc}\n")
        w("\n-- traceback --\n")
        if tb is not None:
            w("".join(traceback.format_exception(type(exc), exc, tb)))
        else:
            w("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))

    if world_dir:
        w("\n-- world folder --\n")
        try:
            import worldcheck
            problems = worldcheck.check_world(world_dir)
            w(f"  {world_dir}\n")
            for f in sorted(os.listdir(world_dir)):
                p = os.path.join(world_dir, f)
                w(f"    {os.path.getsize(p):>12,d}  {f}\n")
            w(f"  problems: {len(problems)}\n")
            for p in problems:
                w(f"    [{p.severity}] {p.message}\n")
        except Exception as e:
            w(f"  could not inspect: {e}\n")

    if extra:
        w("\n-- extra --\n")
        w(str(extra) + "\n")

    if _RING and _RING.records:
        w("\n-- recent log --\n")
        for line in _RING.records[-250:]:
            w(f"  {line}\n")

    return out.getvalue()


def write_report(exc=None, tb=None, settings=None, extra=None, world_dir=None,
                 dest=None):
    """Writes a report file and returns its path (or None)."""
    text = build_report(exc=exc, tb=tb, settings=settings, extra=extra,
                        world_dir=world_dir)
    if dest is None:
        try:
            os.makedirs(paths.log_dir(), exist_ok=True)
        except Exception:
            return None
        dest = os.path.join(
            paths.log_dir(),
            time.strftime("hydrogen-report-%Y%m%d-%H%M%S.txt"))
    try:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(text)
        _log.info("wrote diagnostic report: %s", dest)
        return dest
    except Exception as e:
        _log.error("could not write report: %s", e)
        return None
