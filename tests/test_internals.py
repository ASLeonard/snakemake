import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from functools import partial
from types import SimpleNamespace
from snakemake.cli import parse_set_resources
from io import StringIO
from snakemake.profiles import ProfileConfigFileParser
import textwrap
import pytest

import snakemake.common as common
from snakemake.common import is_local_file
from snakemake.exceptions import CacheMissException
from snakemake.executors.local import Executor as LocalExecutor
from snakemake.pathvars import Pathvars
from snakemake.ioutils import subpath
from snakemake.iocontainers import Wildcards, InputFiles
from snakemake.scheduling import job_scheduler
from snakemake.scheduling.job_scheduler import JobRateLimiter, JobScheduler
from snakemake.settings.types import MaxJobsPerTimespan
from snakemake.workflow import Workflow
from snakemake_interface_common.exceptions import WorkflowError


def test_subpath():
    assert subpath("test.txt", strip_suffix=".txt") == "test"
    assert subpath("test.txt", basename=True) == "test.txt"
    assert subpath("test.txt", parent=True) == "."
    assert subpath("test.txt", ancestor=1) == "."
    assert subpath("test.txt", ancestor=2) == "."

    assert (
        subpath(lambda wildcards, input: "test.txt", strip_suffix=".txt")(
            Wildcards(), input=InputFiles()
        )
        == "test"
    )
    assert subpath("results/foo/test.txt", parent=True) == "results/foo"
    assert subpath("results/foo/test.txt", ancestor=1) == "results/foo"
    assert subpath("results/foo/test.txt", ancestor=2) == "results"
    assert subpath("results/foo/test.txt", ancestor=3) == "."


def test_is_local_file_detects_local_paths():
    assert is_local_file("Snakefile")
    assert is_local_file("/tmp/Snakefile")
    assert is_local_file("file:///tmp/Snakefile")
    assert is_local_file("file:Snakefile")


def test_is_local_file_detects_windows_drive_paths(monkeypatch):
    monkeypatch.setattr(common, "ON_WINDOWS", True)

    assert is_local_file("C:/workflow/Snakefile")
    assert is_local_file("C:\\workflow\\Snakefile")


def test_is_local_file_rejects_remote_and_shorthand_uris():
    assert not is_local_file("https://example.com/workflow/Snakefile")
    assert not is_local_file("gh:owner/repo@main")
    assert not is_local_file("gl:group/project@main")
    assert not is_local_file("s3://bucket/workflow/Snakefile")


def test_pathvars_missing():
    with pytest.raises(WorkflowError):
        Pathvars.from_config({"pathvars": {"results": "myresults"}}).apply(
            "<bar>/log.txt"
        )


def test_pathvars_level():
    # test that pathvars from different levels have the correct priority
    # rule > module_config > module > config > workflow > default

    # default
    pv = Pathvars.with_defaults()
    assert pv.get("results") == "results"
    assert pv.get("logs") == "logs"
    assert pv.get("resources") == "resources"
    assert pv.get("benchmarks") == "benchmarks"
    assert pv.apply("<results>/foo.txt") == "results/foo.txt"
    assert pv.apply("<logs>/foo.txt") == "logs/foo.txt"
    assert pv.apply("<resources>/foo.txt") == "resources/foo.txt"
    assert pv.apply("<benchmarks>/foo.txt") == "benchmarks/foo.txt"

    # workflow
    pv.update(Pathvars.from_workflow({"results": "wf_results"}))
    assert pv.get("results") == "wf_results"
    assert pv.get("logs") == "logs"

    # config
    pv.update(Pathvars.from_config({"pathvars": {"logs": "cfg_logs"}}))
    assert pv.get("results") == "wf_results"
    assert pv.get("logs") == "cfg_logs"

    # module
    pv.update(Pathvars.from_module({"results": "mod_results", "logs": "mod_logs"}))
    assert pv.get("results") == "mod_results"
    assert pv.get("logs") == "mod_logs"

    # module_config
    pv.update(
        Pathvars.from_config(
            {"pathvars": {"logs": "modcfg_logs", "benchmarks": "modcfg_benchmarks"}},
            module_level=True,
        )
    )
    assert pv.get("results") == "mod_results"
    assert pv.get("logs") == "modcfg_logs"
    assert pv.get("benchmarks") == "modcfg_benchmarks"

    # rule
    pv.update(
        Pathvars.from_rule({"logs": "rule_logs", "benchmarks": "rule_benchmarks"})
    )
    assert pv.get("results") == "mod_results"
    assert pv.get("logs") == "rule_logs"
    assert pv.get("benchmarks") == "rule_benchmarks"
    assert pv.apply("<results>/foo.txt") == "mod_results/foo.txt"
    assert pv.apply("<logs>/foo.txt") == "rule_logs/foo.txt"


def test_profile_parse():
    profile = textwrap.dedent("""
    set-resources:
        rule1:
            slurm_partition: "42"
    """)
    stream = StringIO(profile)
    stream.name = "foo/config.yaml"

    parsed_profile = ProfileConfigFileParser().parse(stream)
    assert parsed_profile == {"set-resources": ["rule1:slurm_partition='42'"]}

    parsed_resources = parse_set_resources(parsed_profile["set-resources"])
    # ensure that resource is still a string after evaluation
    assert (
        parsed_resources["rule1"]["slurm_partition"]
        .evaluate(None, None, None, None, None, None)
        .value
        == "42"
    )


class _FakeTimer:
    """Records timers instead of starting threads."""

    started = []

    def __init__(self, delay, function, args=()):
        self.delay, self.function, self.args = delay, function, args

    def start(self):
        _FakeTimer.started.append(self)


def test_schedule_reevaluation_keeps_one_pending_timer_per_reason(monkeypatch):
    monkeypatch.setattr(job_scheduler.threading, "Timer", _FakeTimer)
    _FakeTimer.started = []
    scheduler = SimpleNamespace(
        _lock=threading.Lock(),
        _open_jobs=threading.Semaphore(0),
        _pending_reevaluations=set(),
    )
    scheduler._reevaluate = partial(JobScheduler._reevaluate, scheduler)
    schedule = partial(JobScheduler._schedule_reevalutation, scheduler)

    schedule("rate_limit", 1)
    schedule("rate_limit", 1)
    schedule("queue_input", 10)
    assert [t.delay for t in _FakeTimer.started] == [1, 10]

    # once the timer fired, the woken up round can schedule the next one
    timer = _FakeTimer.started[0]
    timer.function(*timer.args)
    assert scheduler._open_jobs.acquire(blocking=False)
    assert not scheduler._open_jobs.acquire(blocking=False)
    schedule("rate_limit", 0.5)
    assert [t.delay for t in _FakeTimer.started] == [1, 10, 0.5]


def test_job_rate_limiter_time_until_free(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(job_scheduler, "time", SimpleNamespace(time=lambda: now[0]))
    limiter = JobRateLimiter(MaxJobsPerTimespan(2, "10s"))
    assert limiter.time_until_free() == 10

    limiter.register_jobs(1)
    now[0] = 104.0
    limiter.register_jobs(1)
    assert limiter.get_free_jobs() == 0
    # the first job leaves the timespan at 110
    assert limiter.time_until_free() == 6
    now[0] = 110.0
    assert limiter.get_free_jobs() == 1
    assert limiter.time_until_free() == 4


def test_scheduler_shutdown_and_cancel_include_local_executor():
    class _RecordingExecutor:
        def __init__(self, fail_on=None):
            self.calls = []
            self.fail_on = fail_on

        def shutdown(self):
            self.calls.append("shutdown")
            if self.fail_on == "shutdown":
                raise RuntimeError("shutdown boom")

        def cancel(self):
            self.calls.append("cancel")
            if self.fail_on == "cancel":
                raise RuntimeError("cancel boom")

    primary = _RecordingExecutor()
    local = _RecordingExecutor()
    scheduler = SimpleNamespace(_executor=primary, _local_executor=local)

    JobScheduler._shutdown_executors(scheduler)
    JobScheduler._cancel_executors(scheduler)
    assert primary.calls == ["shutdown", "cancel"]
    assert local.calls == ["shutdown", "cancel"]

    # Local executor is still cleaned up if primary raises, and None is tolerated
    failing_primary = _RecordingExecutor(fail_on="shutdown")
    local2 = _RecordingExecutor()
    scheduler2 = SimpleNamespace(_executor=failing_primary, _local_executor=local2)
    with pytest.raises(RuntimeError, match="shutdown boom"):
        JobScheduler._shutdown_executors(scheduler2)
    assert local2.calls == ["shutdown"]

    failing_cancel = _RecordingExecutor(fail_on="cancel")
    local3 = _RecordingExecutor()
    scheduler3 = SimpleNamespace(_executor=failing_cancel, _local_executor=local3)
    with pytest.raises(RuntimeError, match="cancel boom"):
        JobScheduler._cancel_executors(scheduler3)
    assert local3.calls == ["cancel"]

    none_local = _RecordingExecutor()
    scheduler_no_local = SimpleNamespace(_executor=none_local, _local_executor=None)
    JobScheduler._shutdown_executors(scheduler_no_local)
    JobScheduler._cancel_executors(scheduler_no_local)
    assert none_local.calls == ["shutdown", "cancel"]

    def _make_schedule_stub(finish_fn):
        stub = SimpleNamespace(
            workflow=SimpleNamespace(
                dag=SimpleNamespace(
                    queue_input_jobs=False,
                    has_unfinished_queue_input_jobs=lambda: False,
                ),
                remote_execution_settings=SimpleNamespace(immediate_submit=False),
            ),
            _open_jobs=threading.Semaphore(1),
            _lock=threading.Lock(),
            _finish_jobs=finish_fn,
            _error_jobs=lambda: None,
            open_jobs=[],
            running=set(),
            _errors=False,
            _executor_error=None,
            _user_kill=None,
            keepgoing=False,
            remaining_jobs=[],
            _executor=_RecordingExecutor(),
            _local_executor=_RecordingExecutor(),
        )
        stub._shutdown_executors = partial(JobScheduler._shutdown_executors, stub)
        stub._cancel_executors = partial(JobScheduler._cancel_executors, stub)
        return stub

    # Exception during schedule() cancels both executors and re-raises
    def _raise_boom():
        raise RuntimeError("schedule boom")

    failing_stub = _make_schedule_stub(_raise_boom)
    with pytest.raises(RuntimeError, match="schedule boom"):
        JobScheduler.schedule(failing_stub)
    assert failing_stub._executor.calls == ["cancel"]
    assert failing_stub._local_executor.calls == ["cancel"]

    # Normal exit from schedule() shuts down both executors
    ok_stub = _make_schedule_stub(lambda: None)
    assert JobScheduler.schedule(ok_stub) is True
    assert ok_stub._executor.calls == ["shutdown"]
    assert ok_stub._local_executor.calls == ["shutdown"]


def test_workflow_tear_down_skips_running_event_loop():
    wf = SimpleNamespace(
        injected_conda_envs=[],
        _workdir_handler=None,
        _snakemake_tmp_dir=SimpleNamespace(cleanup=lambda: None),
        _async_lock=threading.Lock(),
        _async_runners={},
        _async_executor=ThreadPoolExecutor(max_workers=2),
    )

    async def _noop():
        return None

    Workflow.async_run(wf, _noop())
    main_loop = wf._async_runners[threading.get_ident()]._loop

    entered = threading.Event()
    release = threading.Event()
    bg_errors = []
    bg_tid = None

    def _bg_worker():
        nonlocal bg_tid
        bg_tid = threading.get_ident()

        async def _hold():
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)

        try:
            Workflow.async_run(wf, _hold())
        except Exception as exc:
            bg_errors.append(exc)

    thread = threading.Thread(target=_bg_worker, daemon=True)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        bg_loop = wf._async_runners[bg_tid]._loop

        # Should not raise Cannot close a running event loop
        Workflow.tear_down(wf)

        assert main_loop.is_closed()
        assert bg_tid in wf._async_runners
        assert not bg_loop.is_closed()
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert bg_errors == []

    # Once the worker thread finishes, a subsequent tear_down closes its loop cleanly
    Workflow.tear_down(wf)
    assert bg_loop.is_closed()
    assert wf._async_runners == {}


def test_local_executor_cached_or_run_outside_event_loop():
    async_calls = []

    def _fake_async_run(coro):
        async_calls.append(coro)
        return asyncio.run(coro)

    def _make_executor():
        return SimpleNamespace(
            workflow=SimpleNamespace(
                workflow_settings=SimpleNamespace(cache=None),
                async_run=_fake_async_run,
            )
        )

    # 1. Caching disabled: run_func executes with no running event loop and no async_run calls
    run_calls = []

    def _record_run(arg):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        run_calls.append(arg)

    executor = _make_executor()
    job_no_cache = SimpleNamespace(rule=SimpleNamespace(cache=None))
    LocalExecutor.cached_or_run(executor, job_no_cache, _record_run, "no_cache")
    assert run_calls == ["no_cache"]
    assert async_calls == []

    # 2. Caching enabled + cache miss: fetch awaited, run_func outside event loop, store awaited
    run_calls.clear()
    async_calls.clear()
    cache_events = []

    class _MissCache:
        output = True

        async def fetch(self, job):
            cache_events.append(("fetch", job))
            raise CacheMissException("miss")

        async def store(self, job):
            cache_events.append(("store", job))

    executor.workflow.workflow_settings.cache = object()
    job_miss = SimpleNamespace(rule=SimpleNamespace(cache=_MissCache()))
    LocalExecutor.cached_or_run(executor, job_miss, _record_run, "miss")
    assert run_calls == ["miss"]
    assert cache_events == [("fetch", job_miss), ("store", job_miss)]
    assert len(async_calls) == 2

    # 3. Caching enabled + cache hit: fetch awaited, run_func and store skipped
    run_calls.clear()
    async_calls.clear()
    cache_events.clear()

    class _HitCache:
        output = True

        async def fetch(self, job):
            cache_events.append(("fetch", job))

        async def store(self, job):
            cache_events.append(("store", job))

    job_hit = SimpleNamespace(rule=SimpleNamespace(cache=_HitCache()))
    LocalExecutor.cached_or_run(executor, job_hit, _record_run, "hit")
    assert run_calls == []
    assert cache_events == [("fetch", job_hit)]
    assert len(async_calls) == 1
