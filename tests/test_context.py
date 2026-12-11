"""Tasks recorded in the StreamPU context: a sequence built from its first tasks holds each
task once (what tools that build the sequence from the script do, e.g. SPUlse)."""

import contextlib

import numpy as np
import pytest
import streampu as spu
from streampu._context_manager import _Context

import r4dio as r4


@contextlib.contextmanager
def context():
    ctx = _Context("test")
    spu._context_manager.open_context(ctx)
    spu.Task.call_auto_exec = False
    try:
        yield ctx
    finally:
        spu.Task.call_auto_exec = True
        spu._context_manager.close_context(ctx)


def names(ctx):
    seq = spu.Sequence(list(ctx._firsts), 1)
    return [f"{t.module.name}.{t.name}" for t in seq.get_tasks_per_threads()[0]]


@pytest.mark.parametrize("source", ["file", "nco", "radio"])
def test_sources_are_first_once(tmp_path, source):
    path = tmp_path / "x.cf32"
    np.ones(64, np.complex64).tofile(path)
    with context() as ctx:
        if source == "file":
            x = r4.source_file(path, 16)
        elif source == "nco":
            x = r4.nco(16, 0.1)
        else:
            x = r4.radio_rx("driver=sim", 16, rate=1e6, max_frames=4)
        y = r4.fir(r4.abs2(x), [0.5, 0.5])
        r4.sink_file(y, tmp_path / "y.f32")
    assert len(ctx._firsts) == 1
    got = names(ctx)
    assert len(got) == 4 and len(set(got)) == 4, got


def test_branches_and_two_inputs_once(tmp_path):
    path = tmp_path / "x.cf32"
    np.ones(64, np.complex64).tofile(path)
    with context() as ctx:
        x = r4.source_file(path, 16)
        a = r4.mul(x, r4.conj(x))  # two inputs fed by the same source, through two paths
        spu.sink_no(len(a), spu.float32).send(a, auto_exec=False)
        b = r4.abs(x)
        spu.sink_no(len(b), spu.float32).send(b, auto_exec=False)
    assert len(names(ctx)) == 6, names(ctx)
