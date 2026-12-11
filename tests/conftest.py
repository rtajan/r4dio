import pytest
import streampu as spu


@pytest.fixture
def no_auto_exec():
    """Build a graph without executing its tasks (as for a Sequence of several threads)."""
    previous = spu.Task.call_auto_exec
    spu.Task.call_auto_exec = False
    yield
    spu.Task.call_auto_exec = previous
