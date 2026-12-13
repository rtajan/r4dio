"""The documentation is tested: its examples, the examples of the docstrings, and its
completeness (every public function documented with an example, every example shown)."""

import doctest
import inspect
import importlib.util
import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import streampu as spu

import r4dio as r4

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXAMPLES = sorted((DOCS / "examples").glob("*.py"))
PAGES = sorted(DOCS.rglob("*.md"))


@pytest.fixture
def restore_auto_exec():
    yield
    spu.Task.call_auto_exec = True


@pytest.mark.parametrize("script", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_runs(script, tmp_path, monkeypatch, restore_auto_exec):
    """Each example runs, and its final assertions hold."""
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script), run_name="__main__")


def _public_functions():
    """Functions of r4.__all__, and the public functions of the submodules it lists (r4.design...)."""
    funcs = []
    for name in r4.__all__:
        obj = getattr(r4, name)
        if inspect.ismodule(obj):
            funcs += [f for n, f in inspect.getmembers(obj, inspect.isfunction)
                      if not n.startswith("_") and f.__module__ == obj.__name__]
        else:
            funcs.append(obj)
    return funcs


FUNCS = _public_functions()
IDS = [f"{f.__module__.removeprefix('r4dio.')}.{f.__name__}" for f in FUNCS]


@pytest.mark.parametrize("func", FUNCS, ids=IDS)
def test_docstring_examples(func, tmp_path, monkeypatch, restore_auto_exec):
    """The examples of the docstrings run and print what they show."""
    monkeypatch.chdir(tmp_path)  # some examples write files
    finder = doctest.DocTestFinder(recurse=False)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    tests = finder.find(func, globs={"np": np, "spu": spu, "r4": r4})
    assert tests and tests[0].examples, f"{func.__name__} has no example"
    for t in tests:
        runner.run(t)
    assert runner.summarize(verbose=False).failed == 0


@pytest.mark.parametrize("func", FUNCS, ids=IDS)
def test_public_function_is_documented(func):
    """Every public function has a complete docstring and an entry in the reference."""
    doc = func.__doc__ or ""
    for section in ("Args:", "Returns:", "Raises:", "Notes:", "Examples:"):
        assert section in doc, f"{func.__name__}: no '{section}' section"
    entry = f"::: {func.__module__}.{func.__name__}"
    lines = {line.strip() for p in (DOCS / "reference").glob("*.md") for line in p.read_text().splitlines()}
    assert entry in lines, f"'{entry}' missing"


def test_every_example_is_shown():
    """Every example script is included in at least one page, with existing sections."""
    included = {}
    for page in PAGES:
        for name, section in re.findall(r'--8<-- "([\w.]+\.py):?(\w*)"', page.read_text()):
            included.setdefault(name, set()).add(section)
    for script in EXAMPLES:
        assert script.name in included, f"{script.name} is not shown in the documentation"
        text = script.read_text()
        for section in included[script.name] - {""}:
            assert f"[start:{section}]" in text and f"[end:{section}]" in text, f"{script.name}:{section}"


@pytest.mark.skipif(importlib.util.find_spec("mkdocs") is None, reason="MkDocs not installed (extra 'docs')")
def test_readme_example_is_the_tested_one():
    """The example of the README is docs/examples/showcase.py, which runs in the tests."""
    snippet = (DOCS / "examples" / "showcase.py").read_text().split("# --8<-- [start:showcase]\n")[1]
    snippet = snippet.split("# --8<-- [end:showcase]")[0].rstrip()
    assert f"```python\n{snippet}\n```" in (ROOT / "README.md").read_text(), "copy showcase.py into README.md"


def test_site_builds_strict(tmp_path):
    """The site builds without warning: links, snippets and references all resolve."""
    res = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "-q", "-d", str(tmp_path / "site")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr[-3000:]
