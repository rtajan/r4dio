# Development

## Adding a module

A module is finished only when all of the following are done. The tests check most of them.

1. **C++.** The computation in a free function of `cpp/include/r4dio/Kernel/` when it can
   be reused or optimized on its own; the module in `cpp/include/r4dio/Module/<Family>/`,
   derived from `r4dio::Block` (or `r4dio::Filter` for a filter with memory). Sockets
   `in` and `out`; short names for the other ones (`mu`, `cfo`...).
2. **Replicability.** A module without memory calls `make_replicable()` at the end of its
   constructor. A module whose output depends on previous frames does not.
3. **Binding** in `cpp/src/wrapper/<family>.cpp`, for `float32` and `float64`, real and IQ
   when both make sense. Then regenerate the stubs of the extension,
   `scripts/generate_stubs.sh` (with `pip install pybind11-stubgen==2.5.5`), and commit
   `r4dio/_cpp.pyi`: the CI checks that they are up to date.
4. **Function** in `r4dio/<family>.py`, exported in `r4dio/__init__.py`, with a complete
   Google-style docstring: formula, arguments with their units and real/IQ mode, return
   value, errors, `Notes` (module, task, sockets, replicable or not) and `Examples`
   (doctest).
5. **Tests** in `tests/`, against numpy or scipy: `float32` and `float64`, real and IQ,
   several frames, `reset()` if any, threads.
6. **Documentation.** An entry in `docs/reference/`, a section in a guide, and an example
   in `docs/examples/` included in the guide with `--8<--`. The example ends with
   assertions that check what it prints.
7. **Comparison** with the module it replaces, if it comes from an older project.

## Tests of the documentation

`tests/test_docs.py` runs every script of `docs/examples/`, the examples of the docstrings,
checks that every public function is in the reference with an example, that every example
is used by a page, and builds the site with `mkdocs build --strict` when MkDocs is installed.
