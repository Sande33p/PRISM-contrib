"""Repository-level pytest configuration: registers the hooks for PR #21's tests.

The hooks for tests that PR #21 (AI-ModCon/PRISM) brings in live in
tests/pr21_compat_hooks.py, where the lint gate reads them. Registered here, at the
repository root, they apply to every test path; pytest accepts ``pytest_plugins``
only in such a top-level conftest.py.
"""

pytest_plugins = ("tests.pr21_compat_hooks",)
