"""
Minimal stub for `flask` to silence editor/linter warnings in development.
This file is a development-time aid only. It raises clear ImportError at
runtime to prompt installation of the real `Flask` package. Remove this
stub after installing `flask` in your environment.
"""
from types import SimpleNamespace

class Flask:
    def __init__(self, name=None):
        raise ImportError(
            "The real 'flask' package is not installed.\n"
            "Install it with: pip install flask\n"
            "This stub exists only to silence editor warnings."
        )

def render_template(*args, **kwargs):
    raise ImportError(
        "The real 'flask' package is not installed.\n"
        "Install it with: pip install flask\n"
        "This stub exists only to silence editor warnings."
    )

# Provide a simple request placeholder to stop static analyzer errors
request = SimpleNamespace()

# Expose common names
__all__ = ["Flask", "render_template", "request"]
