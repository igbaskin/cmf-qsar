"""
The package supports Python 3.10 and later. From Python 3.12 on, an f-string may hold its own
quote, a backslash or a comment inside a replacement field (the part between braces). Python
3.10 and 3.11 refuse all of these with a syntax error. A file with such a string then stops the
whole test run on Python 3.10, and a newer Python does not show it.

This test reads every Python file of the repository with the tokenizer of the running Python
and reports the f-strings that Python 3.10 refuses. It needs Python 3.12 or later, where the
tokenizer reports the parts of an f-string.
"""
import io
import os
import sys
import token
import tokenize

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ("cmfqsar", "benchmarks", "tests", "docs", "examples")
SKIPPED_FOLDERS = {"__pycache__", "cache", "results", "node_modules"}


def python_files(root: str = ROOT):
    for folder in FOLDERS:
        for here, dirs, files in os.walk(os.path.join(root, folder)):
            dirs[:] = [d for d in dirs if d not in SKIPPED_FOLDERS and not d.startswith(".")]
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(here, f)


def _quote(text: str) -> str:
    """The quote that opens a string token: one character, or three for a long string."""
    body = text.lstrip("rbufRBUF")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


def _clash(outer: str, inner: str) -> bool:
    """True if a string with the quote `inner` cannot stand inside a field of an f-string with
    the quote `outer` on Python 3.10. A long string may hold a short quote of its own kind."""
    return inner[0] == outer[0] and not (len(outer) == 3 and len(inner) == 1)


def old_python_faults(source: str):
    """(line, description) for every part of an f-string that Python 3.10 refuses."""
    found = []
    stack = []          # (quote, number of open braces when the string started)
    depth = 0
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        if t.type == token.FSTRING_START:
            q = _quote(t.string)
            if stack and _clash(stack[-1][0], q):
                found.append((t.start[0], "an f-string with the same quote inside a field"))
            stack.append((q, depth))
        elif t.type == token.FSTRING_END:
            stack.pop()
        elif stack:
            q, start = stack[-1]
            if t.type == token.OP and t.string == "{":
                depth += 1
            elif t.type == token.OP and t.string == "}":
                depth -= 1
            elif depth > start:
                if t.type == token.STRING:
                    if _clash(q, _quote(t.string)):
                        found.append((t.start[0], "a string with the same quote inside a field"))
                    if "\\" in t.string:
                        found.append((t.start[0], "a backslash inside a field"))
                elif t.type == token.COMMENT:
                    found.append((t.start[0], "a comment inside a field"))
                elif t.type in (token.NL, token.NEWLINE) and len(q) == 1:
                    found.append((t.start[0], "a line break inside a field"))
    return found


needs_new_tokenizer = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="the tokenizer reports the parts of an f-string from "
                                       "Python 3.12 on")


@needs_new_tokenizer
def test_the_check_finds_what_python_310_refuses():
    q = "'"
    assert old_python_faults('x = f"{d[' + q + 'a' + q + ']}"\n') == []
    assert old_python_faults('x = f"{d["a"]}"\n') == [
        (1, "a string with the same quote inside a field")]
    assert old_python_faults("x = f'{float(f'{v:.3g}'):g}'\n") == [
        (1, "an f-string with the same quote inside a field")]
    assert old_python_faults('x = f"{float(f' + q + '{v:.3g}' + q + '):g}"\n') == []
    assert old_python_faults('x = f"{chr(10).join(a)} {{b}}"\n') == []
    assert [d for _, d in old_python_faults('x = f"{"\\n".join(a)}"\n')] == [
        "a string with the same quote inside a field", "a backslash inside a field"]
    assert old_python_faults('x = f"""{d["a"]}"""\n') == []
    assert old_python_faults('x = f"{a +\n b}"\n') == [(1, "a line break inside a field")]


@needs_new_tokenizer
def test_no_file_has_an_f_string_that_python_310_refuses():
    faults = []
    n = 0
    for path in python_files():
        n += 1
        with open(path, encoding="utf-8") as fh:        # line ends are read as "\n"
            source = fh.read()
        for line, what in old_python_faults(source):
            faults.append(f"{os.path.relpath(path, ROOT)}:{line}: {what}")
    assert n > 500
    assert not faults, "Python 3.10 refuses these f-strings:\n" + "\n".join(faults)
