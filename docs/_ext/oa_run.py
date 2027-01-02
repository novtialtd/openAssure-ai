"""The ``run`` directive: shows Python code, runs it while the site is built and shows what it gave.

Every example on the site is run this way, so an example that stops working stops the build.
The code on one page shares its variables, and starts with those of ``_examples/loan.py``.

Options:
    part: Show and run one part of ``_examples/loan.py`` instead of code written on the page.
    quiet: Run the code but show only the code.
    brief: Leave out the note under a plot, for a group of plots that share it.
    needs: Run only where this package is installed. Its result is never shown.
    verdict: Fail the build if a worked example gives a different verdict.
"""
import ast
import contextlib
import inspect
import io
import os
import re
import tempfile
from html import escape
from importlib.util import find_spec
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import Directive, directives

LOAN = Path(__file__).parents[1] / "_examples" / "loan.py"
_loan, _pages, _folders = {}, {}, {}


def _parts():
    pieces = re.split(r"^# %% (\w+)\n", LOAN.read_text(encoding="utf-8"), flags=re.M)
    return {name: code.strip("\n") for name, code in zip(pieces[1::2], pieces[2::2])}


def _variables(page):
    if not _loan:
        for code in _parts().values():
            exec(compile(code, str(LOAN), "exec"), _loan)
    return _pages.setdefault(page, dict(_loan))


def _run(code, where, page):
    """Run the code as a notebook cell would: the last line's value is the result."""
    tree, last = ast.parse(code), None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    variables, printed, start = _variables(page), io.StringIO(), os.getcwd()
    if page not in _folders:
        _folders[page] = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    with contextlib.redirect_stdout(printed):
        os.chdir(_folders[page].name)    # Files that an example writes do not land in the project.
        try:
            exec(compile(tree, where, "exec"), variables)
            value = eval(compile(last, where, "eval"), variables) if last else None
        finally:
            os.chdir(start)
    return printed.getvalue(), value


def _html(printed, value, brief, root):
    shown = ""
    if value is not None:
        if callable(getattr(value, "_body", None)):
            body = value._body(False)
            if brief:
                body = re.sub(r"<p class='note'>(?:(?!</p>).)*</p>", "", body, flags=re.S)
            # Kept apart from the page, so that the site's styles and the plot's styles cannot mix.
            shown = f"<div class='shown'><template shadowrootmode='open'><link rel='stylesheet' " \
                    f"href='{root}_static/openassure.css'><div class='oa'>{body}</div></template></div>"
        elif hasattr(value, "to_html"):
            shown = f"<div class='wy-table-responsive'>{value.to_html(index=False, border=0, classes='docutils')}</div>"
        else:
            printed += f"{value!r}\n"
    if printed:
        shown = f"<pre class='printed'>{escape(printed.rstrip())}</pre>" + shown
    return shown


class Run(Directive):
    has_content = True
    option_spec = {"part": directives.unchanged_required, "quiet": directives.flag, "brief": directives.flag,
                   "needs": directives.unchanged_required, "verdict": directives.unchanged_required}

    def run(self):
        env = self.state.document.settings.env
        code = _parts()[self.options["part"]] if "part" in self.options else "\n".join(self.content)
        block = nodes.literal_block(code, code, language="python")
        needs = self.options.get("needs")
        if "part" in self.options or needs and find_spec(needs) is None:
            return [block]
        try:
            printed, value = _run(code, f"{env.docname}, line {self.lineno}", env.docname)
        except Exception as error:
            raise self.error(f"This example does not run: {type(error).__name__}: {error}") from error
        expected = self.options.get("verdict")
        if expected and getattr(value, "verdict", None) != expected:
            raise self.error(f"Expected verdict {expected!r}, got {getattr(value, 'verdict', None)!r}")
        shown = "" if needs or "quiet" in self.options else _html(printed, value, "brief" in self.options,
                                                                  "../" * env.docname.count("/"))
        return [block, nodes.raw("", shown, format="html")] if shown else [block]


def _check_descriptions(app):
    """Every public name is on the Python API page, and every option it describes exists."""
    import openassureai
    page = (Path(app.srcdir) / "python_api.rst").read_text(encoding="utf-8")
    listed = set(re.findall(r"^   ([\w.]+)$", page, flags=re.M))
    problems = [f"{name} is not on the Python API page" for name in openassureai.__all__ if name not in listed]
    for name in openassureai.__all__:
        thing = getattr(openassureai, name)
        members = [(name, thing)]
        if inspect.isclass(thing):
            members += [(f"{name}.{k}", v) for k, v in vars(thing).items() if inspect.isfunction(v) and k[0] != "_"]
        for label, member in members:
            text = inspect.getdoc(member) or ""
            if name == label and not text:
                problems.append(f"{label} has no description")
            block = re.search(r"^Args:\n((?:    .*\n?|\n)+)", text, flags=re.M)
            if block:
                told = [n.lstrip("*") for n in re.findall(r"^    (\*?\w+):", block[1], flags=re.M)]
                takes = [p for p in inspect.signature(member).parameters if p != "self"]
                if told != takes:
                    problems.append(f"{label} takes {takes} but describes {told}")
    if problems:
        raise RuntimeError("; ".join(problems))


def _finish(app, error):
    from openassureai.views import CSS
    _clear()
    if error is None and app.builder.format == "html":
        folder = Path(app.outdir) / "_static"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "openassure.css").write_text(CSS, encoding="utf-8")


def _hide_signature(app, what, name, thing, options, signature, returns):
    """These four are made by the explore functions, so how to build one by hand would only mislead."""
    if name.split(".")[-1] in ("Case", "TextCase", "Overview", "View"):
        return "", None


def _clear():
    _loan.clear()
    _pages.clear()
    while _folders:
        _folders.popitem()[1].cleanup()


def _start(app):
    _clear()
    _check_descriptions(app)


def setup(app):
    app.add_directive("run", Run)
    app.connect("autodoc-process-signature", _hide_signature)
    app.connect("builder-inited", _start)
    app.connect("build-finished", _finish)
    return {"parallel_read_safe": False, "parallel_write_safe": True}
