"""Settings for the documentation site. Build it with: python -m sphinx -W -b html docs site"""
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE / "_ext")]

project = "OpenAssure AI"
author = "NOVTIA LTD"
copyright = "NOVTIA LTD"
release = version = tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon", "oa_run"]
# views.md is the guide on GitHub until this site is online. releasing.md is for maintainers.
exclude_patterns = ["views.md", "releasing.md", "_examples"]
templates_path = ["_templates"]
myst_heading_anchors = 3
myst_enable_extensions = ["substitution"]
myst_substitutions = {"version": version}

autosummary_generate = True
autosummary_generate_overwrite = True
autodoc_mock_imports = []
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
add_module_names = False
napoleon_numpy_docstring = False

html_theme = "sphinx_rtd_theme"
html_title = "OpenAssure AI documentation"
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_copy_source = False
html_show_sourcelink = False
html_theme_options = {"navigation_depth": 3}
html_context = {"display_github": True, "github_user": "novtialtd", "github_repo": "openAssure-ai",
                "github_version": "main", "conf_py_path": "/docs/"}
