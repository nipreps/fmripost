"""Sphinx configuration for fmripost."""

from importlib.metadata import version as _get_version

project = 'fmripost'
author = 'The NiPreps Developers'
copyright = f'2026, {author}'
release = _get_version('fmripost')
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'myst_parser',  # README.md on the front page
]

source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
root_doc = 'index'
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
myst_heading_anchors = 2

autodoc_member_order = 'bysource'
napoleon_use_param = False
napoleon_custom_sections = [
    ('Inputs', 'Parameters'),
    ('Outputs', 'Parameters'),
]

html_theme = 'sphinx_rtd_theme'

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'bids': ('https://bids-standard.github.io/pybids/', None),
    'nipype': ('https://nipype.readthedocs.io/en/latest/', None),
    'niworkflows': ('https://www.nipreps.org/niworkflows/', None),
    'fmriprep': ('https://fmriprep.org/en/stable/', None),
}
