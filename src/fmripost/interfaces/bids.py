"""Write fMRIPost derivatives in surface and CIFTI spaces, named as fMRIPrep names them.

Each fMRIPost tool names its files with its own path patterns. :class:`DerivativesDataSink`
adds the patterns of functional outputs on surfaces and in CIFTI to them
(:data:`SPACE_PATTERNS`), and names the grayordinate or vertex density as fMRIPrep does
(:func:`sink_entities`).

A tool subclasses it with its own entities and patterns, which take precedence:

.. code-block:: python

    class DerivativesDataSink(
        fmripost.interfaces.bids.DerivativesDataSink,
        entities=tool_spec['entities'],
        patterns=tool_spec['patterns'],
    ):
        '''Store fMRIPost-<tool> derivatives.'''

File names, with ``<s>`` the space's entities
(:attr:`~fmripost.utils.planning.SpacePlan.entities`):

- GIFTI series: ``hemi-{L,R}_<s>_desc-<d>_bold.func.gii``;
- GIFTI maps: ``hemi-{L,R}_<s>_desc-<d>_<suffix>.shape.gii``;
- CIFTI series: ``space-fsLR_den-{91k,170k}_desc-<d>_bold.dtseries.nii``, and its
  metadata ``.dtseries.json``;
- CIFTI maps: ``space-fsLR_den-{91k,170k}_desc-<d>_<suffix>.dscalar.nii``, and its
  metadata ``.dscalar.json``.

The extension is the input file's, as for any niworkflows datasink: series from
:mod:`fmripost.workflows.surfaces` are ``.func.gii`` and ``.dtseries.nii`` files, maps
from :mod:`fmripost.workflows.maps` are ``.shape.gii`` and ``.dscalar.nii`` files.

.. autodata:: SPACE_PATTERNS
.. autodata:: ENTITIES
.. autofunction:: sink_entities
.. autoclass:: DerivativesDataSink

"""

from collections.abc import Iterable, Mapping

from nipype.interfaces.base import Undefined, isdefined
from niworkflows.interfaces.bids import DerivativesDataSink as _BaseDerivativesDataSink

_RUN = (
    'sub-{subject}[/ses-{session}]/{datatype<func>|func}/sub-{subject}[_ses-{session}]'
    '_task-{task}[_acq-{acquisition}][_ce-{ceagent}][_rec-{reconstruction}]'
    '[_dir-{direction}][_run-{run}][_echo-{echo}][_part-{part}][_chunk-{chunk}]'
)
_SPACE = '[_space-{space}][_cohort-{cohort}][_den-{density}][_desc-{desc}]'

#: Path patterns of functional outputs on surfaces (GIFTI) and in CIFTI
SPACE_PATTERNS = (
    f'{_RUN}_hemi-{{hemi<L|R>}}{_SPACE}_{{suffix}}.{{extension<func.gii|shape.gii>}}',
    (
        f'{_RUN}{_SPACE}_{{suffix}}'
        '.{extension<dtseries.nii|dtseries.json|dscalar.nii|dscalar.json>}'
    ),
)

#: Entities of :data:`SPACE_PATTERNS` that neither BIDS nor BIDS-Derivatives defines
#: under these names, as niworkflows defines them
ENTITIES = (
    {'name': 'density', 'pattern': '[_/\\\\]+den-([a-zA-Z0-9+]+)'},
    {'name': 'cohort', 'pattern': '[_/\\\\]+cohort-0*(\\d+)'},
)


def sink_entities(entities: Mapping) -> dict:
    """Return entities named as datasinks take them: ``den`` is ``density``.

    Planning and file names use the BIDS entity ``den``
    (:attr:`~fmripost.utils.planning.SpacePlan.entities`); niworkflows' datasinks take it
    as ``density``, as fMRIPrep passes it.

    Examples
    --------
    >>> sink_entities({'space': 'fsLR', 'den': '91k'})
    {'space': 'fsLR', 'density': '91k'}
    >>> sink_entities({'space': 'MNI152NLin6Asym', 'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}

    """
    entities = dict(entities)
    if 'den' in entities:
        density = entities.pop('den')
        if entities.setdefault('density', density) != density:
            raise ValueError(f'Two densities: den-{density} and density-{entities["density"]}')

    return entities


def _merge_entities(entities: Iterable[Mapping]) -> list[dict]:
    """Merge BIDS, BIDS-Derivatives, :data:`ENTITIES` and ``entities``, the last first."""
    from bids.layout import Config

    merged = {}
    for config in ('bids', 'derivatives'):
        merged.update({name: ent.pattern for name, ent in Config.load(config).entities.items()})

    for entity in (*ENTITIES, *entities):
        merged[entity['name']] = entity['pattern']

    return [{'name': name, 'pattern': pattern} for name, pattern in merged.items()]


class DerivativesDataSink(_BaseDerivativesDataSink):
    """Store derivatives, in volumes and in surface and CIFTI spaces.

    A niworkflows datasink with :data:`SPACE_PATTERNS` after a tool's own patterns, and
    with ``den`` taken as ``density`` (:func:`sink_entities`). Subclasses set their
    entities and patterns as class keywords::

        class DerivativesDataSink(fmripost.interfaces.bids.DerivativesDataSink,
                                  entities=..., patterns=...):
            ...

    The tool's entities are added to BIDS's, BIDS-Derivatives' and :data:`ENTITIES`, and
    its patterns come before :data:`SPACE_PATTERNS`.

    """

    out_path_base = ''
    _config_entities_dict = _merge_entities(())
    _config_entities = frozenset(entity['name'] for entity in _config_entities_dict)
    _allowed_entities = set(_config_entities)
    _file_patterns = SPACE_PATTERNS

    def __init_subclass__(cls, entities=None, patterns=None, **kwargs):
        super().__init_subclass__(**kwargs)
        if entities is not None:
            cls._config_entities_dict = _merge_entities(entities)
            cls._config_entities = frozenset(e['name'] for e in cls._config_entities_dict)
            cls._allowed_entities = set(cls._config_entities)

        if patterns is not None:
            cls._file_patterns = (*patterns, *SPACE_PATTERNS)

    def __init__(self, allowed_entities=None, out_path_base=None, **inputs):
        """Initialize the datasink, taking ``den`` as ``density``."""
        super().__init__(
            allowed_entities=allowed_entities,
            out_path_base=out_path_base,
            **sink_entities(inputs),
        )

    def _run_interface(self, runtime):
        # den may also be connected; sink_entities refuses a conflicting density
        den = getattr(self.inputs, 'den', Undefined)
        if isdefined(den) and den is not None:
            density = self.inputs.density
            current = {'density': density} if isdefined(density) and density is not None else {}
            self.inputs.density = sink_entities({**current, 'den': den})['density']
            self.inputs.den = Undefined

        return super()._run_interface(runtime)
