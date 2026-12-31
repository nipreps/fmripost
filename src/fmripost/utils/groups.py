# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Group runs whose maps are combined, and plan their resampling to a shared space.

Some tools estimate a map in each run's BOLD reference (rapidtide's delays, tedana's T2*),
and combine the maps of several runs. To combine them, each map is resampled to a space the
runs share, and the combined map is resampled back to each run's BOLD reference. The
functions here choose the runs to combine, and the transforms and the grid to do it with.
How the maps are combined is up to each tool.

Messages name what is combined with ``quantity`` (e.g., ``'delay'`` for "delay maps").

.. autofunction:: parse_shared_space
.. autofunction:: shared_space_kind
.. autofunction:: shared_space_entities
.. autofunction:: plan_run_groups
.. autofunction:: shared_space_transforms
.. autofunction:: shared_space_key
.. autofunction:: shared_space_grid
.. autofunction:: group_name_source
.. autofunction:: run_labels
.. autoclass:: RunGroup
.. autoclass:: SharedSpaceTransforms

"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path

from fmripost.utils.collect import RunInputs, template_key
from fmripost.utils.planning import (
    FUNC_SPACES,
    SpacePlan,
    find_anat_chain,
    output_entities,
    space_kind,
)

#: BOLD references shared by several runs, which fMRIPrep writes with
#: ``--bold-coreg-level session`` or ``subject``
SHARED_BOLD_REFERENCES = ('session', 'subject')


def parse_shared_space(value: str, *, option: str, quantity: str) -> tuple[str, dict]:
    """Parse the space to combine maps in into a ``(space, spec)`` pair.

    The value is written as for ``--output-spaces``, but names exactly one volumetric
    space. Besides templates (with an optional resolution and cohort) and the
    anatomical reference (``T1w``/``anat``), the BOLD references fMRIPrep shares
    across runs (``session`` and ``subject``) are accepted. The BOLD reference of
    a single run (``func``, ``run``, ``boldref``, ...) is not, since each run has its own.

    Parameters
    ----------
    value
        The space, as given on the command line.
    option
        The command-line option the space was given with, for error messages.
    quantity
        What the maps show, for error messages.

    Raises
    ------
    ValueError
        If the value does not name one space that runs can share.

    Examples
    --------
    >>> parse_shared_space('session', option='--delay-space', quantity='delay')
    ('session', {})
    >>> parse_shared_space('T1w', option='--delay-space', quantity='delay')
    ('T1w', {})
    >>> parse_shared_space('MNI152NLin6Asym:res-2', option='--delay-space', quantity='delay')
    ('MNI152NLin6Asym', {'res': '2'})

    """
    from niworkflows.utils.spaces import Reference

    value = value.strip()
    name, _, specs = value.partition(':')
    if name in SHARED_BOLD_REFERENCES:
        if specs:
            raise ValueError(
                f'{option} {value}: the {name} BOLD reference takes no specifiers; '
                f'the {quantity} maps are combined at the resolution of the BOLD series.'
            )

        return name, {}

    if name in FUNC_SPACES:
        raise ValueError(
            f'{option} {value}: each run has its own BOLD reference, so {quantity} maps '
            'cannot be combined in it. Use session, subject, T1w, or a template.'
        )

    try:
        references = Reference.from_string(value)
    except (ValueError, TypeError) as err:
        raise ValueError(f'{option} {value}: {err}') from err

    if len(references) != 1:
        raise ValueError(
            f'{option} {value}: name one space and resolution, not {len(references)}.'
        )

    reference = references[0]
    if reference.dim != 3:
        raise ValueError(f'{option} {value}: only volumetric spaces are supported.')

    return reference.space, dict(reference.spec)


def shared_space_kind(space: str, spec: Mapping | None = None) -> str:
    """Classify a shared space as ``session``, ``subject``, ``anat`` or ``template``.

    Examples
    --------
    >>> shared_space_kind('session')
    'session'
    >>> shared_space_kind('T1w')
    'anat'
    >>> shared_space_kind('MNI152NLin6Asym', {'res': '2'})
    'template'

    """
    if space in SHARED_BOLD_REFERENCES:
        return space

    return space_kind(space, spec)


def shared_space_entities(space: str, spec: Mapping | None = None) -> dict:
    """Return the BIDS entities of outputs in a shared space.

    Examples
    --------
    >>> shared_space_entities('session')
    {'space': 'session'}
    >>> shared_space_entities('anat')
    {'space': 'T1w'}
    >>> shared_space_entities('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}

    """
    if space in SHARED_BOLD_REFERENCES:
        return {'space': space}

    return output_entities(space, spec)


@dataclasses.dataclass(frozen=True)
class SharedSpaceTransforms:
    """How one run's maps are resampled to the shared space and back."""

    #: Transforms from the run's BOLD reference to the shared space, in order
    to_space: tuple[str, ...]
    #: Whether to invert each transform of ``to_space``
    to_space_inverse: tuple[bool, ...]
    #: Transforms from the shared space to the run's BOLD reference, in order
    from_space: tuple[str, ...]
    #: Whether to invert each transform of ``from_space``
    from_space_inverse: tuple[bool, ...]


@dataclasses.dataclass(frozen=True)
class RunGroup:
    """Runs whose maps are combined together, and the grid they are combined on.

    The transforms, grid and moving image are left out for a run that is alone in its
    group when :func:`plan_run_groups` is called with ``skip_lone_runs``.
    """

    #: What the runs share (a BOLD or anatomical reference file, or the subject)
    key: str
    #: The runs, in the order they were given
    runs: tuple
    #: Each run's transforms (see :class:`SharedSpaceTransforms`), in the order of ``runs``
    transforms: tuple[SharedSpaceTransforms, ...] = ()
    #: The grid of the shared space (see :class:`~fmripost.workflows.resampling.TargetGrid`)
    grid: object = None
    #: The BOLD reference that sets the resolution of a ``keep_native`` grid
    moving_image: str = ''


def _chain_level(coreg_chain: Sequence[str]) -> str:
    """Return the level fMRIPrep coregistered a run at, from its transform chain.

    Examples
    --------
    >>> _chain_level(('sub-01_from-run_to-session_mode-image_desc-coreg_xfm.txt',
    ...               'sub-01_from-session_to-T1w_mode-image_xfm.txt'))
    'session'
    >>> _chain_level(('sub-01_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',))
    'run'

    """
    first = Path(coreg_chain[0]).name
    for level in SHARED_BOLD_REFERENCES:
        if f'_to-{level}_' in first:
            return level

    return 'run'


def shared_space_transforms(
    run_inputs: RunInputs,
    space: str,
    spec: Mapping | None = None,
    *,
    quantity: str,
) -> SharedSpaceTransforms:
    """Return the transforms between a run's BOLD reference and a shared space.

    The anatomical reference and templates are reached from where the run's
    coregistration ends through a chain of fMRIPrep's anatomical transforms, and
    TemplateFlow's template-to-template transforms when fMRIPrep's alone don't reach
    the template (see :func:`~fmripost.utils.planning.find_anat_chain`). The chain back
    is searched on its own, so fMRIPrep's transforms from a template are used where it
    wrote them, rather than inverting nonlinear transforms.

    Raises
    ------
    ValueError
        If fMRIPrep did not write what the shared space needs for this run, e.g. a
        session BOLD reference when it coregistered the run on its own, or no chain of
        transforms reaches the shared space.

    """
    name = Path(run_inputs.bold_file).name
    failure = f'Cannot combine the {quantity} map of {name}'
    chain = tuple(run_inputs.coreg_chain or ())
    if not chain:
        raise ValueError(f'{failure}: no coregistration transforms.')

    if not run_inputs.boldrefs.get('run'):
        raise ValueError(f'{failure}: no BOLD reference.')

    kind = shared_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        level = _chain_level(chain)
        if level != kind or not run_inputs.boldrefs.get(kind):
            raise ValueError(
                f'{failure} in the {kind} BOLD reference: '
                f'fMRIPrep coregistered the run at the {level} level. '
                f'The {kind} reference exists only with `--bold-coreg-level {kind}`.'
            )

        # Only the run-to-session (or subject) transform
        return SharedSpaceTransforms(
            to_space=chain[:1],
            to_space_inverse=(False,),
            from_space=chain[:1],
            from_space_inverse=(True,),
        )

    # The space the chain reaches, named as the planner names it
    if kind == 'template':
        target = template_key(space, dict(spec or {}))
    else:
        target = 'T1w' if space == 'T1w' else run_inputs.anat_ref

    try:
        if target is None:
            raise ValueError('fMRIPrep wrote no anatomical reference')

        forward, forward_inverse = find_anat_chain(run_inputs, target)
        backward, backward_inverse = _chain_back(run_inputs, target)
    except (ValueError, FileNotFoundError) as err:
        raise ValueError(
            f'{failure} in {target or space}: missing transform chain ({err}).'
        ) from err

    return SharedSpaceTransforms(
        to_space=(*chain, *forward),
        to_space_inverse=(False,) * len(chain) + tuple(forward_inverse),
        from_space=(*backward, *reversed(chain)),
        from_space_inverse=tuple(backward_inverse) + (True,) * len(chain),
    )


def _chain_back(run_inputs: RunInputs, source: str) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Find the transforms from ``source`` to where the run's coregistration ends.

    Inputs without fMRIPrep's anatomical transforms (``anat_xfms``), such as those
    built by hand, use the direct template-to-anatomical transform in ``std2anat``.
    """
    if run_inputs.anat_xfms:
        return find_anat_chain(run_inputs, run_inputs.coreg_target, source=source)

    if source in run_inputs.std2anat:
        return (run_inputs.std2anat[source],), (False,)

    if source in ('anat', 'T1w', 'T2w'):
        return (), ()

    raise ValueError(f'no transform from {source} to the anatomical reference')


def shared_space_key(
    run_inputs: RunInputs,
    space: str,
    spec: Mapping | None = None,
    *,
    quantity: str,
) -> str:
    """Return what a run shares with the runs its map can be combined with.

    - ``session``/``subject``: the shared BOLD reference.
    - ``T1w``/``anat``: the anatomical reference, so runs whose sessions have their
      own anatomical reference are combined per session.
    - Templates: the subject, since every run can be resampled to the template.
    """
    kind = shared_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return str(run_inputs.boldrefs[kind])

    if kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        if not reference:
            raise ValueError(
                f'Cannot combine the {quantity} map of {Path(run_inputs.bold_file).name} in '
                f'{space}: fMRIPrep wrote no anatomical reference.'
            )

        return str(reference)

    return f'sub-{run_inputs.entities["subject"]}'


def shared_space_grid(run_inputs: RunInputs, space: str, spec: Mapping | None = None):
    """Return the grid maps are combined on.

    The shared BOLD references and the anatomical reference are sampled at the
    resolution of the BOLD series (as fMRIPrep's ``T1w`` outputs), and templates as
    for ``--output-spaces``.
    """
    from fmripost.workflows.resampling import TargetGrid, get_target_grid

    kind = shared_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return TargetGrid(fixed_image=str(run_inputs.boldrefs[kind]), keep_native=True)

    plan = SpacePlan(space=space, spec=dict(spec or {}), action='generate', kind=kind)
    return get_target_grid(plan, run_inputs)


def _no_extra_key(run) -> None:
    """Group runs by the shared space alone."""


def _may_be_combined(run, runs: Sequence, space: str, extra_key: Callable) -> bool:
    """Return whether any other run could be combined with a run in the shared space.

    Runs of other sessions never share a session's BOLD reference. The runs that share an
    anatomical reference are not known when one of them has none, so any may.
    """
    session = run.run_inputs.entities.get('session')
    return any(
        extra_key(other) == extra_key(run)
        and (space != 'session' or other.run_inputs.entities.get('session') == session)
        for other in runs
        if other.bold_file != run.bold_file
    )


def plan_run_groups(
    runs: Sequence,
    space: str,
    spec: Mapping | None = None,
    *,
    quantity: str,
    extra_key: Callable[[object], Hashable] | None = None,
    skip_lone_runs: bool = False,
) -> list[RunGroup]:
    """Group runs whose maps are combined together.

    Runs are combined when they share the space (see :func:`shared_space_key`) and have
    the same ``extra_key``. A group may have a single run.

    Parameters
    ----------
    runs
        The runs' setups: any objects with the attributes ``bold_file`` and ``run_inputs``
        (:class:`~fmripost.utils.collect.RunInputs`).
    space, spec
        The shared space (see :func:`parse_shared_space`).
    quantity
        What the maps show, for error messages.
    extra_key
        Function of a run that returns what else the runs of a group must have in common,
        such as their acquisition parameters. Default: nothing else.
    skip_lone_runs
        Whether a run that is not combined with any other needs no plan. If so, a run
        that no other run could be combined with is not an error when it misses what the
        shared space needs, and groups of one run have no transforms or grid. By default,
        every run must reach the shared space, and every group is planned.

    Raises
    ------
    ValueError
        If any run misses what the shared space needs. The message lists every such run.

    """
    extra_key = extra_key or _no_extra_key
    grouped: dict[tuple, list] = {}
    transforms = {}
    failures = []
    for run in runs:
        try:
            # The transforms first: they check that the shared space is defined
            transforms[run.bold_file] = shared_space_transforms(
                run.run_inputs,
                space,
                spec,
                quantity=quantity,
            )
            key = shared_space_key(run.run_inputs, space, spec, quantity=quantity)
        except ValueError as err:
            if not skip_lone_runs or _may_be_combined(run, runs, space, extra_key):
                failures.append(str(err))
                continue

            key = str(run.bold_file)

        grouped.setdefault((key, extra_key(run)), []).append(run)

    if failures:
        raise ValueError('\n'.join(failures))

    groups = []
    for (key, _), members in grouped.items():
        if skip_lone_runs and len(members) < 2:
            groups.append(RunGroup(key=key, runs=tuple(members)))
            continue

        first = members[0].run_inputs
        groups.append(
            RunGroup(
                key=key,
                runs=tuple(members),
                transforms=tuple(transforms[run.bold_file] for run in members),
                grid=shared_space_grid(first, space, spec),
                moving_image=str(first.boldrefs['run']),
            )
        )

    return groups


def group_name_source(name_sources: Sequence[str], entities: Sequence[str]) -> str:
    """Return a name source for the outputs of a group of runs.

    Parameters
    ----------
    name_sources
        The name source of each run's outputs.
    entities
        The entities to keep, besides the subject, in the order they are written.
        Each is kept only if every run has the same value.

    Examples
    --------
    >>> group_name_source(
    ...     [
    ...         '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-1_bold.nii.gz',
    ...         '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_bold.nii.gz',
    ...     ],
    ...     entities=('ses', 'task'),
    ... )
    '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_bold.nii.gz'
    >>> group_name_source(
    ...     [
    ...         '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_echo-2_bold.nii.gz',
    ...         '/data/sub-01/ses-2/func/sub-01_ses-2_task-rest_echo-2_bold.nii.gz',
    ...     ],
    ...     entities=('ses', 'echo'),
    ... )
    '/data/sub-01/func/sub-01_echo-2_bold.nii.gz'

    """
    runs = [
        dict(part.split('-', 1) for part in Path(name_source).name.split('_') if '-' in part)
        for name_source in name_sources
    ]
    subjects = {run['sub'] for run in runs}
    if len(subjects) != 1:
        raise ValueError(f'Runs of more than one subject: {sorted(subjects)}')

    root = Path(name_sources[0]).parent
    # .../sub-<label>[/ses-<label>]/func
    while root.name and not root.name.startswith('sub-'):
        root = root.parent

    prefix = f'sub-{subjects.pop()}'
    for entity in entities:
        values = {run.get(entity) for run in runs}
        value = values.pop()
        if values or not value:
            continue

        prefix += f'_{entity}-{value}'
        if entity == 'ses':
            root = root / f'ses-{value}'

    return (root / 'func' / f'{prefix}_bold.nii.gz').as_posix()


def run_labels(name_sources: Sequence[str]) -> list[str]:
    """Label each run by the entities that differ between the runs.

    Without a difference between the names, the runs are labeled with all of their entities.

    Examples
    --------
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-a_run-2_bold.nii.gz'])
    ['run-1', 'run-2']
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-b_bold.nii.gz'])
    ['task-a_run-1', 'task-b']

    """
    runs = [
        [part for part in Path(name_source).name.split('_') if '-' in part]
        for name_source in name_sources
    ]
    shared = set.intersection(*(set(parts) for parts in runs))
    labels = ['_'.join(part for part in parts if part not in shared) for parts in runs]
    if len(set(labels)) < len(labels) or not all(labels):
        return ['_'.join(parts) for parts in runs]

    return labels
