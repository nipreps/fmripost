"""Tests for fmripost.utils.groups."""

import dataclasses

import pytest

from fmripost.utils.collect import RunInputs
from fmripost.utils.groups import (
    group_name_source,
    parse_shared_space,
    plan_run_groups,
    run_labels,
    shared_space_key,
    shared_space_transforms,
)

TEMPLATE = 'MNI152NLin6Asym'


def _run_inputs(root, level='run', session='1', run='1', anat_session=None, templates=()):
    """RunInputs of a run coregistered at ``level``, with fake file names."""
    func = root / 'sub-01' / f'ses-{session}' / 'func'
    prefix = f'sub-01_ses-{session}_task-rest_run-{run}'
    boldrefs = {'run': str(func / f'{prefix}_desc-coreg_boldref.nii.gz')}
    if level == 'run':
        chain = (str(func / f'{prefix}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'),)
    else:
        shared = f'sub-01_ses-{session}' if level == 'session' else 'sub-01'
        boldrefs[level] = str(root / f'{shared}_space-{level}_boldref.nii.gz')
        chain = (
            str(func / f'{prefix}_from-run_to-{level}_mode-image_desc-coreg_xfm.txt'),
            str(root / f'{shared}_from-{level}_to-T1w_mode-image_xfm.txt'),
        )

    anat_label = f'_ses-{anat_session}' if anat_session else ''
    return RunInputs(
        bold_file=str(func / f'{prefix}_bold.nii.gz'),
        entities={'subject': '01', 'session': session, 'task': 'rest', 'run': run},
        coreg_chain=chain,
        boldrefs=boldrefs,
        anat={'t1w_preproc': str(root / f'sub-01{anat_label}_desc-preproc_T1w.nii.gz')},
        anat2std={t: str(root / f'from-T1w_to-{t}_xfm.h5') for t in templates},
        std2anat={t: str(root / f'from-{t}_to-T1w_xfm.h5') for t in templates},
    )


@dataclasses.dataclass(frozen=True)
class _Run:
    """The attributes of a tool's run that the grouping uses, and one to group by."""

    run_inputs: RunInputs
    acquisition: str = 'a'

    @property
    def bold_file(self):
        return self.run_inputs.bold_file


def _acquisition(run):
    return run.acquisition


# parse_shared_space


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('session', ('session', {})),
        (' subject ', ('subject', {})),
        ('anat', ('anat', {})),
        ('T1w', ('T1w', {})),
        ('MNI152NLin6Asym:res-2', ('MNI152NLin6Asym', {'res': '2'})),
        ('MNI152NLin2009cAsym', ('MNI152NLin2009cAsym', {})),
    ],
)
def test_parse_shared_space(value, expected):
    assert parse_shared_space(value, option='--map-space', quantity='test') == expected


@pytest.mark.parametrize(
    ('value', 'match'),
    [
        ('func', 'so test maps cannot be combined'),
        ('run', 'so test maps cannot be combined'),
        ('boldref', 'so test maps cannot be combined'),
        ('session:res-2', 'the test maps are combined at the resolution'),
        ('NotATemplate', 'NotATemplate'),
        ('fsaverage', 'only volumetric'),
        ('MNI152NLin6Asym:res-1:res-2', 'not 2'),
    ],
)
def test_parse_shared_space_invalid(value, match):
    with pytest.raises(ValueError, match=f'^--map-space {value}: .*{match}'):
        parse_shared_space(value, option='--map-space', quantity='test')


# shared_space_transforms and shared_space_key


@pytest.mark.parametrize('level', ['session', 'subject'])
def test_transforms_shared_reference(tmp_path, level):
    """Only the run-to-session (or subject) transform is used, inverted on the way back."""
    run_inputs = _run_inputs(tmp_path, level=level)
    transforms = shared_space_transforms(run_inputs, level, quantity='test')
    assert transforms.to_space == run_inputs.coreg_chain[:1]
    assert transforms.to_space_inverse == (False,)
    assert transforms.from_space == run_inputs.coreg_chain[:1]
    assert transforms.from_space_inverse == (True,)
    assert shared_space_key(run_inputs, level, quantity='test') == run_inputs.boldrefs[level]


@pytest.mark.parametrize(
    ('level', 'space'),
    [('run', 'session'), ('run', 'subject'), ('session', 'subject'), ('subject', 'session')],
)
def test_transforms_undefined_reference(tmp_path, level, space):
    """The session and subject spaces need fMRIPrep to have defined them."""
    run_inputs = _run_inputs(tmp_path, level=level)
    with pytest.raises(ValueError, match=f'--bold-coreg-level {space}'):
        shared_space_transforms(run_inputs, space, quantity='test')


@pytest.mark.parametrize('level', ['run', 'session'])
def test_transforms_anat(tmp_path, level):
    run_inputs = _run_inputs(tmp_path, level=level)
    chain = run_inputs.coreg_chain
    transforms = shared_space_transforms(run_inputs, 'T1w', quantity='test')
    assert transforms.to_space == chain
    assert transforms.to_space_inverse == (False,) * len(chain)
    assert transforms.from_space == tuple(reversed(chain))
    assert transforms.from_space_inverse == (True,) * len(chain)
    key = shared_space_key(run_inputs, 'T1w', quantity='test')
    assert key == run_inputs.anat['t1w_preproc']


def test_transforms_template(tmp_path):
    """fMRIPrep's transform from the template is used, not the inverse of the other one."""
    run_inputs = _run_inputs(tmp_path, level='session', templates=[TEMPLATE])
    chain = run_inputs.coreg_chain
    transforms = shared_space_transforms(run_inputs, TEMPLATE, {'res': '2'}, quantity='test')
    assert transforms.to_space == (*chain, run_inputs.anat2std[TEMPLATE])
    assert transforms.to_space_inverse == (False, False, False)
    assert transforms.from_space == (run_inputs.std2anat[TEMPLATE], *reversed(chain))
    assert transforms.from_space_inverse == (False, True, True)
    assert shared_space_key(run_inputs, TEMPLATE, {'res': '2'}, quantity='test') == 'sub-01'

    for missing in ('std2anat', 'anat2std'):
        incomplete = dataclasses.replace(run_inputs, **{missing: {}})
        with pytest.raises(ValueError, match=f'in {TEMPLATE}: missing transform chain'):
            shared_space_transforms(incomplete, TEMPLATE, quantity='test')


def test_transforms_template_chain(tmp_path):
    """A template reached only through a chain of transforms, and back."""
    run_inputs = _run_inputs(tmp_path)
    to_std = str(tmp_path / 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5')
    from_std = str(tmp_path / 'sub-01_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5')
    # A linear transform between templates, which may be inverted
    std2custom = str(tmp_path / 'from-MNI152NLin2009cAsym_to-MNI152Lin_mode-image_xfm.txt')
    run_inputs = dataclasses.replace(run_inputs, anat_xfms=(to_std, from_std, std2custom))
    [coreg] = run_inputs.coreg_chain

    transforms = shared_space_transforms(run_inputs, 'MNI152Lin', quantity='test')
    assert transforms.to_space == (coreg, to_std, std2custom)
    assert transforms.to_space_inverse == (False, False, False)
    # fMRIPrep's transform from the template, not the inverse of its nonlinear warp
    assert transforms.from_space == (std2custom, from_std, coreg)
    assert transforms.from_space_inverse == (True, False, True)

    # In the anatomical reference, nothing beyond the coregistration
    transforms = shared_space_transforms(run_inputs, 'T1w', quantity='test')
    assert transforms.to_space == (coreg,)
    assert transforms.from_space == (coreg,)
    assert transforms.from_space_inverse == (True,)


@pytest.mark.parametrize(
    ('missing', 'match'),
    [
        ('coreg_chain', 'no coregistration transforms'),
        ('boldrefs', 'no BOLD reference'),
        ('anat', 'in anat: missing transform chain'),
    ],
)
def test_transforms_missing(tmp_path, missing, match):
    run_inputs = _run_inputs(tmp_path)
    empty = type(getattr(run_inputs, missing))()
    run_inputs = dataclasses.replace(run_inputs, **{missing: empty})
    with pytest.raises(ValueError, match=f'^Cannot combine the test map of sub-01.*{match}'):
        shared_space_transforms(run_inputs, 'anat', quantity='test')


def test_key_anat(tmp_path):
    """``anat`` is the T2w reference without a T1w one; ``T1w`` is not."""
    run_inputs = dataclasses.replace(_run_inputs(tmp_path), anat={'t2w_preproc': 'T2w.nii.gz'})
    assert shared_space_key(run_inputs, 'anat', quantity='test') == 'T2w.nii.gz'
    with pytest.raises(ValueError, match='test map of .* no anatomical reference'):
        shared_space_key(run_inputs, 'T1w', quantity='test')


# plan_run_groups


def test_plan_run_groups(tmp_path):
    """Runs are combined when they share the space."""
    runs = [
        _Run(_run_inputs(tmp_path, 'session', session='1', run='1', anat_session='1')),
        _Run(_run_inputs(tmp_path, 'session', session='1', run='2', anat_session='1')),
        _Run(_run_inputs(tmp_path, 'session', session='2', run='1', anat_session='2')),
    ]
    groups = plan_run_groups(runs, 'session', quantity='test')
    assert [group.runs for group in groups] == [tuple(runs[:2]), (runs[2],)]
    first = runs[0].run_inputs
    assert groups[0].key == first.boldrefs['session']
    assert groups[0].grid.fixed_image == first.boldrefs['session']
    assert groups[0].grid.keep_native
    assert groups[0].moving_image == first.boldrefs['run']
    assert [xfms.to_space for xfms in groups[0].transforms] == [
        run.run_inputs.coreg_chain[:1] for run in runs[:2]
    ]
    # A lone run is planned as the others, unless lone runs are skipped
    assert groups[1].grid.fixed_image == runs[2].run_inputs.boldrefs['session']
    assert len(groups[1].transforms) == 1
    skipped = plan_run_groups(runs, 'session', quantity='test', skip_lone_runs=True)
    assert skipped[0] == groups[0]
    assert skipped[1].runs == (runs[2],)
    assert (skipped[1].transforms, skipped[1].grid, skipped[1].moving_image) == ((), None, '')

    # Sessions with their own anatomical reference are combined separately in it
    groups = plan_run_groups(runs, 'T1w', quantity='test')
    assert [len(group.runs) for group in groups] == [2, 1]


def test_plan_run_groups_extra_key(tmp_path):
    """Runs that share the space are combined only if their extra keys are the same."""
    runs = [
        _Run(_run_inputs(tmp_path, 'session', run=str(i_run)), acquisition=acquisition)
        for i_run, acquisition in enumerate('abab')
    ]
    assert len(plan_run_groups(runs, 'session', quantity='test')) == 1
    groups = plan_run_groups(runs, 'session', quantity='test', extra_key=_acquisition)
    assert [group.runs for group in groups] == [(runs[0], runs[2]), (runs[1], runs[3])]


@pytest.mark.parametrize('skip_lone_runs', [False, True])
def test_plan_run_groups_failures(tmp_path, skip_lone_runs):
    """Every run missing what the space needs is reported."""
    runs = [_Run(_run_inputs(tmp_path, run=run)) for run in ('1', '2')]
    with pytest.raises(ValueError, match='--bold-coreg-level session') as excinfo:
        plan_run_groups(runs, 'session', quantity='test', skip_lone_runs=skip_lone_runs)

    assert str(excinfo.value).count('coregistered the run at the run level') == 2


def test_plan_run_groups_lone_failure(tmp_path):
    """With skip_lone_runs, a run that misses something is an error only with a partner."""

    def plan(runs, space, skip_lone_runs=True):
        return plan_run_groups(
            runs,
            space,
            quantity='test',
            extra_key=_acquisition,
            skip_lone_runs=skip_lone_runs,
        )

    pair = [_Run(_run_inputs(tmp_path, 'session', run=run)) for run in ('1', '2')]
    # Without the session reference, in a session of its own
    lone = _Run(_run_inputs(tmp_path, 'run', session='2'))
    assert [group.runs for group in plan([*pair, lone], 'session')] == [tuple(pair), (lone,)]
    with pytest.raises(ValueError, match='--bold-coreg-level session'):
        plan([*pair, lone], 'session', skip_lone_runs=False)

    # Another run of its session could be combined with it, unless its extra key differs
    partner = _Run(_run_inputs(tmp_path, 'session', session='2', run='2'))
    with pytest.raises(ValueError, match='--bold-coreg-level session'):
        plan([*pair, lone, partner], 'session')

    partner = dataclasses.replace(partner, acquisition='b')
    groups = plan([*pair, lone, partner], 'session')
    assert [len(group.runs) for group in groups] == [2, 1, 1]

    # In the other spaces, runs of any session could be combined with it
    lone = _Run(dataclasses.replace(lone.run_inputs, coreg_chain=None))
    with pytest.raises(ValueError, match='no coregistration transforms'):
        plan([*pair, lone], 'T1w')

    assert [group.runs for group in plan([lone], 'T1w')] == [(lone,)]


# group_name_source and run_labels


def test_group_name_source():
    """Only the entities that are asked for, and that every run shares, are kept."""
    sources = [
        '/data/sub-01/ses-1/func/sub-01_ses-1_task-a_acq-x_run-1_bold.nii.gz',
        '/data/sub-01/ses-1/func/sub-01_ses-1_task-b_acq-x_run-1_bold.nii.gz',
    ]
    func = '/data/sub-01/ses-1/func'
    assert group_name_source(sources, ('ses',)) == f'{func}/sub-01_ses-1_bold.nii.gz'
    named = group_name_source(sources, ('ses', 'task', 'acq', 'echo'))
    assert named == f'{func}/sub-01_ses-1_acq-x_bold.nii.gz'

    with pytest.raises(ValueError, match='more than one subject'):
        group_name_source(['sub-01_task-a_bold.nii.gz', 'sub-02_task-a_bold.nii.gz'], ())


def test_run_labels_same_name():
    """Without a difference between the names, the runs are labeled with them."""
    source = 'sub-01_ses-1_task-rest_bold.nii.gz'
    assert run_labels([source, source]) == ['sub-01_ses-1_task-rest'] * 2


def test_run_labels_sessions():
    """Runs that differ only by session are labeled with it."""
    sources = [
        f'/data/sub-01/ses-{session}/func/sub-01_ses-{session}_task-a_run-1_bold.nii.gz'
        for session in ('1', '2')
    ]
    assert run_labels(sources) == ['ses-1', 'ses-2']
