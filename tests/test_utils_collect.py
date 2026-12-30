"""Tests for fmripost.utils.collect, on mock fMRIPrep derivatives."""

import json
from pathlib import Path

import pytest
from niworkflows.utils.testing import generate_bids_skeleton

from fmripost.utils import collect

#: The processing space of ICA-AROMA, used throughout these tests
PROCESSING_SPACE = ('MNI152NLin6Asym', {'res': '2'})


def collect_runs(*args, **kwargs):
    """Call :func:`~fmripost.utils.collect.collect_runs` in :data:`PROCESSING_SPACE`."""
    kwargs.setdefault('processing_space', PROCESSING_SPACE)
    return collect.collect_runs(*args, **kwargs)


def collect_run(*args, **kwargs):
    """Call :func:`~fmripost.utils.collect.collect_run` in :data:`PROCESSING_SPACE`."""
    kwargs.setdefault('processing_space', PROCESSING_SPACE)
    return collect.collect_run(*args, **kwargs)


ANAT = [
    {'desc': 'preproc', 'suffix': 'T1w'},
    {'desc': 'brain', 'suffix': 'mask'},
    {'suffix': 'dseg'},
    {'label': 'GM', 'suffix': 'probseg'},
    {'label': 'WM', 'suffix': 'probseg'},
    {'label': 'CSF', 'suffix': 'probseg'},
    {
        'from': 'T1w',
        'to': 'MNI152NLin6Asym',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.h5',
    },
    {
        'from': 'T1w',
        'to': 'MNI152NLin2009cAsym',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.h5',
    },
    # fMRIPrep writes both directions; only one here, to test each
    {
        'from': 'MNI152NLin6Asym',
        'to': 'T1w',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.h5',
    },
]

FMAP = [
    {'fmapid': 'auto00000', 'desc': 'preproc', 'suffix': 'fieldmap'},
    {'fmapid': 'auto00000', 'desc': 'coeff', 'suffix': 'fieldmap'},
    {'fmapid': 'auto00000', 'desc': 'epi', 'suffix': 'fieldmap'},
]

RUN = {'task': 'rest', 'run': '1'}

# What fMRIPrep writes for a run at --level minimal
FUNC_MINIMAL = [
    {**RUN, 'desc': 'hmc', 'suffix': 'boldref'},
    {**RUN, 'desc': 'coreg', 'suffix': 'boldref'},
    {**RUN, 'desc': 'brain', 'suffix': 'mask'},
    {
        **RUN,
        'from': 'orig',
        'to': 'boldref',
        'mode': 'image',
        'desc': 'hmc',
        'suffix': 'xfm',
        'extension': '.txt',
    },
    {
        **RUN,
        'from': 'boldref',
        'to': 'T1w',
        'mode': 'image',
        'desc': 'coreg',
        'suffix': 'xfm',
        'extension': '.txt',
    },
]

# What --level full adds
FUNC_FULL_EXTRA = [
    {**RUN, 'desc': 'confounds', 'suffix': 'timeseries', 'extension': '.tsv'},
    {
        **RUN,
        'space': 'MNI152NLin6Asym',
        'res': '2',
        'desc': 'preproc',
        'suffix': 'bold',
        'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    },
    {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'brain', 'suffix': 'mask'},
    {
        **RUN,
        'space': 'MNI152NLin2009cAsym',
        'desc': 'preproc',
        'suffix': 'bold',
        'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    },
    {**RUN, 'space': 'MNI152NLin2009cAsym', 'desc': 'brain', 'suffix': 'mask'},
]

FUNC_FMAP = [
    {
        **RUN,
        'from': 'boldref',
        'to': 'auto00000',
        'mode': 'image',
        'suffix': 'xfm',
        'extension': '.txt',
    },
]

BOLD_MNI6 = 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz'


def _make(tmp_path, name, layout):
    root = tmp_path / name
    # generate_bids_skeleton pops keys from the file dicts. A JSON round trip copies
    # lists shared between sessions separately, which deepcopy would not.
    generate_bids_skeleton(str(root), json.loads(json.dumps(layout)))
    return root


def _names(value):
    """Reduce paths to file names, for comparisons."""
    if isinstance(value, str):
        return Path(value).name
    if isinstance(value, dict):
        return {key: _names(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_names(item) for item in value]
    return value


def _raw(session=None):
    """Return the relative path of the raw BOLD series of the test run."""
    if session is None:
        return 'sub-01/func/sub-01_task-rest_run-1_bold.nii.gz'
    return f'sub-01/ses-{session}/func/sub-01_ses-{session}_task-rest_run-1_bold.nii.gz'


def test_collect_run_full(tmp_path):
    """A full-level dataset provides every run-level item."""
    root = _make(
        tmp_path,
        'full',
        {'01': {'anat': ANAT, 'fmap': FMAP, 'func': FUNC_MINIMAL + FUNC_FULL_EXTRA + FUNC_FMAP}},
    )

    assert _names(collect_runs('01', fmriprep_dir=root)) == [BOLD_MNI6]

    inputs = collect_run(
        root / 'sub-01' / 'func' / BOLD_MNI6,
        fmriprep_dirs=[root],
        references=[('MNI152NLin2009cAsym', {})],
    )
    assert inputs.entities == {
        'subject': '01',
        'session': None,
        'task': 'rest',
        'acquisition': None,
        'ceagent': None,
        'reconstruction': None,
        'direction': None,
        'run': 1,
    }
    assert _names(inputs.hmc) == (
        'sub-01_task-rest_run-1_from-orig_to-boldref_mode-image_desc-hmc_xfm.txt'
    )
    assert _names(inputs.coreg_chain) == [
        'sub-01_task-rest_run-1_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',
    ]
    assert _names(inputs.confounds) == 'sub-01_task-rest_run-1_desc-confounds_timeseries.tsv'
    assert _names(inputs.bold_mask) == 'sub-01_task-rest_run-1_desc-brain_mask.nii.gz'
    assert len(inputs.preproc_sidecars) == 2

    # Fieldmap
    assert inputs.fmap_id == 'auto00000'
    assert _names(inputs.run2fmap) == (
        'sub-01_task-rest_run-1_from-boldref_to-auto00000_mode-image_xfm.txt'
    )
    assert _names(inputs.fieldmap['coeffs']) == [
        'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz',
    ]

    # Preprocessed BOLD per reference; the processing space is always included
    assert _names(inputs.preproc) == {
        'MNI152NLin6Asym:res-2': {
            'bold': BOLD_MNI6,
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        },
        'MNI152NLin2009cAsym': {
            'bold': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz',
        },
    }

    # Chain endpoints
    assert inputs.coreg_source == 'boldref'
    assert inputs.coreg_target == 'T1w'
    assert inputs.anat_ref == 'T1w'

    # No surface space or CIFTI density, so no good-voxels mask and no surface settings
    assert inputs.goodvoxels_mask is None
    assert inputs.fmriprep_settings == {}

    # Anatomical derivatives
    assert _names(inputs.anat_xfms) == [
        'sub-01_from-MNI152NLin6Asym_to-T1w_mode-image_xfm.h5',
        'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
    ]
    assert _names(inputs.anat2std) == {
        'MNI152NLin2009cAsym': 'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        'MNI152NLin6Asym': 'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
    }
    assert _names(inputs.std2anat) == {
        'MNI152NLin6Asym': 'sub-01_from-MNI152NLin6Asym_to-T1w_mode-image_xfm.h5',
    }
    assert _names(inputs.anat['dseg']) == 'sub-01_dseg.nii.gz'
    assert _names(inputs.anat['tpms']) == [
        'sub-01_label-GM_probseg.nii.gz',
        'sub-01_label-WM_probseg.nii.gz',
        'sub-01_label-CSF_probseg.nii.gz',
    ]


def test_collect_run_minimal(tmp_path):
    """A minimal-level dataset has no confounds, preprocessed BOLD, or sidecars."""
    root = _make(tmp_path, 'minimal', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})

    assert collect_runs('01', fmriprep_dir=root) == []

    raw_bold = _raw()
    inputs = collect_run(raw_bold, fmriprep_dirs=[root])
    assert inputs.bold_file == raw_bold
    assert inputs.hmc is not None
    assert inputs.coreg_chain is not None
    assert inputs.confounds is None
    assert inputs.preproc_sidecars == ()
    assert inputs.preproc == {}
    assert inputs.fmap_id is None
    assert inputs.fieldmap == {}
    assert 'MNI152NLin6Asym' in inputs.anat2std


def test_collect_run_resolution_spellings(tmp_path):
    """res-2 and res-02 are the same resolution, and resolutions do not collide."""
    func = [
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '02', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '02', 'desc': 'brain', 'suffix': 'mask'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '1', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '1', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root = _make(tmp_path, 'res', {'01': {'func': func}})

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root],
        references=[('MNI152NLin6Asym', {'res': '1'})],
    )
    assert _names(inputs.preproc['MNI152NLin6Asym:res-2']['bold']) == (
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-02_desc-preproc_bold.nii.gz'
    )
    assert _names(inputs.preproc['MNI152NLin6Asym:res-1']['bold']) == (
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-1_desc-preproc_bold.nii.gz'
    )


def test_collect_run_session_coreg_chain(tmp_path):
    """Session-level coregistration (--bold-coreg-level session) gives a two-step chain."""
    func = [
        {
            **RUN,
            'from': 'orig',
            'to': 'run',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.txt',
        },
        {
            **RUN,
            'from': 'run',
            'to': 'session',
            'mode': 'image',
            'desc': 'coreg',
            'suffix': 'xfm',
            'extension': '.txt',
        },
        {
            'from': 'session',
            'to': 'anat',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.txt',
        },
    ]
    root = _make(tmp_path, 'coreg', {'01': [{'session': '1', 'anat': ANAT, 'func': func}]})

    inputs = collect_run(_raw('1'), fmriprep_dirs=[root])
    assert _names(inputs.hmc) == (
        'sub-01_ses-1_task-rest_run-1_from-orig_to-run_mode-image_xfm.txt'
    )
    assert _names(inputs.coreg_chain) == [
        'sub-01_ses-1_task-rest_run-1_from-run_to-session_mode-image_desc-coreg_xfm.txt',
        'sub-01_ses-1_from-session_to-anat_mode-image_xfm.txt',
    ]
    assert inputs.coreg_source == 'run'
    assert inputs.coreg_target == 'anat'


def test_collect_run_anat_from_other_session(tmp_path):
    """A session without anatomical derivatives uses the only session that has them."""
    root = _make(
        tmp_path,
        'sessions',
        {
            '01': [
                {'session': '1', 'anat': ANAT, 'func': FUNC_MINIMAL},
                {'session': '2', 'func': FUNC_MINIMAL},
            ],
        },
    )

    inputs = collect_run(_raw('2'), fmriprep_dirs=[root])
    assert _names(inputs.anat2std['MNI152NLin6Asym']) == (
        'sub-01_ses-1_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
    )
    # The run-level derivatives still come from the run's own session
    assert _names(inputs.hmc).startswith('sub-01_ses-2_')


def test_collect_run_anat_subject_level(tmp_path):
    """Subject-level anatomical derivatives apply to every session."""
    root = _make(
        tmp_path,
        'subject_anat',
        {
            '01': [
                {'anat': ANAT},
                {'session': '1', 'func': FUNC_MINIMAL},
            ],
        },
    )
    inputs = collect_run(_raw('1'), fmriprep_dirs=[root])
    assert _names(inputs.anat2std['MNI152NLin6Asym']) == (
        'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5'
    )


def test_collect_run_anat_ambiguous(tmp_path):
    """Anatomical derivatives in several other sessions are ambiguous."""
    root = _make(
        tmp_path,
        'ambiguous',
        {
            '01': [
                {'session': '1', 'anat': ANAT},
                {'session': '2', 'anat': ANAT},
                {'session': '3', 'func': FUNC_MINIMAL},
            ],
        },
    )
    with pytest.raises(ValueError, match='Multiple anatomical derivatives'):
        collect_run(_raw('3'), fmriprep_dirs=[root])


def test_collect_run_multiple_datasets(tmp_path):
    """Items may come from several datasets, but must not conflict."""
    anat_root = _make(tmp_path, 'smriprep', {'01': {'anat': ANAT}})
    func_root = _make(tmp_path, 'fmriprep', {'01': {'func': FUNC_MINIMAL + FUNC_FULL_EXTRA}})

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[anat_root, func_root],
    )
    assert inputs.hmc is not None
    assert inputs.confounds is not None
    assert 'MNI152NLin6Asym' in inputs.anat2std

    other_root = _make(tmp_path, 'other', {'01': {'func': FUNC_MINIMAL}})
    with pytest.raises(ValueError, match='Conflicting derivatives for hmc'):
        collect_run(_raw(), fmriprep_dirs=[func_root, other_root])


def _split_datasets(tmp_path, start_time_b=0.5):
    """Make a full-level dataset in T1w space and a resampling-level one in MNI space.

    Each holds the preprocessed BOLD series, and the sidecar, of its own space.
    """
    func_a = [
        *FUNC_MINIMAL,
        {**RUN, 'desc': 'confounds', 'suffix': 'timeseries', 'extension': '.tsv'},
        {
            **RUN,
            'space': 'T1w',
            'desc': 'preproc',
            'suffix': 'bold',
            'metadata': {'SliceTimingCorrected': True, 'StartTime': 0.5},
        },
        {**RUN, 'space': 'T1w', 'desc': 'brain', 'suffix': 'mask'},
    ]
    func_b = [
        {
            **RUN,
            'space': 'MNI152NLin6Asym',
            'res': '2',
            'desc': 'preproc',
            'suffix': 'bold',
            'metadata': {'SliceTimingCorrected': True, 'StartTime': start_time_b},
        },
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root_a = _make(tmp_path, 'full', {'01': {'anat': ANAT, 'func': func_a}})
    root_b = _make(tmp_path, 'resampling', {'01': {'func': func_b}})
    return root_a, root_b


def test_collect_run_sidecars_from_several_datasets(tmp_path):
    """Datasets with preprocessed BOLD in different spaces combine their sidecars."""
    root_a, root_b = _split_datasets(tmp_path)

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root_a, root_b, root_a],
        references=[('T1w', {})],
    )
    assert _names(inputs.preproc_sidecars) == [
        'sub-01_task-rest_run-1_space-T1w_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.json',
    ]
    assert sorted(inputs.preproc) == ['MNI152NLin6Asym:res-2', 'T1w']
    assert inputs.confounds is not None

    # Dataset order sets the order of the sidecars
    swapped = collect_run(_raw(), fmriprep_dirs=[root_b, root_a])
    assert swapped.preproc_sidecars == inputs.preproc_sidecars[::-1]


def test_collect_run_sidecars_disagree(tmp_path):
    """Sidecars combined from several datasets must agree on slice timing."""
    from fmripost.utils.fmriprep_records import load_sidecars
    from fmripost.utils.planning import resolve_stc

    root_a, root_b = _split_datasets(tmp_path, start_time_b=0.3)
    inputs = collect_run(_raw(), fmriprep_dirs=[root_a, root_b])
    assert len(inputs.preproc_sidecars) == 2
    with pytest.raises(ValueError, match='disagree on slice timing'):
        resolve_stc(
            {'SliceTiming': [0.0, 0.5, 1.0]},
            preproc_sidecars=load_sidecars(inputs.preproc_sidecars),
        )


def test_collect_run_two_fieldmaps(tmp_path):
    """More than one fieldmap applying to a run is an error."""
    fmaps = FMAP + [{**item, 'fmapid': 'auto00001'} for item in FMAP]
    func = FUNC_MINIMAL + FUNC_FMAP + [{**FUNC_FMAP[0], 'to': 'auto00001'}]
    root = _make(tmp_path, 'fmaps', {'01': {'fmap': fmaps, 'func': func}})

    with pytest.raises(ValueError, match='More than one fieldmap'):
        collect_run(_raw(), fmriprep_dirs=[root])


def test_collect_run_cifti(tmp_path):
    """fMRIPrep's dense time series is collected at the requested density only."""
    func = [
        {
            **RUN,
            'space': 'fsLR',
            'den': density,
            'suffix': 'bold',
            'extension': '.dtseries.nii',
            'metadata': {'RepetitionTime': 2.0},
        }
        for density in ('91k', '170k')
    ]
    # A postprocessed dense time series another tool wrote alongside fMRIPrep's
    decoy = {**func[0], 'desc': 'smoothed'}
    root = _make(
        tmp_path,
        'cifti',
        {'01': {'anat': ANAT, 'func': [*FUNC_MINIMAL, *func, decoy]}},
    )

    assert collect_run(_raw(), fmriprep_dirs=[root]).cifti is None
    for density in ('91k', '170k'):
        inputs = collect_run(_raw(), fmriprep_dirs=[root], cifti_density=density)
        assert _names(inputs.cifti) == (
            f'sub-01_task-rest_run-1_space-fsLR_den-{density}_bold.dtseries.nii'
        )

    minimal = _make(tmp_path, 'minimal', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})
    assert collect_run(_raw(), fmriprep_dirs=[minimal], cifti_density='91k').cifti is None

    # A described dense time series alone is not fMRIPrep's
    only_decoy = _make(tmp_path, 'decoy', {'01': {'anat': ANAT, 'func': [*FUNC_MINIMAL, decoy]}})
    assert collect_run(_raw(), fmriprep_dirs=[only_decoy], cifti_density='91k').cifti is None


def _for_run(items, entities):
    """Rewrite the test run's files for the run with ``entities``."""
    return [
        {**entities, **{key: value for key, value in item.items() if key not in RUN}}
        for item in items
    ]


def test_collect_run_entities_do_not_leak(tmp_path):
    """Runs that differ by an entity one of them lacks collect only their own files."""
    cifti = {
        'space': 'fsLR',
        'den': '91k',
        'suffix': 'bold',
        'extension': '.dtseries.nii',
    }
    runs = {
        'sub-01_task-rest': {'task': 'rest'},
        'sub-01_task-rest_acq-mb': {'task': 'rest', 'acq': 'mb'},
    }
    func = []
    for entities in runs.values():
        func += _for_run([*FUNC_MINIMAL, *FUNC_FULL_EXTRA, *FUNC_FMAP, {**RUN, **cifti}], entities)

    root = _make(tmp_path, 'leak', {'01': {'anat': ANAT, 'fmap': FMAP, 'func': func}})

    for prefix in runs:
        inputs = collect_run(
            f'sub-01/func/{prefix}_bold.nii.gz',
            fmriprep_dirs=[root],
            references=[('MNI152NLin2009cAsym', {})],
            cifti_density='91k',
        )
        files = [
            inputs.hmc,
            *inputs.coreg_chain,
            inputs.run2fmap,
            inputs.confounds,
            inputs.bold_mask,
            *inputs.preproc_sidecars,
            *(path for found in inputs.preproc.values() for path in found.values()),
            inputs.cifti,
        ]
        assert len(inputs.preproc_sidecars) == 2
        assert len(inputs.preproc) == 2
        for path in files:
            assert _names(path).startswith(f'{prefix}_'), path
            assert ('acq-mb' in _names(path)) == ('acq-mb' in prefix), path


def test_collect_run_multi_echo(tmp_path):
    """The first echo of a raw multi-echo run collects fMRIPrep's combined outputs.

    fMRIPrep's derivatives of a multi-echo run have no ``echo`` entity, except the
    per-echo series it writes with ``--me-output-echos``, which must not be collected.
    """
    stc = {'SliceTimingCorrected': True, 'StartTime': 0.5}
    func = [
        *FUNC_MINIMAL,
        *FUNC_FULL_EXTRA,
        # The combined series in the space of the BOLD reference (--output-spaces func)
        {**RUN, 'desc': 'preproc', 'suffix': 'bold', 'metadata': stc},
        {**RUN, 'space': 'boldref', 'suffix': 'T2starmap'},
        {**RUN, 'desc': 'optcom', 'suffix': 'weights'},
    ]
    for echo in (1, 2, 10):
        func.append({**RUN, 'echo': echo, 'desc': 'preproc', 'suffix': 'bold', 'metadata': stc})

    root = _make(tmp_path, 'me', {'01': {'anat': ANAT, 'func': func}})

    inputs = collect_run(
        'sub-01/func/sub-01_task-rest_run-1_echo-1_bold.nii.gz',
        fmriprep_dirs=[root],
        references=[('func', {}), ('MNI152NLin2009cAsym', {})],
    )

    assert inputs.entities['run'] == 1
    assert 'echo' not in inputs.entities
    # fMRIPrep's echoes, in echo order
    assert _names(inputs.echoes) == [
        f'sub-01_task-rest_run-1_echo-{echo}_desc-preproc_bold.nii.gz' for echo in (1, 2, 10)
    ]
    assert _names(inputs.echo_weights) == 'sub-01_task-rest_run-1_desc-optcom_weights.nii.gz'
    assert _names(inputs.t2star) == 'sub-01_task-rest_run-1_space-boldref_T2starmap.nii.gz'
    # The raw run doesn't exist here
    assert inputs.raw_echoes == ()
    assert inputs.multi_echo
    assert _names(inputs.preproc) == {
        'MNI152NLin6Asym:res-2': {
            'bold': BOLD_MNI6,
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz',
        },
        'MNI152NLin2009cAsym': {
            'bold': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-brain_mask.nii.gz',
        },
        'func': {
            'bold': 'sub-01_task-rest_run-1_desc-preproc_bold.nii.gz',
            'mask': 'sub-01_task-rest_run-1_desc-brain_mask.nii.gz',
        },
    }
    assert sorted(_names(inputs.preproc_sidecars)) == [
        'sub-01_task-rest_run-1_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.json',
        'sub-01_task-rest_run-1_space-MNI152NLin6Asym_res-2_desc-preproc_bold.json',
    ]
    assert _names(inputs.confounds) == 'sub-01_task-rest_run-1_desc-confounds_timeseries.tsv'
    assert inputs.hmc is not None
    assert inputs.coreg_chain is not None


@pytest.mark.parametrize(
    'weights',
    [
        {'space': 'run', 'desc': 'optcomWeights', 'suffix': 'boldmap'},
        {'space': 'boldref', 'desc': 'optcom', 'suffix': 'weights'},
        {'desc': 'optcom', 'suffix': 'weights'},
    ],
)
def test_collect_run_echo_weights(tmp_path, weights):
    """The weights in the BOLD reference are collected, by their current or earlier name."""
    name = '_'.join(f'{key}-{value}' for key, value in weights.items() if key != 'suffix')
    func = [
        *FUNC_MINIMAL,
        {**RUN, **weights},
        # The same weights, resampled to an output space, are not in the BOLD reference
        {**RUN, 'space': 'T1w', 'desc': 'optcomWeights', 'suffix': 'boldmap'},
    ]
    root = _make(tmp_path, 'me', {'01': {'anat': ANAT, 'func': func}})

    inputs = collect_run(
        'sub-01/func/sub-01_task-rest_run-1_echo-1_bold.nii.gz',
        fmriprep_dirs=[root],
    )
    assert _names(inputs.echo_weights) == (
        f'sub-01_task-rest_run-1_{name}_{weights["suffix"]}.nii.gz'
    )


def test_collect_run_fmriprep25_fieldmap_transform(tmp_path):
    """fMRIPrep 25's ``from-boldref``, ``desc-fmap`` transform name is collected."""
    func = FUNC_MINIMAL + [{**FUNC_FMAP[0], 'desc': 'fmap'}]
    root = _make(tmp_path, 'fmriprep25', {'01': {'fmap': FMAP, 'func': func}})

    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert inputs.fmap_id == 'auto00000'
    assert _names(inputs.run2fmap) == (
        'sub-01_task-rest_run-1_from-boldref_to-auto00000_mode-image_desc-fmap_xfm.txt'
    )


def _medic_layout(cited):
    """A run whose BOLD reference cites ``cited``, with a static and two MEDIC fieldmaps."""
    fmaps = [
        {**item, 'fmapid': fmapid}
        for fmapid in ('medicrun1', 'medicrun2')
        for item in FMAP
        if item['desc'] != 'coeff'
    ]
    func = [
        {**item, 'metadata': {'Sources': cited}} if item.get('desc') == 'coreg' else item
        for item in FUNC_MINIMAL
        if item['suffix'] == 'boldref'
    ]
    func += [item for item in FUNC_MINIMAL if item['suffix'] != 'boldref']
    return {'fmap': FMAP + fmaps, 'func': func}


def test_collect_run_dynamic_fieldmap(tmp_path):
    """Without a transform, the fieldmap the run's BOLD reference cites is dynamic."""
    name = 'sub-01_fmapid-medicrun1_desc-preproc_fieldmap.nii.gz'
    cited = ['bids:raw:sub-01/func/sub-01_sbref.nii.gz', f'bids:anat:sub-01/fmap/{name}']
    layout = _medic_layout(cited)
    root = _make(tmp_path, 'medic', {'01': layout})

    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert inputs.fmap_id == 'medicrun1'
    assert inputs.dynamic_fmap
    assert inputs.run2fmap is None
    assert _names(inputs.fmap_files) == [name]

    # The fieldmap may be in another dataset than the reference
    func_only = _make(tmp_path, 'func', {'01': {'func': layout['func']}})
    fmap_only = _make(tmp_path, 'fmap', {'01': {'fmap': layout['fmap']}})
    inputs = collect_run(_raw(), fmriprep_dirs=[func_only, fmap_only])
    assert _names(inputs.fmap_files) == [name]

    # One that is not found is still recorded, so that planning reports it
    inputs = collect_run(_raw(), fmriprep_dirs=[func_only])
    assert inputs.fmap_id == 'medicrun1'
    assert inputs.dynamic_fmap
    assert inputs.fieldmap == {}


@pytest.mark.parametrize(
    'cited',
    [
        ['bids:raw:sub-01/func/sub-01_sbref.nii.gz'],
        ['bids:anat:sub-01/fmap/sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz'],
    ],
)
def test_collect_run_no_dynamic_fieldmap(tmp_path, cited):
    """Fieldmaps the run's BOLD reference does not cite were not applied to it."""
    root = _make(tmp_path, 'medic', {'01': _medic_layout(cited)})
    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert inputs.fmap_id is None
    assert not inputs.dynamic_fmap
    assert inputs.fmap_files == ()


def test_collect_run_raw_echoes(tmp_path):
    """The raw echoes of a multi-echo run are listed in echo order; one echo is none."""
    root = _make(tmp_path, 'fmriprep', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})
    raw = tmp_path / 'raw' / 'sub-01' / 'func'
    raw.mkdir(parents=True)
    for echo in (1, 2, 10):
        (raw / f'sub-01_task-rest_run-1_echo-{echo}_bold.nii.gz').write_text('')

    inputs = collect_run(raw / 'sub-01_task-rest_run-1_echo-1_bold.nii.gz', fmriprep_dirs=[root])
    assert _names(inputs.raw_echoes) == [
        f'sub-01_task-rest_run-1_echo-{echo}_bold.nii.gz' for echo in (1, 2, 10)
    ]
    assert inputs.multi_echo
    # The raw echoes make the combined series in the BOLD reference worth collecting
    assert inputs.echoes == ()

    single = raw / 'sub-01_task-rest_run-1_bold.nii.gz'
    single.write_text('')
    inputs = collect_run(single, fmriprep_dirs=[root])
    assert inputs.raw_echoes == ()
    assert not inputs.multi_echo


def test_collect_run_drops_ambiguous_transforms(tmp_path, caplog):
    """Two files for a link not to a requested template are left out, not an error."""
    import logging

    anat = [
        *ANAT,
        {'from': 'orig', 'to': 'T1w', 'mode': 'image', 'suffix': 'xfm', 'extension': '.txt'},
        {
            'rec': 'norm',
            'from': 'orig',
            'to': 'T1w',
            'mode': 'image',
            'suffix': 'xfm',
            'extension': '.txt',
        },
    ]
    root = _make(tmp_path, 'orig', {'01': {'anat': anat, 'func': FUNC_MINIMAL}})
    with caplog.at_level(logging.INFO, logger='nipype.workflow'):
        inputs = collect_run(_raw(), fmriprep_dirs=[root])

    assert not any('from-orig' in path for path in inputs.anat_xfms)
    assert 'Leaving out the transforms from orig to T1w' in caplog.text


def test_echo_number():
    from fmripost.utils.collect import echo_number

    assert echo_number('/d/sub-01_task-rest_echo-3_part-mag_bold.nii.gz') == 3
    with pytest.raises(ValueError, match='has no numeric echo entity'):
        echo_number('/d/sub-01_task-rest_bold.nii.gz')


def test_drop_ambiguous():
    """Files without both ends are kept; two files to a requested template are an error."""
    from fmripost.utils.collect import _drop_ambiguous

    xfms = (
        'sub-01_desc-preproc_T1w.nii.gz',
        'sub-01_desc-other_T1w.nii.gz',
        'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
        'sub-01_rec-x_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
    )
    assert _drop_ambiguous(xfms, [], 'fmriprep') == xfms[:2]
    with pytest.raises(ValueError, match='More than one transform from T1w to MNI152NLin6Asym'):
        _drop_ambiguous(xfms, ['MNI152NLin6Asym'], 'fmriprep')


def test_collect_run_anat_extra(tmp_path):
    """FreeSurfer's segmentation is collected only when requested."""
    root = _make(
        tmp_path,
        'aseg',
        {'01': {'anat': [*ANAT, {'desc': 'aseg', 'suffix': 'dseg'}], 'func': FUNC_MINIMAL}},
    )

    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert 'aseg' not in inputs.anat

    inputs = collect_run(_raw(), fmriprep_dirs=[root], anat_extra=True)
    assert _names(inputs.anat['aseg']) == 'sub-01_desc-aseg_dseg.nii.gz'
    assert _names(inputs.anat['dseg']) == 'sub-01_dseg.nii.gz'


def test_collect_runs_processing_space(tmp_path):
    """Derivatives-only mode finds the runs in the processing space it is given."""
    root = _make(
        tmp_path,
        'spaces',
        {'01': {'anat': ANAT, 'func': FUNC_MINIMAL + FUNC_FULL_EXTRA}},
    )

    assert _names(collect_runs('01', fmriprep_dir=root)) == [BOLD_MNI6]
    assert _names(
        collect_runs('01', fmriprep_dir=root, processing_space=('MNI152NLin2009cAsym', {}))
    ) == ['sub-01_task-rest_run-1_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz']
    assert collect_runs('01', fmriprep_dir=root, processing_space=('T1w', {})) == []


HEMIS = ('L', 'R')
SURFACES = ('white', 'pial', 'midthickness')

# The cortical surfaces, spheres and cortex mask fMRIPrep (sMRIPrep) writes
ANAT_SURFACES = [
    *(
        {'hemi': hemi, 'suffix': surface, 'extension': '.surf.gii'}
        for hemi in HEMIS
        for surface in SURFACES
    ),
    *(
        {'hemi': hemi, 'desc': 'cortex', 'suffix': 'mask', 'extension': '.label.gii'}
        for hemi in HEMIS
    ),
    *(
        {'hemi': hemi, 'space': space, 'desc': desc, 'suffix': 'sphere', 'extension': '.surf.gii'}
        for hemi in HEMIS
        for space, desc in (('fsaverage', 'reg'), ('fsLR', 'reg'), ('fsLR', 'msmsulc'))
    ),
    *(
        {
            'hemi': hemi,
            'space': 'fsLR',
            'den': '32k',
            'suffix': surface,
            'extension': '.surf.gii',
        }
        for hemi in HEMIS
        for surface in SURFACES
    ),
    # Not collected: the fsnative sphere and inflated surface
    *({'hemi': hemi, 'suffix': 'sphere', 'extension': '.surf.gii'} for hemi in HEMIS),
    *({'hemi': hemi, 'suffix': 'inflated', 'extension': '.surf.gii'} for hemi in HEMIS),
]


def _surface_bold(space, den=None, **extra):
    """fMRIPrep's preprocessed BOLD of the test run on one surface space, both hemispheres."""
    density = {} if den is None else {'den': den}
    return [
        {
            **RUN,
            'hemi': hemi,
            'space': space,
            **density,
            **extra,
            'suffix': 'bold',
            'extension': '.func.gii',
        }
        for hemi in HEMIS
    ]


def _pair(template):
    return {hemi: template.format(hemi=hemi) for hemi in HEMIS}


def test_collect_run_surfaces(tmp_path):
    """Surface outputs, surfaces and spheres are collected for surface spaces."""
    func = [
        *FUNC_MINIMAL,
        *_surface_bold('fsnative'),
        # fMRIPrep names fsaverage outputs by their FreeSurfer names, without a density
        *_surface_bold('fsaverage5'),
        *_surface_bold('fsLR', '32k'),
        # Not fMRIPrep's: postprocessed, or at another density
        *_surface_bold('fsLR', '32k', desc='smoothed'),
        *_surface_bold('fsLR', '59k'),
    ]
    root = _make(tmp_path, 'surfaces', {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}})

    # Without surface spaces, nothing surface-related is collected
    assert collect_run(_raw(), fmriprep_dirs=[root]).surfaces == {}

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root],
        references=[
            ('fsnative', {}),
            ('fsaverage', {'den': '10k'}),
            ('fsLR', {'den': '32k'}),
            ('onavg', {'den': '10k'}),
        ],
    )
    run = 'sub-01_task-rest_run-1_hemi-{hemi}'
    assert _names(inputs.preproc) == {
        'fsnative': {'bold': _pair(f'{run}_space-fsnative_bold.func.gii')},
        'fsaverage:den-10k': {'bold': _pair(f'{run}_space-fsaverage5_bold.func.gii')},
        'fsLR:den-32k': {'bold': _pair(f'{run}_space-fsLR_den-32k_bold.func.gii')},
    }
    assert _names(inputs.surfaces) == {
        **{surface: _pair(f'sub-01_hemi-{{hemi}}_{surface}.surf.gii') for surface in SURFACES},
        'cortex_mask': _pair('sub-01_hemi-{hemi}_desc-cortex_mask.label.gii'),
        'spheres': {
            f'{space}:desc-{desc}': _pair(
                f'sub-01_hemi-{{hemi}}_space-{space}_desc-{desc}_sphere.surf.gii'
            )
            for space, desc in (('fsaverage', 'reg'), ('fsLR', 'reg'), ('fsLR', 'msmsulc'))
        },
        'resampled_surfaces': {
            'fsLR:den-32k': {
                surface: _pair(f'sub-01_hemi-{{hemi}}_space-fsLR_den-32k_{surface}.surf.gii')
                for surface in SURFACES
            },
        },
    }
    # Loggable as JSON
    assert inputs.as_dict()['surfaces']['spheres']['fsLR:desc-msmsulc']['L']


def test_collect_run_cifti_sources(tmp_path):
    """With a grayordinate density, what a CIFTI file is made from is collected."""
    func = [
        *FUNC_MINIMAL,
        *_surface_bold('fsLR', '32k'),
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root = _make(tmp_path, 'cifti', {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}})

    inputs = collect_run(
        _raw(),
        fmriprep_dirs=[root],
        processing_space=('func', {}),
        cifti_density='91k',
    )
    assert set(inputs.preproc) >= {'fsLR:den-32k', 'MNI152NLin6Asym:res-2'}
    assert set(inputs.surfaces) >= {'white', 'pial', 'midthickness', 'spheres'}
    assert 'MNI152NLin6Asym' in inputs.anat2std


def test_collect_run_surfaces_anat_series(tmp_path):
    """With surface spaces, the series surfaces are sampled from is collected too."""
    func = [
        *FUNC_MINIMAL,
        {**RUN, 'space': 'T1w', 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'T1w', 'desc': 'brain', 'suffix': 'mask'},
    ]
    root = _make(tmp_path, 'surfaces', {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}})

    # Not without surface spaces
    assert 'anat' not in collect_run(_raw(), fmriprep_dirs=[root]).preproc

    inputs = collect_run(_raw(), fmriprep_dirs=[root], references=[('fsnative', {})])
    assert _names(inputs.preproc['anat']) == {
        'bold': 'sub-01_task-rest_run-1_space-T1w_desc-preproc_bold.nii.gz',
        'mask': 'sub-01_task-rest_run-1_space-T1w_desc-brain_mask.nii.gz',
    }


def test_collect_run_surface_missing_hemisphere(tmp_path):
    """A surface file found for only one hemisphere is an error, not half a pair."""
    anat = [item for item in ANAT + ANAT_SURFACES if item != ANAT_SURFACES[0]]
    func = [*FUNC_MINIMAL, *_surface_bold('fsLR', '32k')[:1]]
    root = _make(tmp_path, 'half', {'01': {'anat': anat, 'func': func}})

    # Not looked at without surface spaces
    assert collect_run(_raw(), fmriprep_dirs=[root]).surfaces == {}

    with pytest.raises(ValueError, match=r'\(white\) is missing a hemisphere'):
        collect_run(_raw(), fmriprep_dirs=[root], references=[('fsnative', {})])

    root = _make(
        tmp_path,
        'half_bold',
        {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}},
    )
    with pytest.raises(ValueError, match=r'BOLD on fsLR \(bold\) is missing a hemisphere'):
        collect_run(_raw(), fmriprep_dirs=[root], references=[('fsLR', {'den': '32k'})])


def test_collect_run_fsaverage_two_names(tmp_path):
    """The same fsaverage output under its FreeSurfer name and with a density is an error."""
    func = [*FUNC_MINIMAL, *_surface_bold('fsaverage5'), *_surface_bold('fsaverage', '10k')]
    root = _make(tmp_path, 'both', {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}})

    with pytest.raises(ValueError, match='more than one name.*fsaverage5, fsaverage:den-10k'):
        collect_run(_raw(), fmriprep_dirs=[root], references=[('fsaverage', {'den': '10k'})])


def test_collect_run_surfaces_from_several_datasets(tmp_path):
    """Spheres and resampled surfaces found in different datasets are combined."""
    msmsulc = [item for item in ANAT_SURFACES if item.get('desc') == 'msmsulc']
    first = _make(
        tmp_path,
        'first',
        {'01': {'anat': [item for item in ANAT + ANAT_SURFACES if item not in msmsulc]}},
    )
    second = _make(tmp_path, 'second', {'01': {'anat': msmsulc, 'func': FUNC_MINIMAL}})

    inputs = collect_run(_raw(), fmriprep_dirs=[first, second], references=[('fsnative', {})])
    assert sorted(inputs.surfaces['spheres']) == [
        'fsLR:desc-msmsulc',
        'fsLR:desc-reg',
        'fsaverage:desc-reg',
    ]


def test_collect_run_surface_two_files_one_hemisphere(tmp_path):
    """Two files for one hemisphere (here, session- and subject-level) are an error."""
    root = _make(
        tmp_path,
        'duplicate',
        {
            '01': [
                {'anat': ANAT + ANAT_SURFACES},
                {
                    'session': '1',
                    'anat': [{'hemi': 'L', 'suffix': 'white', 'extension': '.surf.gii'}],
                    'func': FUNC_MINIMAL,
                },
            ],
        },
    )

    with pytest.raises(ValueError, match=r'More than one surface \(white\) for hemi-L'):
        collect_run(_raw('1'), fmriprep_dirs=[root], references=[('fsnative', {})])


def test_collect_run_surfaces_conflict(tmp_path):
    """Two datasets with different files for the same sphere are an error."""
    msmsulc = [item for item in ANAT_SURFACES if item.get('desc') == 'msmsulc']
    first = _make(tmp_path, 'first', {'01': {'anat': ANAT + ANAT_SURFACES}})
    second = _make(tmp_path, 'second', {'01': {'anat': msmsulc, 'func': FUNC_MINIMAL}})

    with pytest.raises(ValueError, match=r"surfaces\['spheres'\]\['fsLR:desc-msmsulc'\]"):
        collect_run(_raw(), fmriprep_dirs=[first, second], references=[('fsnative', {})])


def _xfm(frm, to, extension='.h5'):
    return {'from': frm, 'to': to, 'mode': 'image', 'suffix': 'xfm', 'extension': extension}


@pytest.mark.parametrize('label', ['anat', 'T1w', 'T2w'])
def test_collect_run_transform_labels(tmp_path, label):
    """Every image-mode transform is collected, whatever fMRIPrep called its reference."""
    anat = [
        {'desc': 'preproc', 'suffix': 'T2w' if label == 'T2w' else 'T1w'},
        _xfm(label, 'MNI152NLin6Asym'),
        _xfm('MNI152NLin6Asym', label),
        # Not requested: in anat_xfms, but not in anat2std
        _xfm(label, 'MNIInfant+2'),
        _xfm(label, 'fsnative', '.txt'),
        _xfm('fsnative', label, '.txt'),
        # Not image-mode transforms
        {'from': label, 'to': 'fsnative', 'mode': 'points', 'suffix': 'xfm', 'extension': '.h5'},
    ]
    # Not named after the label: pybids would take a folder named "anat" for the datatype
    root = _make(tmp_path, f'labels-{label}', {'01': {'anat': anat, 'func': FUNC_MINIMAL}})

    inputs = collect_run(_raw(), fmriprep_dirs=[root])
    assert sorted(_names(inputs.anat_xfms)) == sorted(
        [
            f'sub-01_from-{label}_to-MNI152NLin6Asym_mode-image_xfm.h5',
            f'sub-01_from-{label}_to-MNIInfant+2_mode-image_xfm.h5',
            f'sub-01_from-{label}_to-fsnative_mode-image_xfm.txt',
            f'sub-01_from-MNI152NLin6Asym_to-{label}_mode-image_xfm.h5',
            f'sub-01_from-fsnative_to-{label}_mode-image_xfm.txt',
        ]
    )
    assert _names(inputs.anat2std) == {
        'MNI152NLin6Asym': f'sub-01_from-{label}_to-MNI152NLin6Asym_mode-image_xfm.h5',
    }
    assert _names(inputs.std2anat) == {
        'MNI152NLin6Asym': f'sub-01_from-MNI152NLin6Asym_to-{label}_mode-image_xfm.h5',
    }
    assert inputs.anat_ref == ('T2w' if label == 'T2w' else 'T1w')


def test_collect_run_two_anatomical_transforms(tmp_path):
    """Transforms to one template from two anatomical labels are ambiguous."""
    anat = [*ANAT, _xfm('T2w', 'MNI152NLin6Asym')]
    root = _make(tmp_path, 'two', {'01': {'anat': anat, 'func': FUNC_MINIMAL}})

    with pytest.raises(ValueError, match='More than one transform between'):
        collect_run(_raw(), fmriprep_dirs=[root])


def test_collect_run_transform_session_and_subject(tmp_path):
    """The same transform at session and subject level is ambiguous."""
    root = _make(
        tmp_path,
        'levels',
        {
            '01': [
                {'anat': [_xfm('T1w', 'MNI152NLin6Asym')]},
                {'session': '1', 'anat': ANAT, 'func': FUNC_MINIMAL},
            ],
        },
    )

    with pytest.raises(ValueError, match='More than one transform from T1w to MNI152NLin6Asym'):
        collect_run(_raw('1'), fmriprep_dirs=[root])


def test_collect_run_transforms_from_several_datasets(tmp_path):
    """Transforms are combined across datasets, but must not conflict."""
    first = _make(tmp_path, 'first', {'01': {'anat': ANAT, 'func': FUNC_MINIMAL}})
    second = _make(tmp_path, 'second', {'01': {'anat': [_xfm('T1w', 'MNIInfant+2')]}})

    inputs = collect_run(_raw(), fmriprep_dirs=[first, second])
    assert _names(inputs.anat_xfms) == [
        'sub-01_from-MNI152NLin6Asym_to-T1w_mode-image_xfm.h5',
        'sub-01_from-T1w_to-MNI152NLin2009cAsym_mode-image_xfm.h5',
        'sub-01_from-T1w_to-MNI152NLin6Asym_mode-image_xfm.h5',
        'sub-01_from-T1w_to-MNIInfant+2_mode-image_xfm.h5',
    ]
    assert str(second) in inputs.anat_xfms[-1]

    third = _make(tmp_path, 'third', {'01': {'anat': [_xfm('T1w', 'MNI152NLin6Asym')]}})
    with pytest.raises(ValueError, match='Conflicting derivatives for anat_xfms'):
        collect_run(_raw(), fmriprep_dirs=[first, third])


def _write_config(path, **workflow):
    """Write a minimal fmriprep.toml for subject 01."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['[execution]', 'processing_groups = ["sub-01"]', '', '[workflow]']
    lines += [f'{key} = {str(value).lower()}' for key, value in workflow.items()]
    path.write_text('\n'.join(lines) + '\n')


def test_collect_run_goodvoxels_and_settings(tmp_path):
    """The good-voxels mask is collected, and surface settings come from fmriprep.toml."""
    func = [
        *FUNC_MINIMAL,
        {**RUN, 'space': 'T1w', 'desc': 'goodvoxels', 'suffix': 'mask'},
    ]
    root = _make(tmp_path, 'goodvoxels', {'01': {'anat': ANAT, 'func': func}})

    # Without a configuration, the settings are unknown
    inputs = collect_run(_raw(), fmriprep_dirs=[root], references=[('fsnative', {})])
    assert _names(inputs.goodvoxels_mask) == (
        'sub-01_task-rest_run-1_space-T1w_desc-goodvoxels_mask.nii.gz'
    )
    assert inputs.fmriprep_settings == {'run_msmsulc': None, 'project_goodvoxels': None}

    _write_config(
        root / 'sub-01' / 'log' / '20261218-120000_abc' / 'fmriprep.toml',
        run_msmsulc=False,
        project_goodvoxels=True,
    )
    inputs = collect_run(_raw(), fmriprep_dirs=[root], references=[('fsnative', {})])
    assert inputs.fmriprep_settings == {'run_msmsulc': False, 'project_goodvoxels': True}

    # A CIFTI density reads them too; volume outputs alone do not
    inputs = collect_run(_raw(), fmriprep_dirs=[root], cifti_density='91k')
    assert inputs.fmriprep_settings == {'run_msmsulc': False, 'project_goodvoxels': True}
    assert collect_run(_raw(), fmriprep_dirs=[root]).fmriprep_settings == {}


def _echo_func(echo):
    """Return the outputs of fMRIPrep's ``--echo-idx``, all named with the echo."""
    return [{**item, 'echo': echo} for item in FUNC_MINIMAL + FUNC_FULL_EXTRA]


def test_collect_run_echo_idx_combined(tmp_path):
    """One echo of a run fMRIPrep combined shares its transforms, not its series."""
    from fmripost.utils.planning import plan_run

    func = [
        *FUNC_MINIMAL,
        *FUNC_FULL_EXTRA,
        {**RUN, 'desc': 'preproc', 'suffix': 'bold'},
        {**RUN, 'space': 'boldref', 'suffix': 'T2starmap'},
        {**RUN, 'desc': 'optcom', 'suffix': 'weights'},
        {**RUN, 'space': 'fsLR', 'den': '91k', 'suffix': 'bold', 'extension': '.dtseries.nii'},
    ]
    root = _make(tmp_path, 'me', {'01': {'anat': ANAT, 'func': func}})
    raw = tmp_path / 'raw' / 'sub-01' / 'func'
    raw.mkdir(parents=True)
    for echo in (1, 2, 3):
        (raw / f'sub-01_task-rest_run-1_echo-{echo}_bold.nii.gz').write_text('')

    bold_file = raw / 'sub-01_task-rest_run-1_echo-2_bold.nii.gz'
    inputs = collect_run(
        bold_file,
        fmriprep_dirs=[root],
        references=[('func', {})],
        cifti_density='91k',
        echo_idx=2,
    )
    assert not inputs.multi_echo
    assert inputs.raw_echoes == inputs.echoes == ()
    assert inputs.echo_weights is None
    assert inputs.cifti is None
    assert not [key for key, found in inputs.preproc.items() if 'bold' in found]
    whole = collect_run(bold_file, fmriprep_dirs=[root])
    assert whole.multi_echo
    for name in ('hmc', 'coreg_chain', 'boldrefs', 'confounds', 'bold_mask'):
        assert getattr(inputs, name)
        assert getattr(inputs, name) == getattr(whole, name)

    # The echo is generated from its raw series, as a single-echo run
    plan = plan_run(inputs, [], processing_space=('func', {}), has_raw_bold=True)
    assert plan.processing.action == 'generate'
    assert plan.processing.source == 'single'


def test_collect_run_echo_idx_own_outputs(tmp_path):
    """The outputs of fMRIPrep's --echo-idx are preferred to the run's, and to other echoes'."""
    func = [*FUNC_MINIMAL, *FUNC_FULL_EXTRA, *_echo_func(1), *_echo_func(2)]
    root = _make(tmp_path, 'echoes', {'01': {'anat': ANAT, 'func': func}})
    inputs = collect_run(
        'sub-01/func/sub-01_task-rest_run-1_echo-2_bold.nii.gz',
        fmriprep_dirs=[root],
        echo_idx=2,
    )
    assert 'echo' not in inputs.entities
    preproc = inputs.preproc['MNI152NLin6Asym:res-2']
    collected = [
        inputs.hmc,
        *inputs.coreg_chain,
        *inputs.boldrefs.values(),
        inputs.confounds,
        inputs.bold_mask,
        *inputs.preproc_sidecars,
        preproc['bold'],
        preproc['mask'],
    ]
    assert all('_echo-2_' in Path(path).name for path in collected)


def test_collect_run_echo_idx_me_output_echos(tmp_path):
    """fMRIPrep's --me-output-echos series is the echo's series in the BOLD reference."""
    func = [*FUNC_MINIMAL, *FUNC_FULL_EXTRA]
    for echo in (1, 2):
        func.append({**RUN, 'echo': echo, 'desc': 'preproc', 'suffix': 'bold'})

    root = _make(tmp_path, 'me', {'01': {'anat': ANAT, 'func': func}})
    expected = 'sub-01_task-rest_run-1_echo-2_desc-preproc_bold.nii.gz'
    found = collect_runs('01', fmriprep_dir=root, processing_space=('func', {}), echo_idx=2)
    assert _names(found) == [expected]
    assert collect_runs('01', fmriprep_dir=root, echo_idx=2) == []

    inputs = collect_run(found[0], fmriprep_dirs=[root], references=[('func', {})], echo_idx=2)
    assert _names(inputs.preproc['func']) == {
        'bold': expected,
        'mask': 'sub-01_task-rest_run-1_desc-brain_mask.nii.gz',
    }


def test_collect_run_echo_idx_surfaces(tmp_path):
    """The combined series on surfaces is not collected for one echo."""
    func = [
        *FUNC_MINIMAL,
        *FUNC_FULL_EXTRA,
        *_surface_bold('fsnative'),
        *({**item, 'echo': 3} for item in _surface_bold('fsnative')),
    ]
    root = _make(tmp_path, 'fs', {'01': {'anat': ANAT + ANAT_SURFACES, 'func': func}})
    for echo, collected in ((2, False), (3, True)):
        inputs = collect_run(
            f'sub-01/func/sub-01_task-rest_run-1_echo-{echo}_bold.nii.gz',
            fmriprep_dirs=[root],
            references=[('fsnative', {})],
            echo_idx=echo,
        )
        assert ('fsnative' in inputs.preproc) == collected
