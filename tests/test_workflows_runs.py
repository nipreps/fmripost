"""Tests for fmripost.workflows.runs."""

import json
import logging
from types import SimpleNamespace

import pytest
from nipype.interfaces.base import isdefined

from fmripost.utils.planning import RunPlan, SpacePlan
from fmripost.workflows.runs import (
    bold_filters,
    clean_datasinks,
    estimate_datasink_mem_gb,
    fmriprep_dirs,
    init_space_buffers,
    log_run_inputs,
    output_shape,
    space_sources,
    warn_or_raise,
)


def test_warn_or_raise_warns(caplog):
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        warn_or_raise('Something is off')

    assert 'Something is off' in caplog.text


def test_collected_surface_buffers(tmp_path):
    """Collected surfaces and CIFTI files fill their own buffers' fields."""
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    bold = {'L': 'hemi-L_bold.func.gii', 'R': 'hemi-R_bold.func.gii'}
    surface = SpacePlan('fsLR', {'den': '32k'}, 'collect', 'surface', bold=bold)
    assert space_sources(surface, bold_file='bold.nii.gz', run_inputs=None) == list(bold.values())

    assert surface.entities == {'space': 'fsLR', 'den': '32k'}

    cifti_file = tmp_path / 'space-fsLR_den-91k_bold.dtseries.nii'
    (tmp_path / 'space-fsLR_den-91k_bold.json').write_text('{}')
    cifti = SpacePlan('fsLR', {'den': '91k'}, 'collect', 'cifti', bold=str(cifti_file))
    assert space_sources(cifti, bold_file='bold.nii.gz', run_inputs=None) == [str(cifti_file)]

    volume = SpacePlan('T1w', {}, 'collect', 'anat', bold='bold.nii.gz', mask='mask.nii.gz')
    assert space_sources(volume, bold_file='raw.nii.gz', run_inputs=None) == [
        'bold.nii.gz',
        'mask.nii.gz',
    ]

    workflow = Workflow(name='wf')
    workflow.__desc__ = ''
    plan = RunPlan(spaces=(volume, surface, cifti), processing_key='T1w')
    buffers, generation = init_space_buffers(
        workflow,
        plan=plan,
        bold_file='bold.nii.gz',
        metadata={},
        run_inputs=None,
        fmriprep_dirs=[],
        omp_nthreads=1,
    )
    assert generation is None
    assert buffers['fsLR:den-32k'].inputs.bold_gifti == list(bold.values())
    assert buffers['fsLR:den-91k'].inputs.bold_cifti == str(cifti_file)
    sidecar = tmp_path / 'space-fsLR_den-91k_bold.json'
    assert buffers['fsLR:den-91k'].inputs.cifti_metadata == str(sidecar)
    assert buffers['T1w'].inputs.bold == 'bold.nii.gz'
    assert 'collected from *fMRIPrep* in T1w, fsLR:den-32k, fsLR:den-91k' in workflow.__desc__

    # Without a sidecar, the CIFTI file has no metadata
    sidecar.unlink()
    workflow = Workflow(name='wf')
    workflow.__desc__ = ''
    buffers, _ = init_space_buffers(
        workflow,
        plan=RunPlan(spaces=(cifti,), processing_key='fsLR:den-91k'),
        bold_file='bold.nii.gz',
        metadata={},
        run_inputs=None,
        fmriprep_dirs=[],
        omp_nthreads=1,
    )
    assert not isdefined(buffers['fsLR:den-91k'].inputs.cifti_metadata)


def test_warn_or_raise_raises():
    with pytest.raises(RuntimeError, match='Something is off.*--error-on-warnings'):
        warn_or_raise('Something is off', error=True)


def test_bold_filters(caplog):
    bids_filters = {'task': 'rest', 'run': 1}
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        filters = bold_filters('01', bids_filters=bids_filters, task_id='nback')

    assert filters == {'task': 'nback', 'run': 1, 'subject': '01'}
    assert '--task-id' in caplog.text
    # The filters passed in are not modified
    assert bids_filters == {'task': 'rest', 'run': 1}


@pytest.mark.parametrize(
    ('option', 'filters', 'expected', 'warns'),
    [
        ({'session_label': ['pre']}, {'session': 'pre'}, {'session': ['pre']}, False),
        ({'session_label': ['pre']}, {'session': ['post']}, {'session': ['pre']}, True),
        ({'session_label': ['a', 'b']}, {'session': ['b', 'a']}, {'session': ['a', 'b']}, False),
        ({'session_label': None}, {'session': 'pre'}, {'session': 'pre'}, False),
        ({'echo_idx': 2}, None, {'echo': 2}, False),
        ({'echo_idx': 2}, {'echo': 1}, {'echo': 2}, True),
    ],
)
def test_bold_filters_session_and_echo(caplog, option, filters, expected, warns):
    """--session-label and --echo-idx win over the filter file, with a warning."""
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        assert bold_filters('01', bids_filters=filters, **option) == {'subject': '01', **expected}

    assert ('overrides the' in caplog.text) == warns


def test_bold_filters_defaults():
    assert bold_filters('01') == {'subject': '01'}


def test_fmriprep_dirs(tmp_path):
    assert fmriprep_dirs(bids_dir=tmp_path) == [tmp_path]
    assert fmriprep_dirs(
        bids_dir=tmp_path,
        derivatives={'a': '/data/a', 'b': '/data/b'},
    ) == [tmp_path.__class__('/data/a'), tmp_path.__class__('/data/b')]


def test_log_run_inputs(tmp_path):
    run_inputs = SimpleNamespace(
        bold_file='/data/sub-01/func/sub-01_task-rest_bold.nii.gz',
        entities={'subject': '01', 'task': 'rest'},
        as_dict=lambda: {'hmc': 'hmc.txt'},
    )
    log_run_inputs(run_inputs, output_dir=tmp_path, run_uuid='20260101-000000_abc')

    out_file = tmp_path / 'sub-01/log/20260101-000000_abc/run_inputs_task_rest_wf.json'
    assert json.loads(out_file.read_text()) == {'hmc': 'hmc.txt'}


def test_clean_datasinks(tmp_path):

    from nipype.interfaces.utility import IdentityInterface
    from nipype.pipeline import engine as pe
    from niworkflows.interfaces.bids import DerivativesDataSink

    workflow = pe.Workflow(name='wf')
    workflow.add_nodes(
        [
            pe.Node(DerivativesDataSink(), name='ds_bold'),
            pe.Node(DerivativesDataSink(), name='ds_report_summary'),
            pe.Node(IdentityInterface(fields=['a']), name='other'),
        ]
    )
    clean_datasinks(workflow, 'sub-01_bold.nii.gz', output_dir=tmp_path)

    for name in ('ds_bold', 'ds_report_summary'):
        node = workflow.get_node(name)
        assert node.inputs.base_directory == str(tmp_path)
        assert node.interface.out_path_base == ''

    assert workflow.get_node('ds_bold').inputs.source_file == ['sub-01_bold.nii.gz']
    assert workflow.get_node('ds_report_summary').inputs.datatype == 'figures'


def test_collect_bold_files_derivatives_only(tmp_path, monkeypatch):
    """Derivatives-only mode collects runs in the processing space, with the filters."""
    from fmripost.utils import collect
    from fmripost.workflows.runs import collect_bold_files

    calls = []

    def _collect_runs(subject, **kwargs):
        calls.append((subject, kwargs))
        return ['bold.nii.gz']

    monkeypatch.setattr(collect, 'collect_runs', _collect_runs)
    found = collect_bold_files(
        '01',
        bids_dir=tmp_path,
        processing_space=('MNI152NLin6Asym', {'res': '2'}),
        task_id='rest',
    )
    assert found == ['bold.nii.gz']
    assert calls == [
        (
            '01',
            {
                'fmriprep_dir': tmp_path,
                'processing_space': ('MNI152NLin6Asym', {'res': '2'}),
                'filters': {'subject': '01', 'task': 'rest'},
                'echo_idx': None,
            },
        )
    ]


def test_collect_bold_files_raw(tmp_path):
    """Raw+derivatives mode lists raw BOLD series from the layout, one per run."""
    from fmripost.workflows.runs import collect_bold_files

    class _Layout:
        def get(self, **query):
            self.query = query
            return [
                'sub-01_task-rest_echo-1_bold.nii.gz',
                'sub-01_task-rest_echo-2_bold.nii.gz',
            ]

    layout = _Layout()
    found = collect_bold_files(
        '01',
        bids_dir=tmp_path,
        processing_space=('func', {}),
        layout=layout,
        derivatives={'fmriprep': str(tmp_path)},
    )
    assert found == ['sub-01_task-rest_echo-1_bold.nii.gz']
    assert layout.query['subject'] == '01'
    assert layout.query['suffix'] == 'bold'
    assert not {'session', 'echo'} & set(layout.query)

    collect_bold_files(
        '01',
        bids_dir=tmp_path,
        processing_space=('func', {}),
        layout=layout,
        derivatives={'fmriprep': str(tmp_path)},
        session_label=['pre'],
        echo_idx=2,
    )
    assert layout.query['session'] == ['pre']
    assert layout.query['echo'] == 2


def _fieldmap(path, raw_sources=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'')
    if raw_sources is not None:
        sidecar = path.with_name(path.name.removesuffix('.gz').removesuffix('.nii') + '.json')
        sidecar.write_text(json.dumps({'RawSources': raw_sources}))

    return str(path)


def test_estimator_methods(tmp_path):
    from fmripost.workflows.runs import estimator_methods

    fmap = tmp_path / 'sub-01/fmap'
    sources = ['bids:raw:sub-01/fmap/sub-01_dir-AP_epi.nii.gz']
    run_inputs = SimpleNamespace(
        fmap_id='auto00000',
        fieldmap={
            'fieldmap': _fieldmap(
                fmap / 'sub-01_fmapid-auto00000_desc-preproc_fieldmap.nii.gz', sources
            ),
            'coeffs': [
                _fieldmap(
                    fmap / 'sub-01_fmapid-auto00000_desc-coeff_fieldmap.nii.gz',
                    [*sources, 'bids:raw:sub-01/fmap/sub-01_dir-PA_epi.nii.gz'],
                ),
            ],
            'magnitude': _fieldmap(
                fmap / 'sub-01_fmapid-auto00000_desc-magnitude_fieldmap.nii.gz'
            ),
        },
    )
    # The arguments fmripost 0.1 needed are still accepted
    assert estimator_methods(
        run_inputs=run_inputs,
        bold_file='bold.nii.gz',
        configs={},
        layout=None,
    ) == {'auto00000': 'PEPOLAR'}

    run_inputs.fieldmap = {
        'fieldmap': _fieldmap(fmap / 'sub-01_fmapid-auto00001_desc-preproc_fieldmap.nii.gz'),
    }
    assert estimator_methods(run_inputs=run_inputs) == {}


def _gifti(path, n_vertices, n_arrays=2):
    import nibabel as nb
    import numpy as np

    arrays = [
        nb.gifti.GiftiDataArray(np.zeros(n_vertices, dtype='float32')) for _ in range(n_arrays)
    ]
    nb.GiftiImage(darrays=arrays).to_filename(path)
    return str(path)


def test_estimate_datasink_mem_gb():
    # Files that are copied need no more than Python and its imports
    assert estimate_datasink_mem_gb() == 0.2
    # Peaks measured with 243 volumes: 1.04 GB for the volume, 0.36 GB for the surface
    assert estimate_datasink_mem_gb((110, 110, 72, 243)) == pytest.approx(1.04, abs=0.1)
    assert estimate_datasink_mem_gb((170000, 243)) == pytest.approx(0.36, abs=0.05)


def test_output_shape(tmp_path):
    import nibabel as nb
    import numpy as np

    bold = str(tmp_path / 'bold.nii.gz')
    nb.Nifti1Image(np.zeros((4, 5, 6, 7), dtype='float32'), np.eye(4)).to_filename(bold)
    surfs = {
        'L': _gifti(tmp_path / 'hemi-L.func.gii', 10),
        'R': _gifti(tmp_path / 'hemi-R.func.gii', 12),
    }
    run_inputs = SimpleNamespace(surfaces={'midthickness': surfs}, boldrefs={'run': bold})

    volume = SpacePlan(space='T1w', spec={}, action='collect', kind='anat', bold=bold)
    assert output_shape(volume, run_inputs) == (4, 5, 6, 1)
    boldref = SpacePlan(space='func', spec={}, action='generate', kind='func')
    assert output_shape(boldref, run_inputs, 7) == (4, 5, 6, 7)

    # The larger hemisphere, from the series, or the surface it is generated on
    collected = SpacePlan(
        space='fsnative',
        spec={},
        action='collect',
        kind='surface',
        bold=surfs,
    )
    assert output_shape(collected, run_inputs, 7) == (12, 7)
    generated = SpacePlan(space='fsnative', spec={}, action='generate', kind='surface')
    assert output_shape(generated, run_inputs) == (12, 1)
    spheres = {hemi: _gifti(tmp_path / f'{hemi}.surf.gii', 20) for hemi in 'LR'}
    template = SpacePlan(
        space='fsLR',
        spec={'den': '32k'},
        action='generate',
        kind='surface',
        template_files={'sphere': spheres},
    )
    assert output_shape(template, run_inputs) == (20, 1)

    cifti = SpacePlan(space='fsLR', spec={'den': '91k'}, action='generate', kind='cifti')
    assert output_shape(cifti, run_inputs) is None


def test_output_shape_no_data(tmp_path):
    empty = _gifti(tmp_path / 'empty.func.gii', 1, n_arrays=0)
    plan = SpacePlan(
        space='fsnative',
        spec={},
        action='collect',
        kind='surface',
        bold={'L': empty, 'R': empty},
    )
    with pytest.raises(ValueError, match='has no data array'):
        output_shape(plan, None)
