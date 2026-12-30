"""Tests for fmripost.utils.planning."""

import warnings

import pytest
from sdcflows.fieldmaps import EstimatorType

from fmripost.utils import planning
from fmripost.utils.collect import RunInputs
from fmripost.utils.planning import (
    RunPlan,
    compute_tzero,
    newest_fmriprep_configs,
    override_from,
    resolve_dummy_scans,
    resolve_jacobian,
    resolve_stc,
    select_fmriprep_configs,
    space_kind,
)

MNI6 = ('MNI152NLin6Asym', {'res': '2'})
MNI09 = ('MNI152NLin2009cAsym', {})
SLICE_TIMING = [0.0, 0.5, 1.0, 1.5]


def plan_run(*args, **kwargs):
    """Call :func:`~fmripost.utils.planning.plan_run` in ICA-AROMA's processing space."""
    kwargs.setdefault('processing_space', MNI6)
    return planning.plan_run(*args, **kwargs)


def _run_inputs(**kwargs):
    """Return the inputs of a run with everything needed to generate any space."""
    values = {
        'bold_file': 'sub-01_task-rest_bold.nii.gz',
        'entities': {'subject': '01', 'task': 'rest'},
        'hmc': 'hmc.txt',
        'coreg_chain': ('run2anat.txt',),
        'boldrefs': {'run': 'coreg_boldref.nii.gz'},
        'bold_mask': 'boldref_mask.nii.gz',
        'anat2std': {
            'MNI152NLin6Asym': 'anat2mni6.h5',
            'MNI152NLin2009cAsym': 'anat2mni09.h5',
            'MNIPediatricAsym+1': 'anat2ped.h5',
        },
        'anat': {'t1w_preproc': 'T1w.nii.gz', 'mask': 'T1w_mask.nii.gz'},
    }
    values.update(kwargs)
    return RunInputs(**values)


def _preproc(*keys):
    return {key: {'bold': f'{key}_bold.nii.gz', 'mask': f'{key}_mask.nii.gz'} for key in keys}


# plan_run


def test_plan_collect_requested_processing_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=False)

    [mni6] = plan.spaces
    assert mni6.action == 'collect'
    assert mni6.kind == 'template'
    assert not mni6.internal
    assert mni6.bold == 'MNI152NLin6Asym:res-2_bold.nii.gz'
    assert mni6.mask == 'MNI152NLin6Asym:res-2_mask.nii.gz'
    assert plan.processing is mni6
    assert plan.outputs == (mni6,)
    assert plan.generated == ()
    assert not plan.needs_raw


def test_plan_adds_internal_processing_space():
    run_inputs = _run_inputs(
        preproc=_preproc('MNI152NLin6Asym:res-2', 'MNI152NLin2009cAsym'),
    )
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=False)

    assert [p.key for p in plan.spaces] == ['MNI152NLin2009cAsym', 'MNI152NLin6Asym:res-2']
    assert plan.processing.internal
    assert [p.key for p in plan.outputs] == ['MNI152NLin2009cAsym']
    assert all(p.action == 'collect' for p in plan.spaces)


def test_plan_deduplicates_requested_spaces():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6, ('MNI152NLin6Asym', {'res': '2'})], has_raw_bold=True)

    assert len(plan.spaces) == 1


def test_plan_resolution_spellings_are_one_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [('MNI152NLin6Asym', {'res': '02'})], has_raw_bold=False)

    [mni6] = plan.spaces
    assert not mni6.internal
    assert mni6.action == 'collect'
    assert mni6.spec == {'res': '02'}
    assert plan.processing is mni6


def test_plan_generate_template():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=True)

    mni09 = plan.outputs[0]
    assert mni09.action == 'generate'
    assert mni09.kind == 'template'
    assert mni09.anat2std == 'anat2mni09.h5'
    assert mni09.bold is None
    assert plan.processing.action == 'collect'
    assert plan.generated == (mni09,)
    assert plan.needs_raw


ECHOES = {
    'raw_echoes': ('echo-1_bold.nii.gz', 'echo-2_bold.nii.gz'),
    'echoes': ('echo-1_desc-preproc_bold.nii.gz', 'echo-2_desc-preproc_bold.nii.gz'),
    'echo_weights': 'desc-optcom_weights.nii.gz',
}


def test_plan_multi_echo_collects():
    """A multi-echo run's spaces are collected when fMRIPrep wrote them."""
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=True, multi_echo=True)
    assert plan.processing.action == 'collect'


def test_plan_multi_echo_from_echoes():
    """With the raw echoes and fMRIPrep's weights, a space is made from the raw echoes."""
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2', 'func'), **ECHOES)
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=True, multi_echo=True)

    mni09 = plan.outputs[0]
    assert mni09.action == 'generate'
    assert mni09.source == 'echoes'
    assert mni09.boldref_bold is None
    assert plan.needs_raw


def test_plan_multi_echo_from_boldref(caplog):
    """Without the raw echoes, a space is made from the combined series in the boldref."""
    import logging

    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2', 'func'), hmc=None)
    with caplog.at_level(logging.WARNING, logger='nipype.workflow'):
        plan = plan_run(run_inputs, [MNI09], has_raw_bold=False, multi_echo=True)

    mni09 = plan.outputs[0]
    assert mni09.source == 'boldref'
    assert mni09.boldref_bold == 'func_bold.nii.gz'
    assert not plan.needs_raw
    assert 'interpolated twice' in caplog.text

    # Or from fMRIPrep's echoes and weights. The run is multi-echo by its derivatives.
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'), **ECHOES)
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=False)
    assert plan.outputs[0].source == 'boldref'
    assert plan.outputs[0].boldref_bold is None

    # Raw echoes without weights fall back to the BOLD reference too
    run_inputs = _run_inputs(
        preproc=_preproc('MNI152NLin6Asym:res-2', 'func'),
        **{**ECHOES, 'echo_weights': None},
    )
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=True, multi_echo=True)
    assert plan.outputs[0].source == 'boldref'

    # So do raw echoes without the grid of the BOLD reference, where they are combined
    run_inputs = _run_inputs(preproc=_preproc('func'), boldrefs={}, **ECHOES)
    mni09_res2 = ('MNI152NLin2009cAsym', {'res': '2'})
    plan = plan_run(run_inputs, [mni09_res2], has_raw_bold=True, multi_echo=True)
    assert plan.outputs[0].source == 'boldref'
    run_inputs = _run_inputs(boldrefs={}, **{**ECHOES, 'echoes': ()})
    with pytest.raises(ValueError, match='from the raw echoes: coregistration BOLD reference'):
        plan_run(run_inputs, [mni09_res2], has_raw_bold=True, multi_echo=True)


def test_plan_multi_echo_fails():
    """A multi-echo space that neither route can make names what each route misses."""
    run_inputs = _run_inputs(
        preproc=_preproc('MNI152NLin6Asym:res-2'),
        **{**ECHOES, 'echo_weights': None},
    )
    with pytest.raises(ValueError, match='MNI152NLin2009cAsym') as error:
        plan_run(run_inputs, [MNI09], has_raw_bold=True, multi_echo=True)

    message = str(error.value)
    assert "from the raw echoes: fMRIPrep's echo-combination weights" in message
    assert "or from fMRIPrep's BOLD reference: fMRIPrep's combined series" in message

    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2', 'func'), coreg_chain=None)
    with pytest.raises(ValueError, match='from the raw echoes: raw echoes'):
        plan_run(run_inputs, [MNI09], has_raw_bold=True, multi_echo=True)


def test_plan_multi_echo_without_combining():
    """A tool that resamples each echo itself plans a multi-echo run as single-echo."""
    # The raw echoes make the run multi-echo, but there are no weights to combine them
    run_inputs = _run_inputs(
        preproc=_preproc('MNI152NLin6Asym:res-2'),
        **{**ECHOES, 'echo_weights': None},
    )
    for multi_echo in (False, True):
        plan = plan_run(
            run_inputs,
            [MNI09],
            has_raw_bold=True,
            multi_echo=multi_echo,
            combine_echoes=False,
        )
        mni09 = plan.outputs[0]
        assert mni09.action == 'generate'
        assert mni09.source == 'single'
        assert mni09.boldref_bold is None
        assert plan.needs_raw

    # A space fMRIPrep wrote is its combined series, so it is generated, not collected,
    # on multi-echo and single-echo runs alike
    for echoes in (ECHOES, {}):
        run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'), **echoes)
        plan = plan_run(run_inputs, [MNI6], has_raw_bold=True, combine_echoes=False)
        assert plan.processing.action == 'generate'
        assert plan.processing.source == 'single'
        assert plan.processing.bold is None

    # It still needs what a single-echo space does
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'), hmc=None, **ECHOES)
    with pytest.raises(ValueError, match='head-motion transforms') as error:
        plan_run(run_inputs, [MNI09], has_raw_bold=True, combine_echoes=False)

    assert 'echo-combination weights' not in str(error.value)


def test_plan_generate_template_with_cohort():
    space = ('MNIPediatricAsym', {'res': '2', 'cohort': '1'})
    plan = plan_run(_run_inputs(), [space], has_raw_bold=True)

    pediatric = plan.outputs[0]
    assert pediatric.key == 'MNIPediatricAsym:cohort-1:res-2'
    assert pediatric.anat2std == 'anat2ped.h5'


def test_plan_generate_when_mask_missing():
    run_inputs = _run_inputs(preproc={'MNI152NLin6Asym:res-2': {'bold': 'bold.nii.gz'}})
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=True)

    assert plan.processing.action == 'generate'
    assert plan.processing.anat2std == 'anat2mni6.h5'


@pytest.mark.parametrize('space', ['T1w', 'anat'])
def test_plan_generate_anat(space):
    plan = plan_run(_run_inputs(), [(space, {})], has_raw_bold=True)

    anat = plan.outputs[0]
    assert anat.action == 'generate'
    assert anat.kind == 'anat'
    assert anat.anat2std is None


def test_plan_anat_accepts_t2w_reference():
    run_inputs = _run_inputs(anat={'t2w_preproc': 'T2w.nii.gz', 'mask': 'T2w_mask.nii.gz'})
    plan = plan_run(run_inputs, [('anat', {})], has_raw_bold=True)
    assert plan.outputs[0].action == 'generate'

    with pytest.raises(ValueError, match='T1w: missing preprocessed anatomical reference'):
        plan_run(run_inputs, [('T1w', {})], has_raw_bold=True)


@pytest.mark.parametrize('space', ['func', 'run', 'bold', 'boldref'])
def test_plan_generate_func(space):
    # func spaces need neither the coregistration chain nor the anatomical reference
    run_inputs = _run_inputs(
        coreg_chain=None,
        anat={},
        preproc=_preproc('MNI152NLin6Asym:res-2'),
    )
    plan = plan_run(run_inputs, [(space, {})], has_raw_bold=True)

    # Every func-kind space is planned as "func"
    func = next(p for p in plan.spaces if p.space == 'func')
    assert func.action == 'generate'
    assert func.kind == 'func'
    assert not func.internal


def test_plan_func_spaces_are_one_space():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(
        run_inputs,
        [('func', {}), ('boldref', {}), ('run', {}), ('bold', {})],
        has_raw_bold=True,
    )
    assert [p.key for p in plan.spaces] == ['func', 'MNI152NLin6Asym:res-2']


def test_plan_func_processing_space():
    """A pipeline that runs in the BOLD reference plans it as "func", internal by default."""
    plan = plan_run(_run_inputs(), [MNI6], has_raw_bold=True, processing_space=('boldref', {}))
    assert plan.processing.key == 'func'
    assert plan.processing.internal
    assert [p.key for p in plan.outputs] == ['MNI152NLin6Asym:res-2']


def test_plan_required_references():
    """Required references are planned as internal unless requested."""
    plan = plan_run(
        _run_inputs(),
        [('T1w', {})],
        has_raw_bold=True,
        required_references=(MNI09,),
    )
    assert {p.key: p.internal for p in plan.spaces} == {
        'T1w': False,
        'MNI152NLin6Asym:res-2': True,
        'MNI152NLin2009cAsym': True,
    }

    plan = plan_run(_run_inputs(), [MNI09], has_raw_bold=True, required_references=(MNI09,))
    assert {p.key: p.internal for p in plan.spaces} == {
        'MNI152NLin2009cAsym': False,
        'MNI152NLin6Asym:res-2': True,
    }


def test_plan_anat_requires_brain_mask():
    run_inputs = _run_inputs(anat={'t1w_preproc': 'T1w.nii.gz'})
    with pytest.raises(ValueError, match='T1w: missing anatomical brain mask'):
        plan_run(run_inputs, [('T1w', {})], has_raw_bold=True)


@pytest.mark.parametrize(
    ('space', 'needs_boldref'),
    [
        (('T1w', {}), True),
        (MNI09, True),
        (('MNI152NLin2009cAsym', {'res': 'native'}), True),
        (('MNI152NLin2009cAsym', {'res': '2'}), False),
    ],
)
def test_plan_native_resolution_requires_coreg_boldref(space, needs_boldref):
    """The BOLD reference gives the resolution of native-resolution grids."""
    run_inputs = _run_inputs(boldrefs={}, preproc=_preproc('MNI152NLin6Asym:res-2'))
    if needs_boldref:
        with pytest.raises(ValueError, match='missing coregistration BOLD reference'):
            plan_run(run_inputs, [space], has_raw_bold=True)
    else:
        plan = plan_run(run_inputs, [space], has_raw_bold=True)
        assert plan.outputs[0].action == 'generate'


def test_plan_func_requires_coreg_boldref():
    run_inputs = _run_inputs(boldrefs={'hmc': 'hmc_boldref.nii.gz'})
    with pytest.raises(ValueError, match='func: missing coregistration BOLD reference'):
        plan_run(run_inputs, [('func', {})], has_raw_bold=True)


def test_plan_collects_func_space():
    run_inputs = _run_inputs(preproc=_preproc('func', 'MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [('func', {})], has_raw_bold=False)

    assert all(p.action == 'collect' for p in plan.spaces)


def test_plan_force_resample():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2', 'T1w'))
    plan = plan_run(run_inputs, [('T1w', {})], has_raw_bold=True, force_resample=True)

    assert all(p.action == 'generate' for p in plan.spaces)
    assert all(p.bold is None for p in plan.spaces)


def test_plan_force_resample_without_raw_bold():
    run_inputs = _run_inputs(preproc=_preproc('MNI152NLin6Asym:res-2'))
    with pytest.raises(ValueError, match='resampling was forced') as excinfo:
        plan_run(run_inputs, [MNI6], has_raw_bold=False, force_resample=True)

    assert 'MNI152NLin6Asym:res-2: missing raw BOLD series' in str(excinfo.value)


def test_plan_lists_every_unsatisfiable_space():
    run_inputs = _run_inputs(
        hmc=None,
        coreg_chain=None,
        anat2std={},
        anat={},
        preproc=_preproc('func'),
    )
    with pytest.raises(ValueError, match='did not write') as excinfo:
        plan_run(run_inputs, [MNI09, ('T1w', {}), ('func', {})], has_raw_bold=False)

    message = str(excinfo.value)
    # Without a coregistration, there is no space to start a transform chain from
    assert (
        '- MNI152NLin2009cAsym: missing raw BOLD series, head-motion transforms, '
        'coregistration transforms\n'
    ) in message
    assert (
        '- T1w: missing raw BOLD series, head-motion transforms, '
        'coregistration transforms, preprocessed anatomical reference'
    ) in message
    assert '- MNI152NLin6Asym:res-2: missing' in message
    # func was collected, so it is not listed
    assert '- func' not in message


def test_plan_requires_boldref_mask():
    run_inputs = _run_inputs(bold_mask=None)
    with pytest.raises(ValueError, match='missing boldref-space brain mask'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)


def test_plan_requires_fieldmap_coefficients():
    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'fieldmap': 'fmap.nii.gz'},
    )
    with pytest.raises(ValueError, match='missing coefficients of fieldmap auto00000'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)

    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap='run2fmap.txt',
        fieldmap={'coeffs': ['coeff.nii.gz']},
    )
    assert plan_run(run_inputs, [MNI6], has_raw_bold=True).processing.action == 'generate'


def test_plan_requires_dynamic_fieldmap():
    """A dynamic fieldmap needs no coefficients or transform, but must be found."""
    run_inputs = _run_inputs(fmap_id='medic', dynamic_fmap=True)
    with pytest.raises(ValueError, match='missing dynamic fieldmap medic'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)

    run_inputs = _run_inputs(
        fmap_id='medic',
        dynamic_fmap=True,
        fieldmap={'fieldmap': 'fmap.nii.gz'},
    )
    assert plan_run(run_inputs, [MNI6], has_raw_bold=True).processing.action == 'generate'


def test_plan_requires_fieldmap_transform():
    run_inputs = _run_inputs(
        fmap_id='auto00000',
        run2fmap=None,
        fieldmap={'coeffs': ['coeff.nii.gz']},
    )
    with pytest.raises(ValueError, match='missing boldref-to-fieldmap auto00000 transform'):
        plan_run(run_inputs, [MNI6], has_raw_bold=True)


def test_plan_unsupported_space():
    with pytest.raises(ValueError, match='"T2w" is not supported'):
        plan_run(_run_inputs(), [('T2w', {})], has_raw_bold=True)


def _pair(name):
    return {'L': f'hemi-L_{name}', 'R': f'hemi-R_{name}'}


#: Surfaces as fMRIPrep writes them with --cifti-output and MSMSulc
SURFACES = {
    'white': _pair('white.surf.gii'),
    'pial': _pair('pial.surf.gii'),
    'midthickness': _pair('midthickness.surf.gii'),
    'cortex_mask': _pair('desc-cortex_mask.label.gii'),
    'spheres': {
        'fsLR:desc-msmsulc': _pair('space-fsLR_desc-msmsulc_sphere.surf.gii'),
        'fsLR:desc-reg': _pair('space-fsLR_desc-reg_sphere.surf.gii'),
        'fsaverage:desc-reg': _pair('space-fsaverage_desc-reg_sphere.surf.gii'),
    },
    'resampled_surfaces': {
        'fsLR:den-32k': {'midthickness': _pair('space-fsLR_den-32k_midthickness.surf.gii')},
    },
}
FSLR = ('fsLR', {'den': '32k'})


@pytest.fixture
def templateflow(monkeypatch):
    """Replace TemplateFlow's sphere listing and fetching; record what is fetched."""
    offered = {
        ('fsLR', None, '32k'): ((None, None), ('fsaverage', None)),
        ('onavg', None, '41k'): ((None, None), ('fsLR', None)),
        ('dhcpAsym', '42', '41k'): (('fsaverage', 'reg'),),
        ('onavg', None, '164k'): ((None, None),),
    }
    fetched = []

    def fetch(template, cohort, space, desc, density):
        fetched.append((template, cohort, space, desc, density))
        return _pair(f'tpl-{template}_space-{space}_den-{density}_sphere.surf.gii')

    monkeypatch.setattr(
        planning,
        '_template_sphere_spaces',
        lambda template, cohort, density: offered.get((template, cohort, density), ()),
    )
    monkeypatch.setattr(planning, '_fetch_template_sphere', fetch)
    return fetched


def _surface_plan(run_inputs, spaces, **kwargs):
    plan = plan_run(run_inputs, spaces, has_raw_bold=True, **kwargs)
    return plan, {item.key: item for item in plan.spaces}


def test_plan_surfaces_collected(templateflow):
    run_inputs = _run_inputs(
        surfaces=SURFACES,
        preproc={'fsLR:den-32k': {'bold': _pair('space-fsLR_den-32k_bold.func.gii')}},
    )
    plan, by_key = _surface_plan(run_inputs, [FSLR])

    assert by_key['fsLR:den-32k'].action == 'collect'
    assert by_key['fsLR:den-32k'].bold == _pair('space-fsLR_den-32k_bold.func.gii')
    # Nothing is sampled, so no anatomical series is planned
    assert 'anat' not in by_key
    assert templateflow == []


def test_plan_surfaces_generated(templateflow):
    run_inputs = _run_inputs(surfaces=SURFACES, goodvoxels_mask='goodvoxels.nii.gz')
    plan, by_key = _surface_plan(run_inputs, [('fsnative', {}), FSLR])

    # Sampled from an internal series in the anatomical reference
    assert by_key['anat'].internal
    assert by_key['anat'].kind == 'anat'
    assert [space.key for space in plan.outputs] == ['fsnative', 'fsLR:den-32k']
    ordered = [space.key for space in plan.topological()]
    assert ordered.index('anat') < ordered.index('fsnative') < ordered.index('fsLR:den-32k')
    assert sorted(ordered) == sorted(by_key)

    fsnative = by_key['fsnative']
    assert (fsnative.action, fsnative.depends_on) == ('generate', ('anat',))
    assert fsnative.goodvoxels_mask == 'goodvoxels.nii.gz'
    assert fsnative.subject_sphere is None

    # fMRIPrep's own fsLR sphere (MSMSulc's, since it wrote one) and TemplateFlow's
    fslr = by_key['fsLR:den-32k']
    assert fslr.subject_sphere == 'fsLR:desc-msmsulc'
    assert templateflow == [('fsLR', None, None, None, '32k')]
    assert fslr.template_files['sphere'] == _pair('tpl-fsLR_space-None_den-32k_sphere.surf.gii')
    assert fslr.resampled_midthickness == _pair('space-fsLR_den-32k_midthickness.surf.gii')


@pytest.mark.parametrize(
    ('run_msmsulc', 'spheres', 'expected'),
    [
        (False, SURFACES['spheres'], 'fsLR:desc-reg'),
        (True, SURFACES['spheres'], 'fsLR:desc-msmsulc'),
        (None, {'fsLR:desc-reg': _pair('reg')}, 'fsLR:desc-reg'),
    ],
)
def test_plan_surfaces_msmsulc(templateflow, run_msmsulc, spheres, expected):
    run_inputs = _run_inputs(
        surfaces={**SURFACES, 'spheres': spheres},
        fmriprep_settings={'run_msmsulc': run_msmsulc},
    )
    _, by_key = _surface_plan(run_inputs, [FSLR])
    assert by_key['fsLR:den-32k'].subject_sphere == expected


def test_plan_surfaces_msmsulc_missing(templateflow):
    """fMRIPrep's records say it ran MSMSulc, but only its reg sphere is there."""
    run_inputs = _run_inputs(
        surfaces={**SURFACES, 'spheres': {'fsLR:desc-reg': _pair('reg')}},
        fmriprep_settings={'run_msmsulc': True},
    )
    with pytest.raises(ValueError, match='MSMSulc fsLR sphere'):
        _surface_plan(run_inputs, [FSLR])


def test_plan_surfaces_sphere_order(templateflow):
    """The template's own sphere, then fsLR's, then any other space TemplateFlow has."""
    spheres = {**SURFACES['spheres'], 'dhcpAsym:desc-reg': _pair('dhcp')}
    run_inputs = _run_inputs(surfaces={**SURFACES, 'spheres': spheres})
    onavg = ('onavg', {'den': '41k'})
    dhcp = ('dhcpAsym', {'cohort': '42', 'den': '41k'})
    _, by_key = _surface_plan(run_inputs, [onavg, dhcp])

    # fMRIPrep wrote no onavg sphere: fsLR's, with tpl-onavg_space-fsLR
    assert by_key['onavg:den-41k'].subject_sphere == 'fsLR:desc-msmsulc'
    assert by_key['onavg:den-41k'].resampled_midthickness is None
    # fMRIPrep's dhcpAsym sphere has no cohort, so it doesn't match cohort 42; the only
    # TemplateFlow sphere of cohort 42 at 41k is in fsaverage, with desc-reg
    assert by_key['dhcpAsym:cohort-42:den-41k'].subject_sphere == 'fsaverage:desc-reg'
    assert templateflow == [
        ('onavg', None, 'fsLR', None, '41k'),
        ('dhcpAsym', '42', 'fsaverage', 'reg', '41k'),
    ]


def test_plan_surfaces_failures(templateflow):
    # No sphere pair: TemplateFlow has only onavg's own 164k sphere
    run_inputs = _run_inputs(surfaces=SURFACES)
    with pytest.raises(ValueError, match='registration spheres') as excinfo:
        _surface_plan(run_inputs, [('onavg', {'den': '164k'})])

    assert (
        'a pair of registration spheres for onavg den-164k: fMRIPrep wrote spheres '
        'fsLR:desc-msmsulc, fsaverage:desc-reg, and TemplateFlow has spheres of onavg '
        'den-164k in onavg itself'
    ) in str(excinfo.value)

    # No surfaces at all, and no anatomical series to sample from
    run_inputs = _run_inputs(anat={}, preproc={'MNI152NLin6Asym:res-2': _preproc_pair()})
    with pytest.raises(ValueError, match='Cannot generate') as excinfo:
        _surface_plan(run_inputs, [('fsnative', {})])

    message = str(excinfo.value)
    assert '- anat: missing preprocessed anatomical reference' in message
    assert (
        "- fsnative: missing fMRIPrep's white surfaces, fMRIPrep's pial surfaces, "
        "fMRIPrep's midthickness surfaces, the anat series the surfaces are sampled from"
    ) in message


def _preproc_pair():
    return {'bold': 'mni6_bold.nii.gz', 'mask': 'mni6_mask.nii.gz'}


def test_plan_surfaces_from_requested_t1w(templateflow):
    """A requested T1w series is the anatomical series when the reference is T1w."""
    preproc = {'MNI152NLin6Asym:res-2': _preproc_pair(), 'T1w': _preproc_pair()}
    run_inputs = _run_inputs(surfaces=SURFACES, preproc=preproc)
    plan, by_key = _surface_plan(run_inputs, [('T1w', {}), ('fsnative', {})])

    assert 'anat' not in by_key
    assert by_key['fsnative'].depends_on == ('T1w',)
    # Every volume was collected, so the raw series isn't needed
    assert by_key['T1w'].action == 'collect'
    assert not plan.needs_raw


def test_plan_surfaces_collected_anat_series(templateflow):
    """Surfaces sampled from fMRIPrep's anatomical-reference series need no raw BOLD."""
    preproc = {'MNI152NLin6Asym:res-2': _preproc_pair(), 'anat': _preproc_pair()}
    run_inputs = _run_inputs(surfaces=SURFACES, preproc=preproc)
    plan = plan_run(run_inputs, [('fsnative', {})], has_raw_bold=False)
    by_key = {item.key: item for item in plan.spaces}

    assert (by_key['anat'].action, by_key['anat'].internal) == ('collect', True)
    assert by_key['fsnative'].action == 'generate'
    assert not plan.needs_raw


def test_plan_surfaces_goodvoxels(templateflow, caplog):
    run_inputs = _run_inputs(
        surfaces=SURFACES,
        goodvoxels_mask='goodvoxels.nii.gz',
        preproc={'fsLR:den-32k': {'bold': _pair('bold.func.gii')}},
    )
    with caplog.at_level('WARNING', logger='nipype.workflow'):
        _, by_key = _surface_plan(
            run_inputs,
            [FSLR, ('fsnative', {})],
            ignore_goodvoxels=True,
        )

    assert by_key['fsnative'].goodvoxels_mask is None
    assert '--ignore goodvoxels has no effect on the surfaces collected' in caplog.text

    # fMRIPrep's records say good voxels was on, but no mask was found
    caplog.clear()
    run_inputs = _run_inputs(surfaces=SURFACES, fmriprep_settings={'project_goodvoxels': True})
    with caplog.at_level('INFO', logger='nipype.workflow'):
        _surface_plan(run_inputs, [('fsnative', {})])

    assert 'sampled without one' in caplog.text


def test_template_sphere_spaces(monkeypatch):
    """The spaces of TemplateFlow's spheres, and which desc each uses."""
    from templateflow import api

    listing = [
        '/tf/tpl-X/tpl-X_hemi-L_den-1k_desc-std_sphere.surf.gii',
        '/tf/tpl-X/tpl-X_hemi-L_den-1k_sphere.surf.gii',
        '/tf/tpl-X/tpl-X_space-fsaverage_hemi-L_den-1k_desc-reg_sphere.surf.gii',
        '/tf/tpl-X/tpl-X_space-fsLR_hemi-L_den-1k_desc-reg_sphere.surf.gii',
        '/tf/tpl-X/tpl-X_space-fsLR_hemi-L_den-1k_sphere.surf.gii',
    ]
    queries = []

    def ls(**query):
        queries.append(query)
        return listing

    monkeypatch.setattr(api, 'ls', ls)
    planning._template_sphere_spaces.cache_clear()
    try:
        # desc-std is skipped; no desc wins over desc-reg, whichever is listed first
        assert dict(planning._template_sphere_spaces('X', '1', '1k')) == {
            None: None,
            'fsaverage': 'reg',
            'fsLR': None,
        }
        listing.reverse()
        assert dict(planning._template_sphere_spaces('X', None, '1k')) == {
            None: None,
            'fsaverage': 'reg',
            'fsLR': None,
        }
    finally:
        planning._template_sphere_spaces.cache_clear()

    assert queries[0]['cohort'] == '1'
    assert 'cohort' not in queries[1]


def test_fetch_template_sphere(monkeypatch):
    from templateflow import api

    found = {'L': ['/tf/L.surf.gii'], 'R': '/tf/R.surf.gii'}
    queries = []

    def get(**query):
        queries.append(query)
        return found[query['hemi']]

    monkeypatch.setattr(api, 'get', get)
    assert planning._fetch_template_sphere('X', '1', 'fsLR', None, '1k') == {
        'L': '/tf/L.surf.gii',
        'R': '/tf/R.surf.gii',
    }
    assert queries[0] == {
        'template': 'X',
        'space': 'fsLR',
        'density': '1k',
        'desc': None,
        'hemi': 'L',
        'suffix': 'sphere',
        'extension': '.surf.gii',
        'cohort': '1',
    }

    found['R'] = []
    with pytest.raises(FileNotFoundError, match='TemplateFlow has 0 hemi-R spheres of X'):
        planning._fetch_template_sphere('X', None, None, None, '1k')


@pytest.mark.parametrize(
    ('run_msmsulc', 'spheres', 'expected'),
    [
        # Only MSMSulc's fsLR sphere, but fMRIPrep's records say it didn't run
        (False, ['fsLR:desc-msmsulc'], {}),
        # A space with no reg sphere is skipped
        (None, ['fsaverage:desc-other', 'onavg:desc-reg'], {('onavg', None): 'onavg:desc-reg'}),
        # A sphere with a cohort
        (None, ['dhcp:cohort-42:desc-reg'], {('dhcp', '42'): 'dhcp:cohort-42:desc-reg'}),
    ],
)
def test_subject_spheres(run_msmsulc, spheres, expected):
    run_inputs = _run_inputs(
        surfaces={'spheres': {key: _pair(key) for key in spheres}},
        fmriprep_settings={'run_msmsulc': run_msmsulc},
    )
    assert planning._subject_spheres(run_inputs) == expected


CIFTI_FILES = {'dparc': _pair('dparc.label.gii'), 'dseg': 'dseg.nii.gz'}


@pytest.fixture
def cifti_files(monkeypatch):
    """Replace fetching the CIFTI TemplateFlow files; record the densities fetched."""
    fetched = []

    def fetch(density):
        fetched.append(density)
        return CIFTI_FILES

    monkeypatch.setattr(planning, '_fetch_cifti_files', fetch)
    return fetched


def test_plan_cifti_collected(cifti_files):
    run_inputs = _run_inputs(cifti='bold.dtseries.nii', preproc=_preproc('MNI152NLin6Asym:res-2'))
    plan = plan_run(run_inputs, [MNI6], has_raw_bold=False, cifti_density='91k')

    *_, cifti = plan.spaces
    assert (cifti.key, cifti.action, cifti.kind) == ('fsLR:den-91k', 'collect', 'cifti')
    assert cifti.bold == 'bold.dtseries.nii'
    assert cifti.entities == {'space': 'fsLR', 'den': '91k'}
    assert cifti in plan.outputs
    # Nothing it would be made from is planned or fetched
    assert [space.key for space in plan.spaces] == ['MNI152NLin6Asym:res-2', 'fsLR:den-91k']
    assert cifti_files == []


@pytest.mark.parametrize('force_resample', [False, True])
def test_plan_cifti_generated(templateflow, cifti_files, force_resample):
    """Made from an internal fsLR surface and the MNI152NLin6Asym series."""
    cifti = 'bold.dtseries.nii' if force_resample else None
    run_inputs = _run_inputs(surfaces=SURFACES, cifti=cifti)
    plan = plan_run(
        run_inputs,
        [MNI6],
        has_raw_bold=True,
        cifti_density='91k',
        force_resample=force_resample,
    )
    by_key = {space.key: space for space in plan.spaces}

    cifti = by_key['fsLR:den-91k']
    assert (cifti.action, cifti.kind) == ('generate', 'cifti')
    assert cifti.depends_on == ('fsLR:den-32k', 'MNI152NLin6Asym:res-2')
    assert cifti.template_files == CIFTI_FILES
    assert cifti_files == ['91k']
    assert by_key['fsLR:den-32k'].internal
    assert by_key['fsLR:den-32k'].depends_on == ('anat',)
    assert [space.key for space in plan.outputs] == ['MNI152NLin6Asym:res-2', 'fsLR:den-91k']

    ordered = [space.key for space in plan.topological()]
    assert ordered.index('anat') < ordered.index('fsLR:den-32k') < ordered.index('fsLR:den-91k')
    assert ordered[-1] == 'fsLR:den-91k'
    # The volume source is resampled on the atlas's grid
    assert by_key['MNI152NLin6Asym:res-2'].target_image == 'dseg.nii.gz'


def test_plan_cifti_from_collected_sources(cifti_files):
    """fMRIPrep's fsLR surfaces and MNI152NLin6Asym series need no raw BOLD."""
    preproc = {
        **_preproc('MNI152NLin6Asym:res-6'),
        'fsLR:den-59k': {'bold': _pair('space-fsLR_den-59k_bold.func.gii')},
    }
    run_inputs = _run_inputs(preproc=preproc)
    plan = plan_run(
        run_inputs,
        [],
        processing_space=('MNI152NLin6Asym', {'res': '6'}),
        has_raw_bold=False,
        cifti_density='170k',
    )
    by_key = {space.key: space for space in plan.spaces}

    assert by_key['fsLR:den-170k'].depends_on == ('fsLR:den-59k', 'MNI152NLin6Asym:res-6')
    assert by_key['fsLR:den-59k'].action == 'collect'
    # A collected volume source keeps its own grid
    assert by_key['MNI152NLin6Asym:res-6'].target_image is None
    assert 'anat' not in by_key
    assert not plan.needs_raw


def test_plan_cifti_failures(cifti_files, monkeypatch):
    # No surfaces: the fsLR source fails, and so does the CIFTI file
    with pytest.raises(ValueError, match='Cannot generate') as excinfo:
        plan_run(_run_inputs(), [MNI6], has_raw_bold=True, cifti_density='91k')

    message = str(excinfo.value)
    assert "- fsLR:den-32k: missing fMRIPrep's white surfaces" in message
    assert (
        '- fsLR:den-91k: missing the fsLR:den-32k series the CIFTI file is made from'
    ) in message

    def missing(density):
        raise FileNotFoundError('TemplateFlow has 0 HCP atlases of MNI152NLin6Asym res-02')

    monkeypatch.setattr(planning, '_fetch_cifti_files', missing)
    run_inputs = _run_inputs(
        preproc={
            **_preproc('MNI152NLin6Asym:res-2'),
            'fsLR:den-32k': {'bold': _pair('bold.func.gii')},
        },
    )
    with pytest.raises(ValueError, match='fsLR:den-91k: missing TemplateFlow has 0 HCP'):
        plan_run(run_inputs, [MNI6], has_raw_bold=False, cifti_density='91k')

    with pytest.raises(ValueError, match="Unknown grayordinate density '32k'"):
        plan_run(run_inputs, [MNI6], has_raw_bold=False, cifti_density='32k')


@pytest.mark.parametrize(
    ('density', 'resolution', 'surface_density'),
    [('91k', '02', '32k'), ('170k', '06', '59k')],
)
@pytest.mark.parametrize(
    ('label_suffix', 'tried'),
    [('mask', ['mask']), ('dparc', ['mask', 'dparc'])],
    ids=['templateflow26', 'templateflow25'],
)
def test_fetch_cifti_files(
    monkeypatch,
    density,
    resolution,
    surface_density,
    label_suffix,
    tried,
):
    """The files are GenerateCifti's, by their names in either TemplateFlow version."""
    from templateflow import api

    queries = []

    def get(template, **query):
        queries.append((template, query))
        if query['suffix'] == 'dseg':
            return '/tf/dseg.nii.gz'

        if query['suffix'] != label_suffix:
            return []

        return [f'/tf/hemi-{query["hemi"]}_labels.label.gii']

    monkeypatch.setattr(api, 'get', get)
    assert planning._fetch_cifti_files(density) == {
        'dparc': {'L': '/tf/hemi-L_labels.label.gii', 'R': '/tf/hemi-R_labels.label.gii'},
        'dseg': '/tf/dseg.nii.gz',
    }
    assert queries == [
        *(
            (
                'fsLR',
                {
                    'density': surface_density,
                    'hemi': hemi,
                    'desc': 'nomedialwall',
                    'suffix': suffix,
                },
            )
            for hemi in ('L', 'R')
            for suffix in tried
        ),
        ('MNI152NLin6Asym', {'suffix': 'dseg', 'atlas': 'HCP', 'resolution': resolution}),
    ]

    monkeypatch.setattr(api, 'get', lambda template, **query: [])
    with pytest.raises(FileNotFoundError, match='has 0 hemi-L medial-wall labels of fsLR'):
        planning._fetch_cifti_files(density)


def test_topological_errors():
    surface = planning.SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('anat',))
    with pytest.raises(ValueError, match='depends on anat, which is not planned'):
        RunPlan(spaces=(surface,), processing_key='fsnative').topological()

    first = planning.SpacePlan('anat', {}, 'generate', 'anat', depends_on=('fsnative',))
    with pytest.raises(ValueError, match='depend on each other'):
        RunPlan(spaces=(surface, first), processing_key='anat').topological()


def test_space_kind():
    assert space_kind('MNI152NLin2009cAsym') == 'template'
    assert space_kind('T1w') == 'anat'
    assert space_kind('boldref') == 'func'
    assert space_kind('MNIPediatricAsym', {'res': '2', 'cohort': '1'}) == 'template'


@pytest.mark.parametrize(
    ('space', 'spec'),
    [
        ('fsnative', {}),
        ('fsaverage', {'den': '10k'}),
        ('fsaverage', {'den': '164k'}),
        ('fsLR', {'den': '32k'}),
        ('onavg', {'den': '10k'}),
        ('dhcpAsym', {'cohort': '40', 'den': '32k'}),
    ],
)
def test_space_kind_surface(space, spec):
    assert space_kind(space, spec) == 'surface'


@pytest.mark.parametrize(
    ('space', 'spec', 'message'),
    [
        ('fsLR', {}, r'needs a density, e\.g\., "fsLR:den-32k".*32k, 59k, 164k'),
        ('onavg', {'den': '32k'}, 'no sphere of onavg with density "32k"'),
        ('onavg', {'den': '10k', 'res': '2'}, 'not a resolution'),
        ('dhcpAsym', {'cohort': '40', 'den': '41k'}, 'no sphere of dhcpAsym cohort 40'),
        ('dhcpAsym', {'den': '32k'}, 'not fully defined'),
        ('fsnative', {'den': '10k'}, 'takes no modifiers'),
    ],
)
def test_space_kind_bad_surface(space, spec, message):
    with pytest.raises(ValueError, match=message):
        space_kind(space, spec)


@pytest.mark.parametrize(
    ('space', 'spec', 'expected'),
    [
        ('fsnative', {}, {'space': 'fsnative'}),
        ('fsLR', {'den': '32k'}, {'space': 'fsLR', 'den': '32k'}),
        # As fMRIPrep names them: FreeSurfer's names, without a density
        ('fsaverage', {'den': '10k'}, {'space': 'fsaverage5'}),
        ('fsaverage', {'den': '41k'}, {'space': 'fsaverage6'}),
        ('fsaverage', {'den': '164k'}, {'space': 'fsaverage'}),
        # TemplateFlow's 3k is niworkflows' fsaverage4 (2562), which fMRIPrep never
        # writes under this density, so it keeps its density
        ('fsaverage', {'den': '3k'}, {'space': 'fsaverage', 'den': '3k'}),
        (
            'dhcpAsym',
            {'cohort': '40', 'den': '32k'},
            {'space': 'dhcpAsym', 'cohort': '40', 'den': '32k'},
        ),
    ],
)
def test_output_entities_surface(space, spec, expected):
    assert planning.output_entities(space, spec) == expected


def test_run_plan_is_frozen():
    plan = plan_run(_run_inputs(), [MNI6], has_raw_bold=True)
    assert isinstance(plan, RunPlan)
    with pytest.raises(AttributeError):
        plan.spaces = ()


# select_fmriprep_configs


def _pg(*groups):
    return {'execution': {'processing_groups': list(groups)}}


@pytest.mark.parametrize(
    ('groups', 'subject', 'session', 'expected'),
    [
        (['sub-01'], '01', None, True),
        (['sub-01'], '01', 'pre', True),  # sessions not tracked
        (['sub-01_ses-pre'], '01', 'pre', True),
        (['sub-01_ses-pre,post'], '01', 'post', True),
        (['sub-01_ses-pre'], '01', 'post', False),
        (['sub-01_ses-pre'], '01', None, False),
        (['sub-02', 'sub-01_ses-post'], '01', 'post', True),
        (['sub-02'], '01', None, False),
        (['sub-010'], '01', None, False),
        ([], '01', None, False),
    ],
)
def test_select_configs_processing_groups(groups, subject, session, expected):
    selected = select_fmriprep_configs({'a': _pg(*groups)}, subject, session)
    assert bool(selected) is expected


@pytest.mark.parametrize(
    ('execution', 'session', 'expected'),
    [
        ({'participant_label': ['01', '02']}, None, True),
        ({'participant_label': ['sub-01']}, 'pre', True),
        ({'participant_label': ['02']}, None, False),
        ({'participant_label': ['01'], 'session_label': ['pre']}, 'pre', True),
        ({'participant_label': ['01'], 'session_label': ['pre']}, 'post', False),
        ({}, None, False),
    ],
)
def test_select_configs_legacy(execution, session, expected):
    selected = select_fmriprep_configs({'a': {'execution': execution}}, '01', session)
    assert bool(selected) is expected


def test_select_configs_keeps_every_match():
    configs = {
        'sub-01/ses-pre/log/1/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/ses-multi+ab12/log/2/fmriprep.toml': _pg('sub-01_ses-pre,post,long'),
        'sub-01/ses-post/log/3/fmriprep.toml': _pg('sub-01_ses-post'),
    }
    assert sorted(select_fmriprep_configs(configs, '01', 'pre')) == [
        'sub-01/ses-multi+ab12/log/2/fmriprep.toml',
        'sub-01/ses-pre/log/1/fmriprep.toml',
    ]


def test_newest_configs_by_log_folder_and_run_uuid():
    configs = {
        # Windows paths, ordered by the log folder name
        'sub-01\\log\\20250101-000000_a\\fmriprep.toml': {'workflow': {'dummy_scans': 2}},
        'sub-01\\log\\20260101-000000_b\\fmriprep.toml': {'workflow': {'dummy_scans': 3}},
        # execution.run_uuid takes precedence over the folder name
        'copied/fmriprep.toml': {
            'execution': {'run_uuid': '20240101-000000_c'},
            'workflow': {'dummy_scans': 4},
        },
    }
    with pytest.warns(UserWarning, match='20250101-000000_a.*copied'):
        newest = newest_fmriprep_configs(configs)

    assert list(newest) == ['sub-01\\log\\20260101-000000_b\\fmriprep.toml']


def test_newest_configs_keeps_ties_and_unordered():
    tied = {
        'sub-01/log/20260101-000000_a/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/ses-pre/log/20260101-000000_a/fmriprep.toml': _pg('sub-01_ses-pre'),
        'sub-01/log/20250101-000000_b/fmriprep.toml': _pg('sub-01_ses-pre'),
    }
    assert sorted(newest_fmriprep_configs(tied)) == sorted(list(tied)[:2])

    # Without a start time for every configuration, they cannot be ordered
    unordered = {**tied, 'sub-01/log/custom/fmriprep.toml': _pg('sub-01_ses-pre')}
    assert newest_fmriprep_configs(unordered) == unordered


RUN = {'subject': '01', 'session': 'pre', 'task': 'rest', 'acquisition': 'mb', 'run': 2}


@pytest.mark.parametrize(
    ('execution', 'expected'),
    [
        ({}, True),
        ({'task_id': 'rest'}, True),
        ({'task_id': 'nback'}, False),
        ({'bids_filters': {'bold': {'task': 'rest'}}}, True),
        ({'bids_filters': {'bold': {'task': ['nback', 'rest']}}}, True),
        ({'bids_filters': {'bold': {'task': 'nback'}}}, False),
        ({'bids_filters': {'bold': {'run': '02'}}}, True),
        ({'bids_filters': {'bold': {'run': 2}}}, True),
        ({'bids_filters': {'bold': {'run': [1, 3]}}}, False),
        ({'bids_filters': {'bold': {'acquisition': 'sb'}}}, False),
        ({'bids_filters': {'bold': {'session': 'pre'}}}, True),
        ({'bids_filters': {'bold': {'session': 'post'}}}, False),
        # The run has no reconstruction entity, so a filter on one excludes it
        ({'bids_filters': {'bold': {'reconstruction': 'mag'}}}, False),
        # Serialized PyBIDS queries: NONE selects runs without the entity, ANY (written as
        # REQUIRED) runs with it, OPTIONAL every run
        ({'bids_filters': {'bold': {'reconstruction': '<Query.NONE: 1>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': '<Query.NONE: 1>'}}}, False),
        ({'bids_filters': {'bold': {'acquisition': '<Query.REQUIRED: 2>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['<Query.ANY: 2>']}}}, True),
        ({'bids_filters': {'bold': {'reconstruction': '<Query.REQUIRED: 2>'}}}, False),
        ({'bids_filters': {'bold': {'reconstruction': '<Query.OPTIONAL: 3>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['sb', '<Query.NONE: 1>']}}}, False),
        ({'bids_filters': {'bold': {'acquisition': ['mb', '<Query.NONE: 1>']}}}, True),
        ({'bids_filters': {'bold': {'reconstruction': ['mag', '<Query.NONE: 1>']}}}, True),
        ({'bids_filters': {'bold': {'acquisition': 'Query.NONE'}}}, False),
        # Labels that merely contain "Query" are labels
        ({'bids_filters': {'bold': {'acquisition': 'QueryAcq'}}}, False),
        # --task-id replaces the task of the BOLD filters
        ({'task_id': 'rest', 'bids_filters': {'bold': {'task': 'nback'}}}, True),
        ({'task_id': 'nback', 'bids_filters': {'bold': {'task': 'rest'}}}, False),
        # Filters that cannot be evaluated never exclude a run
        ({'bids_filters': {'bold': {'acquisition': '<Query.UNKNOWN: 9>'}}}, True),
        ({'bids_filters': {'bold': {'acquisition': ['sb', {'regex': 'm.*'}]}}}, True),
        ({'bids_filters': {'bold': {'suffix': 'sbref'}}}, True),
        ({'bids_filters': {'bold': {'subject': '02'}}}, True),
        # Filters of other data types do not apply to the BOLD series
        ({'bids_filters': {'fmap': {'acquisition': 'sb'}}}, True),
        ({'bids_filters': {}}, True),
    ],
)
def test_select_configs_run_filters(execution, expected):
    configs = {'a': {'execution': {'processing_groups': ['sub-01_ses-pre'], **execution}}}
    assert bool(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) is expected
    # Without entities, only subject and session are matched
    assert select_fmriprep_configs(configs, '01', 'pre') == configs


@pytest.mark.parametrize(
    ('execution', 'entities', 'expected'),
    [
        ({'bids_filters': {'bold': {'acquisition': 'QueryA'}}}, {'acquisition': 'QueryA'}, True),
        # Only run labels are numbers; other labels are compared as strings
        ({'bids_filters': {'bold': {'task': '01'}}}, {'task': '1'}, False),
        ({'task_id': '01'}, {'task': '1'}, False),
        ({'bids_filters': {'bold': {'acquisition': 2}}}, {'acquisition': '2'}, True),
        ({'bids_filters': {'bold': {'run': '002'}}}, {'run': 2}, True),
    ],
)
def test_select_configs_run_labels(execution, entities, expected):
    configs = {'a': {'execution': {'processing_groups': ['sub-01'], **execution}}}
    entities = {'subject': '01', 'task': 'rest', **entities}
    assert bool(select_fmriprep_configs(configs, '01', None, entities=entities)) is expected


def _filtered_run(start, acquisition, ignore):
    return {
        'execution': {
            'processing_groups': ['sub-01_ses-pre'],
            'run_uuid': f'{start}_x',
            'bids_filters': {'bold': {'acquisition': acquisition}},
        },
        'workflow': {'ignore': ignore},
    }


def test_select_configs_query_filter_does_not_replace_covering_run():
    """A newer run whose ``Query.NONE`` filter excluded the run must not replace an older one.

    fMRIPrep writes ``null`` filters to ``fmriprep.toml`` as ``'<Query.NONE: 1>'``.
    """
    configs = {
        'jan': _filtered_run('20260101-000000', 'mb', ['slicetiming']),
        'feb': _filtered_run('20260201-000000', '<Query.NONE: 1>', []),
    }
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert list(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) == ['jan']
        no_acq = {key: val for key, val in RUN.items() if key != 'acquisition'}
        assert list(select_fmriprep_configs(configs, '01', 'pre', entities=no_acq)) == ['feb']


@pytest.mark.parametrize(
    ('unknown_start', 'expected'),
    [
        # An unevaluable filter cannot make a newer run replace one that covered the run...
        ('20260201-000000', ['jan', 'unknown']),
        # ...and a run that covered the run replaced older runs, whatever their filters
        ('20251201-000000', ['jan']),
    ],
)
def test_select_configs_unevaluable_filter(unknown_start, expected):
    configs = {
        'jan': _filtered_run('20260101-000000', 'mb', ['slicetiming']),
        'unknown': _filtered_run(unknown_start, {'regex': 'm.*'}, []),
    }
    selected = select_fmriprep_configs(configs, '01', 'pre', entities=RUN)
    assert sorted(selected) == expected


def test_select_configs_unevaluable_filters_only():
    configs = {
        'a': _filtered_run('20260101-000000', {'regex': 'm.*'}, []),
        'b': _filtered_run('20260201-000000', {'regex': 'mb'}, []),
    }
    assert sorted(select_fmriprep_configs(configs, '01', 'pre', entities=RUN)) == ['a', 'b']


# resolve_stc


def _toml(**workflow):
    return {'workflow': workflow}


def test_compute_tzero():
    assert compute_tzero(SLICE_TIMING, 0.5) == 0.75
    assert compute_tzero([1.5, 0.0, 1.0, 0.5], 0.0) == 0.0
    assert compute_tzero(SLICE_TIMING, 1.0) == 1.5
    assert compute_tzero([0.0, 0.1234, 0.2468], 0.5) == 0.123


def test_compute_tzero_rounds_like_numpy():
    # 2.6755 rounds to 2.676 with numpy.round, as in fMRIPrep, but to 2.675 with round()
    assert round(2.6755, 3) == 2.675
    assert compute_tzero([0.0, 5.351], 0.5) == 2.676

    # A sidecar written by fMRIPrep for this run agrees with the toml
    decision = resolve_stc(
        {'SliceTiming': [0.0, 5.351]},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 2.676}},
        fmriprep_configs={'a': _toml(slice_time_ref=0.5)},
    )
    assert decision.tzero == 2.676


def test_stc_from_sidecars():
    sidecars = {
        'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
        'b.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
    }
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)
    assert decision.apply
    assert decision.tzero == 0.75
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'sidecars'


def test_stc_from_sidecars_not_applied():
    sidecars = {'a.json': {'SliceTimingCorrected': False}}
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)
    assert not decision.apply
    assert decision.tzero is None
    assert decision.slice_timing is None
    assert decision.source == 'sidecars'


def test_stc_sidecars_disagree():
    sidecars = {
        'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75},
        'b.json': {'SliceTimingCorrected': True, 'StartTime': 0.5},
    }
    with pytest.raises(ValueError, match='sidecars of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)

    sidecars['b.json'] = {'SliceTimingCorrected': False}
    with pytest.raises(ValueError, match='sidecars of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)


def test_stc_sidecars_without_start_time():
    sidecars = {'a.json': {'SliceTimingCorrected': True}}
    with pytest.raises(ValueError, match='without a StartTime'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, preproc_sidecars=sidecars)


def test_stc_sidecars_applied_without_raw_slice_timing():
    sidecars = {'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}}
    with pytest.raises(ValueError, match='sidecars record .* have no SliceTiming'):
        resolve_stc({}, preproc_sidecars=sidecars)


def test_stc_ignores_sidecars_without_record():
    sidecars = {'a.json': {'RepetitionTime': 2.0}}
    configs = {'fmriprep.toml': _toml(slice_time_ref=0.5)}
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars=sidecars,
        fmriprep_configs=configs,
    )
    assert decision.source == 'fmriprep.toml'
    assert decision.apply


@pytest.mark.parametrize(('slice_time_ref', 'tzero'), [(0.5, 0.75), (0.0, 0.0), (1.0, 1.5)])
def test_stc_from_configs(slice_time_ref, tzero):
    configs = {'fmriprep.toml': _toml(slice_time_ref=slice_time_ref, ignore=['fieldmaps'])}
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs)
    assert decision.apply
    assert decision.tzero == tzero
    assert decision.source == 'fmriprep.toml'


def test_stc_from_configs_default_slice_time_ref():
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs={'a': _toml()})
    assert decision.tzero == 0.75


@pytest.mark.parametrize(
    ('metadata', 'workflow'),
    [
        ({'SliceTiming': SLICE_TIMING}, {'ignore': ['slicetiming']}),
        ({'SliceTiming': SLICE_TIMING}, {'ignore': 'slicetiming'}),
        ({'SliceTiming': [0.0]}, {'ignore': ['slicetiming']}),
        ({}, {}),
        ({'SliceTiming': []}, {}),
    ],
)
def test_stc_from_configs_not_applied(metadata, workflow):
    decision = resolve_stc(metadata, fmriprep_configs={'a': _toml(**workflow)})
    assert not decision.apply
    assert decision.tzero is None
    assert decision.source == 'fmriprep.toml'


def test_stc_single_slice_timing():
    with pytest.raises(ValueError, match='single-value SliceTiming'):
        resolve_stc({'SliceTiming': [0.0]}, fmriprep_configs={'a': _toml()})


def test_stc_configs_agree():
    configs = {
        'a': _toml(slice_time_ref=0.5, ignore=['fieldmaps', 'sbref']),
        'b': _toml(slice_time_ref=0.5, ignore=['sbref', 'fieldmaps']),
    }
    assert resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs).apply


@pytest.mark.parametrize(
    ('first', 'second'),
    [
        ({'slice_time_ref': 0.5}, {'slice_time_ref': 0.0}),
        ({}, {'slice_time_ref': 0.0}),
        ({'ignore': ['slicetiming']}, {'ignore': []}),
        ({'ignore': ['slicetiming']}, {}),
    ],
)
def test_stc_configs_disagree(first, second):
    configs = {'a': _toml(**first), 'b': _toml(**second)}
    with pytest.raises(ValueError, match='configurations of this run disagree'):
        resolve_stc({'SliceTiming': SLICE_TIMING}, fmriprep_configs=configs)


def test_stc_sources_agree():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}},
        fmriprep_configs={'a': _toml(slice_time_ref=0.5)},
    )
    assert decision.apply
    assert decision.tzero == 0.75
    assert decision.source == 'sidecars'

    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': False}},
        fmriprep_configs={'a': _toml(ignore=['slicetiming'])},
    )
    assert not decision.apply
    assert decision.source == 'sidecars'


@pytest.mark.parametrize(
    ('sidecar', 'workflow'),
    [
        ({'SliceTimingCorrected': True, 'StartTime': 0.75}, {'ignore': ['slicetiming']}),
        ({'SliceTimingCorrected': False}, {}),
        ({'SliceTimingCorrected': True, 'StartTime': 0.75}, {'slice_time_ref': 0.0}),
    ],
)
def test_stc_sources_disagree(sidecar, workflow):
    with pytest.raises(ValueError, match='sidecars and fmriprep.toml disagree'):
        resolve_stc(
            {'SliceTiming': SLICE_TIMING},
            preproc_sidecars={'a.json': sidecar},
            fmriprep_configs={'a': _toml(**workflow)},
        )


def test_stc_no_source_defaults():
    """Without fMRIPrep's records, its defaults apply: correct to slice_time_ref."""
    decision = resolve_stc({'SliceTiming': SLICE_TIMING}, slice_time_ref=0.0)
    assert decision.apply
    assert decision.tzero == 0.0
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'fmriprep defaults'


def test_stc_no_source_no_slice_timing():
    decision = resolve_stc({})
    assert not decision.apply
    assert decision.source == 'fmriprep defaults'


def test_stc_no_source_single_value():
    with pytest.raises(ValueError, match='single-value'):
        resolve_stc({'SliceTiming': [0.0]})


def test_stc_override_on():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': False}},
        override='on',
        slice_time_ref=0.0,
    )
    assert decision.apply
    assert decision.tzero == 0.0
    assert decision.slice_timing == tuple(SLICE_TIMING)
    assert decision.source == 'force'


@pytest.mark.parametrize(
    ('metadata', 'match'), [({}, 'no SliceTiming'), ({'SliceTiming': [0.0]}, 'single-value')]
)
def test_stc_override_on_without_slice_timing(metadata, match):
    with pytest.raises(ValueError, match=match):
        resolve_stc(metadata, override='on')


def test_stc_override_off():
    decision = resolve_stc(
        {'SliceTiming': SLICE_TIMING},
        preproc_sidecars={'a.json': {'SliceTimingCorrected': True, 'StartTime': 0.75}},
        override='off',
    )
    assert not decision.apply
    assert decision.source == 'ignore'


def test_stc_unknown_override():
    with pytest.raises(ValueError, match='Unknown slice-timing override'):
        resolve_stc({}, override='maybe')


# resolve_dummy_scans


def _fail():
    raise AssertionError('detection should not run')


NSS = ['trans_x', 'non_steady_state_outlier00', 'non_steady_state_outlier01']


@pytest.mark.parametrize('count', [0, 3])
def test_dummy_scans_from_configs(count):
    decision = resolve_dummy_scans(
        fmriprep_configs={'a': _toml(dummy_scans=count), 'b': _toml(dummy_scans=count)},
        confounds_columns=NSS,
        detect=_fail,
    )
    assert decision.count == count
    assert decision.source == 'fmriprep.toml'


def test_dummy_scans_configs_disagree():
    configs = {'a': _toml(dummy_scans=2), 'b': _toml()}
    with pytest.raises(ValueError, match='disagree on workflow.dummy_scans'):
        resolve_dummy_scans(fmriprep_configs=configs, confounds_columns=NSS)


def test_dummy_scans_from_confounds():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        decision = resolve_dummy_scans(
            fmriprep_configs={'a': _toml()},
            confounds_columns=NSS,
            detect=lambda: 2,
        )

    assert decision.count == 2
    assert decision.source == 'confounds'


def test_dummy_scans_from_confounds_without_outliers():
    decision = resolve_dummy_scans(confounds_columns=['trans_x', 'non_steady_state_outlier'])
    assert decision.count == 0
    assert decision.source == 'confounds'


def test_dummy_scans_confounds_disagree_with_detection():
    with pytest.warns(UserWarning, match='mark 2 non-steady-state volumes.*finds 4'):
        decision = resolve_dummy_scans(confounds_columns=NSS, detect=lambda: 4)

    assert decision.count == 2
    assert decision.source == 'confounds'


def test_dummy_scans_detected():
    decision = resolve_dummy_scans(fmriprep_configs={'a': _toml()}, detect=lambda: 5)
    assert decision.count == 5
    assert decision.source == 'detected'


def test_dummy_scans_no_source():
    with pytest.raises(ValueError, match='Cannot determine the number of dummy scans'):
        resolve_dummy_scans(fmriprep_configs={'a': _toml()})


# resolve_jacobian

METHODS = {
    'pepolar': EstimatorType.PEPOLAR,
    'phasediff': 'PHASEDIFF',
    'syn': EstimatorType.ANAT,
    'mapped': 'mapped',
    'pepolar_str': 'pepolar',
}


@pytest.mark.parametrize('override', ['auto', 'on', 'off'])
def test_jacobian_without_fieldmap(override):
    decision = resolve_jacobian(None, override=override)
    assert not decision.apply
    assert decision.source == 'no fieldmap'


@pytest.mark.parametrize(('override', 'expected'), [('on', True), ('off', False)])
def test_jacobian_override(override, expected):
    decision = resolve_jacobian('unknown', override=override)
    assert decision.apply is expected
    assert decision.source == ('force' if expected else 'ignore')


@pytest.mark.parametrize(
    ('fmap_id', 'expected'),
    [
        ('pepolar', True),
        ('pepolar_str', True),
        ('phasediff', False),
        ('syn', False),
        ('mapped', False),
    ],
)
def test_jacobian_by_estimator(fmap_id, expected):
    decision = resolve_jacobian(
        fmap_id,
        estimator_methods=METHODS,
        fmriprep_configs={'a': _toml(force=['bbr'], ignore=['slicetiming'])},
    )
    assert decision.apply is expected
    assert decision.source == 'estimator'


@pytest.mark.parametrize('fmap_id', ['pepolar', 'phasediff', 'syn', 'unknown'])
def test_jacobian_forced(fmap_id):
    # force takes precedence over ignore, as in fMRIPrep
    configs = {'a': _toml(force=['fmap-jacobian'], ignore=['fmap-jacobian'])}
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS, fmriprep_configs=configs)
    assert decision.apply
    assert decision.source == 'fmriprep.toml'


@pytest.mark.parametrize('fmap_id', ['pepolar', 'unknown'])
def test_jacobian_ignored(fmap_id):
    configs = {'a': _toml(ignore=['fmap-jacobian'])}
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS, fmriprep_configs=configs)
    assert not decision.apply
    assert decision.source == 'fmriprep.toml'


@pytest.mark.parametrize(('fmap_id', 'expected'), [('pepolar', True), ('syn', False)])
def test_jacobian_without_configs(fmap_id, expected):
    """Without fMRIPrep's configuration, its defaults apply: only for PEPOLAR."""
    decision = resolve_jacobian(fmap_id, estimator_methods=METHODS)
    assert decision.apply is expected
    assert decision.source == 'fmriprep defaults'


@pytest.mark.parametrize('methods', [METHODS, {}, None])
def test_jacobian_estimator_mismatch(methods):
    with pytest.raises(ValueError, match='estimation method of fieldmap unknown is unknown'):
        resolve_jacobian('unknown', estimator_methods=methods, fmriprep_configs={'a': _toml()})


@pytest.mark.parametrize('key', ['force', 'ignore'])
def test_jacobian_configs_disagree(key):
    configs = {'a': _toml(**{key: ['fmap-jacobian']}), 'b': _toml()}
    with pytest.raises(ValueError, match=f'disagree on workflow.{key}'):
        resolve_jacobian('pepolar', estimator_methods=METHODS, fmriprep_configs=configs)


@pytest.mark.parametrize(
    ('raw_sources', 'expected'),
    [
        (['sub-01/fmap/sub-01_dir-AP_epi.nii.gz', 'sub-01/fmap/sub-01_dir-PA_epi.nii'], 'PEPOLAR'),
        # PEPOLAR from BOLD series and their single-band references
        (
            [
                'bids:raw:sub-01/func/sub-01_task-rest_dir-AP_sbref.nii.gz',
                'bids:raw:sub-01/func/sub-01_task-rest_dir-PA_bold.nii.gz',
            ],
            'PEPOLAR',
        ),
        (
            ['sub-01/dwi/sub-01_dir-AP_dwi.nii.gz', 'sub-01/dwi/sub-01_dir-PA_dwi.nii.gz'],
            'PEPOLAR',
        ),
        # SyN: sdcflows leaves the anatomical source out of RawSources
        (['bids::sub-01/func/sub-01_task-rest_bold.nii.gz'], 'ANAT'),
        (['sub-01/fmap/sub-01_fieldmap.nii.gz', 'sub-01/fmap/sub-01_magnitude.nii.gz'], 'MAPPED'),
        (
            [
                'sub-01/fmap/sub-01_phase1.nii.gz',
                'sub-01/fmap/sub-01_phase2.nii.gz',
                'sub-01/fmap/sub-01_magnitude1.nii.gz',
                'sub-01/fmap/sub-01_magnitude2.nii.gz',
            ],
            'PHASEDIFF',
        ),
        (
            [
                'sub-01/func/sub-01_task-rest_echo-1_part-mag_bold.nii.gz',
                'sub-01/func/sub-01_task-rest_echo-1_part-phase_bold.nii.gz',
                'sub-01/func/sub-01_task-rest_echo-2_part-mag_bold.nii.gz',
                'sub-01/func/sub-01_task-rest_echo-2_part-phase_bold.nii.gz',
            ],
            'MEDIC',
        ),
        # Magnitude-only multi-echo sources are not MEDIC
        (
            [
                'sub-01/fmap/sub-01_dir-AP_part-mag_epi.nii.gz',
                'sub-01/fmap/sub-01_dir-PA_part-mag_epi.nii.gz',
            ],
            'PEPOLAR',
        ),
    ],
)
def test_fieldmap_method(raw_sources, expected):
    assert planning.fieldmap_method(raw_sources) == expected


def test_fieldmap_method_matches_sdcflows():
    """The inferred methods are sdcflows' EstimatorType names."""
    methods = {
        planning.fieldmap_method(sources)
        for sources in (
            ['a_dir-AP_epi.nii.gz', 'a_dir-PA_epi.nii.gz'],
            ['a_bold.nii.gz'],
            ['a_fieldmap.nii.gz'],
            ['a_phasediff.nii.gz'],
            ['a_echo-1_part-mag_bold.nii.gz', 'a_echo-1_part-phase_bold.nii.gz'],
        )
    }
    assert methods <= set(EstimatorType.__members__)


@pytest.mark.parametrize(
    ('raw_sources', 'match'),
    [
        ([], 'lists no RawSources'),
        (['sub-01/fmap/sub-01_epi.json'], 'Cannot read the suffix'),
        (['a_fieldmap.nii.gz', 'a_phasediff.nii.gz'], 'Incompatible fieldmap sources'),
        (['a_magnitude1.nii.gz'], 'No estimation method fits'),
    ],
)
def test_fieldmap_method_errors(raw_sources, match):
    with pytest.raises(ValueError, match=match):
        planning.fieldmap_method(raw_sources)


def test_jacobian_unknown_override():
    with pytest.raises(ValueError, match='Unknown Jacobian override'):
        resolve_jacobian('pepolar', override='maybe')


def test_jacobian_estimator_methods_are_lazy():
    configs = {'a': _toml(force=['fmap-jacobian'])}
    decision = resolve_jacobian('pepolar', estimator_methods=_fail, fmriprep_configs=configs)
    assert decision.apply

    calls = []

    def _methods():
        calls.append(True)
        return METHODS

    decision = resolve_jacobian(
        'pepolar', estimator_methods=_methods, fmriprep_configs={'a': _toml()}
    )
    assert decision.apply
    assert decision.source == 'estimator'
    assert calls == [True]

    for override in ('on', 'off'):
        resolve_jacobian('pepolar', estimator_methods=_fail, override=override)


@pytest.mark.parametrize(
    ('force', 'ignore', 'expected'),
    [
        (None, None, 'auto'),
        ([], [], 'auto'),
        (['resample'], ['fmap-jacobian'], 'auto'),
        (['resample', 'slicetiming'], None, 'on'),
        (None, ['slicetiming'], 'off'),
    ],
)
def test_override_from(force, ignore, expected):
    assert override_from('slicetiming', force=force, ignore=ignore) == expected


def test_override_from_conflict():
    with pytest.raises(ValueError, match='Cannot both force and ignore'):
        override_from('fmap-jacobian', force=['fmap-jacobian'], ignore=['fmap-jacobian'])


def _references(*specs):
    from niworkflows.utils.spaces import Reference, SpatialReferences

    return SpatialReferences([ref for spec in specs for ref in Reference.from_string(spec)])


def test_get_output_spaces():
    from fmripost.utils.planning import get_output_spaces

    spaces = _references('MNI152NLin2009cAsym:res-2', 'T1w', 'func')
    spaces.checkpoint()
    # References added after the checkpoint (e.g., for internal use) are not outputs
    spaces += _references('MNI152NLin6Asym:res-1').references
    assert get_output_spaces(spaces) == [
        ('MNI152NLin2009cAsym', {'res': '2'}),
        ('T1w', {}),
        ('func', {}),
    ]

    # Before the checkpoint, every reference is an output
    assert get_output_spaces(_references('MNI152NLin6Asym:res-2')) == [
        ('MNI152NLin6Asym', {'res': '2'}),
    ]

    # An empty --output-spaces requests no outputs
    empty = _references()
    empty.checkpoint()
    assert get_output_spaces(empty) == []

    with pytest.raises(ValueError, match='not supported yet: fsaverage'):
        get_output_spaces(_references('MNI152NLin6Asym:res-2', 'fsaverage:den-10k'))


def _parsed(*values):
    """Parse ``--output-spaces`` as the tools do, with niworkflows' action."""
    from argparse import ArgumentParser

    from niworkflows.utils.spaces import OutputReferencesAction

    parser = ArgumentParser()
    parser.add_argument('--output-spaces', nargs='*', action=OutputReferencesAction)
    return parser.parse_args(['--output-spaces', *values]).output_spaces


def test_get_output_spaces_surfaces():
    from fmripost.utils.planning import get_output_spaces

    spaces = _parsed('MNI152NLin6Asym:res-2', 'fsnative', 'fsaverage5', 'fsLR:den-32k')
    assert get_output_spaces(spaces, allow_surfaces=True) == [
        ('MNI152NLin6Asym', {'res': '2'}),
        ('fsnative', {}),
        ('fsaverage', {'den': '10k'}),
        ('fsLR', {'den': '32k'}),
    ]

    # fsaverage5 and fsaverage:den-10k write the same files
    assert get_output_spaces(_parsed('fsaverage5', 'fsaverage:den-10k'), allow_surfaces=True) == [
        ('fsaverage', {'den': '10k'}),
    ]


def test_get_output_spaces_duplicates(caplog):
    from fmripost.utils.planning import get_output_spaces

    assert get_output_spaces(_parsed('T1w', 'anat')) == [('T1w', {})]
    assert 'anat writes the same files as T1w' in caplog.text


def test_get_output_spaces_drops_added_resolution():
    """niworkflows adds res-native to surface templates not named fs*; it is dropped."""
    from fmripost.utils.planning import get_output_spaces

    added = _parsed('onavg:den-10k')
    assert added.references[0].spec == {'den': '10k', 'res': 'native'}
    expected = [('onavg', {'den': '10k'})]
    assert get_output_spaces(added, allow_surfaces=True) == expected
    assert get_output_spaces(_parsed('onavg:den-10k:res-native'), allow_surfaces=True) == expected

    with pytest.raises(ValueError, match='not a resolution'):
        get_output_spaces(_parsed('onavg:den-10k:res-2'), allow_surfaces=True)


def test_get_output_spaces_checks_surfaces_when_not_allowed():
    """A bad surface space gets its own error, not only "not supported yet"."""
    from fmripost.utils.planning import get_output_spaces

    with pytest.raises(ValueError, match='needs a density'):
        get_output_spaces(_parsed('fsLR'))


# Transform chains (find_anat_chain). Planning only reads the transforms' names.


def _xfm(frm, to, extension='.h5'):
    return f'/d/sub-01_from-{frm}_to-{to}_mode-image_xfm{extension}'


def _coreg(to):
    return (f'/d/sub-01_task-rest_from-boldref_to-{to}_mode-image_desc-coreg_xfm.txt',)


def _chain_inputs(coreg_to='T1w', anat_xfms=(), anat=None, **kwargs):
    """Return generation-ready inputs with BIDS-named transforms."""
    return _run_inputs(
        coreg_chain=_coreg(coreg_to),
        anat_xfms=tuple(anat_xfms),
        anat2std={},
        anat=anat or {'t1w_preproc': 'T1w.nii.gz', 'mask': 'T1w_mask.nii.gz'},
        **kwargs,
    )


@pytest.mark.parametrize(
    ('coreg_to', 'xfm_from', 'anat'),
    [
        # Coregistration to "anat", transforms from the reference's modality
        ('anat', 'T1w', None),
        # and the reverse
        ('T1w', 'anat', None),
        # T2w-only data: "anat" is the T2w reference
        ('anat', 'T2w', {'t2w_preproc': 'T2w.nii.gz', 'mask': 'T2w_mask.nii.gz'}),
    ],
)
def test_find_anat_chain_aliases(coreg_to, xfm_from, anat):
    run_inputs = _chain_inputs(coreg_to, [_xfm(xfm_from, 'MNI152NLin6Asym')], anat)
    chain, inverse = planning.find_anat_chain(run_inputs, 'MNI152NLin6Asym')
    # The file itself, not its aliased name
    assert chain == (_xfm(xfm_from, 'MNI152NLin6Asym'),)
    assert inverse == (False,)


def test_find_anat_chain_anat_is_not_t2w():
    """With a T1w reference, T2w is another space: anat is not an alias of it."""
    run_inputs = _chain_inputs('anat', [_xfm('T2w', 'MNI152NLin6Asym')])
    with pytest.raises(ValueError, match='T1w'):
        planning.find_anat_chain(run_inputs, 'MNI152NLin6Asym')


def test_find_anat_chain_ambiguous_aliases():
    run_inputs = _chain_inputs(
        'T1w',
        [_xfm('anat', 'MNI152NLin6Asym'), _xfm('T1w', 'MNI152NLin6Asym')],
    )
    with pytest.raises(ValueError, match='two transforms link the same spaces'):
        planning.find_anat_chain(run_inputs, 'MNI152NLin6Asym')


def test_plan_template_chain_inverted_cohort():
    """A linear template-to-anatomical transform is inverted, and cohorts use '+'."""
    xfm = _xfm('MNIPediatricAsym+1', 'T1w', '.txt')
    # The processing space is always planned
    run_inputs = _chain_inputs('T1w', [xfm, _xfm('T1w', 'MNI152NLin6Asym')])
    pediatric = ('MNIPediatricAsym', {'cohort': '1', 'res': '2'})
    plan = plan_run(run_inputs, [pediatric], has_raw_bold=True)

    space = next(item for item in plan.spaces if item.space == 'MNIPediatricAsym')
    assert space.anat2target == (xfm,)
    assert space.anat2target_inverse == (True,)
    # Not a single forward file, so not anat2std
    assert space.anat2std is None
    assert space.anat_chain == ((xfm,), (True,))


def test_plan_template_chain_two_steps():
    xfms = [_xfm('T1w', 'MNI152NLin6Asym'), _xfm('MNI152NLin6Asym', 'MNI152NLin2009cAsym')]
    run_inputs = _chain_inputs('T1w', xfms)
    plan = plan_run(run_inputs, [MNI09], has_raw_bold=True)

    by_key = {item.key: item for item in plan.spaces}
    assert by_key['MNI152NLin2009cAsym'].anat2target == tuple(xfms)
    assert by_key['MNI152NLin2009cAsym'].anat2std is None
    # The processing space's chain is the direct file, which tools still read as anat2std
    assert by_key['MNI152NLin6Asym:res-2'].anat2target == (xfms[0],)
    assert by_key['MNI152NLin6Asym:res-2'].anat2std == xfms[0]


def test_plan_anat_chain():
    """The anat kind targets the anatomical reference, from where coregistration ends."""
    # Usually the coregistration ends in the reference, so the chain is empty
    run_inputs = _chain_inputs('anat', [_xfm('T1w', 'MNI152NLin6Asym')])
    plan = plan_run(run_inputs, [('anat', {})], has_raw_bold=True)
    anat = next(item for item in plan.spaces if item.space == 'anat')
    assert anat.anat2target == ()

    # A coregistration to T2w, with a T1w reference, needs fMRIPrep's T2w-to-T1w transform
    t2w2t1w = _xfm('T2w', 'T1w', '.txt')
    xfms = [_xfm('T1w', 'MNI152NLin6Asym'), t2w2t1w]
    plan = plan_run(_chain_inputs('T2w', xfms), [('anat', {})], has_raw_bold=True)
    by_key = {item.key: item for item in plan.spaces}
    assert by_key['anat'].anat2target == (t2w2t1w,)
    assert by_key['MNI152NLin6Asym:res-2'].anat2target == (t2w2t1w, xfms[0])

    with pytest.raises(ValueError, match='transform chain from T2w to T1w'):
        plan_run(
            _chain_inputs('T2w', [_xfm('T1w', 'MNI152NLin6Asym')]),
            [('anat', {})],
            has_raw_bold=True,
        )


def test_plan_chain_failures():
    # No transform links the anatomical reference to anything with a template
    run_inputs = _chain_inputs('T1w', [_xfm('fsnative', 'T1w', '.txt')])
    with pytest.raises(ValueError, match='transform chain from T1w to MNI152NLin6Asym'):
        plan_run(run_inputs, [], has_raw_bold=True)

    # The coregistration's last transform has no "to" entity
    run_inputs = _run_inputs(coreg_chain=('c.txt',), anat_xfms=(_xfm('T1w', 'MNI152NLin6Asym'),))
    with pytest.raises(ValueError, match="coregistration chain's target space is unknown"):
        plan_run(run_inputs, [], has_raw_bold=True)


def test_find_anat_chain_from_source():
    """A chain can start in a template, e.g. for a map made there."""
    xfms = [_xfm('T1w', 'MNI152NLin6Asym'), _xfm('MNI152NLin6Asym', 'T1w')]
    run_inputs = _chain_inputs('T1w', xfms)
    chain, inverse = planning.find_anat_chain(run_inputs, 'T1w', source='MNI152NLin6Asym')
    assert chain == (_xfm('MNI152NLin6Asym', 'T1w'),)
    assert inverse == (False,)

    # The same space, also by alias
    assert planning.find_anat_chain(run_inputs, 'T1w', source='anat') == ((), ())

    # Without fMRIPrep's transforms, a source naming the anatomical reference uses
    # anat2std, which starts there
    hand_built = _run_inputs(anat2std={'MNI152NLin6Asym': 'anat2mni6.h5'})
    for source in ('T1w', 'anat'):
        assert planning.find_anat_chain(hand_built, 'MNI152NLin6Asym', source=source) == (
            ('anat2mni6.h5',),
            (False,),
        )

    t2w_only = _run_inputs(
        anat2std={'MNI152NLin6Asym': 'anat2mni6.h5'},
        anat={'t2w_preproc': 'T2w.nii.gz', 'mask': 'T2w_mask.nii.gz'},
    )
    assert planning.find_anat_chain(t2w_only, 'MNI152NLin6Asym', source='T2w') == (
        ('anat2mni6.h5',),
        (False,),
    )


@pytest.mark.parametrize(
    ('anat', 'source'),
    [
        ({'t1w_preproc': 'T1w.nii.gz', 'mask': 'T1w_mask.nii.gz'}, 'T2w'),
        ({'t2w_preproc': 'T2w.nii.gz', 'mask': 'T2w_mask.nii.gz'}, 'T1w'),
    ],
)
def test_find_anat_chain_other_modality(anat, source):
    """A map in the other modality doesn't use anat2std, which starts in the reference."""
    hand_built = _run_inputs(
        coreg_chain=_coreg('T1w'),
        anat2std={'MNI152NLin6Asym': 'anat2mni6.h5'},
        anat=anat,
    )
    with pytest.raises(ValueError, match=source):
        planning.find_anat_chain(hand_built, 'MNI152NLin6Asym', source=source)


def test_plan_from_boldref(templateflow, cifti_files):
    """Every space is generated from the caller's series, and nothing is collected."""
    run_inputs = _run_inputs(
        surfaces=SURFACES,
        preproc=_preproc('MNI152NLin6Asym:res-2', 'func'),
        cifti='bold.dtseries.nii',
        hmc=None,
        bold_mask=None,
        fmap_id='fmap0',
    )
    plan = plan_run(
        run_inputs,
        [MNI6, ('func', {}), ('fsLR', {'den': '32k'})],
        processing_space=('func', {}),
        has_raw_bold=False,
        multi_echo=True,
        cifti_density='91k',
        from_boldref=True,
    )
    by_key = {space.key: space for space in plan.spaces}
    assert {space.action for space in plan.spaces} == {'generate'}
    for key in ('MNI152NLin6Asym:res-2', 'func', 'anat'):
        assert by_key[key].source == 'input'

    assert by_key['MNI152NLin6Asym:res-2'].anat2target == ('anat2mni6.h5',)
    assert by_key['MNI152NLin6Asym:res-2'].target_image == 'dseg.nii.gz'
    assert by_key['fsLR:den-32k'].depends_on == ('anat',)
    assert by_key['fsLR:den-91k'].depends_on == ('fsLR:den-32k', 'MNI152NLin6Asym:res-2')
    assert not plan.needs_raw


def test_plan_from_boldref_failures():
    run_inputs = _run_inputs(coreg_chain=None, boldrefs={})
    with pytest.raises(ValueError, match='made from a series in the BOLD reference') as error:
        plan_run(run_inputs, [MNI6], has_raw_bold=False, from_boldref=True)

    message = str(error.value)
    assert 'coregistration transforms' in message
    assert 'raw BOLD series' not in message
    assert 'brain mask' not in message
