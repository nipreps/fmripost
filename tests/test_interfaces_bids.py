"""Tests for fmripost.interfaces.bids."""

import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from fmripost.interfaces.bids import (
    SPACE_PATTERNS,
    DerivativesDataSink,
    sink_entities,
)
from fmripost.utils.planning import SpacePlan

SOURCE = 'sub-01/ses-1/func/sub-01_ses-1_task-rest_dir-AP_run-1_echo-1_part-mag_bold.nii.gz'
RUN = 'sub-01/ses-1/func/sub-01_ses-1_task-rest_dir-AP_run-1'

#: A tool's own patterns: volumes only, with an entity of its own
TOOL_PATTERNS = (
    (
        'sub-{subject}[/ses-{session}]/{datatype<func>|func}/sub-{subject}[_ses-{session}]'
        '_task-{task}[_dir-{direction}][_run-{run}][_space-{space}][_cohort-{cohort}]'
        '[_res-{res}][_flavor-{flavor}][_desc-{desc}]_{suffix<bold|boldmap>}'
        '.{extension<nii|nii.gz|json>|nii.gz}'
    ),
)
TOOL_ENTITIES = ({'name': 'flavor', 'pattern': '[_/\\\\]+flavor-([a-zA-Z0-9]+)'},)


class ToolDataSink(
    DerivativesDataSink,
    entities=TOOL_ENTITIES,
    patterns=TOOL_PATTERNS,
):
    """A tool's datasink."""


def _gifti(path):
    darray = nb.gifti.GiftiDataArray(np.zeros(4, dtype='float32'))
    nb.save(nb.GiftiImage(darrays=[darray]), path)
    return str(path)


def _cifti(path, axis):
    brain_models = nb.cifti2.BrainModelAxis.from_mask(np.ones(4, dtype=bool), 'CORTEX_LEFT')
    header = nb.cifti2.Cifti2Header.from_axes((axis, brain_models))
    nb.save(nb.Cifti2Image(np.zeros((1, 4), dtype='float32'), header), path)
    return str(path)


def _json(path):
    path.write_text(json.dumps({'Density': '91k'}))
    return str(path)


def _sink(tmp_path, in_file, plan, sink=DerivativesDataSink, **inputs):
    datasink = sink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(tmp_path / SOURCE),
        in_file=in_file,
        dismiss_entities=('echo', 'part'),
        **plan.entities,
        **inputs,
    )
    out_file = datasink.run().outputs.out_file
    return str(Path(out_file).relative_to(tmp_path / 'out'))


@pytest.fixture
def files(tmp_path):
    scalar = nb.cifti2.ScalarAxis(['map000'])
    series = nb.cifti2.SeriesAxis(0, 2.0, 1)
    return {
        'func.gii': _gifti(tmp_path / 'bold.func.gii'),
        'shape.gii': _gifti(tmp_path / 'map_hemi-L.shape.gii'),
        'dtseries.nii': _cifti(tmp_path / 'bold.dtseries.nii', series),
        'dtseries.json': _json(tmp_path / 'bold.dtseries.json'),
        'dscalar.nii': _cifti(tmp_path / 'map.dscalar.nii', scalar),
        'dscalar.json': _json(tmp_path / 'map.dscalar.json'),
    }


SURFACES = [
    (SpacePlan('fsLR', {'den': '32k'}, 'generate', 'surface'), '_space-fsLR_den-32k'),
    (SpacePlan('fsnative', {}, 'generate', 'surface'), '_space-fsnative'),
    (SpacePlan('fsaverage', {'den': '10k'}, 'generate', 'surface'), '_space-fsaverage5'),
    (SpacePlan('onavg', {'den': '41k'}, 'generate', 'surface'), '_space-onavg_den-41k'),
]


@pytest.mark.parametrize(('plan', 'space'), SURFACES)
@pytest.mark.parametrize('sink', [DerivativesDataSink, ToolDataSink])
def test_surface_names(tmp_path, files, plan, space, sink):
    """Series and maps on surfaces are named as fMRIPrep names them."""
    out_file = _sink(
        tmp_path,
        files['func.gii'],
        plan,
        sink=sink,
        hemi='L',
        desc='denoised',
        suffix='bold',
    )
    assert out_file == f'{RUN}_hemi-L{space}_desc-denoised_bold.func.gii'

    out_file = _sink(tmp_path, files['shape.gii'], plan, sink=sink, hemi='R', suffix='delaymap')
    assert out_file == f'{RUN}_hemi-R{space}_delaymap.shape.gii'


@pytest.mark.parametrize('density', ['91k', '170k'])
def test_cifti_names(tmp_path, files, density):
    """CIFTI series and maps, and their metadata, are named by the grayordinate density."""
    plan = SpacePlan('fsLR', {'den': density}, 'generate', 'cifti')
    space = f'_space-fsLR_den-{density}'
    for extension, suffix in (
        ('dtseries.nii', 'bold'),
        ('dtseries.json', 'bold'),
        ('dscalar.nii', 'T2starmap'),
        ('dscalar.json', 'T2starmap'),
    ):
        out_file = _sink(tmp_path, files[extension], plan, sink=ToolDataSink, suffix=suffix)
        assert out_file == f'{RUN}{space}_{suffix}.{extension}'

    # The metadata is copied as it is
    assert json.loads((tmp_path / 'out' / f'{RUN}{space}_T2starmap.dscalar.json').read_text()) == {
        'Density': '91k'
    }


def test_tool_patterns_first(tmp_path):
    """A tool's own patterns name its volumes, with its own entities."""
    in_file = tmp_path / 'map.nii.gz'
    nb.save(nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4)), in_file)
    plan = SpacePlan('MNIPediatricAsym', {'cohort': '1', 'res': '2'}, 'generate', 'template')
    out_file = _sink(tmp_path, str(in_file), plan, sink=ToolDataSink, flavor='a', suffix='boldmap')
    assert out_file == (f'{RUN}_space-MNIPediatricAsym_cohort-1_res-2_flavor-a_boldmap.nii.gz')
    assert ToolDataSink._file_patterns == (*TOOL_PATTERNS, *SPACE_PATTERNS)
    assert {'flavor', 'density', 'cohort', 'den', 'hemi'} <= ToolDataSink._allowed_entities

    # The base sink has no volume patterns
    with pytest.raises(ValueError, match='Could not build path'):
        _sink(tmp_path, str(in_file), plan, suffix='boldmap')


def test_den_connected(tmp_path, files):
    """den set after the sink is made, as a connection does, is taken as density."""
    datasink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(tmp_path / SOURCE),
        in_file=files['dscalar.nii'],
        dismiss_entities=('echo', 'part'),
        space='fsLR',
        suffix='boldmap',
    )
    datasink.inputs.den = '91k'
    out_file = Path(datasink.run().outputs.out_file)
    assert out_file.name == (
        'sub-01_ses-1_task-rest_dir-AP_run-1_space-fsLR_den-91k_boldmap.dscalar.nii'
    )

    datasink.inputs.density = '170k'
    datasink.inputs.den = '91k'
    with pytest.raises(ValueError, match='Two densities'):
        datasink.run()


def test_sink_entities_conflict():
    assert sink_entities({'den': '91k', 'density': '91k'}) == {'density': '91k'}
    with pytest.raises(ValueError, match='Two densities'):
        sink_entities({'den': '91k', 'density': '170k'})

    with pytest.raises(ValueError, match='Two densities'):
        DerivativesDataSink(den='91k', density='170k')


def test_subclass_keywords():
    """A subclass's entities and patterns are each set only when given."""

    class PatternsOnly(DerivativesDataSink, patterns=TOOL_PATTERNS):
        """A datasink with patterns of its own."""

    class EntitiesOnly(DerivativesDataSink, entities=TOOL_ENTITIES):
        """A datasink with entities of its own."""

    assert PatternsOnly._file_patterns == (*TOOL_PATTERNS, *SPACE_PATTERNS)
    assert PatternsOnly._allowed_entities == DerivativesDataSink._allowed_entities
    assert 'flavor' not in PatternsOnly._allowed_entities

    assert EntitiesOnly._file_patterns == SPACE_PATTERNS
    assert EntitiesOnly._allowed_entities == DerivativesDataSink._allowed_entities | {'flavor'}
