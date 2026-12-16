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
"""Shared code for the fMRIPost postprocessing tools.

fMRIPost tools (fMRIPost-AROMA, fMRIPost-phase, fMRIPost-rapidtide, fMRIPost-tedana and
the fMRIPost-template they are built from) postprocess fMRIPrep derivatives.
This package holds the code they share: collecting fMRIPrep's derivatives of a run,
planning which output spaces to collect or generate, reading what fMRIPrep recorded,
and generating BOLD series that fMRIPrep did not write.
"""

try:
    from ._version import __version__
except ImportError:  # pragma: no cover
    __version__ = '0+unknown'

__all__ = ['__version__']
