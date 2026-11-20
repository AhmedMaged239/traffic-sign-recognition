"""Digit model: 20 / 30 / other from the tens-digit patch of a speed-limit sign.

Lives apart from the main T1 members because it may be trained on outside digit data
(other GTSRB speed limits, fonts, SVHN). The main ensemble never trains on that data.
"""

from functools import partial

from digit_model.features import DIM, N_DIM, digit_block, ncc_block


def register(templates=None):
    """Expose the digit patch as feature block "D" (and, given font templates, the template
    matching block "N") to the shared extraction code."""
    import features

    features.BLOCKS.setdefault("D", digit_block)
    features.DIMS.setdefault("D", DIM)
    if templates is not None:
        features.BLOCKS["N"] = partial(ncc_block, templates=templates)
        features.DIMS["N"] = N_DIM
