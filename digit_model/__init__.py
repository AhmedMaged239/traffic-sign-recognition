"""Digit model: 20 / 30 / other from the tens-digit patch of a speed-limit sign.

Lives apart from the main T1 members because it may be trained on outside digit data
(other GTSRB speed limits, fonts, SVHN). The main ensemble never trains on that data.
"""

from digit_model.features import DIM, digit_block


def register():
    """Expose the digit patch as feature block "D" to the shared extraction code."""
    import features

    features.BLOCKS.setdefault("D", digit_block)
    features.DIMS.setdefault("D", DIM)
