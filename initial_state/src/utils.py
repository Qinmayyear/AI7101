# src/utils.py

import random
import numpy as np


def set_seed(seed: int = 48):
    random.seed(seed)
    np.random.seed(seed)
