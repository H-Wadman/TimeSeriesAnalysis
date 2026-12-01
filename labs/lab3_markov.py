import numpy as np
import random

# MARKOV_MAT = np.array([
#     [7/8, 1/8],
#     [1/8, 7/8]
# ])


def simulate_u2(N):
    res = []
    state = 1
    for _ in range(N):
        res.append(state)
        rand = random.random()
        if rand >= 7/8:
            state = state % 2 + 1

    return res

