import numpy as np

from iris.evaluate import TemplateSet, evaluate, genuine_pairs, impostor_pairs
from iris.match import euclidean_distance, hamming_distance

RNG = np.random.default_rng(42)


def random_code(shape=(16, 128, 2)):
    return RNG.random(shape) < 0.5


def test_hamming_self_is_zero():
    code = random_code()
    mask = RNG.random(code.shape) < 0.9
    assert hamming_distance(code, mask, code, mask, max_shift=8) == (0.0, 0)


def test_hamming_random_is_half():
    a, b = random_code(), random_code()
    mask = np.ones_like(a)
    hd, _ = hamming_distance(a, mask, b, mask)
    assert abs(hd - 0.5) < 0.02


def test_hamming_shifted_code_matches_with_shift():
    a = random_code()
    mask = np.ones_like(a)
    b = np.roll(a, -5, axis=1)  # head tilt: same iris rotated by 5 columns
    assert hamming_distance(a, mask, b, mask, max_shift=0)[0] > 0.4
    assert hamming_distance(a, mask, b, mask, max_shift=8) == (0.0, 5)


def test_hamming_ignores_masked_bits():
    a = random_code()
    b = a.copy()
    b[:, :64] = ~b[:, :64]
    mask_b = np.ones_like(b)
    mask_b[:, :64] = False
    assert hamming_distance(a, np.ones_like(a), b, mask_b)[0] == 0.0
    assert hamming_distance(a, np.zeros_like(a), b, mask_b)[0] == 1.0


def test_euclidean_distance():
    assert euclidean_distance([0, 0], [3, 4]) == 5.0


def test_pairs():
    ids = ["a", "a", "a", "b", "b", "c"]
    assert len(genuine_pairs(ids)) == 3 + 1
    imp = impostor_pairs(ids, max_pairs=1000, rng=RNG)
    assert len(imp) == 15 - 4
    sampled = impostor_pairs(ids, max_pairs=5, rng=RNG)
    assert len(sampled) == 5 and len({tuple(p) for p in sampled}) == 5
    assert all(ids[i] != ids[j] and i < j for i, j in sampled)


def test_evaluate_separable_and_random():
    ids = [f"id{k}" for k in range(20) for _ in range(4)]
    centers = RNG.normal(size=(20, 8)) * 10
    x = np.repeat(centers, 4, axis=0) + RNG.normal(size=(80, 8)) * 0.1
    ts = TemplateSet(ids, lambda a, b: euclidean_distance(x[a], x[b]), "separable")
    m, _ = evaluate(ts)
    assert m["eer"] == 0.0 and m["rank1"] == 1.0 and m["frr_at_far_0.1%"] == 0.0
    assert m["d_prime"] > 5

    noise = RNG.normal(size=(80, 8))
    ts = TemplateSet(ids, lambda a, b: euclidean_distance(noise[a], noise[b]), "random")
    m, _ = evaluate(ts)
    assert 0.3 < m["eer"] < 0.7 and m["rank1"] < 0.3
