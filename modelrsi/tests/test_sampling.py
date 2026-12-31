"""Sampling must work with the installed library, not only with a stand-in model."""


def test_temperature_takes_effect_and_repeats_with_the_seed(tiny):
    p = ["one two three"] * 6
    a, b, c = (tiny.generate(p, max_tokens=12, temperature=1.0, seed=s) for s in (1, 1, 2))
    assert a == b != c and len(set(a)) > 1 and len(set(tiny.generate(p, max_tokens=12))) == 1
