"""Sanity tests for the hydrological metrics in src/evaluate/metrics.py."""
import numpy as np
import pytest

from src.evaluate.metrics import kge, mpte, nse, pbias_hf

RNG = np.random.default_rng(0)
OBS = RNG.gamma(2.0, 2.0, size=500) + 0.1  # positive, skewed like streamflow


# --------------------------------------------------------------------- NSE
def test_nse_perfect_is_one():
    assert nse(OBS, OBS) == pytest.approx(1.0)


def test_nse_mean_predictor_is_zero():
    assert nse(OBS, np.full_like(OBS, OBS.mean())) == pytest.approx(0.0, abs=1e-12)


def test_nse_worse_than_mean_is_negative():
    assert nse(OBS, OBS[::-1]) < 0


def test_nse_constant_obs_is_nan():
    assert np.isnan(nse(np.ones(10), np.arange(10.0)))


def test_nse_invariant_to_common_affine_transform():
    # Relevant because v1 normalises per basin before scoring some quantities.
    sim = OBS + RNG.normal(0, 1, OBS.size)
    a, b = 3.7, -2.0
    assert nse(a * OBS + b, a * sim + b) == pytest.approx(nse(OBS, sim))


# --------------------------------------------------------------------- KGE
def test_kge_perfect_is_one():
    assert kge(OBS, OBS) == pytest.approx(1.0)


def test_kge_components_scaled_sim():
    # sim = 2*obs -> r = 1, alpha = sigma_s/sigma_o = 2, beta = mu_s/mu_o = 2
    assert kge(OBS, 2 * OBS) == pytest.approx(1 - np.sqrt(0 + 1 + 1))


def test_kge_components_shifted_sim():
    # sim = obs + c -> r = 1, alpha = 1, beta = (mu+c)/mu
    c = 1.5
    beta = (OBS.mean() + c) / OBS.mean()
    assert kge(OBS, OBS + c) == pytest.approx(1 - abs(beta - 1))


def test_kge_uses_std_ratio_2009_form():
    """Pins the implemented variability term: alpha = sigma_sim / sigma_obs
    (Gupta et al., 2009). The 2012 variant (KGE') uses the CV ratio instead;
    see AUDIT.md (A9) for which form the manuscript should state."""
    sim = 0.5 * OBS + 1.0  # r = 1; alpha = 0.5; CV ratio differs from 0.5
    beta = sim.mean() / OBS.mean()
    expected_2009 = 1 - np.sqrt(0 + (0.5 - 1) ** 2 + (beta - 1) ** 2)
    assert kge(OBS, sim) == pytest.approx(expected_2009)


# ---------------------------------------------------------------- PBIAS-HF
def test_pbias_hf_hand_built():
    obs = np.arange(1.0, 101.0)            # 98th percentile = 98.02 -> {99, 100}
    sim = 0.8 * obs                        # 20 % underestimation everywhere
    assert pbias_hf(obs, sim) == pytest.approx(-20.0)


def test_pbias_hf_sign_convention():
    obs = np.arange(1.0, 101.0)
    assert pbias_hf(obs, 1.1 * obs) > 0    # overestimation -> positive
    assert pbias_hf(obs, 0.9 * obs) < 0    # underestimation -> negative


def test_pbias_hf_only_uses_high_flows():
    obs = np.arange(1.0, 101.0)
    sim = obs.copy()
    sim[:90] = 0.0                         # wreck the low flows only
    assert pbias_hf(obs, sim) == pytest.approx(0.0)


# --------------------------------------------------------------------- MPTE
def _hydrograph(n, peaks, height=10.0, half_width=3):
    q = np.full(n, 1.0)
    for p in peaks:
        for d in range(-half_width, half_width + 1):
            if 0 <= p + d < n:
                q[p + d] = max(q[p + d], 1.0 + height * (1 - abs(d) / (half_width + 1)))
    return q


def test_mpte_zero_for_identical_peaks():
    obs = _hydrograph(200, [30, 90, 150])
    assert mpte(obs, obs) == pytest.approx(0.0)


def test_mpte_hand_built_two_day_lag():
    obs = _hydrograph(200, [30, 90, 150])
    sim = _hydrograph(200, [32, 92, 152])  # every peak 2 days late
    assert mpte(obs, sim) == pytest.approx(2.0)


def test_mpte_nan_when_sim_has_no_peak():
    obs = _hydrograph(200, [30, 90, 150])
    assert np.isnan(mpte(obs, np.ones(200)))
