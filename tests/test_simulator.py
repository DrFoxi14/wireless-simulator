from wireless_simulator.config import SimulationConfig
from wireless_simulator.simulator import run_simulation


def test_small_simulation_runs_and_returns_valid_metrics():
    config = SimulationConfig(
        users=8,
        receivers=2,
        spreading_factor=16,
        symbols=200,
        bandwidth_hz=2e6,
        multipath_taps=1,
        max_delay_chips=0,
        phase_calibration_error_deg=0,
        channel_estimation_error=0,
        seed=7,
    )
    result = run_simulation(config)
    assert 0.0 <= result.aggregate_ber <= 1.0
    assert result.per_user_ber.shape == (8,)
    assert result.per_user_post_sinr_db.shape == (8,)
    assert result.received_power_dbm.shape == (2, 8)


def test_simulation_is_reproducible():
    config = SimulationConfig(
        users=5,
        receivers=2,
        spreading_factor=16,
        symbols=100,
        bandwidth_hz=1e6,
        multipath_taps=1,
        max_delay_chips=0,
        seed=99,
    )
    first = run_simulation(config)
    second = run_simulation(config)
    assert first.aggregate_ber == second.aggregate_ber


def test_synchronous_walsh_flat_channel_has_no_multiuser_interference():
    config = SimulationConfig(
        users=8,
        receivers=2,
        spreading_factor=8,
        symbols=500,
        bandwidth_hz=20e6,
        tx_power_dbm=10,
        near_far_span_db=0,
        shadowing_std_db=0,
        code_family="walsh",
        asynchronous_users=False,
        detector="matched_filter",
        multipath_taps=1,
        max_delay_chips=0,
        phase_calibration_error_deg=0,
        channel_estimation_error=0,
        seed=10,
    )
    result = run_simulation(config)
    assert result.aggregate_ber == 0.0


def test_rician_channel_model_runs():
    config = SimulationConfig(
        users=6,
        receivers=2,
        spreading_factor=16,
        symbols=120,
        bandwidth_hz=2e6,
        channel_model="rician",
        multipath_taps=3,
        max_delay_chips=3,
        seed=17,
    )
    result = run_simulation(config)
    assert 0.0 <= result.aggregate_ber <= 1.0
    assert result.detector_rank == config.users
