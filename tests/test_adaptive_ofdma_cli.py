import pytest
import json

from wireless_simulator.adaptive_ofdma_cli import main


def test_adaptive_ofdma_cli_writes_channel_users_and_grid_files(tmp_path):
    config_path = tmp_path / "adaptive.json"
    output_dir = tmp_path / "adaptive-results"
    config_path.write_text(
        json.dumps(
            {
                "microphones": 6,
                "channel_bandwidth_hz": 8_000_000,
                "audio_bitrate_bps": 96_000,
                "packet_interval_ms": 5,
                "subcarrier_spacing_hz": 15_000,
                "cyclic_prefix_us": 4.7,
                "edge_guard_fraction": 0.1,
                "subcarriers_per_resource_block": 12,
                "tdd_switch_guard_us": 20,
                "carrier_frequency_hz": 600_000_000,
                "tx_power_dbm": 10,
                "max_delay_us": 4,
                "multipath_taps": 6,
                "cqi_estimation_error_db_rms": 0,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        ["--config", str(config_path), "--out", str(output_dir)]
    )

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "cqi_aware_adaptive_ofdma_indoor_channel"
    assert summary["channel"]["coherence_bandwidth_approx_hz"] == pytest.approx(247_741.935, rel=1e-6)
    assert (output_dir / "users.csv").exists()
    assert (output_dir / "channel_quality.csv").exists()
    assert (output_dir / "resource_grid.csv").exists()
