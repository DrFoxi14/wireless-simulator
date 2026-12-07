import json

from wireless_simulator.sampled_ofdma_cli import main


def test_sampled_ofdma_cli_exports_summary_and_csv_files(tmp_path):
    config_path = tmp_path / "sampled.json"
    output_dir = tmp_path / "sampled-results"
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
                "pilot_spacing_subcarriers": 6,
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

    exit_code = main(["--config", str(config_path), "--out", str(output_dir)])

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == (
        "sampled_complex_baseband_ofdma_with_pilot_channel_estimation"
    )
    assert summary["waveform"]["cyclic_prefix_covers_channel"] is True
    assert (output_dir / "users.csv").exists()
    assert (output_dir / "resource_block_estimates.csv").exists()
    assert (output_dir / "resource_grid.csv").exists()
