import json

from wireless_simulator.ofdma_cli import main


def test_ofdma_cli_writes_machine_readable_resource_grid(tmp_path):
    config_path = tmp_path / "ofdma.json"
    output_path = tmp_path / "grid.json"
    config_path.write_text(
        json.dumps(
            {
                "microphones": 1000,
                "channel_bandwidth_hz": 8_000_000,
                "audio_bitrate_bps": 96_000,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["--config", str(config_path), "--out", str(output_path)])

    assert exit_code == 0
    summary = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["model"] == "deterministic_ofdma_time_frequency_grid"
    assert summary["resource_blocks"] == 40
    assert summary["max_microphones_per_carrier"] == 78
    assert summary["missed_deadline_microphones"] == 922
    assert len(summary["resource_grid"]) == 55
