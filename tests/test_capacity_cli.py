import json

from wireless_simulator.capacity_cli import main


def test_capacity_cli_writes_a_machine_readable_summary(tmp_path):
    config_path = tmp_path / "capacity.json"
    output_path = tmp_path / "summary.json"
    config_path.write_text(
        json.dumps(
            {
                "microphones": 120,
                "channel_bandwidth_hz": 6_000_000,
                "audio_bitrate_bps": 64_000,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--microphones",
            "1000",
            "--bandwidth-mhz",
            "8",
            "--audio-kbps",
            "96",
            "--out",
            str(output_path),
        ]
    )

    assert exit_code == 0
    summary = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["config"]["microphones"] == 1000
    assert summary["config"]["channel_bandwidth_hz"] == 8_000_000
    assert summary["config"]["audio_bitrate_bps"] == 96_000
    assert summary["model"] == "analytical_shared_carrier_capacity_budget"
