import json

from wireless_simulator.tdma_cli import main


def test_tdma_cli_writes_slot_schedule_json(tmp_path):
    config_path = tmp_path / "tdma.json"
    output_path = tmp_path / "frame.json"
    config_path.write_text(
        json.dumps(
            {
                "microphones": 1000,
                "channel_bandwidth_hz": 6_000_000,
                "audio_bitrate_bps": 96_000,
                "packet_interval_ms": 5,
                "packet_overhead_bytes": 16,
                "transport_overhead_fraction": 0.05,
                "modulation_bits_per_symbol": 4,
                "fec_code_rate": 0.75,
                "phy_overhead_fraction": 0.20,
                "uplink_time_fraction": 0.80,
                "capacity_reserve_fraction": 0.20,
                "tdma_guard_us_per_packet": 1,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(["--config", str(config_path), "--out", str(output_path)])

    assert exit_code == 0
    summary = json.loads(output_path.read_text(encoding="utf-8"))
    assert summary["max_microphones_per_carrier"] == 70
    assert summary["scheduled_microphones"] == 70
    assert summary["missed_deadline_microphones"] == 930
    assert len(summary["schedule"]) == 70
