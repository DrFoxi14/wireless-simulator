import json

from wireless_simulator.feedback_loop_cli import main


def test_feedback_loop_cli_writes_frames_and_users(tmp_path):
    config_path = tmp_path / "feedback.json"
    output_dir = tmp_path / "feedback-results"
    config_path.write_text(
        json.dumps(
            {
                "microphones": 50,
                "channel_bandwidth_hz": 6_000_000,
                "audio_bitrate_bps": 96_000,
                "packet_interval_ms": 5,
                "pilot_spacing_subcarriers": 6,
                "max_delay_us": 4,
                "multipath_taps": 6,
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--config",
            str(config_path),
            "--frames",
            "2",
            "--temporal-correlation",
            "0.95",
            "--out",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == (
        "multi_frame_pilot_cqi_feedback_and_service_age_fairness"
    )
    assert summary["frame_count"] == 2
    assert summary["unique_users_served"] == 50
    assert (output_dir / "frames.csv").exists()
    assert (output_dir / "users.csv").exists()
