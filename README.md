# Wireless Simulator

A research simulator for a shared-channel multiuser wireless-audio uplink, with distributed receiver sites and centralized multiuser detection.

The first research target is to test how far a code-domain shared-channel architecture can go when many microphone-like sources transmit simultaneously, while exposing the near-far problem, fading, multipath, receiver diversity, synchronization errors, and data-rate constraints.

> **Research warning:** this is a physical-layer abstraction, not a standards-compliant Wi-Fi/WMAS simulator, not a regulatory-compliance tool, and not proof that 100 live microphones can fit in one legal RF channel. Results must be interpreted within the assumptions in [docs/model.md](docs/model.md).

## Features in v0.1

- 1–100+ independent BPSK/QPSK user streams.
- Shared-band DSSS-style spreading with deterministic random bipolar or Walsh-Hadamard signatures.
- One or multiple spatially distributed receiver sites.
- Indoor log-distance path loss, per-link log-normal shadowing, Rayleigh/Rician fading, multipath chip delays, and near-far transmit-power spread.
- Optional idealized uplink power control.
- Joint centralized matched-filter, decorrelator, or linear-MMSE detection.
- BER per user, post-detection SINR, received-power distribution, condition number, and nominal per-user/aggregate bit-rate budget.
- Repeatable near-far, user-loading, receiver-count, and detector-comparison sweeps.
- JSON, CSV and optional PNG output.

## Quick start

Python 3.10+ and NumPy are required. Matplotlib and pytest are optional.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[plots,test]"
pytest

wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot
```

Without installing the console script:

```bash
PYTHONPATH=src python -m wireless_simulator simulate \\
  --config configs/hall_100.json --out results/hall_100 --plot
```

## Useful experiments

Near-far sweep:

```bash
wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 5
```

Distributed-receiver sweep:

```bash
wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 5
```

Compare linear detectors:

```bash
wireless-sim compare-detectors --config configs/hall_100.json --detectors matched_filter,decorrelator,mmse --seeds 5
```

User-loading sweep:

```bash
wireless-sim sweep-users --config configs/hall_100.json --user-counts 8,16,32,64,100 --seeds 5
```

## First scenario

[configs/hall_100.json](configs/hall_100.json) is a 100-user, 4-receiver, 20 MHz, 127-chip, QPSK experiment. It includes a 24 dB transmit-power spread, indoor path loss, shadowing, three-path fading, imperfect receiver phase calibration, and a small channel-estimation error.

The nominal rate budget is calculated separately from BER. With these settings, the code computes symbol rate and estimated net bitrate per user; the configured target is 96 kbit/s. This check is intentionally explicit because a system can separate users in a mathematical model and still fail the audio throughput requirement. The BER reported in v0.1 is uncoded, pre-FEC BER: the FEC code-rate parameter only reduces the estimated payload rate; no FEC encoder or decoder is implemented yet. The default 20 MHz / SF 127 / QPSK rate estimate is not enough for uncompressed 48 kHz mono PCM at 16 or 24 bits per sample, so an audio codec or a substantially different PHY rate budget would be required.

## Output files

- `summary.json`: config, BER/SINR, received power, condition number and rate-budget summary.
- `users.csv`: per-user transmit/received power, nearest AP distance, BER and post-detection SINR.
- `layout.csv`: microphone and receiver coordinates used in the indoor scenario.
- `diagnostics.png`: indoor layout, BER versus received power, and post-detection SINR histogram (when `--plot` is supplied).

## Model boundaries

Read [docs/model.md](docs/model.md) before interpreting results. In particular, v0.1 assumes block-synchronous joint processing at the central detector, with per-user chip phase offsets and a guard-interval-equivalent circular multipath model. It does not yet model pilot acquisition, continuous-time RF, full inter-symbol interference, packet jitter, audio codecs, or regulatory emission masks.

The next milestones are listed in [docs/roadmap.md](docs/roadmap.md).
