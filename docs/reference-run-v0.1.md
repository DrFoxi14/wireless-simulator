# Reference experiments — v0.1

These results were produced by the repository's NumPy simulator on 7 December 2026. They are reproducible model outputs, **not measured radio hardware results**.

## Main 100-user run

Scenario: `configs/hall_100.json`, seed `20261207`, 1500 QPSk symbols per user, 100 users, 4 distributed receiver sites, 20 MHz nominal bandwidth/chip rate, spreading factor 127, random bipolar signatures, 24 dB transmit-power offset range, Raygeigh fading, three multipath taps, random user chip offsets, 2-degree residual AP phase-calibration error, and 2% channel-estimation error.

| Metric | Result |
|---|---:|
| Aggregate uncoded BER | 1.787% |
| Median per-user BER | 0.000% |
| Users with zero observed errors | 77 / 100 |
| Worst individual BER | 33.2% |
| Median post-detection SINR | 19.11 dB |
| Weakest link's large-scale received power | -105.86 dBm |
| Thermal noise + receiver NF over 20 MHz | -93.99 dBm |
| Joint observation dimensions | 508 |
| Estimated channel rank | 100 |
| Joint user/dimension load | 0.197 |
| Per-AP user/spreading-factor load | 0.787 |
| Estimated net payload rate per user | 206.6 kbit/s |
| Configured target audio payload | 96 kbit/s/user |

The weak links and high worst-user BER are important. A low aggregate BER or a high median SINR does not mean every microphone is reliable. Some users are power-limited in this scenario.

The nominal rate budget is enough for the configured 96 kbit/s payload under the chosen overhead assumptions, but it does not support raw uncompressed 48 kHz mono PCM at 16 bit (768 kbit/s) or 24 bit (1.152 Mbit/s). No actual codec or FEC is applied.

## Detector comparison

100 users, 4 receiver sites, same base scenario, 3 seeds, 1,500 symbols/user per seed.

| Detector | Mean uncoded BER | Standard deviation across seeds | Mean median post-SINR |
|---|---:|---:|---:|
| Matched filter | 22.822% | 1.876 percentage points | -2.91 dB |
| Decorrelator | 1.173% | 0.460 percentage points | 19.37 dB |
| Linear MMSE | 1.160% | 0.454 percentage points | 19.42 dB |

In this modeled load and power spread, a plain matched filter performs poorly. Linear multiuser detection is important. MMSE and decorrelator are close in this particular three-seed experiment; the MMSE detector is expected to behave better under noise and ill-conditioning, but that is not a universal result.

## Number of distributed receiver sites

100 users, same base scenario, linear MMSE detection, 3 seeds.

| Receiver sites | Mean uncoded BER | Standard deviation across seeds | Mean median post-SINR |
|---:|---:|---:|---:|
| 1 | 7.207% | 0.390 percentage points | 9.02 dB |
| 2 | 3.830% | 1.186 percentage points | 14.13 dB |
| 4 | 1.160% | 0.454 percentage points | 19.42 dB |
| 8 | 0.0428% | 0.0301 percentage points | 24.06 dB |

This supports the hypothesis that additional spatially separated receive observations can improve central multiuser detection in this model. It does **not** show that adding APs creates additional RF spectrum or guarantees a particular real-world gain. The current model gives each AP h separate `SF`-chip observation block and assumes aligned block timing at the central detector.

## Near-far transmit-power spread

100 users, 4 receiver sites, linear MMSE, 3 seeds at each point. `near_far_span_db` is the uniform per-user transmit-power offset range; geometry and shadowing add further received-power variation.

| Transmit-power offset span | Mean uncoded BER | Standard deviation across seeds | Mean median post-SINR |
|---:|---:|---:|---:|
| 0 dB | 0.000% | 0.000 percentage points | 28.32 dB |
| 10 dB | 0.0081% | 0.0068 percentage points | 25.61 dB |
| 20 dB | 0.464% | 0.215 percentage points | 21.33 dB |
| 30 dB | 3.313% | 0.827 percentage points | 16.85 dB |
| 40 dB | 8.950% | 1.295 percentage points | 12.63 dB |

The trend demonstrates the near-far sensitivity of the modeled random-code uplink. It also shows why power control, receiver diversity, and stronger multiuser detection need to be studied together.

## Reproduction

```bash
wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot
wireless-sim compare-detectors --config configs/hall_100.json --seeds 3 --out results/detectors.csv
wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 3 --out results/receivers.csv
wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 3 --out results/near_far.csv
```

The exact pseudorandom sequences are deterministic for the supplied seed. NumPy version changes may affect results if a future version changes random-number algorithms or linear algebra backends.
