# Dense wireless-audio capacity planning

## The question we are actually solving

The target is 100–1,000 active audio transmitters sharing a constrained PMSE allocation. This is not the same as requiring every transmitter to use a distinct RF carrier. A multichannel system can put many independent audio links inside one wide RF carrier, provided a base station coordinates access to the shared time-frequency resources.

The first candidate architecture is **WMAS-style scheduled broadband access**:

- one wideband RF carrier (for example, 6 or 8 MHz where a suitable channel is available);
- one coordinating base station;
- each portable is authenticated and assigned periodic uplink resources;
- TDMA/TDD is the reference scheduling method; OFDMA/FDMA resource mapping is a comparison candidate;
- receiver/antenna heads provide coverage and diversity, while the base station performs demodulation, scheduling, and audio output;
- audio leaves the RF system through a wired digital transport such as an appropriate AES67/Dante-style or proprietary low-latency interface.

This is a **single-carrier shared-band architecture**, not 1,000 independent narrowband transmitters and not 1,000 simultaneous full-band waveforms.

## Why the existing CDMA experiment is not the final answer

The v0.1/v0.2 path models DSSS/CDMA-style code-domain sharing. A code is a user signature, not an unlimited private channel. All signals still add in the receiver. Capacity is constrained by processing gain, code cross-correlation, near-far imbalance, multipath, timing/CFO error, channel estimation, and receiver noise.

More receiver sites can improve coverage and selection diversity. They do **not** create more RF bandwidth or multiply the aggregate bit budget by the number of sites. The current sampled model implements independent per-site receive chains and selects one decoded packet copy using CRC, not coherent MRC, joint multi-site detection, or spatial multiplexing. Spatial reuse requires genuinely separable spatial streams demonstrated by channel measurements, synchronization and interference isolation.

For this reason the planner compares:
1. **WMAS TDMA/TDD** — scheduled bursts over a shared wideband carrier, with per-packet guard-time cost;
2. **OFDMA** — users receive orthogonal subsets of subcarriers and OFDM symbols;
3. **DSSS/CDMA** — overlapping code-domain access, bounded by an equal-power interference approximation;
4. **narrowband FDMA** — one narrow channel per microphone, all contained in the same wider tuning range.

## Capacity model

For each microphone:

`R_{mic} = (R_{audio} + 8H/T_p)(1 + alpha)`

where:
- `R_audio` is the encoded audio bitrate;
- `H` is the packet-header size in bytes;
- `T_p` is the packet interval in seconds;
- `alpha` is additional transport overhead.

The payload rate while the uplink is active is:

`C_{radio} = B · b · r_{FEC} · (1 - eta_{PHY}) · (1 - m)`

The average shared-carrier payload budget before TDMA guard intervals is:

`C = C_{radio} · d_{UL}`

where:
- `B` is the occupied RF channel bandwidth;
- `b` is modulation bits per complex symbol per hertz (the configured MCS abstraction);
- `r_FEC` is the FEC code rate;
- `eta_PHY` is the fraction spent on pilots, framing, cyclic prefix, and other PHY overhead;
- `m` is reserved engineering capacity;
- `d_UL` is the fraction of time reserved for uplink.

OFDMA's initial capacity bound is `floor(C / R_mic)`.

For TDMA/TDD, every microphone's packet also consumes a guard interval `g`. With one packet every `T_p`, the uplink data-time fraction left after the guard intervals is `d_UL - N g/T_p`. The bound is:

`N · R_mic <= C_radio · (d_UL - N g/T_p)`

The corresponding integer limit is `floor(C / (R_mic + C_radio · g/T_p))`. The frame scheduler also rounds each packet to a whole bit and places its airtime and guard interval explicitly inside the configured uplink window. This avoids counting the uplink fraction twice or undercharging guard time. It is still a deterministic resource schedule, not a radio waveform or packet-error simulation.

The CDMA interference bound is deliberately simple and optimistic:

`N <= 1 + (B / R_mic) / 10^(EbN0_target_dB/10)`

It assumes equal received powers and an interference-limited single cell. It is not a replacement for the sampled waveform detector. The FDMA bound is limited by both the configured channel spacing and the total rate budget.

## Reproducible 1,000-microphone reference case

Run the 6 MHz comparison case:

```bash
wireless-capacity --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/summary.json
```

For the European 8 MHz channel-width reference, run:

```bash
wireless-capacity --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/summary.json
wireless-tdma-frame --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/tdma-frame.json
```

The supplied configuration is an **illustrative planning point**, not a claim about a commercial codec or a selected radio MCS:

- 1,000 microphone links;
- one 6 MHz RF carrier;
- 96 kbit/s encoded audio per microphone;
- 16-byte packet header every 5 ms;
- 5% additional transport overhead;
- 16-QAM abstraction (4 bits/symbol), FEC rate 3/4;
- 20% PHY overhead, 80% uplink time, and 20% capacity reserve;
- 1 microsecond TDMA guard per packet;
- 125 kHz narrowband spacing for the FDMA comparison;
- 7 dB target Eb/N0 in the simplified CDMA bound.

Under those assumptions, each microphone requires 127.68 kbit/s at the shared-carrier interface, or 127.68 Mbit/s for 1,000. The modeled net shared-carrier payload budget is 9.216 Mbit/s. That immediately rules out 1,000 such links on one 6 MHz carrier under this MCS/overhead profile. The planner calculates per-access-family limits and the number of nominal carriers required.

Changing the codec bitrate, packet interval/header, modulation, coding, PHY overhead, uplink share, and reserve changes the result. A lower bitrate is not automatically acceptable: audio quality, transient response, latency, and codec artifacts must be measured independently.

### Planner output for the supplied 6 MHz reference

The current deterministic model returns the following integer limits:

| Access family | Links / 6 MHz | 6 MHz carriers / 1,000 | Links / 8 MHz | 8 MHz carriers / 1,000 |
|---|---:|---:|---:|---:|
| WMAS-style TDMA/TDD | 70 | 15 | 93 | 11 |
| OFDMA resource allocation | 72 | 14 | 96 | 11 |
| DSSS/CDMA equal-power bound | 10 | 100 | 13 | 77 |
| Narrowband FDMA at 125 kHz spacing | 48 | 21 | 64 | 16 |

These are **model outputs**, not measured product specifications. The 125 kHz FDMA spacing is a comparison assumption. The CDMA result is an intentionally simplified interference bound. TDMA/TDD includes a 1 µs guard interval per 5 ms audio packet. All results share the same 127.68 kbit/s per-microphone demand and 9.216 Mbit/s net payload budget per 6 MHz carrier.

The first useful design conclusion is that a scheduled broadband carrier is substantially more promising than assigning one small narrowband channel to each microphone or relying on spreading codes alone. It still does not fit 1,000 of these audio links into a single 6 MHz carrier. The nominal carrier count means multiple adjacent or coordinated carriers inside the same broader PMSE tuning allocation, where the band plan and local coordination permit them.


### Executable TDMA frame schedule

The exact packet-slot timing can be inspected with:

```bash
wireless-tdma-frame --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/tdma-frame.json
```

For the reference profile, the scheduler calculates a 639-bit packet, approximately 55.47 microseconds of data airtime at the assumed PHY rate, plus a 1 microsecond guard interval. The 4 ms uplink window therefore fits 70 complete packet slots. For 1,000 microphones, 930 packets miss that single-frame deadline in this one-carrier case. The scheduler does not silently pretend those packets were delivered.

## What a credible path to 1,000 looks like

There are two distinct targets:

**A. Hundreds of links in one carrier.** Develop a WMAS-like scheduler and PHY: periodic low-latency uplink grants, deterministic frame timing, fast power control, robust MCS selection, channel-aware scheduling, short FEC/interleaving, and central receiver diversity. Validate it progressively at 32, 64, 128, and 256 devices.

**B. 1,000 links in one PMSE tuning range.** Treat this as a coordinated multi-carrier and/or spatial-reuse system. Several wideband carriers can operate within the same wider PMSE allocation, with frequency planning, synchronized base stations, and isolation between cells/zones. In one venue, spatial reuse must be demonstrated by measured co-channel interference, not assumed from the number of receiver antennas. Centralize audio over wired fronthaul so RF channel count does not become mixer-I/O complexity.

If the non-negotiable requirement is **1,000 simultaneous, high-quality, low-latency audio streams on one 6–8 MHz RF carrier**, the project must prove the required net spectral efficiency and link margin first. The current planning case says that requirement is not met. It is better to expose that limit than to make a simulator report an impressive but physically unsupported user count.

## External engineering and deployment reality checks

ETSI TR 103 450 describes the same basic architecture that this project should investigate: one WMAS base coordinates all portable devices, and the audio links share one physical wideband RF channel. It identifies TDMA/TDD and FDMA as possible resource-sharing methods, with OFDMA also discussed. In TDMA/TDD, devices take assigned time slots; the report notes that non-overlapping portable transmissions avoid intermodulation between those portable transmitters. The cost is demanding time/phase synchronization between uplink and downlink. The same report explicitly describes a trade-off among audio quality, robustness, working range, and number of simultaneously operated audio channels. See ETSI TR 103 450, clauses 5 and 7.2.5–7.2.6.

This supports our choice to investigate a **centrally scheduled TDMA/TDD wideband carrier first**, rather than trying to let 1,000 unsynchronized transmitters emit continuously under different spreading codes. It does not mean TDMA is automatically best in every venue: guard intervals, synchronization error, uplink/downlink ratio, power limits, and multipath all need to be modeled.

A useful commercial reality check is Shure's published Axient Digital High Density figure of up to 47 active channels per 6 MHz TV band (63 per 8 MHz). This is a product-specific claim, not a directly comparable benchmark for our assumed 96 kbit/s encoded stream or our analytical MCS. Still, it is a useful reminder that real-world systems need spectrum margin, link margin, frequency coordination, and coexistence—not just enough raw bit capacity on paper. The 8 MHz planner's 93-link result is therefore an **optimistic resource-budget ceiling**, not a realistic deployment promise; its PHY still omits measured channel quality, receiver blocking, interference coordination, and detailed packet-error behaviour. The ETSI report separately describes a WMAS Standard Mode baseline of at least three audio channels per MHz (24 in 8 MHz); that is a defined minimum mode, not a maximum channel count. These figures are not directly interchangeable, but together they show why product-grade link and reliability assumptions must be added before treating our arithmetic as a design target.

For Romania, the ANCOM RO-IR MICRO Edition 5/2025 document lists 470–574 MHz and 582–694 MHz for the relevant microphone interface, while its change history states that 574–582 MHz requires licensing. The document also lists other PMSE/microphone ranges. These are tuning/regulatory ranges, not a promise that the whole span is clean, contiguous or available at a particular venue. Existing TV use, local coordination, exact interface conditions, device conformity, and any required authorization still matter. The simulator must therefore accept a venue-specific measured/cleared spectrum plan rather than assuming that all nominal tuning range is available.

**Implication for the target:** tens of channels in one 6–8 MHz carrier are supported by public technical and product references. Hundreds in one carrier require a major step in per-channel audio efficiency and radio architecture, and 1,000 in one carrier is not supported by the evidence gathered here. A more credible research target is 100–1,000 active microphone endpoints managed by one coordinated system across several wideband carriers and/or genuinely isolated spatial zones, while preserving a shared broader PMSE band and a centralized wired audio network.


## Implementation boundary

The planner and sampled waveform do not claim:
- compliance with ETSI EN 300 422 or any national radio interface;
- availability of any specific frequency at a venue;
- field-validated BER, packet-error rate, or audio-quality performance;
- a measured range or fade margin;
- hardware support for the selected MCS;
- that more receiver sites create proportional capacity.

Next implementation stages:
1. waveform-level TDMA frame and burst scheduler with actual sample-level guard intervals;
2. OFDM numerology, subcarrier allocation, pilot and cyclic-prefix modelling;
3. asynchronous device timing, timing advance, CFO and sample-clock tracking;
4. link adaptation and per-user power control under near-far conditions;
5. packet loss, FEC, audio codec and end-to-end latency;
6. multiple coordinated base stations/carriers and spatial reuse;
7. SDR capture/replay and measured venue data.

## Technical references

- CEPT ECC Report 372 (2025), especially its WMAS discussion: https://docdb.cept.org/download/4912
- ETSI TR 103 450 V1.2.1 (2023), WMAS technical characteristics and multiple-access options: https://www.etsi.org/deliver/etsi_tr/103400_103499/103450/01.02.01_60/tr_103450v010201p.pdf
- ETSI EN 300 422-1 V2.2.1 (2021), Audio PMSE equipment up to 3 GHz: https://www.etsi.org/deliver/etsi_en/300400_300499/30042201/02.02.01_60/en_30042201v020201p.pdf
- ANCOM RO-IR MICRO, Edition 5/2025: https://www.ancom.ro/en/uploads/links_files/RO_IR_MICRO_Radio_microphones_en_2025.pdf
- Sennheiser Spectera system overview: https://www.sennheiser.com/en-us/product-families/spectera

The references describe the regulatory/technical context and commercially available WMAS direction. They do not validate this project's model.


## OFDMA time-frequency grid

The separate command `wireless-ofdma-grid` turns the OFDMA capacity idea into an explicit two-dimensional allocation grid. This follows the OFDMA access principle described in ETSI TR 103 450: a portable receives a subset of OFDM subcarriers. ETSI also warns that assigning very few subcarriers can reduce frequency diversity, and that channel-aware allocation or frequency hopping improves robustness but increases system complexity.

The current reference numerology is deliberately configurable, not a standardized WMAS waveform:

- 15 kHz subcarrier spacing;
- 4.7 μs cyclic prefix;
- 12 active subcarriers per resource block;
- 10% edge spectrum guard;
- one 5 ms audio packet frame;
- 80% uplink share with a 20 μs TDD switching guard;
- 20% aggregate pilot/control/PHY overhead and 20% engineering reserve;
- 16-QAM abstraction (4 bits per resource element) and 3/4 FEC rate.

A resource unit is one resource block in one OFDM symbol. The scheduler calculates:
1. complete OFDM symbols that fit in the frame;
2. uplink symbols after the TDD split and switching guard;
3. usable subcarriers and complete 12-subcarrier resource blocks;
4. resource units after PHY overhead and reserve;
5. the number of resource units needed by one microphone packet;
6. a deterministic, round-robin time-frequency grid with per-microphone packet completion and missed-deadline counts.

Run the reference scenarios:

```bash
wireless-ofdma-grid --config configs/ofdma_1000_6mhz.json --out results/ofdma_6mhz/grid.json
wireless-ofdma-grid --config configs/ofdma_1000_8mhz.json --out results/ofdma_8mhz/grid.json
```

With the supplied assumptions, the detailed grid scheduler gives:

| OFDMA resource-grid result | 6 MHz | 8 MHz |
|---|---:|---:|
| Total OFDM symbols per 5 ms frame | 70 | 70 |
| Uplink OFDM symbols after TDD guard | 55 | 55 |
| Active resource blocks | 30 | 40 |
| Raw uplink resource units | 1,650 | 2,200 |
| Usable units after PHY overhead and reserve | 1,056 | 1,408 |
| Units required per microphone packet | 18 | 18 |
| Microphones scheduled per carrier | 58 | 78 |
| Nominal carriers for 1,000 microphones | 18 | 13 |

This table is **not directly interchangeable** with the simple OFDMA rate-budget result earlier in the document. The grid scheduler now includes 15 kHz OFDM numerology, cyclic prefix, edge guards, whole resource-block-symbol allocations and a TDD switching guard. It still assumes a fixed MCS and does not model frequency-selective fading, channel estimation, CQI feedback, frequency hopping, actual pilots, retransmissions, or waveform-level BER/PER.

The resource grid spreads each microphone's resource units across time and frequency for deterministic interleaving. It does not adapt allocations to the best subcarriers. That is an intentional next research gap, not an implied capability.

## What the industry evidence says about the model boundary

ETSI TR 103 450 is a System Reference Document, not a complete air-interface standard for this project. It describes WMAS as a wideband multi-channel audio system where one base manages multiple portables and all audio links share one physical wideband RF channel. It gives examples of 6 MHz in the US and 8 MHz in Europe, with a stated maximum bandwidth of 20 MHz in the described regulatory context. The report notes that TDMA/TDD can avoid simultaneous emissions from the portables, while OFDMA assigns subsets of subcarriers and creates a need for channel-aware allocation or frequency hopping to preserve frequency diversity. ETSI EN 300 422-1 contains relevant equipment requirements, but the report does not define one mandatory OFDM numerology for our scheduler.

For Romania, ANCOM's RO-IR MICRO Edition 5/2025 lists the relevant PMSE radio-interface ranges and notes that 574–582 MHz within the broader 470–694 MHz television range is license-based. The full nominal tuning span must not be treated as clean, contiguous or available at a particular event. The eventual simulator needs a measured venue-specific frequency plan and a selectable regulatory profile.

Commercial reference: Sennheiser states that Spectera operates in 6 MHz or 8 MHz TV-channel widths depending on region, and its technical paper describes up to 64 combined microphone/IEM audio links in a 6 or 8 MHz channel. That figure is product-specific and use-case dependent; it is not directly comparable to our encoded 96 kbit/s-per-microphone planning point. It is nevertheless an important reality check against interpreting the 78-link 8 MHz grid estimate as a proven deployment result.

The current research path now includes channel-aware OFDMA, sampled packet decoding, and distributed receive-site selection. The next stages are accurate timing/CFO acquisition and correction, optional soft-information combining across sites, fronthaul delay/synchronization, external interferers, and measurement-driven indoor channels. A fair final comparison must evaluate TDMA and OFDMA with the same power limits, propagation, channel quality, packet deadlines and audio-quality target.


## Frequency-selective indoor channel and adaptive CQI scheduling

The next layer now goes beyond assigning the same MCS and the same number of resource units to each portable. It generates an indoor multipath channel for every portable, estimates SNR separately for every resource block, selects an MCS for each user/resource-block pair, and schedules packets on the resulting time-frequency grid.

### Indoor channel reference

ETSI TR 103 450 clause 7.2.8 gives typical maximum-delay/coherence-bandwidth pairs:

| Scenario | Maximum delay spread | Approximate coherence bandwidth |
|---|---:|---:|
| Indoor studio | 0.5 μs | 2 MHz |
| Indoor large event hall | 4 μs | 250 kHz |
| Outdoor stage | 0.5–1 μs | 1–2 MHz |

ETSI uses the approximation `B_c ≈ 1/τ_max`. The current large-event-hall configuration uses 4 μs maximum delay spread. With 15 kHz subcarrier spacing and 12 subcarriers per resource block, one block spans 180 kHz, near but below the 250 kHz coherence-bandwidth reference. The 4.7 μs cyclic prefix is longer than the configured 4 μs maximum path delay. These are design assumptions based on the ETSI example, not measurements of a particular room.

Reference: [ETSI TR 103 450 V1.2.1, clause 7.2.8 and Table 1](https://www.etsi.org/deliver/etsi_tr/103400_103499/103450/01.02.01_60/tr_103450v010201p.pdf#page=19).

The implementation in `ofdma_channel.py` currently assumes:
- one to sixteen receive sites on a deterministic, evenly spaced grid inside the rectangular hall;
- each microphone is assigned a stable primary site using the highest median estimated resource-block SNR, including configured CQI estimation error;
- uniformly distributed portable positions;
- log-distance path loss referenced to free-space Friis loss at one metre;
- configurable log-normal shadowing;
- six complex Rayleigh or Rician channel taps, with an exponential power-delay profile spanning the configured maximum delay;
- a complex frequency response evaluated at every active OFDM subcarrier;
- SNR averaged over the 12 subcarriers of each resource block;
- an independent Gaussian CQI estimation error for each user/resource-block pair.

The supplied `adaptive_ofdma_1000_6mhz.json` and `adaptive_ofdma_1000_8mhz.json` use a 600 MHz carrier-frequency assumption, 10 dBm configured transmit power, a 7 dB receiver noise figure, a 2.2 path-loss exponent, 4 dB shadowing standard deviation, and 1.5 dB RMS CQI estimation error. These are simulation inputs only. They are not a power recommendation, a legal frequency assignment, or a calibrated model of a specific microphone product.

### Per-resource-block MCS selection

The scheduler evaluates the estimated SNR for every user and every resource block against this illustrative threshold table:

| MCS | Minimum estimated SNR | Modulation bits/symbol | Code rate |
|---|---:|---:|---:|
| QPSK 1/2 | 3.0 dB | 2 | 1/2 |
| QPSK 3/4 | 5.5 dB | 2 | 3/4 |
| 16-QAM 1/2 | 9.0 dB | 4 | 1/2 |
| 16-QAM 3/4 | 13.0 dB | 4 | 3/4 |
| 64-QAM 2/3 | 17.0 dB | 6 | 2/3 |
| 64-QAM 3/4 | 20.5 dB | 6 | 3/4 |
| 256-QAM 3/4 | 26.0 dB | 8 | 3/4 |

Only profiles within the configuration's modulation and FEC caps are available. The supplied reference profile caps modulation at 16-QAM and the code rate at 3/4. The thresholds are engineering assumptions used to compare adaptive scheduling behaviour; they are not taken from a normative WMAS MCS table and must be calibrated against a target radio, receiver implementation, and desired block-error rate.

The single-frame policy is packet-completion-first. Portables are ordered by median estimated CQI (descending, with a seeded tie-breaker). For each portable, the scheduler ranks resource blocks by the selected MCS payload per unit and estimated SNR, then allocates available block/symbol units until that packet is complete or the frame runs out of resources. This avoids scattering one partial block among hundreds of microphones that then all miss their packet deadline. It deliberately maximizes complete packets for this one frame; it is **not** a multi-frame proportional-fair scheduler and can leave weaker links waiting. A future real-time scheduler needs queue age, session weights, and fairness across frames.

Each allocation is then evaluated against the **true simulated SNR**:
- if true SNR meets the selected MCS threshold, useful payload bits are delivered;
- if true SNR is below the threshold, the unit is counted as a failed allocation and does not advance the packet;
- a failed user/resource-block pair is not reused within the same frame because the channel is static over that frame in this model.

This exposes CQI over-estimation as a real scheduling cost. It is not a BLER curve: the link is represented by a hard SNR threshold, without soft decoding, FEC, retransmission, HARQ, or time-varying channel behaviour.

### Run the CQI-aware scheduler

Run either reference case:

```bash
wireless-ofdma-adaptive --config configs/adaptive_ofdma_1000_6mhz.json --out results/adaptive-ofdma-6mhz
wireless-ofdma-adaptive --config configs/adaptive_ofdma_1000_8mhz.json --out results/adaptive-ofdma-8mhz
```

Each run writes:
- `summary.json`: frame budget, CQI statistics, MCS distribution, deadline misses and model boundaries;
- `users.csv`: per-microphone distance, received power, true/estimated SNR summaries, packet completion and MCS allocation counts;
- `channel_quality.csv`: true and estimated SNR for every microphone/resource-block pair;
- `resource_grid.csv`: user IDs assigned to resource blocks over OFDM symbols.

### Full-scale CQI-aware results with explicit pilot overhead

The 1,000-microphone 6 MHz and 8 MHz cases were executed in GitHub Actions with seed 20261207. This run uses the explicit three-pilot-per-resource-block pattern and the packet-completion-first scheduler. It supersedes the earlier 58/78 figures from the pilot-free resource-grid model.

The audio/header/transport budget is 639 bits per 5 ms packet. The sampled OFDM link adds 16 CRC-16 bits and six convolutional termination bits, so the scheduler budgets 661 bits. A 12-subcarrier resource block contains three pilot resource elements and nine data resource elements. With 16-QAM 3/4, the scheduler budgets:

`9 data subcarriers × 4 bits/symbol × 3/4 code rate = 27 net bits per resource unit`

Therefore each packet requires 25 resource-block/symbol units. The resulting per-frame budget is:

| Result | 6 MHz | 8 MHz |
|---|---:|---:|
| Usable resource units per 5 ms frame | 1,056 | 1,408 |
| Units required per packet | 25 | 25 |
| Complete microphone packets | **42** | **56** |
| Packets missing the 5 ms deadline | 958 | 944 |
| MCS assigned to resource units | 16-QAM 3/4 | 16-QAM 3/4 |
| Allocated units accepted by CQI threshold | 1,056 / 1,056 | 1,408 / 1,408 |
| CQI-threshold failures | 0 | 0 |

The previous sampled-waveform run reported uncoded BER values of 0.000447 (6 MHz) and 0.001026 (8 MHz), with 17 and 52 raw bit errors respectively. Those figures are **historical pre-FEC baseline measurements** from the earlier build and are not measurements of the current CRC/Viterbi receiver. The current waveform command reports pre-FEC BER, post-Viterbi bit errors, CRC packets tested/passed, and delivery rate separately. Full-scale CRC/FEC results must come from a completed run of the current code; the old artifact linked below is retained only for reproducibility of the earlier baseline.

The high link-budget SNR values in the historical table are an optimistic one-receiver reference, not a realistic venue guarantee. The configuration assumes a 600 MHz carrier, 10 dBm transmitter power, a 7 dB receiver noise figure, a central receiver, and a 30 m × 20 m hall with a statistical tapped-delay channel. Wall attenuation, body shadowing, antenna patterns, polarization, RF front-end effects, external co-channel signals and receiver blocking are not included. Multi-site selection is implemented separately, but coherent combining is not. The run is therefore **resource- and packet-deadline-limited under the current assumptions**, not evidence that real microphones would achieve zero radio packet loss.

The earlier [sampled OFDM GitHub Actions run](https://github.com/DrFoxi14/wireless-simulator/actions/runs/47861296853) contains the pre-FEC baseline outputs; it does not contain the new packet-FEC/CRC implementation.

The adaptive CQI scheduler remains a resource allocator, while the sampled command now adds the complete modeled packet path: IFFT/FFT, CP handling, pilot LS estimation, interpolation, equalization, QAM demodulation, convolutional FEC, max-log QAM LLR generation, soft-decision Viterbi decoding and CRC validation. The separate multi-frame controller feeds pilot-derived CQI into the next frame and uses CRC-verified packet delivery for service-age and fairness accounting. Residual CFO can now be configured per portable as a Gaussian-distributed impairment; no receiver CFO estimation/correction is implemented. Phase noise, synchronization tracking/timing advance, Doppler, frequency hopping, time-varying external interference and receiver blocking remain outside the model.

ETSI explicitly identifies adaptive subcarrier assignment from fast channel feedback or subcarrier frequency hopping as desirable for OFDMA robustness, while noting that this increases system complexity. See [ETSI TR 103 450, clause 7.2.6.4](https://www.etsi.org/deliver/etsi_tr/103400_103499/103450/01.02.01_60/tr_103450v010201p.pdf#page=18).


## Sampled complex-baseband OFDM receiver with pilot estimation and distributed selection

The command `wireless-ofdma-waveform` runs the adaptive OFDMA schedule through sampled complex-baseband transmitters and one independent receive chain per configured site:

`resource grid → QAM and pilots → IFFT → cyclic prefix → per-portable CFO → site-specific tapped-delay channel → site-specific AWGN → CP removal → FFT → LS pilot estimates → interpolation → equalization → QAM LLRs → soft Viterbi → CRC`.

The 6/8 MHz reference cases use a 512-point FFT at 7.68 Msamples/s with 15 kHz subcarrier spacing. Each 12-subcarrier resource block uses pilot positions 0, 6 and 11; the remaining nine resource elements carry QAM data. The scheduler accounts for the pilot overhead, CRC-16 and six convolutional termination bits before deciding whether a 661-bit packet can fit in the frame. A complete packet requires 25 RB-symbol units at the reference 16-QAM 3/4 scheduler budget.

Each receive site has its own channel taps, path loss, shadowing, sampled receive stream and independent AWGN realization. The site count can be configured from 1 to 16 using `receiver_site_count` in the OFDM link JSON. For each scheduled complete microphone packet, each site independently estimates the channel, equalizes the QAM symbols, forms max-log LLRs, decodes the convolutional code with soft-decision Viterbi, and checks the packet CRC. The receiver chooses a CRC-passing copy; if multiple sites pass, decoded bit errors and then median pilot CQI break the tie. When no site passes CRC, the primary associated site is retained for diagnostic metrics and the packet is marked undelivered.

This is **packet-level CRC selection diversity**. The simulator does not coherently add RF waveforms, combine LLRs between sites, perform MRC, or model fronthaul latency and inter-site clock synchronization. The scheduler maintains a stable primary site per microphone so pilot CQI feedback is not accidentally reused from a different receiver.

Run the one-site reference cases:

```bash
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_6mhz.json --out results/ofdma-waveform-6mhz
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_8mhz.json --out results/ofdma-waveform-8mhz
```

Ready-to-run four-site examples are provided as `configs/adaptive_ofdma_1000_6mhz_4site.json` and `configs/adaptive_ofdma_1000_8mhz_4site.json`. Use these with either `wireless-ofdma-waveform` or `wireless-ofdma-loop`. The output includes `receiver_site_index`, `primary_receiver_site_index`, the number of CRC-passing receiver sites, and a per-resource-block `selected_for_packet` marker. The summary records site positions and microphone associations. The GitHub Actions matrix also runs both four-site 1,000-microphone waveform cases and uploads their per-site CSV/JSON outputs. Site count does not multiply the scheduler's 42/56 resource-limited packet ceilings; it changes the probability that a scheduled packet can be decoded at one receive site.

The model uses sample-quantized multipath, pilot-based least-squares channel estimates and linear interpolation. The LLR noise variance assumes AWGN based on the estimated channel and receiver thermal-noise variance; unmodeled inter-carrier/inter-user interference is not included in that variance. Residual CFO can be configured per portable but is not estimated or corrected. The model still assumes common symbol timing, and does not include phase noise, timing advance/recovery, Doppler within a frame, external co-channel interference, RF front-end nonlinearity, blocking, PA/ADC effects, standardized WMAS coding, retransmission/HARQ, or an audio codec. This is a research PHY prototype, not a compliant WMAS implementation or hardware-validation result.

The channel-estimation approach follows least-squares estimates at known pilot resource elements with interpolation across the resource block. See [IIT Madras OFDM notes](https://www.ee.iitm.ac.in/uday/notes/wsd/ofdm.html) and [MathWorks OFDM channel-estimation documentation](https://www.mathworks.com/help/comm/ug/ofdm-channel-estimation.html).


## Multi-frame pilot-CQI feedback and service-age fairness

The single-frame OFDMA experiment now has a multi-frame controller, exposed as `wireless-ofdma-loop`. The control loop closes the measurement-to-scheduler path:

1. The first frame uses the initial statistical per-user/per-resource-block CQI estimate.
2. The sampled OFDM receiver demodulates the scheduled data and estimates the complex channel at the explicit pilot resource elements.
3. For each user/resource-block pair that was actually scheduled, the receiver converts the interpolated pilot channel estimate into a measured CQI/SNR estimate.
4. That pilot-derived CQI is fed to the scheduler one frame later.
5. User/resource-block pairs not measured in a frame keep their previous CQI estimate; their feedback-age counter increases until a later pilot observation refreshes it.
6. Between frames, diffuse multipath taps evolve through a correlated complex AR(1) process. User positions, path loss, shadowing and the delay profile remain fixed for this experiment.

The scheduling policy also changes from a single-frame link-quality ranking to **service-age first, then CQI**. A microphone that did not complete its previous frame's packet gains service age and moves ahead of microphones recently served. Median CQI still breaks ties. The tie-breaker and data/noise random seeds vary reproducibly from frame to frame.

Run the 1,000-microphone fairness studies:

```bash
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_6mhz.json --frames 24 --temporal-correlation 0.95 --out results/ofdma-loop-6mhz
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_8mhz.json --frames 18 --temporal-correlation 0.95 --out results/ofdma-loop-8mhz
```

### Full-scale multi-frame reference results

The earlier CI runs used **scheduler-level** packet completion, before the sampled waveform contained an FEC decoder or packet CRC. Their values (1,012 completed scheduler packets / Jain 0.98856 over 23 frames in 6 MHz; 1,044 / 0.96284 over 18 frames in 8 MHz) are historical scheduling baselines only. They must not be described as decoded audio-packet deliveries and are not directly comparable to the current CRC-verified fairness metrics.

The current implementation distinguishes:
- scheduler-complete packets: enough CQI-eligible resource units were allocated;
- CRC-tested packets: complete scheduled codewords passed through Viterbi decoding;
- CRC-verified deliveries: decoded packets whose CRC-16 passed.

Only CRC-verified deliveries increment a microphone's completed-packet count and reset its service age. The updated 6 MHz reference command uses 24 frames; the 8 MHz command uses 18 frames. Current full-scale values should be taken from the summary.json, frames.csv and users.csv artifacts produced by a successful run of the current code, rather than reusing the historical table above.

The 661-bit scheduler budget gives 42 and 56 scheduler-complete packets per frame in 6 MHz and 8 MHz respectively under the reference 16-QAM 3/4 MCS. These figures are resource-allocation ceilings, not guaranteed CRC pass counts. They also do not imply 1,000 microphones transmitting simultaneously in a single 5 ms frame.

The controller writes:
- summary.json: CRC-verified completed packets, scheduler-complete packets, unique microphones delivered, Jain fairness index, service age and per-frame results;
- frames.csv: scheduler completions, CRC tests/passes, packet-delivery misses, post-Viterbi BER, pre-FEC BER, pilot-CQI updates, stale CQI count/age, EVM and channel-estimation NMSE;
- users.csv: CRC-verified packet deliveries, final service age, final median CQI and feedback age per microphone.

The controller **does not retransmit missed packets**. Each 5 ms audio packet has a hard deadline; a miss is counted as a dropped packet, and service age is only a scheduling priority for the next new packet. This is not an ARQ protocol or a jitter buffer. It demonstrates how a scheduler can rotate service among microphones over time while accounting for delayed, partial pilot feedback.

The AR(1) correlation parameter controls how quickly diffuse taps change from frame to frame. A value near 1 means slow channel variation; a lower value means faster fading. It is a block-fading model, not a Doppler/oscillator/continuous-motion implementation. The controller still assumes a common frame/symbol clock and no timing-advance error. Residual CFO is an optional uncorrected impairment; phase noise, external co-channel interference and receiver blocking are not included. It includes soft-decision packet FEC and CRC, but not a standardized code profile, interleaving, retransmission, HARQ, or an audio codec.

A fair production scheduler will eventually need more than service age: per-session weights, queue occupancy, audio priority, retransmission policy, explicit latency budgets and channel-quality uncertainty should be included. This experiment provides a measurable baseline for CQI feedback age and starvation avoidance; it is not a production protocol.
