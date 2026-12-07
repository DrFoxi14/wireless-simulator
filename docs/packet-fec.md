# Packet FEC and integrity model

## Packet construction

The adaptive scheduler starts from the configured encoded-audio bitrate, packet header, packet interval, and transport overhead. The sampled OFDM link adds two explicit packet-integrity costs:

- 16 CRC bits using CRC-16/CCITT-FALSE (polynomial 0x1021, initial value 0xFFFF, no reflection, no final XOR);
- six zero tail bits to terminate the convolutional encoder in state zero.

The receiver checks CRC over the packet bits preceding the appended checksum. Scheduler completion therefore budgets the complete packet plus integrity and termination overhead.

## Forward-error correction

The sampled waveform uses a constraint-length-7 convolutional mother code with rate 1/2 and generator polynomials 171 and 133 (octal). The encoder appends six zero tail bits.

A deterministic rate-matching mask punctures the mother-code output to fit the exact coded-bit capacity of each microphone's allocated OFDMA resource elements. At least one output bit is retained at every trellis step; additional output bits are spread across the packet. Any resource-element capacity left after the terminated codeword is filled with known zero bits. An incomplete packet transmits a mother-code prefix and is not passed to the packet decoder.

The receiver reconstructs each microphone's coded-bit stream, computes max-log bit log-likelihood ratios (LLRs) from the equalized QAM symbols and per-symbol noise variance, applies soft-decision Viterbi decoding with the same puncturing mask, and validates the CRC. When multiple receiver sites are configured, this entire chain runs independently at each site; the receiver delivers the packet if at least one site's CRC passes, and selects one passing copy for the packet-level metrics. The model separately reports:
- coded-bit errors before FEC;
- decoded packet-bit errors after Viterbi;
- number of scheduler-complete packets;
- number of packets whose CRC passed;
- packet delivery rate across all configured microphones.

A packet is called **delivered** only when the scheduler completed its resource allocation and the receiver's CRC passed. The feedback controller now uses this verified-delivery result for service-age and fairness accounting.

## Rate and capacity accounting

The reference case previously required 639 bits per 5 ms packet before packet-integrity overhead. The sampled OFDM scheduler now reserves 16 CRC bits and six convolutional termination bits, for 661 scheduler-budget bits per packet.

With the reference 16-QAM 3/4 MCS and nine data subcarriers per resource block, the scheduler budgets 27 source-budget bits per RB-symbol, while each RB-symbol carries 36 physical coded bits. A 25-unit allocation therefore carries 900 coded bits for 661 terminated information bits, an effective convolutional code rate of approximately 0.734. The required allocation rises from 24 to 25 RB-symbols per complete packet:

| Reference carrier | Usable RB-symbols per 5 ms frame | RB-symbols per complete packet | Scheduler-complete packets per frame |
|---|---:|---:|---:|
| 6 MHz | 1,056 | 25 | 42 |
| 8 MHz | 1,408 | 25 | 56 |

These are scheduler ceilings under the configured MCS/CQI assumptions. They are not CRC-verified delivery counts; the sampled receiver results and multi-frame CI output report those separately.

## Model limits

This is a real encoder and decoder in the sampled baseband simulation, but it is not a standardized WMAS/3GPP coding profile. The rate-matching mask is project-defined. The max-log QAM LLRs use an AWGN likelihood approximation based on the estimated channel and receiver thermal-noise variance; unmodeled inter-carrier/inter-user interference is not included in that variance. The Viterbi decoder uses soft input, not hard bit decisions. There is no interleaver, retransmission, HARQ, audio codec, jitter buffer, end-to-end audio latency, or perceptual audio-quality metric. Residual CFO is now an optional per-portable impairment (zero-mean Gaussian offset with configurable standard deviation); the receiver does not yet estimate or correct it, so it produces inter-carrier interference. Phase noise, timing recovery/advance, Doppler, and external co-channel interference are still outside the current model. RF front-end nonlinearity, blocking and ADC/AGC effects also remain unmodeled.

The result is a more meaningful packet-delivery simulation than scheduler-only completion, but not a claim of product-grade radio performance or regulatory conformity.
