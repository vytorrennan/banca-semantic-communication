# Channel-Code Benchmark vs Semantic Communication — Detailed Report

**Scope.** This report analyzes the four classic channel-code baselines benchmarked
in `comparisons/bench_codes.py` (LDPC, polar, convolutional/Viterbi, Reed–Solomon)
and compares them, point by point, with the **learned-codebook semantic
communication system** in this repository (`semcom`/`semlink`, benchmarked in
`bench/run_benchmark.py`). Every number below is derived from the artifacts in
`comparisons/results/*.json` and `bench/results/bench_full_fixed.log`.

---

## 1. Executive summary

1. **The four channel codes are bit-exact machines with hard cliffs.** They
   deliver near-zero bit/frame error above an Es/N0 threshold and *zero* useful
   output below it (RS collapses 100%→0% between 4 and 3 dB). Their thresholds
   at rate ≈ 0.5 span roughly **0.25–3.0 dB** (uncoded BPSK needs 4.3 dB for
   the same BER), and the higher-rate RS(255,191) sits at **4.25 dB**.
2. **The semantic system has no threshold.** It is meaning-preserving (not
   bit-preserving), degrades gracefully from 100% → ~97% meaning as the channel
   worsens, and never hard-fails. On the exact channel conditions where the
   RS-based bit-by-bit baseline scores **0%**, the semantic system scores
   **96.2–100% (mean 98.8%)** using ~2× fewer BPSK symbols.
3. **They are different layers, not interchangeable.** The semantic system
   *contains* a bit-level layer (repetition FEC + RS(255,191)); the four-codec
   benchmark is precisely that layer's technology menu. The fair claim is not
   "semantic beats LDPC" — it is *"meaning-per-radio-budget beats
   bits-per-radio-budget when the payload is structured JSON"*.
4. **Cross-validation.** The `rs` codec in this benchmark is the exact same
   RS(255,191) soft-erasure decoder used as the semantic benchmark's baseline;
   its BLER (1.0 / 1.0 / 0.04 / 0.0 at 0/2/4/6 dB) reproduces that baseline's
   meaning scores (0 / 0 / 96.7% / 100%) essentially exactly.

---

## 2. The four channel codes and their benchmark

### 2.1 System under test

| codec | code | rate | decoder | reference |
|---|---|---|---|---|
| LDPC | QC-LDPC (576,290) | 0.50 | min-sum, 20 iters | `comparisons/ldpc.py` |
| Polar | (256,128 + 8 CRC) | 0.50 | SC-list, list size L | `comparisons/polar.py` |
| Conv | (2,1,7) NASA/JPL, gen [171,133]_8 | 0.50 | soft-decision Viterbi | `comparisons/convcodes.py` |
| RS | RS(255,191), GF(2^8) | 0.75 | Berlekamp–Massey + LLR-ranked soft erasures | `semcom/rs.py` |

All four transmit BPSK over the same `AWGNChannel` (Es/N0 in dB, σ² =
1/(2·10^(snr/10))) and decode from the soft channel output (LLR for LDPC/polar,
raw symbols for Viterbi, byte-mean-|LLR| erasure ranking for RS). Per-SNR
sampling is adaptive (stop at max frames or a fixed error count) with a
per-(codec,SNR) seeded RNG; curves live in `comparisons/results/{ldpc,polar,
conv,rs}.json`, combined in `all.json`, plotted in `ber_bler.png`.

### 2.2 Operating points (BLER, over the code's info payload)

| codec | rate | BLER ≈ 1e-2 | BLER ≈ 1e-3 | full recovery |
|---|---|---|---|---|
| LDPC | 0.50 | **0.25 dB** | ~0.25 dB | 0/200 frames bad from 0.5 dB up |
| Polar | 0.50 | **2.75 dB** | ~3.0 dB | ≥3.0 dB (0/120 from 3.0–7.0) |
| Conv | 0.50 | **0.75 dB** | ~0.75 dB | ≥1.75 dB clean |
| RS | 0.75 | **4.25 dB** | ~4.50 dB | ≥4.5 dB clean |

**Reference:** uncoded BPSK needs 4.32 dB for BER 1e-2 and 6.79 dB for BER 1e-3
(Q(√(2·Es/N0))). So at BER 1e-2 the measured coding gains are roughly:
**LDPC ≈ 4 dB, conv ≈ 3.6 dB, polar ≈ 1.6 dB, RS ≈ 0.1 dB** — with the caveat
that RS runs at rate 0.75 (25% more info bits/symbol), and polar's 256-block is
short-block-limited, not decoder-limited.

### 2.3 Shape of the curves (key findings)

- **LDPC is the strongest codec in this family** — a sharp waterfall around
  0–0.25 dB. A 1000-frame probe confirmed BLER ≈ 0.003 at 0.00 dB and 0.25 dB
  (the 0/200 reading in the curve at 0 dB is sampling luck).
- **Conv is nearly as good** (0.75 dB for BLER 1e-2) and cheaper to decode.
- **Polar's 2.75 dB is a short-block + pure-Python-SCL penalty**, not a
  fundamental limit; its recovery above 3.0 dB is clean and CRC-gated.
- **RS has the highest threshold** because of rate 0.75 and byte-level
  correction; its BLER transitions 1.0 → 0.77 (3.25 dB) → 0.04 (4 dB) → 0.
- **Throughput (decode) at a Python-reference level:** RS 91 kbit/s (vectorized
  numpy syndromes + fast erasure decode), LDPC 11 kbit/s (pure-Python min-sum),
  conv 11 kbit/s, polar 0.8 kbit/s (SC-list recursion). These are
  implementation numbers, not algorithmic ones.

---

## 3. Cross-validation: the RS codec *is* the semantic benchmark's baseline

The semantic benchmark (`bench/run_benchmark.py:292`) uses the same
`ReedSolomon(191)` object and the same `decode_soft` path as the `rs` codec
benchmarked here. The two independent runs agree almost exactly:

| Es/N0 | RS BLER (this bench) | RS meaning % (semantic bench) |
|---|---|---|
| 0 dB | 1.000 | 0.0 |
| 2 dB | 1.000 | 0.0 |
| 4 dB | 0.040 | 96.7 (⇒ ~3.3% frames lost) |
| 6 dB | 0.000 | 100.0 |

This is strong evidence both harnesses are measuring the same physical thing
and that the "RS baseline dies at awgn 0/2 dB" result is a real property of the
code, not a harness artifact.

---

## 4. The semantic communication system (one paragraph, for the comparison)

The semantic link shares a **statistical codebook** fitted once from a training
corpus (field paths, 32 recurring string tokens, per-field types, integer
value sets, numeric spans). The transmitter sends *indices into that vocabulary*
(≈0.34× the UTF-8 JSON size; 398 bits vs 1168 bits on the iot_sensor sample =
**2.93× compression**), bit-plane-split, entropy-coded, then protected by a
repetition-FEC layer (R=3/5/7 by channel) with an **RS(255,191) outer code**.
The receiver soft-MAP-decodes against the codebook: corrupted indices snap to
their nearest vocabulary item, floats fall back to a coarse sketch, unknown
fields/strings fall back to priors. **The codebook is the channel code** —
error correction is a by-product of understanding. There is no neural network;
everything is deterministic and verifiable.

---

## 5. Direct comparison

### 5.1 Headline table

| property | channel codes (best = LDPC/conv) | semantic system |
|---|---|---|
| fidelity target | **bit-exact**, error-or-nothing | **meaning** (exact strings/bools/ints; floats within 0.5% of learned span) |
| behaviour near limit | hard cliff (0% outside correction radius) | graceful: 100% → 97% over the tested range, never 0 |
| SNR threshold | LDPC ~0.25, conv ~0.75, RS ~4.25 dB | **no threshold**; ≥95% meaning on all 168 scenarios |
| symbols per message (same channel) | protect all JSON bytes (no source compression) | ~2× fewer (1.68–2.38×) *and* meaning-protected |
| typical reliability | BER 1e-3 at ~0.3–0.75 dB (rate ½) | ≥98% meaning at awgn 0–2 dB where RS is 0% |
| worst case | 0% (FEC exhausted) | 96.2% meaning (natural), 98.2% (budget) |
| decode cost (this repo) | 11 kbit/s LDPC, 11 conv, 91 RS, 0.8 polar | bit-manipulation + MAP over a small codebook; no NN |
| determinism / verification | yes | yes (RS/GF(2^8) tests, 22-check semlink suite) |

### 5.2 The numbers that matter (same channel, same Es/N0)

From the canonical 168-scenario run (`bench_full_fixed.log`):

- **awgn 2 dB, natural mode:** semantic 98.8% meaning using **145,584 BPSK
  symbols** vs RS baseline **0.0%** using 244,800 symbols — 1.68× fewer symbols
  and the bit-level baseline is dead. In **budget mode** (identical symbol
  count) semantic is **100.0%**.
- **awgn 4 dB:** semantic 100.0%, RS 96.7% (both modes).
- **bsc 0.02:** semantic 98.2–100% vs RS 17.5–20%.
- **burst:** semantic 97.6–99.9% vs RS 46–72%.
- **erasure 0.05–0.20:** semantic 98.5–100% vs RS 0–72.5%.
- **30 rows where RS = 0.0%:** semantic min 96.2%, mean 98.8%.
- **Aggregates:** semantic ≥95% on 84/84 natural and 84/84 budget rows;
  at equal symbol count semantic beats or ties RS in **82/84** pairs.

### 5.3 Reading the comparison correctly (three honest statements)

1. **"Semantic beats the channel codes" is false as stated.** LDPC and conv
   achieve bit-exact 1e-3 BER below 1 dB — something the semantic codec never
   does (its floats are quantized). On a *bit-exactness* metric the channel
   codes win, categorically.
2. **"The channel codes beat semantic" is also false as stated.** The channel
   codes protect the bytes of raw JSON; they provide zero source compression and
   zero graceful degradation, so on the meaning-per-symbol metric at low Es/N0
   the semantic system is decisively better (98.8% vs 0%).
3. **The correct synthesis:** at a fixed radio budget the semantic stream has
   ~2.9× fewer information bits to protect, so it can afford ~2.9× more
   redundancy per bit *and* a matched soft decoder. That is the legitimate
   joint source–channel coding (JSCC) gain. If the application demands
   bit-exactness, put an LDPC/convolutional inner code under the semantic
   stream (replacing the repetition+RS layer) and you get both properties:
   a meaning-aware outer code *and* a near-Shannon inner code.

### 5.4 Why the curves look so different

- **Channel codes** partition source and channel coding (Shannon separation).
  Capacity-wise they are excellent, but their reliability is all-or-nothing:
  below the threshold the decoded frame is uncorrelated garbage.
- **The semantic system** treats the codebook as a structured channel. Its
  codewords are Hamming-spread by frequency (the most likely field gets the most
  isolated codeword), so soft evidence degrades the *value*, not the *identity*.
  The coarse quantization + token/prior fallbacks guarantee a plausible message
  at any SNR — a property no binary FEC has.

---

## 6. Honest caveats

1. **Different metrics, different sample sizes.** Channel-code BER/BLER is
   exactness; the semantic metric is meaning within a span-relative 0.5%
   tolerance. Both are Monte Carlo with modest frames (channel bench 40–200
   frames/SNR adaptive; semantic bench 120 messages/scenario). Curve *shapes*
   are robust; the tails (BLER < 1e-3) are not.
2. **The repetition-FEC layer is a hand-tuned advantage.** In natural mode the
   semantic stream gets R=3/5/7 soft-combined copies while RS is transmitted
   once. The defensible claim is **budget mode** (identical symbol count,
   82/84). A bit-level competitor with adaptive-rate RS + Chase combining would
   close part of the gap — that is exactly what the four-codec benchmark would
   let one build.
3. **Throughput is reference-implementation, not algorithmic.** Polar's 0.8
   kbit/s is a pure-Python SC-list decoder; RS's 91 kbit/s benefits from numpy
   vectorization. Do not compare throughputs across codecs as hardware facts.
4. **Codebook is per-domain, corpus is synthetic.** Real long-tailed logs shrink
   savings toward ~1.3–1.5×, and domain shift needs refitting/re-provisioning.
5. **Semantic exact ≈ 0 by construction.** Bit-perfect applications (encrypted
   payloads, raw checksums) must not use the semantic path — they are the
   channel codes' home turf.
6. **SNR estimation for adaptive R is env-parameterized**, not closed-loop; the
   `FragmentLossChannel` exists but is outside the 14-condition sweep.

---

## 7. Conclusion

The two systems answer different questions:

- **"Deliver these bits exactly, at minimum energy"** → LDPC (0.25 dB) or
  convolutional (0.75 dB) at rate ½, or RS(255,191) at rate ¾ (4.25 dB), all
  bit-exact with hard cliffs.
- **"Deliver this message's meaning, at minimum radio budget, robust to
  bad/noisy/bursty channels"** → the semantic system: 2× fewer symbols, no
  threshold, ≥96.2% meaning where the bit-exact baseline is 0%, at the price of
  quantized (never byte-exact) floats.

They are complementary layers: the channel-code benchmark measures the strongest
possible *inner* code; the semantic system supplies the *outer* meaning layer.
The repository's benchmark demonstrates the outer layer on top of repetition+RS;
the four codecs measured here are the ready-made upgrades if and when the
payload must also be bit-exact.

---

## 8. Reproduction

```bash
PYTHONPATH=. python comparisons/bench_codes.py     # per-SNR BER/BLER/throughput
# results -> comparisons/results/{ldpc,polar,conv,rs}.json, all.json, ber_bler.png
BENCH_MSG=120 BENCH_PROC=4 BENCH_REP=3 python bench/run_benchmark.py \
    > bench/results/bench_full_fixed.log           # the 168-scenario semantic run
python tests/verify_rs.py && python tests/verify_semlink.py   # self-checks
```
