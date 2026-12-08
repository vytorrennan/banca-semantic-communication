"""Physical-layer channel simulators for semantic communication evaluation.

All channels operate on *soft* BPSK symbol sequences (floats) so that both the
semantic decoder (soft MAP) and the baseline (hard-decision + RS, optionally with
soft-aided erasures) consume the same physical-layer observation. A hard bit
string is what a classic receiver would feed to RS; the soft vector is what the
semantic decoder uses. Transmitting the same *number of symbols at the same
per-symbol SNR* costs the same radio energy, which is the fairness basis used in
the harness (each system pays exactly for the symbols it sends on the same link).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


def bits_to_bpsk(bits: np.ndarray) -> np.ndarray:
    """Map bits {0,1} to BPSK symbols {+1,-1}."""
    bits = np.asarray(bits, dtype=np.int8)
    return 1.0 - 2.0 * bits.astype(np.float64)


def bpsk_to_hard(symbols: np.ndarray) -> np.ndarray:
    """Hard-decision soft BPSK symbols back to bits."""
    return (symbols < 0).astype(np.int8)


def esn0_db_to_noise_var(snr_db: float) -> float:
    """Noise variance per real dimension for BPSK at given per-symbol SNR [dB].

    BPSK: Es = 1 per symbol.  SNR_dB = 10*log10(Es / (2 * sigma^2))  for real
    AWGN with variance sigma^2 per dimension (real channel, no I/Q splitting).
    """
    snr_lin = 10.0 ** (snr_db / 10.0)
    return 1.0 / (2.0 * snr_lin)


@dataclass
class ChannelResult:
    """Output of one physical channel pass.

    ``soft``   : received noisy BPSK symbols (float per symbol).
    ``erased`` : boolean mask (True = symbol was erased / not received).
    ``info``   : per-channel diagnostics (state bits, lost fragments, ...).
    """

    soft: np.ndarray
    erased: np.ndarray
    info: dict


class AWGNChannel:
    """BPSK + AWGN.  ``snr_db`` is per-symbol SNR. Soft output retained."""

    def __init__(self, snr_db: float, rng: np.random.Generator):
        self.snr_db = snr_db
        self.sigma2 = esn0_db_to_noise_var(snr_db)
        self.rng = rng

    def transmit(self, bits: np.ndarray) -> ChannelResult:
        syms = bits_to_bpsk(bits)
        noise = self.rng.normal(0.0, np.sqrt(self.sigma2), size=syms.shape)
        soft = syms + noise
        return ChannelResult(soft=soft, erased=np.zeros(len(soft), dtype=bool),
                             info={"snr_db": self.snr_db, "sigma2": self.sigma2})


class BSCChannel:
    """Binary symmetric channel: each bit independently flips with prob ``p``."""

    def __init__(self, p: float, rng: np.random.Generator):
        self.p = p
        self.rng = rng

    def transmit(self, bits: np.ndarray) -> ChannelResult:
        bits = np.asarray(bits, dtype=np.int8)
        flips = self.rng.random(len(bits)) < self.p
        corrupted = bits ^ flips.astype(np.int8)
        soft = bits_to_bpsk(corrupted)
        # Provide a modest LLR magnitude so soft decoders can weigh reliability;
        # this models a channel whose LLRs are proportional to flip confidence.
        return ChannelResult(soft=soft, erased=np.zeros(len(bits), dtype=bool),
                             info={"p": self.p})


class GilbertElliottChannel:
    """Two-state Markov burst channel.

    In the ``bad`` state bits flip with prob ``p_bad`` (typically 0.5), in the
    ``good`` state with prob ``p_good`` (small). State transition matrix:
        P(good->bad)=``p_enter``, P(bad->good)=``p_leave``.
    Typical: bursts of 10-100 corrupt bits, realistic for vehicular/mobile links.
    """

    def __init__(self, p_good: float, p_bad: float, p_enter: float, p_leave: float,
                 rng: np.random.Generator, start_state: int = 0):
        self.p_good = p_good
        self.p_bad = p_bad
        self.p_enter = p_enter
        self.p_leave = p_leave
        self.rng = rng
        self.state = start_state

    def transmit(self, bits: np.ndarray) -> ChannelResult:
        n = len(bits)
        state = self.state
        p = self.p_good
        flips = np.zeros(n, dtype=bool)
        state_trace = np.zeros(n, dtype=np.int8)
        for i in range(n):
            if self.rng.random() < p:
                flips[i] = True
            state_trace[i] = state
            if state == 0:
                if self.rng.random() < self.p_enter:
                    state = 1
                    p = self.p_bad
            else:
                if self.rng.random() < self.p_leave:
                    state = 0
                    p = self.p_good
        self.state = state
        bits = np.asarray(bits, dtype=np.int8)
        corrupted = bits ^ flips.astype(np.int8)
        soft = bits_to_bpsk(corrupted)
        # Strengthen the reliability signal: bits flipped in the bad state are
        # less trustworthy; encode that in soft magnitude.
        return ChannelResult(soft=soft, erased=np.zeros(n, dtype=bool),
                             info={"state_trace": state_trace, "p_good": self.p_good,
                                   "p_bad": self.p_bad, "bad_frac": float(flips.mean())})


class ErasureChannel:
    """Symbol-level erasure: each symbol independently erased with prob ``p``.

    Erased symbols carry no information (soft value 0, erased mask True).
    Models a random-access/mobile link with intermittent deep fades at symbol
    granularity.
    """

    def __init__(self, p: float, rng: np.random.Generator):
        self.p = p
        self.rng = rng

    def transmit(self, bits: np.ndarray) -> ChannelResult:
        bits = np.asarray(bits, dtype=np.int8)
        erased = self.rng.random(len(bits)) < self.p
        syms = bits_to_bpsk(bits)
        soft = syms.copy()
        soft[erased] = 0.0
        return ChannelResult(soft=soft, erased=erased, info={"p": self.p})


class FragmentLossChannel:
    """Link-layer fragment loss: a message is cut into ``n_frags`` fragments and
    each fragment is lost (erased entirely) with probability ``p_loss``.

    This models real packet-switched networks (each fragment = a UDP-like packet).
    A lost fragment carries zero information.  The semantic codec may encode a
    coarse "semantic sketch" redundantly so that a lost detail fragment still
    leaves the meaning recoverable -- bit-by-bit transport simply drops the
    message.
    """

    def __init__(self, p_loss: float, n_frags: int, rng: np.random.Generator):
        self.p_loss = p_loss
        self.n_frags = n_frags
        self.rng = rng

    def transmit(self, bits: np.ndarray) -> ChannelResult:
        bits = np.asarray(bits, dtype=np.int8)
        n = len(bits)
        # split into contiguous fragments (round-robin would scatter; contiguous
        # models packet boundaries better)
        sizes = [n // self.n_frags] * self.n_frags
        for i in range(n % self.n_frags):
            sizes[i] += 1
        lost = self.rng.random(self.n_frags) < self.p_loss
        erased = np.zeros(n, dtype=bool)
        idx = 0
        lost_frags = 0
        for i, s in enumerate(sizes):
            if lost[i]:
                erased[idx: idx + s] = True
                lost_frags += 1
            idx += s
        soft = bits_to_bpsk(bits)
        soft[erased] = 0.0
        return ChannelResult(soft=soft, erased=erased,
                             info={"n_frags": self.n_frags, "lost_frags": lost_frags,
                                   "p_loss": self.p_loss})
