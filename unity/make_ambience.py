"""Orchard ambience, synthesised (no recordings, so no licences): writes WAVs for Unity's AmbientSound.

Loops (seamless: built periodic, e.g. noise from an inverse FFT over the whole loop, modulators
with whole cycles per loop):
    wind_loop.wav       40 s  low rumble + soft rustle band (250-1400 Hz), slow gusts
    crickets_loop.wav   20 s  five field crickets (3-4 pulse chirps, 4.2-5 kHz), short room tail
    cicadas_loop.wav    20 s  Mediterranean cicada buzz (4-8 kHz noise, fast pulses, slow swells)
One-shots (played from random trees near the listener):
    bird_01..08.wav     short songs: up-sweeps, trills, falling whistles, two-tone calls
    coqui_loop.wav      20 s  coqui antillano (Eleutherodactylus johnstonei), timed and pitched from a
                              reference recording: two held notes (~3.5 then ~3.7 kHz) every ~1.5 s,
                              two farther frogs; written quieter (subtle)

Usage:
    python unity/make_ambience.py [--out ../My_VR_tree/My_VR_tree/Assets/Environments/Audio]
        [--spectrogram sheet.png]
"""
import argparse
import wave
from pathlib import Path

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT

SR = 44100
rng = np.random.default_rng(7)


def write_wav(path, x, peak=0.8):
    x = x / max(1e-9, np.abs(x).max()) * peak
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def periodic_noise(n, lo, hi, tilt=0.0):
    """Noise of n samples that loops seamlessly: random phases over a band, inverse FFT."""
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = np.where((f >= lo) & (f <= hi), 1.0, 0.0) * np.where(f > 0, (np.maximum(f, 1) / 1000) ** tilt, 0)
    # soft band edges
    spec *= np.clip((f - lo * 0.7) / (lo * 0.3 + 1e-9), 0, 1) * np.clip((hi * 1.3 - f) / (hi * 0.3), 0, 1) + 0
    x = np.fft.irfft(spec * np.exp(2j * np.pi * rng.random(len(f))), n)
    return x / np.abs(x).max()


def periodic_lfo(n, loop_s, cycles_list, amps):
    t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * c / loop_s * t + rng.random() * 6.28) for c, a in zip(cycles_list, amps))


def circular_reverb(x, tail_s=0.35, mix=0.25):
    n = len(x)
    k = int(tail_s * SR)
    ir = np.zeros(n)
    ir[:k] = rng.standard_normal(k) * np.exp(-np.arange(k) / (k / 5))
    wet = np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ir), n)
    return x + mix * wet / np.abs(wet).max() * np.abs(x).max()


def wind(loop_s=40):
    n = loop_s * SR
    low = periodic_noise(n, 25, 300, tilt=-1.0)
    air = periodic_noise(n, 250, 1400, tilt=-1.6)  # leaves rustle, kept dark (bright = hiss)
    gust = 0.55 + 0.45 * np.tanh(periodic_lfo(n, loop_s, [1, 2, 3, 5, 7], [0.6, 0.5, 0.35, 0.25, 0.15]))
    gust = np.clip(gust, 0.1, 1.0)
    return low * (0.45 + 0.4 * gust) + air * 0.55 * gust ** 2


def crickets(loop_s=20):
    n = loop_s * SR
    t = np.arange(n) / SR
    out = np.zeros(n)
    for carrier, period, pulses, amp in [(4500, 0.5, 3, 1.0), (4800, 0.625, 4, 0.7), (4250, 0.8, 3, 0.55),
                                         (5000, 0.4, 3, 0.4), (4650, 1.0, 4, 0.35)]:
        start = rng.random() * period
        env = np.zeros(n)
        for c in range(int(loop_s / period)):
            g = 0.75 + 0.25 * rng.random()
            for p in range(pulses):
                t0 = start + c * period + p * 0.032
                i0 = int(t0 * SR) % n
                k = int(0.018 * SR)
                idx = (i0 + np.arange(k)) % n
                env[idx] += g * np.sin(np.pi * np.arange(k) / k) ** 2
        out += amp * env * np.sin(2 * np.pi * carrier * t) * (1 + 0.15 * np.sin(2 * np.pi * 2 * carrier * t))
    return circular_reverb(out, 0.3, 0.3)


def cicadas(loop_s=20):
    n = loop_s * SR
    t = np.arange(n) / SR
    out = np.zeros(n)
    for centre, rate, amp in [(5200, 160, 1.0), (6100, 190, 0.6), (4700, 130, 0.45)]:
        band = periodic_noise(n, centre * 0.75, centre * 1.35)
        pulse = (0.5 + 0.5 * np.sin(2 * np.pi * round(rate * loop_s) / loop_s * t)) ** 3
        swell = np.clip(0.6 + 0.5 * periodic_lfo(n, loop_s, [1, 3, 4], [0.7, 0.4, 0.3]), 0.15, 1.0)
        out += amp * band * (0.35 + 0.65 * pulse) * swell
    return out


def tone(f0, f1, dur, vib=0.0, harm=0.12, curve=1.0, attack=0.15):
    """A whistle sweeping f0 -> f1 (curve shapes the sweep), soft attack/release."""
    k = int(dur * SR)
    u = np.linspace(0, 1, k)
    f = f0 + (f1 - f0) * u ** curve
    f *= 1 + vib * np.sin(2 * np.pi * 28 * u * dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    a = np.minimum(1, u / attack) * np.minimum(1, (1 - u) / 0.25) ** 1.5
    return a * (np.sin(ph) + harm * np.sin(2 * ph))


def phrase(parts):
    """parts: (gap_before_s, samples) -> one array."""
    out = [np.zeros(int(0.05 * SR))]
    for gap, x in parts:
        out += [np.zeros(int(gap * SR)), x]
    out.append(np.zeros(int(0.4 * SR)))
    return np.concatenate(out)


def birds():
    r = lambda a, b: a + (b - a) * rng.random()
    songs = []
    # 1 three rising tweets
    songs.append(phrase([(0.06, tone(r(2800, 3200), r(4300, 4800), 0.09)) for _ in range(3)]))
    # 2 fast trill
    songs.append(phrase([(0.012, tone(4200, 3600, 0.035, attack=0.3)) for _ in range(14)]))
    # 3 falling whistle, robin-like
    songs.append(phrase([(0, tone(5200, 3400, 0.22, vib=0.02)), (0.08, tone(4300, 3900, 0.12)),
                         (0.05, tone(3600, 4400, 0.1))]))
    # 4 two-tone "tee-oo"
    songs.append(phrase([(0, tone(4100, 4000, 0.16)), (0.03, tone(3200, 2900, 0.22))] * 2))
    # 5 chips then buzzy trill (sparrow-ish)
    songs.append(phrase([(0.09, tone(3800, 3300, 0.04)) for _ in range(3)] +
                        [(0.005, tone(3500, 3100, 0.025, harm=0.4)) for _ in range(10)]))
    # 6 warbled phrase
    songs.append(phrase([(0.02, tone(r(2800, 5000), r(2800, 5000), r(0.05, 0.11), vib=0.03)) for _ in range(9)]))
    # 7 single high "seee"
    songs.append(phrase([(0, tone(7200, 6900, 0.45, attack=0.4, harm=0.02))]))
    # 8 descending series (finch-like)
    songs.append(phrase([(0.025, tone(5000 - 180 * i, 4300 - 160 * i, 0.06)) for i in range(8)] +
                        [(0.05, tone(3000, 4600, 0.14))]))
    return [circular_reverb(np.concatenate([s, np.zeros(int(0.3 * SR))]), 0.25, 0.18) for s in songs]


def held_note(f_start, f_hold, f_end, dur, hook=0.025):
    """A level whistle: short upward hook f_start -> f_hold, held, drifting to f_end; soft edges,
    no ring-out (the coqui's notes are sustained, not bell-like)."""
    k = int(dur * SR)
    t = np.arange(k) / SR
    f = np.where(t < hook, f_start + (f_hold - f_start) * t / hook,
                 f_hold + (f_end - f_hold) * (t - hook) / max(1e-6, dur - hook))
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1, t / 0.012) * np.minimum(1, (dur - t) / 0.03)
    return env * (np.sin(ph) + 0.04 * np.sin(2 * ph))


def coqui(loop_s=20):
    """Coqui antillano chorus, measured from a reference recording (calls every ~1.5 s; two held
    notes ~200 and ~175 ms, 30 ms apart, ~3.5 then ~3.7 kHz, each with a short upward hook).
    The recording's faint steady distant-chorus tone is left out: as a pure tone it read as an
    unrelated hum. A near frog plus two farther ones,
    each on a steady beat dividing the loop; now and then a call with only the first note."""
    n = loop_s * SR
    t = np.arange(n) / SR
    out = np.zeros(n)
    frogs = [(loop_s / 13, 1.00, 1.0, 0.2), (loop_s / 11, 0.97, 0.38, 0.9), (loop_s / 9, 1.03, 0.22, 0.5)]
    for period, pitch, amp, start in frogs:
        n1 = held_note(3300 * pitch, 3490 * pitch, 3550 * pitch, 0.20)
        n2 = held_note(3500 * pitch, 3650 * pitch, 3700 * pitch, 0.175)
        for c in range(int(round(loop_s / period))):
            call = n1 if rng.random() < 0.15 else np.concatenate([n1, np.zeros(int(0.03 * SR)), n2])
            i0 = int((start + c * period) * SR)
            idx = (i0 + np.arange(len(call))) % n
            out[idx] += amp * (0.92 + 0.08 * rng.random()) * call
    return circular_reverb(out, 0.3, 0.18)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=ROOT.parent / "My_VR_tree" / "My_VR_tree" / "Assets" / "Environments" / "Audio")
    ap.add_argument("--spectrogram", type=Path, help="also save a spectrogram sheet (for checking)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clips = {"wind_loop": (wind(), 0.7), "crickets_loop": (crickets(), 0.6), "cicadas_loop": (cicadas(), 0.6),
             "coqui_loop": (coqui(), 0.45)}  # subtle
    for i, b in enumerate(birds(), 1):
        clips[f"bird_{i:02d}"] = (b, 0.7)
    for name, (x, peak) in clips.items():
        write_wav(args.out / f"{name}.wav", x, peak)
    print(f"{len(clips)} clips -> {args.out}")

    if args.spectrogram:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 4, figsize=(16, 10))
        for ax, (name, (x, _)) in zip(axes.flat, clips.items()):
            seg = x[: int(6 * SR)]
            ax.specgram(seg, NFFT=1024, Fs=SR, noverlap=768, cmap="magma")
            ax.set_ylim(0, 10000)
            ax.set_title(name, fontsize=9)
        for ax in list(axes.flat)[len(clips):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.spectrogram, dpi=70)


if __name__ == "__main__":
    main()
