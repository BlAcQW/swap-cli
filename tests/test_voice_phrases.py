"""Phrase segmenter: synthetic audio in, phrases out.

What matters to the customer: words aren't clipped (pre-roll), silence isn't
sent (it costs money), coughs/clicks aren't sent, nothing exceeds the server's
maximum, and a room that gets noisier doesn't make us stream noise forever.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from voice_fakes import RATE, concat, room, speech  # noqa: E402

from swap_cli.voice_phrases import (  # noqa: E402
    Phrase,
    PhraseSegmenter,
    SegmenterConfig,
    as_int16,
    frame_dbfs,
)


def _run(samples: np.ndarray, config: SegmenterConfig | None = None, chunk: int = 320,
         flush: bool = False) -> list[Phrase]:
    seg = PhraseSegmenter(config)
    out: list[Phrase] = []
    for i in range(0, len(samples), chunk):
        out.extend(seg.push(samples[i : i + chunk]))
    if flush:
        out.extend(seg.flush())
    return out


def test_one_utterance_becomes_one_phrase_with_preroll_and_short_tail() -> None:
    audio = concat(room(1.0), speech(1.0), room(1.0))
    phrases = _run(audio)
    assert len(phrases) == 1
    phrase = phrases[0]
    # 1 s of speech + ≤0.2 s pre-roll + ≤0.1 s tail (+ one 20 ms frame of slack).
    assert 1.0 <= phrase.duration <= 1.0 + 0.2 + 0.1 + 0.02
    # The loud part is all in there, and the phrase starts quiet (pre-roll).
    assert int(np.abs(phrase.samples).max()) >= 7000
    assert frame_dbfs(phrase.samples[:160]) < -40
    assert phrase.sample_rate == RATE


def test_pre_roll_keeps_audio_from_before_the_trigger() -> None:
    audio = concat(room(1.0), speech(0.8), room(1.0))
    phrase = _run(audio)[0]
    loud = np.flatnonzero(np.abs(phrase.samples) > 1000)
    lead_in = loud[0] / RATE
    assert 0.15 <= lead_in <= 0.25  # ~200 ms of room before the first word


def test_trailing_silence_is_trimmed_so_it_is_not_charged() -> None:
    audio = concat(room(1.0), speech(1.0), room(2.0))
    phrase = _run(audio)[0]
    loud = np.flatnonzero(np.abs(phrase.samples) > 1000)
    tail = (len(phrase.samples) - loud[-1]) / RATE
    assert tail <= 0.12


def test_two_utterances_split_by_a_pause_are_two_phrases() -> None:
    audio = concat(room(1.0), speech(0.8), room(0.6), speech(0.6, freq=300), room(1.0))
    phrases = _run(audio)
    assert len(phrases) == 2
    assert phrases[0].duration > phrases[1].duration


def test_a_short_gap_inside_a_sentence_does_not_split_it() -> None:
    audio = concat(room(1.0), speech(0.6), room(0.2), speech(0.6), room(1.0))
    phrases = _run(audio)
    assert len(phrases) == 1
    assert phrases[0].duration >= 1.4


def test_blips_shorter_than_the_minimum_are_dropped() -> None:
    audio = concat(room(1.0), speech(0.1), room(1.0), speech(0.2), room(1.0))
    assert _run(audio) == []


def test_minimum_comes_from_the_server_config() -> None:
    audio = concat(room(1.0), speech(0.25), room(1.0))
    assert len(_run(audio, SegmenterConfig(min_phrase_s=0.2))) == 1
    assert _run(audio, SegmenterConfig(min_phrase_s=0.3)) == []


def test_silence_alone_produces_nothing() -> None:
    assert _run(room(5.0)) == []
    assert _run(np.zeros(RATE * 3, dtype=np.int16)) == []


def test_long_speech_is_cut_below_the_maximum_and_nothing_is_lost() -> None:
    config = SegmenterConfig(max_phrase_s=3.0)
    # 7 s of continuous speech with a dip every second (like breaths).
    parts = [room(1.0)]
    for _ in range(7):
        parts += [speech(0.9), room(0.1, level=300)]
    parts.append(room(1.0))
    audio = concat(*parts)
    phrases = _run(audio, config)
    assert len(phrases) >= 3
    for phrase in phrases:
        assert phrase.duration <= 3.0 - config.max_margin_s + 1e-9
    sent_loud = sum(int((np.abs(p.samples) > 1000).sum()) for p in phrases)
    spoken_loud = int((np.abs(audio) > 1000).sum())
    assert sent_loud >= 0.99 * spoken_loud  # every word made it into some phrase


def test_cut_lands_on_a_quiet_frame_when_there_is_one() -> None:
    config = SegmenterConfig(max_phrase_s=2.0)
    # Dip at ~1.3-1.4 s into the speech: inside the last second before 1.9 s.
    audio = concat(room(1.0), speech(1.3), room(0.1, level=200), speech(1.5), room(1.0))
    first = _run(audio, config)[0]
    # The first phrase ends in the dip, not mid-tone.
    assert frame_dbfs(first.samples[-320:]) < -40


def test_max_phrase_with_no_quiet_point_is_still_capped() -> None:
    config = SegmenterConfig(max_phrase_s=2.0)
    phrases = _run(concat(room(1.0), speech(5.0), room(1.0)), config)
    assert len(phrases) >= 2
    assert all(p.duration <= 1.9 + 1e-9 for p in phrases)


def test_flush_emits_the_open_phrase_and_drops_partial_frames() -> None:
    seg = PhraseSegmenter()
    assert seg.push(concat(room(1.0), speech(0.7))) == []
    assert seg.in_phrase
    seg.push(np.zeros(100, dtype=np.int16))  # partial frame stays in carry
    phrases = seg.flush()
    assert len(phrases) == 1 and not seg.in_phrase
    assert seg.flush() == []


def test_chunk_size_does_not_change_the_result() -> None:
    audio = concat(room(1.0), speech(0.9), room(0.7), speech(0.5), room(1.0))
    a = _run(audio, chunk=320)
    b = _run(audio, chunk=1234)
    c = _run(audio, chunk=48)
    assert [len(p.samples) for p in a] == [len(p.samples) for p in b] == [len(p.samples) for p in c]


def test_noise_floor_learns_a_louder_room_and_stops_streaming_noise() -> None:
    """A fan switches on: at most a short burst is sent, then the floor adapts."""
    rng = np.random.default_rng(1)
    fan = np.clip(rng.normal(0, 600, RATE * 8), -32768, 32767).astype(np.int16)
    phrases = _run(concat(room(1.0), fan, speech(0.0)))
    assert sum(p.duration for p in phrases) < 4.0
    seg = PhraseSegmenter()
    seg.push(concat(room(1.0), fan))
    assert seg.noise_floor_dbfs is not None and seg.noise_floor_dbfs > -45


def test_speech_in_a_noisy_room_is_still_found() -> None:
    rng = np.random.default_rng(2)
    noise = lambda s: np.clip(rng.normal(0, 300, int(RATE * s)), -32768, 32767)  # noqa: E731
    audio = concat(noise(2.0), speech(1.0, amp=9000) + noise(1.0), noise(1.5))
    phrases = _run(audio)
    assert len(phrases) == 1
    assert 0.9 <= phrases[0].duration <= 1.5


def test_calibration_does_not_mistake_early_speech_for_the_room() -> None:
    """Talking from the first instant: the floor uses the quiet end of what it
    heard, so speech after the first pause is still detected."""
    audio = concat(speech(0.5), room(0.6), speech(0.8), room(1.0))
    phrases = _run(audio)
    assert len(phrases) >= 1
    assert any(p.duration >= 0.8 for p in phrases)


def test_phrase_bytes_are_signed_16_bit_little_endian() -> None:
    phrase = Phrase(np.array([1, -2, 300], dtype=np.int16), RATE)
    assert phrase.to_bytes() == b"\x01\x00\xfe\xff\x2c\x01"
    assert phrase.duration == pytest.approx(3 / RATE)


def test_as_int16_accepts_bytes_floats_and_ints() -> None:
    assert as_int16(b"\x01\x00\xff\xff").tolist() == [1, -1]
    assert as_int16(np.array([0.5, -1.0, 2.0])).tolist() == [16383, -32767, 32767]
    assert as_int16(np.array([[3], [4]], dtype=np.int32)).tolist() == [3, 4]


def test_frame_level_of_silence_and_full_scale() -> None:
    assert frame_dbfs(np.zeros(320, dtype=np.int16)) == -100.0
    assert frame_dbfs(np.zeros(0, dtype=np.int16)) == -100.0
    assert frame_dbfs(np.full(320, 32767, dtype=np.int16)) == pytest.approx(0.0, abs=0.01)


def test_config_frame_maths() -> None:
    config = SegmenterConfig(sample_rate=16_000, frame_ms=20)
    assert config.frame_samples == 320
    assert config.frame_s == pytest.approx(0.02)
    assert config.frames(0.4) == 20
