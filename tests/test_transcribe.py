"""Многодорожечный STT: временная шкала, участники и возобновляемый кэш."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from absorbent.audio import AudioError, AudioTrack, probe_audio_tracks
from absorbent.config import ConfigError, ModelSpec, Provider
from absorbent.events import Journal, stage
from absorbent.transcribe import STTError, _extract_audio, run_stt


PROVIDER = Provider(name="test", base_url="https://audio.example.test/v1")


def audio_track(index=1, offset=0.0, title=None, language=None):
    return AudioTrack(index, title, language, False, 1, offset, offset)


def spec(backend="whisper"):
    return ModelSpec(name="speech", backend=backend, whisper_model="tiny", model="voxtral")


@pytest.fixture
def media(tmp_path, monkeypatch):
    """Все dummy-файлы имеют явные подделки probe и извлечения, не production fallback."""
    source = tmp_path / "lecture.mkv"
    source.write_bytes(b"dummy media")
    state = {"source": source, "tracks": [audio_track()], "extractions": [], "duration": 10.0}
    monkeypatch.setattr("absorbent.transcribe.probe_audio_tracks", lambda path: state["tracks"])
    def extract(source, target, track):
        state["extractions"].append(track.index)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"dummy extracted audio")
    monkeypatch.setattr("absorbent.transcribe._extract_audio", extract)
    monkeypatch.setattr("absorbent.transcribe._audio_duration_seconds", lambda path: state["duration"])
    def run(backend="whisper", **kwargs):
        model = kwargs.pop("model", spec(backend))
        provider = kwargs.pop("provider", PROVIDER)
        language = kwargs.pop("language", "auto")
        return run_stt(model, provider, source, language, tmp_path / "transcript.json", tmp_path, **kwargs)
    state["run"] = run
    state["read"] = lambda: json.loads((tmp_path / "transcript.json").read_text())
    return state


@pytest.fixture(params=["whisper", "voxtral"])
def backend(request, fake_whisper, fake_openai):
    fake_whisper["segments"] = [{"start": 0, "end": 2, "text": " same words "}]
    fake_whisper["language"] = "ru"
    fake_openai.audio.transcriptions.payload = {
        "language": "ru", "segments": [{"start": 0, "end": 2, "text": " same words ", "speaker_id": "speaker_1"}],
    }
    return request.param


def calls(backend, fake_whisper, fake_openai):
    return fake_whisper["transcribe_calls"] if backend == "whisper" else fake_openai.audio.transcriptions.calls


def test_both_backends_use_extracted_selection_and_source(media, backend, fake_whisper, fake_openai, tmp_path):
    media["tracks"] = [audio_track(2, title="System audio", language="rus"), audio_track(5)]
    assert media["run"](backend, audio_tracks=[2]) == "ru"
    assert media["extractions"] == [2]
    segment = media["read"]()[0]
    assert segment["text"] == "same words"
    assert segment["source"] == {"stream_index": 2, "title": "System audio", "language": "rus"}
    assert segment["speaker"] == (None if backend == "whisper" else "stream:2:speaker_1")
    if backend == "whisper":
        call = fake_whisper["transcribe_calls"][0]
        assert Path(call["path"]).suffix == ".wav" and Path(call["path"]) != media["source"]
        assert call["language"] is None and call["beam_size"] == 5 and call["verbose"] is False
        assert len(fake_whisper["load_calls"]) == 1
    else:
        call = fake_openai.audio.transcriptions.calls[0]
        assert call["file"][0].endswith(".wav")
        assert call["response_format"] == "verbose_json"
        assert call["extra_body"] == {"diarize": True, "timestamp_granularities": "segment", "language": None}
    assert (tmp_path / "language.txt").read_text() == "ru"


def test_timeline_preserves_offsets_gaps_and_overlaps(media, backend, fake_whisper, fake_openai):
    media["tracks"] = [audio_track(2, 3), audio_track(7, 0)]
    fake_whisper["segments"] = [{"start": 0, "end": 6, "text": "same"},
                                {"start": 8, "end": 9, "text": "later"}]
    fake_openai.audio.transcriptions.payload["segments"] = [
        {"start": 0, "end": 6, "text": "same", "speaker_id": "speaker_1"},
        {"start": 8, "end": 9, "text": "later", "speaker_id": "speaker_1"},
    ]
    media["run"](backend, audio_tracks=[2, 7])
    data = media["read"]()
    assert [(row["start"], row["end"], row["source"]["stream_index"]) for row in data] == [
        (0, 6, 7), (3, 9, 2), (8, 9, 7), (11, 12, 2),
    ]
    assert [row["text"] for row in data].count("same") == 2
    if backend == "whisper":
        assert len(fake_whisper["load_calls"]) == 1
        assert len(fake_whisper["transcribe_calls"]) == 2
    else:
        assert {row["speaker"] for row in data} == {"stream:2:speaker_1", "stream:7:speaker_1"}


def test_identical_overlapping_words_are_not_deduplicated(media, backend):
    media["tracks"] = [audio_track(0), audio_track(1)]
    media["run"](backend, audio_tracks=[0, 1])
    assert [(row["start"], row["end"], row["text"]) for row in media["read"]()] == [
        (0, 2, "same words"), (0, 2, "same words"),
    ]


def test_explicit_track_bindings_override_all_diarization(media, backend, fake_openai):
    media["tracks"] = [audio_track(0, title="Not a participant"), audio_track(1)]
    fake_openai.audio.transcriptions.payload["segments"].append(
        {"start": 3, "end": 4, "text": "another voice", "speaker_id": "speaker_2"})
    media["run"](backend, audio_tracks=[0, 1], track_speakers={0: "Рюмин", 1: "Иван Михнович"})
    assert {(row["source"]["stream_index"], row["speaker"]) for row in media["read"]()} == {
        (0, "Рюмин"), (1, "Иван Михнович"),
    }


def test_numeric_zero_speaker_is_not_lost(media, fake_openai):
    fake_openai.audio.transcriptions.payload = {"segments": [{"start": 0, "end": 1, "text": "hi", "speaker_id": 0}]}
    media["run"]("voxtral")
    assert media["read"]()[0]["speaker"] == "stream:1:0"


def test_missing_selection_never_writes_transcript(media, tmp_path):
    media["tracks"] = [audio_track(0), audio_track(1)]
    with pytest.raises(AudioError):
        media["run"]()
    assert not (tmp_path / "transcript.json").exists()
    assert media["extractions"] == []


def test_no_audio_creates_empty_transcript_without_loading_a_model(media, monkeypatch):
    media["tracks"] = []
    def unexpected_model(spec):
        pytest.fail("no audio must not load a model")
    monkeypatch.setattr("absorbent.transcribe._load_whisper_model", unexpected_model)
    assert media["run"]() is None
    assert media["read"]() == []
    assert media["extractions"] == []


def test_legacy_output_cannot_bypass_selection(media, tmp_path):
    out = tmp_path / "transcript.json"
    out.write_text("[]")
    media["tracks"] = [audio_track(0), audio_track(1)]
    with pytest.raises(AudioError):
        media["run"]()
    assert out.read_text() == "[]"


def test_legacy_output_is_not_a_cache(media, backend, fake_whisper, fake_openai, tmp_path):
    (tmp_path / "transcript.json").write_text("[]")
    media["run"](backend)
    assert len(calls(backend, fake_whisper, fake_openai)) == 1
    assert media["read"]()[0]["text"] == "same words"


def test_valid_merged_cache_skips_backend_but_still_validates_selection(media, backend, fake_whisper, fake_openai, tmp_path):
    media["run"](backend)
    with Journal(tmp_path / "events.jsonl"), stage("stt"):
        assert media["run"](backend) == "ru"
    assert len(calls(backend, fake_whisper, fake_openai)) == 1
    assert media["extractions"] == [1]
    rows = [json.loads(row) for row in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert next(row for row in rows if row["event"] == "stage_end")["status"] == "skipped"
    with pytest.raises(AudioError):
        media["run"](backend, audio_tracks=[99])
    with pytest.raises(AudioError):
        media["run"](backend, track_speakers={3: "Wrong"})


@pytest.mark.parametrize("change", ["stat", "language", "model", "backend", "provider", "metadata"])
def test_stale_track_identity_requires_new_transcription(media, fake_whisper, fake_openai, change):
    fake_whisper["segments"] = [{"start": 0, "end": 1, "text": "old"}]
    fake_openai.audio.transcriptions.payload = {"segments": [{"start": 0, "end": 1, "text": "new"}]}
    media["run"]()
    kwargs = {}
    if change == "stat":
        media["source"].write_bytes(b"changed input media")
    elif change == "language":
        kwargs["language"] = "en"
    elif change == "model":
        kwargs["model"] = replace(spec(), whisper_model="other")
    elif change == "backend":
        kwargs["model"] = spec("voxtral")
    elif change == "provider":
        kwargs["provider"] = replace(PROVIDER, base_url="https://new.example.test")
    else:
        media["tracks"] = [replace(media["tracks"][0], title="changed metadata", offset=2)]
    media["run"](**kwargs)
    assert len(fake_whisper["transcribe_calls"]) + len(fake_openai.audio.transcriptions.calls) == 2


def test_selection_expansion_and_rebinding_reuse_paid_track_cache(media, backend, fake_whisper, fake_openai):
    media["tracks"] = [audio_track(0), audio_track(1)]
    media["run"](backend, audio_tracks=[0], track_speakers={0: "Old name"})
    media["run"](backend, audio_tracks=[0, 1], track_speakers={0: "Рюмин", 1: "Иван Михнович"})
    assert len(calls(backend, fake_whisper, fake_openai)) == 2
    assert media["extractions"] == [0, 1]
    assert [row["speaker"] for row in media["read"]()] == ["Рюмин", "Иван Михнович"]
    media["run"](backend, audio_tracks=[1])
    assert len(calls(backend, fake_whisper, fake_openai)) == 2
    assert [row["source"]["stream_index"] for row in media["read"]()] == [1]


def test_interrupted_run_resumes_completed_tracks(media, backend, fake_whisper, fake_openai, monkeypatch, tmp_path):
    import absorbent.transcribe as module

    media["tracks"] = [audio_track(0), audio_track(1)]
    name = "_whisper_transcribe" if backend == "whisper" else "_voxtral_transcribe"
    original = getattr(module, name)
    attempts = []
    def interrupted(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 2:
            raise STTError("interrupted")
        return original(*args, **kwargs)
    monkeypatch.setattr(module, name, interrupted)
    with pytest.raises(STTError, match="interrupted"):
        media["run"](backend, audio_tracks=[0, 1])
    assert not (tmp_path / "transcript.json").exists()
    assert len(list((tmp_path / "stt-tracks").glob("*.json"))) == 1
    monkeypatch.setattr(module, name, original)
    media["run"](backend, audio_tracks=[0, 1])
    assert len(calls(backend, fake_whisper, fake_openai)) == 2
    assert len(media["read"]()) == 2


@pytest.mark.parametrize("damage", ["missing", "invalid", "modified", "manifest"])
def test_damaged_merge_is_rebuilt_without_paid_work(media, backend, fake_whisper, fake_openai, tmp_path, damage):
    media["run"](backend)
    output = tmp_path / "transcript.json"
    if damage == "missing":
        output.unlink()
    elif damage == "invalid":
        output.write_text("[")
    elif damage == "modified":
        data = media["read"]()
        data[0]["text"] = "stale changed transcript"
        output.write_text(json.dumps(data))
    else:
        (tmp_path / "stt-cache.json").write_text("{broken")
    media["run"](backend)
    assert len(calls(backend, fake_whisper, fake_openai)) == 1
    assert media["read"]()[0]["text"] == "same words"


def test_partial_track_cache_is_not_reused(media, backend, fake_whisper, fake_openai, tmp_path):
    media["run"](backend)
    (tmp_path / "transcript.json").unlink()
    next((tmp_path / "stt-tracks").glob("*.json")).write_text('{"key": "partial"}')
    media["run"](backend)
    assert len(calls(backend, fake_whisper, fake_openai)) == 2


@pytest.mark.parametrize("segments", [
    None,
    [None],
    [{"start": 0, "end": 1, "text": 42}],
    [{"start": True, "end": 1, "text": "bad timestamp"}],
    [{"start": 0, "end": float("nan"), "text": "bad timestamp"}],
    [{"start": 0, "end": float("inf"), "text": "bad timestamp"}],
    [{"start": 2, "end": 1, "text": "reversed timestamps"}],
    [{"start": 0, "text": "missing timestamp"}],
    [{"start": 0, "end": 1, "text": "bad speaker", "speaker": []}],
])
def test_invalid_cached_segments_are_retranscribed(media, backend, fake_whisper, fake_openai, tmp_path, segments):
    media["run"](backend)
    output = tmp_path / "transcript.json"
    output.unlink()
    cache_path, = (tmp_path / "stt-tracks").glob("*.json")
    cached = json.loads(cache_path.read_text())
    cached["segments"] = segments
    cache_path.write_text(json.dumps(cached))

    media["run"](backend)

    assert len(calls(backend, fake_whisper, fake_openai)) == 2
    assert media["extractions"] == [1, 1]
    assert media["read"]()[0]["text"] == "same words"
    repaired = json.loads(cache_path.read_text())
    assert repaired["segments"][0]["text"] == "same words"
    media["run"](backend)
    assert len(calls(backend, fake_whisper, fake_openai)) == 2


def test_invalid_backend_timestamps_are_not_cached_and_can_be_retried(
    media, backend, fake_whisper, fake_openai, tmp_path,
):
    invalid = [{"start": 2, "end": 1, "text": "invalid interval"}]
    fake_whisper["segments"] = invalid
    fake_openai.audio.transcriptions.payload["segments"] = invalid
    with pytest.raises(STTError):
        media["run"](backend)
    assert not (tmp_path / "transcript.json").exists()
    assert not (tmp_path / "stt-cache.json").exists()
    assert not (tmp_path / "language.txt").exists()
    assert list((tmp_path / "stt-tracks").glob("*.json")) == []

    valid = [{"start": 0, "end": 1, "text": "recovered"}]
    fake_whisper["segments"] = valid
    fake_openai.audio.transcriptions.payload["segments"] = valid
    media["run"](backend)
    assert media["read"]()[0]["text"] == "recovered"
    assert len(calls(backend, fake_whisper, fake_openai)) == 2


def test_disappeared_source_cannot_reuse_or_overwrite_valid_cache(
    media, backend, fake_whisper, fake_openai, tmp_path,
):
    media["run"](backend)
    paths = [tmp_path / "transcript.json", tmp_path / "stt-cache.json",
             tmp_path / "language.txt", *sorted((tmp_path / "stt-tracks").glob("*.json"))]
    before = {path: path.read_bytes() for path in paths}
    media["source"].unlink()

    with pytest.raises(STTError):
        media["run"](backend)

    assert {path: path.read_bytes() for path in paths} == before
    assert media["extractions"] == [1]
    assert len(calls(backend, fake_whisper, fake_openai)) == 1


def test_force_repeats_all_selected_tracks(media, backend, fake_whisper, fake_openai):
    media["tracks"] = [audio_track(0), audio_track(1)]
    media["run"](backend, audio_tracks=[0, 1])
    media["run"](backend, audio_tracks=[0, 1], force=True)
    assert len(calls(backend, fake_whisper, fake_openai)) == 4


def test_silent_audio_is_distinct_from_missing_audio_and_clears_language(media, fake_whisper, tmp_path):
    (tmp_path / "language.txt").write_text("old")
    fake_whisper["segments"] = []
    assert media["run"]() is None
    assert media["read"]() == []
    assert not (tmp_path / "language.txt").exists()


def test_whisper_cpu_and_explicit_language(media, fake_whisper):
    fake_whisper["cuda"] = False
    media["run"](language="en")
    assert fake_whisper["load_calls"] == [("tiny", "cpu")]
    assert fake_whisper["transcribe_calls"][0]["language"] == "en"


def test_voxtral_fallback_and_explicit_language(media, fake_openai):
    fake_openai.audio.transcriptions.payload = {"text": " text without segments ", "segments": []}
    media["run"]("voxtral", language="ru")
    row = media["read"]()[0]
    assert (row["start"], row["end"], row["text"], row["speaker"]) == (0, 10, "text without segments", None)
    assert fake_openai.audio.transcriptions.calls[0]["extra_body"]["language"] == "ru"


def test_voxtral_discards_blank_segments_and_caches_silence(media, fake_openai, tmp_path):
    fake_openai.audio.transcriptions.payload = {"segments": [
        {"text": " \t", "start": "invalid", "end": "invalid", "speaker_id": "empty"},
        {"text": None},
        {},
    ]}
    (tmp_path / "language.txt").write_text("old")
    assert media["run"]("voxtral") is None
    assert media["read"]() == []
    assert not (tmp_path / "language.txt").exists()
    media["run"]("voxtral")
    assert len(fake_openai.audio.transcriptions.calls) == 1
    assert media["extractions"] == [1]


def test_voxtral_key_required(media, fake_openai, monkeypatch):
    monkeypatch.delenv("TEST_STT_KEY", raising=False)
    with pytest.raises(ConfigError, match="TEST_STT_KEY"):
        media["run"]("voxtral", provider=replace(PROVIDER, api_key_env="TEST_STT_KEY"))


def test_unknown_backend(media):
    with pytest.raises(STTError, match="bogus"):
        media["run"](model=replace(spec(), backend="bogus"))


def test_aggregate_progress_never_restarts_between_tracks(media, backend, fake_whisper, tmp_path, monkeypatch):
    monkeypatch.setattr("absorbent.events._PROGRESS_INTERVAL_SECONDS", 0.0)
    fake_whisper["frames"] = 100
    media["tracks"] = [audio_track(0), audio_track(1)]
    with Journal(tmp_path / "events.jsonl"), stage("stt"):
        media["run"](backend, audio_tracks=[0, 1])
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    progress = [row for row in rows if row["event"] == "stage_progress"]
    values = [row["completed"] for row in progress]
    assert values[0] == 0 and values[-1] == 20
    assert values == sorted(values)
    assert all(row["unit"] == "seconds" and row["total"] == 20 for row in progress)
    if backend == "voxtral":
        assert values == [0, 10, 20]


def test_disabled_whisper_progress_and_adapter_restoration(fake_whisper, monkeypatch, tmp_path):
    import sys
    from absorbent.transcribe import _whisper_progress

    monkeypatch.setattr("absorbent.events._PROGRESS_INTERVAL_SECONDS", 0.0)
    module = sys.modules["whisper.transcribe"]
    original = module.tqdm
    with Journal(tmp_path / "events.jsonl"), stage("stt"):
        with _whisper_progress(completed=5, total=20, duration=10):
            with module.tqdm.tqdm(total=1000, disable=True) as progress:
                progress.update(250)
    assert module.tqdm is original
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [row for row in rows if row["event"] == "stage_progress"][-1]["completed"] == 7.5
    with pytest.raises(RuntimeError), _whisper_progress():
        raise RuntimeError("failed")
    assert module.tqdm is original


@pytest.mark.parametrize("frame_total", [None, 1000])
def test_whisper_progress_without_duration_reports_frames_and_completes_known_total(
    fake_whisper, monkeypatch, tmp_path, frame_total,
):
    import sys
    from absorbent.transcribe import _whisper_progress

    monkeypatch.setattr("absorbent.events._PROGRESS_INTERVAL_SECONDS", 0.0)
    module = sys.modules["whisper.transcribe"]
    with Journal(tmp_path / "events.jsonl"), stage("stt"):
        with _whisper_progress():
            with module.tqdm.tqdm(total=frame_total, disable=True) as progress:
                progress.update(250)

    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    progress = [row for row in rows if row["event"] == "stage_progress"]
    assert [row["completed"] for row in progress] == (
        [0, 2.5] if frame_total is None else [0, 2.5, 10]
    )
    assert all(row["unit"] == "seconds" for row in progress)
    if frame_total is not None:
        assert all(row["total"] == 10 for row in progress)


def test_whisper_progress_caps_frame_overrun_at_track_duration(fake_whisper, monkeypatch, tmp_path):
    import sys
    from absorbent.transcribe import _whisper_progress

    monkeypatch.setattr("absorbent.events._PROGRESS_INTERVAL_SECONDS", 0.0)
    module = sys.modules["whisper.transcribe"]
    with Journal(tmp_path / "events.jsonl"), stage("stt"):
        with _whisper_progress(completed=5, total=20, duration=3):
            with module.tqdm.tqdm(total=1000, disable=True) as progress:
                progress.update(1000)
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    progress = [row for row in rows if row["event"] == "stage_progress"]
    assert [row["completed"] for row in progress] == [5, 8]
    assert all(row["total"] == 20 for row in progress)


def test_extraction_maps_absolute_index_and_preserves_pts(monkeypatch, tmp_path):
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
    monkeypatch.setattr("absorbent.transcribe.subprocess.run", run)
    _extract_audio(tmp_path / "media.mkv", tmp_path / "audio.wav", audio_track(7, 3))
    command = commands[0]
    assert command[command.index("-map") + 1] == "0:7"
    assert "-copyts" in command
    filters = command[command.index("-af") + 1]
    assert "asetpts=PTS-STARTPTS" in filters and "async=1" in filters and "first_pts=0" in filters


def test_media_command_errors_are_not_empty_success(monkeypatch, tmp_path):
    from absorbent.transcribe import _audio_duration_seconds

    monkeypatch.setattr("absorbent.transcribe.subprocess.run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 1, stdout="", stderr="bad input"))
    with pytest.raises(STTError, match="bad input"):
        _extract_audio(tmp_path / "in", tmp_path / "out", audio_track())
    with pytest.raises(STTError, match="bad input"):
        _audio_duration_seconds(tmp_path / "out")
    monkeypatch.setattr("absorbent.transcribe.subprocess.run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 0, stdout="NaN", stderr=""))
    with pytest.raises(STTError, match="длительность"):
        _audio_duration_seconds(tmp_path / "out")


@pytest.mark.parametrize("command", ["extract", "duration"])
def test_missing_media_executable_is_actionable_failure(monkeypatch, tmp_path, command):
    from absorbent.transcribe import _audio_duration_seconds

    monkeypatch.setenv("PATH", str(tmp_path / "no-executables"))
    target = tmp_path / "audio.wav"
    executable = "ffmpeg" if command == "extract" else "ffprobe"
    with pytest.raises(STTError, match=executable) as error:
        if command == "extract":
            _extract_audio(tmp_path / "media.mkv", target, audio_track())
        else:
            _audio_duration_seconds(target)
    assert isinstance(error.value.__cause__, FileNotFoundError)
    assert not target.exists()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg/ffprobe")
def test_real_extraction_preserves_delayed_start_and_internal_gap(tmp_path):
    """PTS с разрывом должны стать тишиной WAV, а не склеиться до STT."""
    source = tmp_path / "gaps.mka"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=0.8",
        "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=16000:duration=0.6",
        "-filter_complex", "[1:a]asetnsamples=n=160,aselect='lt(t,0.1)+gte(t,0.4)',asetpts=PTS+0.2/TB[late]",
        "-map", "0:a", "-map", "[late]", "-c:a", "pcm_s16le", str(source),
    ], check=True, capture_output=True)
    tracks = probe_audio_tracks(source)
    assert len(tracks) == 2
    assert tracks[1].offset == pytest.approx(0.2, abs=0.002)
    target = tmp_path / "late.wav"
    _extract_audio(source, target, tracks[1])
    with wave.open(str(target), "rb") as audio:
        rate = audio.getframerate()
        samples = struct.unpack("<" + "h" * audio.getnframes(), audio.readframes(audio.getnframes()))
    assert len(samples) / rate == pytest.approx(0.6, abs=0.02)
    def energy(start, end):
        section = samples[int(start * rate):int(end * rate)]
        return sum(value * value for value in section) / len(section)
    assert energy(0.02, 0.08) > 10000
    assert energy(0.2, 0.3) < 1
    assert energy(0.45, 0.55) > 10000
