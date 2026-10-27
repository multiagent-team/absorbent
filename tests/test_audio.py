"""Индексы контейнера, метаданные и обязательный выбор аудиодорожек."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from absorbent.audio import AudioError, AudioTrack, probe_audio_tracks, select_audio_tracks


def track(index: int, **kwargs) -> AudioTrack:
    return AudioTrack(index=index, title=kwargs.get("title"), language=kwargs.get("language"),
                      default=kwargs.get("default", False), channels=1,
                      start_time=kwargs.get("start_time", 0.0), offset=kwargs.get("offset", 0.0))


@pytest.fixture
def probe(monkeypatch):
    calls = []

    def install(data, returncode=0, stderr=""):
        def run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, returncode,
                                               stdout=json.dumps(data), stderr=stderr)
        monkeypatch.setattr("absorbent.audio.subprocess.run", run)
        return calls
    return install


def test_probe_keeps_absolute_indices_and_container_origin(probe, tmp_path):
    calls = probe({"format": {"start_time": "10.5"}, "streams": [
        {"index": 0, "codec_type": "video"},
        {"index": 2, "codec_type": "audio", "channels": 2, "start_time": "11.75",
         "tags": {"TITLE": "System audio", "language": "rus"}, "disposition": {"default": 1}},
        {"index": 4, "codec_type": "subtitle"},
        {"index": 5, "codec_type": "audio", "channels": 1, "start_time": "10.5"},
    ]})
    tracks = probe_audio_tracks(tmp_path / "video.mkv")
    assert tracks == [AudioTrack(2, "System audio", "rus", True, 2, 11.75, 1.25),
                      AudioTrack(5, None, None, False, 1, 10.5, 0.0)]
    assert "-show_streams" in calls[0] and "-show_format" in calls[0]


def test_missing_timestamps_and_pts_fallback(probe, tmp_path):
    probe({"format": {"start_time": "-3"}, "streams": [
        {"index": 1, "codec_type": "audio", "start_time": "N/A"},
        {"index": 2, "codec_type": "audio", "start_pts": "-2000", "time_base": "1/1000"},
        {"index": 3, "codec_type": "audio", "start_time": "NaN", "time_base": "0/0"},
    ]})
    tracks = probe_audio_tracks(tmp_path / "media")
    assert [(item.start_time, item.offset) for item in tracks] == [(-3, 0), (-2, 1), (-3, 0)]
    probe({"streams": [{"index": 0, "codec_type": "audio"}]})
    assert probe_audio_tracks(tmp_path / "media")[0].offset == 0


@pytest.mark.parametrize("time_base", ["1/0", "1/N/A", "N/A/1000", "1/NaN", None, ""])
def test_invalid_pts_time_base_falls_back_to_container_origin(probe, tmp_path, time_base):
    probe({"format": {"start_time": "4.5"}, "streams": [
        {"index": 2, "codec_type": "audio", "start_pts": "2000", "time_base": time_base},
    ]})
    item, = probe_audio_tracks(tmp_path / "media")
    assert (item.start_time, item.offset) == (4.5, 0.0)


@pytest.mark.parametrize("channels", [-1, True, "2", 1.5])
def test_invalid_channel_count_rejects_probe_instead_of_returning_partial_tracks(probe, tmp_path, channels):
    probe({"streams": [
        {"index": 0, "codec_type": "audio", "channels": 1},
        {"index": 2, "codec_type": "audio", "channels": channels},
    ]})
    with pytest.raises(AudioError):
        probe_audio_tracks(tmp_path / "media")


@pytest.mark.parametrize("data", [{}, {"streams": None}, {"streams": [
    {"index": "2", "codec_type": "audio"}]}, {"streams": [
    {"index": 1, "codec_type": "audio"}, {"index": 1, "codec_type": "audio"}]}])
def test_malformed_probe_is_error(probe, tmp_path, data):
    probe(data)
    with pytest.raises(AudioError, match="ffprobe"):
        probe_audio_tracks(tmp_path / "media")


def test_invalid_json_and_command_errors(monkeypatch, tmp_path, probe):
    probe({}, returncode=1, stderr="Invalid data found")
    with pytest.raises(AudioError, match="Invalid data found"):
        probe_audio_tracks(tmp_path / "media")
    monkeypatch.setattr("absorbent.audio.subprocess.run", lambda command, **kwargs:
                        subprocess.CompletedProcess(command, 0, stdout="not json", stderr=""))
    with pytest.raises(AudioError, match="ffprobe"):
        probe_audio_tracks(tmp_path / "media")
    def missing(*args, **kwargs):
        raise FileNotFoundError("ffprobe")
    monkeypatch.setattr("absorbent.audio.subprocess.run", missing)
    with pytest.raises(AudioError, match="ffprobe"):
        probe_audio_tracks(tmp_path / "media")


def test_single_automatic_multiple_explicit_even_when_default():
    first, second = track(1, default=True, title="Microphone", language="rus"), track(3)
    assert select_audio_tracks([second]) == [second]
    with pytest.raises(AudioError, match="--audio-track") as error:
        select_audio_tracks([first, second])
    message = str(error.value)
    assert "--list-audio-tracks" in message
    assert "1: title=Microphone, language=rus, default=1, channels=1" in message
    assert "3: title=—, language=—, default=0, channels=1" in message
    assert select_audio_tracks([first, second], [3, 1]) == [second, first]
    assert select_audio_tracks([first, second], [3]) == [second]


@pytest.mark.parametrize("indices", [[], [0], [1, 1], [True], [-1]])
def test_invalid_selection(indices):
    with pytest.raises(AudioError):
        select_audio_tracks([track(1), track(2)], indices)


@pytest.mark.parametrize("bindings", [{2: "Other"}, {1: ""}, {1: " \t"}, {1: None}, {True: "Name"}])
def test_invalid_speaker_bindings(bindings):
    with pytest.raises(AudioError):
        select_audio_tracks([track(1), track(2)], [1], bindings)


def test_binding_is_exact_and_title_does_not_become_participant():
    item = track(7, title="Combined desktop sound")
    assert select_audio_tracks([item], speakers={7: " Рюмин "}) == [item]
    assert item.title == "Combined desktop sound"


def test_no_audio_allows_empty_transcript_but_rejects_explicit_track(probe, tmp_path):
    probe({"streams": [{"index": 0, "codec_type": "video"}]})
    assert probe_audio_tracks(tmp_path / "silent.mp4") == []
    assert select_audio_tracks([]) == []
    with pytest.raises(AudioError):
        select_audio_tracks([], [1])
