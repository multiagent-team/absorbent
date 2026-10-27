"""Обнаружение и явный выбор аудиопотоков контейнера."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path


class AudioError(Exception):
    """Медиафайл нельзя прочитать или выбор аудиодорожек неоднозначен."""


@dataclass(frozen=True)
class AudioTrack:
    index: int
    title: str | None
    language: str | None
    default: bool
    channels: int
    start_time: float
    offset: float


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def probe_audio_tracks(path: Path) -> list[AudioTrack]:
    """Вернуть аудиопотоки с абсолютными индексами ffprobe.

    offset отсчитывается от format.start_time, а не от первого аудиопотока.
    Неизвестное начало потока совпадает с началом контейнера.
    """
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, text=True,
        )
    except OSError as exc:
        raise AudioError(f"не удалось запустить ffprobe: {exc}") from exc
    if proc.returncode:
        raise AudioError(f"ffprobe не прочитал {path}: {proc.stderr.strip()}")
    try:
        data = json.loads(proc.stdout)
        streams = data["streams"]
        if not isinstance(streams, list):
            raise ValueError("streams не является списком")
        origin = _number((data.get("format") or {}).get("start_time"))
        origin = origin if origin is not None else 0.0
        tracks = []
        for stream in streams:
            if stream.get("codec_type") != "audio":
                continue
            index = stream["index"]
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ValueError("некорректный индекс аудиопотока")
            start = _number(stream.get("start_time"))
            if start is None:
                pts = _number(stream.get("start_pts"))
                time_base = stream.get("time_base", "")
                if pts is not None and isinstance(time_base, str) and "/" in time_base:
                    numerator, denominator = time_base.split("/", 1)
                    num, den = _number(numerator), _number(denominator)
                    if num is not None and den:
                        start = _number(pts * num / den)
            start = start if start is not None else origin
            tags = {str(key).lower(): value for key, value in (stream.get("tags") or {}).items()}
            title = tags.get("title")
            language = tags.get("language")
            channels = stream.get("channels") or 0
            if not isinstance(channels, int) or isinstance(channels, bool) or channels < 0:
                raise ValueError("некорректное число каналов")
            tracks.append(AudioTrack(
                index=index,
                title=title if isinstance(title, str) and title else None,
                language=language if isinstance(language, str) and language else None,
                default=(stream.get("disposition") or {}).get("default") in (1, "1"),
                channels=channels, start_time=start, offset=start - origin,
            ))
        if len({track.index for track in tracks}) != len(tracks):
            raise ValueError("повторяющиеся индексы аудиопотоков")
        return tracks
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise AudioError(f"некорректный ответ ffprobe для {path}: {exc}") from exc


def select_audio_tracks(tracks: list[AudioTrack], indices: list[int] | None = None,
                        speakers: dict[int, str] | None = None) -> list[AudioTrack]:
    """Выбрать дорожки; несколько потоков требуют явного списка индексов."""
    if not tracks:
        if indices is not None or speakers:
            raise AudioError("в файле нет аудиодорожек для указанного выбора")
        return []
    available = {track.index: track for track in tracks}
    if indices is None:
        if len(tracks) != 1:
            choices = "\n".join(
                f"  {track.index}: title={track.title or '—'}, language={track.language or '—'}, "
                f"default={int(track.default)}, channels={track.channels}"
                for track in tracks
            )
            raise AudioError(
                "несколько аудиодорожек: явно выберите --audio-track INDEX "
                "(можно повторить); --list-audio-tracks показывает JSON.\n"
                f"Доступные дорожки:\n{choices}"
            )
        selected = list(tracks)
    else:
        if not indices:
            raise AudioError("не выбрана ни одна аудиодорожка")
        seen = set()
        selected = []
        for index in indices:
            if not isinstance(index, int) or isinstance(index, bool) or index not in available:
                raise AudioError(f"неизвестный индекс аудиодорожки: {index}")
            if index in seen:
                raise AudioError(f"повторный индекс аудиодорожки: {index}")
            seen.add(index)
            selected.append(available[index])
    selected_indices = {track.index for track in selected}
    for index, name in (speakers or {}).items():
        if not isinstance(index, int) or isinstance(index, bool) or index not in selected_indices:
            raise AudioError(f"имя участника задано для невыбранной дорожки: {index}")
        if not isinstance(name, str) or not name.strip():
            raise AudioError(f"пустое имя участника для дорожки {index}")
    return selected
