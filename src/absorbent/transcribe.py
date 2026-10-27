"""Распознавание выбранных аудиопотоков на общей временной шкале."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from absorbent.api import create_client
from absorbent.audio import AudioTrack, probe_audio_tracks, select_audio_tracks
from absorbent.config import ModelSpec, Provider, api_key_from
from absorbent.events import api_call, current_journal, report_progress, skip_stage


class STTError(Exception):
    """Ошибка этапа распознавания речи."""


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _read_cache(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _valid_segments(segments: object) -> bool:
    if not isinstance(segments, list):
        return False
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            return False
        start, end = segment.get("start"), segment.get("end")
        if not all(isinstance(value, (float, int)) and not isinstance(value, bool)
                   and math.isfinite(value) for value in (start, end)) or end < start:
            return False
        if segment.get("speaker") is not None and not isinstance(segment["speaker"], (str, int)):
            return False
    return True


@contextmanager
def _whisper_progress(completed: float = 0.0, total: float | None = None,
                      duration: float | None = None) -> Iterator[None]:
    """Перевести кадры внутреннего tqdm Whisper в общий прогресс дорожек."""
    if current_journal() is None:
        yield
        return
    import tqdm as tqdm_module
    from whisper.audio import HOP_LENGTH, SAMPLE_RATE

    seconds_per_frame = HOP_LENGTH / SAMPLE_RATE
    whisper_transcribe = importlib.import_module("whisper.transcribe")
    state: dict[str, float | None] = {"total": None}

    class _RecordingTqdm(tqdm_module.tqdm):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._processed_frames = 0
            state["total"] = self.total * seconds_per_frame if self.total else None
            report_progress("seconds", completed, total or state["total"], force=True)

        def update(self, n: float = 1) -> None:
            # disable=True не обновляет tqdm.n, но Whisper продолжает обработку.
            self._processed_frames += n
            super().update(n)
            seconds = self._processed_frames * seconds_per_frame
            if duration is not None:
                seconds = min(seconds, duration)
            report_progress("seconds", completed + seconds, total or state["total"])

    class _TqdmShim:
        tqdm = _RecordingTqdm

    previous = whisper_transcribe.tqdm
    whisper_transcribe.tqdm = _TqdmShim
    try:
        yield
    finally:
        whisper_transcribe.tqdm = previous
    if state["total"] is not None and total is None:
        report_progress("seconds", completed + state["total"], state["total"], force=True)


def _load_whisper_model(spec: ModelSpec):
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper.load_model(spec.whisper_model, device=device)


def _whisper_transcribe(model, audio_path: Path, language: str, *, completed: float,
                        total: float, duration: float) -> tuple[list[dict], str | None]:
    with _whisper_progress(completed, total, duration):
        result = model.transcribe(
            str(audio_path), language=(None if language == "auto" else language),
            beam_size=5, verbose=False,
        )
    segments = [
        {"start": float(seg["start"]), "end": float(seg["end"]),
         "text": seg["text"].strip(), "speaker": None}
        for seg in result["segments"] if seg["text"].strip()
    ]
    return segments, result.get("language") or None


def _audio_duration_seconds(audio_path: Path) -> float:
    proc = _media_command(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=noprint_wrappers=1:nokey=1", str(audio_path)],
    )
    try:
        duration = float(proc.stdout.strip())
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("длительность должна быть положительной")
        return duration
    except ValueError as exc:
        raise STTError(f"ffprobe не определил длительность {audio_path}") from exc


def _media_command(command: list[str]) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        raise STTError(f"не удалось запустить {command[0]}: {exc}") from exc
    if proc.returncode:
        raise STTError(f"{command[0]}: {proc.stderr.strip()}")
    return proc


def _extract_audio(input_path: Path, audio_path: Path, track: AudioTrack) -> None:
    """Извлечь ровно выбранный поток, сохранив разрывы его временной шкалы.

    copyts оставляет исходные PTS; asetpts убирает только начало потока.
    aresample заполняет внутренние разрывы тишиной, не склеивая реплики.
    Внешнее смещение track.offset прибавляется к сегментам при слиянии.
    """
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    _media_command([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-copyts", "-i", str(input_path),
        "-map", f"0:{track.index}", "-vn", "-af",
        "asetpts=PTS-STARTPTS,aresample=16000:async=1:first_pts=0:min_hard_comp=0",
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(audio_path),
    ])


def _voxtral_transcribe(spec: ModelSpec, provider: Provider, audio_path: Path, language: str,
                        duration: float) -> tuple[list[dict], str | None]:
    """Запросить независимую диаризацию выбранного потока у Mistral."""
    api_key = api_key_from(provider)
    extra_headers = {"X-Api-Key": api_key} if api_key else {}
    client = create_client(provider)
    with open(audio_path, "rb") as audio_file, api_call("stt", provider.name, spec.api_model):
        raw = client.audio.transcriptions.with_raw_response.create(
            model=spec.api_model,
            file=(audio_path.name, audio_file, "audio/wav"),
            response_format="verbose_json", extra_headers=extra_headers,
            extra_body={"diarize": True, "timestamp_granularities": "segment",
                        "language": (None if language == "auto" else language)},
        )
    data = raw.http_response.json()
    segments = []
    for seg in data.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = seg.get("speaker_id")
        if speaker is None:
            speaker = seg.get("speaker")
        segments.append({"start": float(seg.get("start", 0.0)), "end": float(seg.get("end", 0.0)),
                         "text": text, "speaker": speaker})
    if not segments and (data.get("text") or "").strip():
        segments.append({"start": 0.0, "end": duration, "text": data["text"].strip(), "speaker": None})
    return segments, data.get("language") or None


def run_stt(spec: ModelSpec, provider: Provider, input_path: Path, language: str, out_json: Path,
            work_dir: Path, force: bool = False, *, audio_tracks: list[int] | None = None,
            track_speakers: dict[int, str] | None = None) -> str | None:
    """Распознать выбранные потоки независимо и слить без удаления перекрытий.

    Кэш дорожки хранит исходные локальные сегменты до привязки имён, поэтому
    смена выбора или участников не повторяет оплаченные запросы. Кэш слияния
    проверяет входной файл, параметры, метаданные потоков и содержимое результата.
    Старый transcript.json без соответствующего манифеста кэшем не считается.
    """
    selected = select_audio_tracks(probe_audio_tracks(input_path), audio_tracks, track_speakers)
    if spec.backend not in ("whisper", "voxtral"):
        raise STTError(f"неизвестный backend распознавания: '{spec.backend}'")
    try:
        stat = input_path.stat()
    except OSError as exc:
        raise STTError(f"не удалось прочитать {input_path}: {exc}") from exc
    identity = {
        "version": 1, "input": str(input_path.resolve()), "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
        "backend": spec.backend, "model": spec.whisper_model if spec.backend == "whisper" else spec.api_model,
        "provider": provider.name, "base_url": provider.base_url, "language": language,
    }
    bindings = track_speakers or {}
    keys = [_digest({**identity, "track": asdict(track)}) for track in selected]
    merged_key = _digest({"tracks": keys, "bindings": sorted(bindings.items())})
    manifest_path = work_dir / "stt-cache.json"
    manifest = None if force else _read_cache(manifest_path)
    if manifest and manifest.get("key") == merged_key:
        try:
            segments = json.loads(out_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            segments = None
        if _valid_segments(segments) and _digest(segments) == manifest.get("transcript_hash"):
            skip_stage()
            return manifest.get("language")

    work_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for track, key in zip(selected, keys):
        cache_path = work_dir / "stt-tracks" / f"{key}.json"
        cached = None if force else _read_cache(cache_path)
        if cached and (cached.get("key") != key or not _valid_segments(cached.get("segments"))
                       or not isinstance(cached.get("duration"), (float, int))
                       or not math.isfinite(cached["duration"]) or cached["duration"] <= 0
                       or (cached.get("language") is not None and not isinstance(cached["language"], str))):
            cached = None
        audio_path = work_dir / "stt-tracks" / f"{key}.wav"
        if cached is None:
            _extract_audio(input_path, audio_path, track)
            duration = _audio_duration_seconds(audio_path)
        else:
            duration = cached["duration"]
        jobs.append((track, key, cache_path, audio_path, duration, cached))

    total = sum(job[4] for job in jobs)
    completed = 0.0
    report_progress("seconds", completed, total, force=True)
    model = None
    merged = []
    languages = []
    for track, key, cache_path, audio_path, duration, cached in jobs:
        if cached is not None:
            segments, detected = cached["segments"], cached.get("language")
        else:
            if spec.backend == "whisper":
                if model is None:
                    model = _load_whisper_model(spec)
                segments, detected = _whisper_transcribe(
                    model, audio_path, language, completed=completed, total=total, duration=duration,
                )
            else:
                segments, detected = _voxtral_transcribe(spec, provider, audio_path, language, duration)
            if not _valid_segments(segments):
                raise STTError(f"некорректные сегменты распознавания дорожки {track.index}")
            _write_json(cache_path, {"key": key, "segments": segments, "language": detected, "duration": duration})
        if detected:
            languages.append(detected)
        source = {"stream_index": track.index, "title": track.title, "language": track.language}
        for segment in segments:
            speaker = segment.get("speaker")
            if track.index in bindings:
                speaker = bindings[track.index]
            elif speaker is not None:
                speaker = f"stream:{track.index}:{speaker}"
            merged.append({**segment, "start": segment["start"] + track.offset,
                           "end": segment["end"] + track.offset, "speaker": speaker, "source": source})
        completed += duration
        report_progress("seconds", completed, total, force=True)
    # Стабильная сортировка сохраняет все реплики, включая полностью совпавшие.
    merged.sort(key=lambda segment: (segment["start"], segment["end"], segment["source"]["stream_index"]))
    detected = languages[0] if languages and len(set(languages)) == 1 else None
    _write_json(out_json, merged)
    lang_file = work_dir / "language.txt"
    if detected:
        lang_file.write_text(detected, encoding="utf-8")
    elif lang_file.exists():
        lang_file.unlink()
    _write_json(manifest_path, {"key": merged_key, "transcript_hash": _digest(merged), "language": detected})
    return detected
