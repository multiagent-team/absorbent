"""Тесты CLI: разбор аргументов, коды выхода, обработка директорий, ошибки."""

from __future__ import annotations

import json
import shutil
import sys
import wave
from pathlib import Path

import pytest

from absorbent.cli import build_parser, collect_inputs, main
from absorbent.config import ConfigError


def _write_config(tmp_path: Path) -> Path:
    """Конфигурация с одной моделью в каждой категории и без ключей API."""
    config = tmp_path / "config.yaml"
    config.write_text(
        "providers:\n  p: {base_url: u, api_key_env: ''}\n"
        "stt:\n  s: {backend: whisper, whisper_model: tiny, default: true}\n"
        "vision:\n  v: {provider: p, default: true}\n"
        "llm:\n  l: {provider: p, default: true}\n",
        encoding="utf-8",
    )
    return config


class TestCollectInputs:
    def test_single_file(self, tmp_path: Path) -> None:
        video = tmp_path / "a.mp4"
        video.write_bytes(b"x")
        assert collect_inputs(str(video)) == [video]

    def test_directory_filters_and_sorts(self, tmp_path: Path) -> None:
        (tmp_path / "b.mkv").write_bytes(b"x")
        (tmp_path / "a.mp4").write_bytes(b"x")
        (tmp_path / "notes.txt").write_bytes(b"x")  # не медиа.
        result = collect_inputs(str(tmp_path))
        assert [p.name for p in result] == ["a.mp4", "b.mkv"]

    def test_directory_supports_audio_extensions(self, tmp_path: Path) -> None:
        for ext in (".mp3", ".wav", ".opus"):
            (tmp_path / f"x{ext}").write_bytes(b"x")
        result = collect_inputs(str(tmp_path))
        assert len(result) == 3

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="не существует"):
            collect_inputs(str(tmp_path / "nope.mp4"))

    def test_empty_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="не найдено медиафайлов"):
            collect_inputs(str(tmp_path))



class TestParser:

    def test_input_is_optional(self) -> None:
        """Без позиционного аргумента парсер не падает: вход спросит мастер."""
        assert build_parser().parse_args([]).input is None

    def test_explicit_values(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "in.mkv", "--config", "c.yaml", "--stt", "x", "--vision-model", "v",
            "--llm-model", "l", "--language", "ru", "--output-language", "en",
            "--fps", "2", "--hash-threshold", "5",
            "--min-scene-seconds", "2",
            "--output-dir", "out", "--force", "--skip-render", "--flat",
            "--slides", "deck.pdf", "--slides-dpi", "300",
        ])
        assert args.language == "ru" and args.output_language == "en"
        assert args.fps == 2.0 and args.hash_threshold == 5
        assert args.min_scene_seconds == 2.0
        assert args.skip_render is True
        assert args.stt == "x" and args.output_dir == "out" and args.force is True
        assert args.flat is True
        assert args.slides == ["deck.pdf"] and args.slides_dpi == 300

    def test_slides_flag_accumulates(self) -> None:
        args = build_parser().parse_args(["in.mp4", "--slides", "a.pdf",
                                          "--slides", "b.pptx"])
        assert args.slides == ["a.pdf", "b.pptx"]

    @pytest.mark.parametrize(("raw", "expected"), [
        ("0=Рюмин", (0, "Рюмин")),
        ("02=  Анна Петрова  ", (2, "Анна Петрова")),
        ("3=Группа A=B", (3, "Группа A=B")),
    ])
    def test_track_speaker_preserves_name_and_absolute_index(self, raw: str,
                                                            expected: tuple[int, str]) -> None:
        args = build_parser().parse_args(["lecture.mkv", f"--track-speaker={raw}"])
        assert args.track_speaker == [expected]

    @pytest.mark.parametrize("raw", [
        "0", "=Анна", "-1=Анна", "1.5=Анна", "one=Анна", " 1=Анна", "1=", "1= \t",
    ])
    def test_invalid_track_speaker_is_usage_error(self, raw: str,
                                                 capsys: pytest.CaptureFixture) -> None:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["lecture.mkv", f"--track-speaker={raw}"])
        assert exc.value.code == 2
        assert "--track-speaker" in capsys.readouterr().err

    def test_bad_language_rejected(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["in.mp4", "--language", "fr"])

    def test_bad_output_language_rejected(self) -> None:
        with pytest.raises(SystemExit):
            build_parser().parse_args(["in.mp4", "--output-language", "fr"])

    def test_missing_input_exits_2(self, capsys: pytest.CaptureFixture) -> None:
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code == 2


class TestListAudioTracks:
    @pytest.mark.skipif(shutil.which("ffprobe") is None, reason="нужен ffprobe")
    def test_real_wav_is_listed_without_configuration(self, tmp_path: Path,
                                                     capsys: pytest.CaptureFixture) -> None:
        audio_path = tmp_path / "лекция.wav"
        with wave.open(str(audio_path), "wb") as audio:
            audio.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0\0\0\0" * 1600)

        code = main([str(audio_path), "--list-audio-tracks",
                     "--config", str(tmp_path / "missing-config.yaml")])

        assert code == 0
        captured = capsys.readouterr()
        assert captured.err == ""
        tracks = json.loads(captured.out)
        assert len(tracks) == 1
        assert tracks[0]["index"] == 0
        assert tracks[0]["channels"] == 2
        assert tracks[0]["start_time"] == pytest.approx(0)
        assert tracks[0]["offset"] == pytest.approx(0)

    @pytest.mark.parametrize("input_kind", ["omitted", "missing", "directory"])
    def test_requires_one_existing_file(self, input_kind: str, tmp_path: Path,
                                       capsys: pytest.CaptureFixture) -> None:
        inputs = {
            "omitted": [],
            "missing": [str(tmp_path / "missing.wav")],
            "directory": [str(tmp_path)],
        }
        code = main([*inputs[input_kind], "--list-audio-tracks",
                     "--config", str(tmp_path / "missing-config.yaml")])

        assert code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "--list-audio-tracks" in captured.err
        assert "missing-config.yaml" not in captured.err

    @pytest.mark.skipif(shutil.which("ffprobe") is None, reason="нужен ffprobe")
    def test_unreadable_media_reports_probe_failure(self, tmp_path: Path,
                                                   capsys: pytest.CaptureFixture) -> None:
        audio_path = tmp_path / "broken.wav"
        audio_path.write_bytes(b"not an audio file")

        code = main([str(audio_path), "--list-audio-tracks",
                     "--config", str(tmp_path / "missing-config.yaml")])

        assert code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "ffprobe" in captured.err
        assert audio_path.name in captured.err
        assert "missing-config.yaml" not in captured.err


class TestMain:
    @pytest.mark.parametrize("second_name", ["Анна", "Борис"])
    def test_duplicate_track_speaker_rejected_before_processing(self, second_name: str,
                                                               tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture) -> None:
        video = tmp_path / "lecture.mkv"
        video.write_bytes(b"media")
        config = _write_config(tmp_path)
        journal = tmp_path / "events.jsonl"

        def unexpected_process(*args, **kwargs):
            pytest.fail("Конвейер не должен запускаться при неоднозначной привязке.")

        monkeypatch.setattr("absorbent.pipeline.process_file", unexpected_process)
        code = main([str(video), "--config", str(config), "--audio-track", "0",
                     "--track-speaker", "0=Анна", "--track-speaker", f"0={second_name}",
                     "--journal", str(journal)])

        assert code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err
        assert not journal.exists()

    def test_no_input_without_terminal_exits_2(self, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture) -> None:
        """Без TTY мастер не запускается: ошибка и код 2 вместо зависания на вводе."""
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        with pytest.raises(SystemExit) as exc:
            main([])
        assert exc.value.code == 2
        assert "мастер доступен только в терминале" in capsys.readouterr().err

    def test_wizard_arguments_run_pipeline(self, tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
        """Мастер возвращает argv; main разбирает его и запускает конвейер."""
        video = tmp_path / "lec.mp4"
        video.write_bytes(b"x")
        deck = tmp_path / "deck.pdf"
        deck.write_bytes(b"%PDF")
        seen: dict = {}

        def _fake_process(input_path, cfg, args):
            seen["input"] = input_path
            seen["flat"] = args.flat
            seen["slides"] = args.slides
            seen["slides_dpi"] = args.slides_dpi
            return input_path.with_name("lec.md")

        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("absorbent.wizard.run_wizard",
                            lambda cfg, config: [str(video), "--config", str(config), "--flat",
                                                 "--slides", str(deck), "--slides-dpi", "300"])
        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        assert main([]) == 0
        assert seen["input"] == video
        assert seen["flat"] is True
        assert seen["slides"] == [deck]  # слайды развёрнуты в пути до конвейера.
        assert seen["slides_dpi"] == 300

    def test_wizard_cancel_exits_130(self, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture) -> None:
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("absorbent.wizard.run_wizard", lambda cfg, config: None)
        assert main([]) == 130
        assert "отменено" in capsys.readouterr().err

    def test_slides_are_resolved_before_pipeline(self, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
        """Каталог в --slides разворачивается в файлы презентаций."""
        video = tmp_path / "lec.mp4"
        video.write_bytes(b"x")
        slides_dir = tmp_path / "slides"
        slides_dir.mkdir()
        (slides_dir / "b.pdf").write_bytes(b"%PDF")
        (slides_dir / "a.pdf").write_bytes(b"%PDF")
        (slides_dir / "notes.txt").write_bytes(b"x")
        config = _write_config(tmp_path)
        seen: dict = {}

        def _fake_process(input_path, cfg, args):
            seen["slides"] = args.slides
            return input_path.with_name("lec.md")

        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        code = main([str(video), "--config", str(config), "--slides", str(slides_dir)])
        assert code == 0
        assert [path.name for path in seen["slides"]] == ["a.pdf", "b.pdf"]

    def test_missing_slides_path_exits_2(self, tmp_path: Path,
                                         capsys: pytest.CaptureFixture) -> None:
        video = tmp_path / "lec.mp4"
        video.write_bytes(b"x")
        config = _write_config(tmp_path)
        code = main([str(video), "--config", str(config),
                     "--slides", str(tmp_path / "nope.pdf")])
        assert code == 2
        assert "не существует" in capsys.readouterr().err

    def test_processes_single_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        video = tmp_path / "lec.mp4"
        video.write_bytes(b"x")
        config = _write_config(tmp_path)
        processed: list[Path] = []

        def _fake_process(input_path, cfg, args):
            processed.append(input_path)
            return input_path.with_name("notes.md")

        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        code = main([str(video), "--config", str(config)])
        assert code == 0
        assert processed == [video]

    def test_flat_flag_reaches_process_file(self, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
        """--flat доезжает до process_file в аргументах."""
        video = tmp_path / "lec.mp4"
        video.write_bytes(b"x")
        config = _write_config(tmp_path)
        seen: dict = {}

        def _fake_process(input_path, cfg, args):
            seen["flat"] = args.flat
            return input_path.with_name("lec.md")

        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        assert main([str(video), "--config", str(config), "--flat"]) == 0
        assert seen["flat"] is True

    def test_processes_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "a.mp4").write_bytes(b"x")
        (tmp_path / "b.mkv").write_bytes(b"x")
        processed: list[str] = []

        def _fake_process(input_path, cfg, args):
            processed.append(input_path.name)
            return input_path.with_name("notes.md")

        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        code = main([str(tmp_path), "--skip-render"])
        assert code == 0
        assert processed == ["a.mp4", "b.mkv"]

    def test_stage_error_continues_and_exits_1(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "a.mp4").write_bytes(b"x")
        (tmp_path / "b.mp4").write_bytes(b"x")
        processed: list[str] = []

        def _fake_process(input_path, cfg, args):
            processed.append(input_path.name)
            if input_path.name == "a.mp4":
                raise RuntimeError("boom")
            return input_path.with_name("notes.md")

        monkeypatch.setattr("absorbent.pipeline.process_file", _fake_process)
        code = main([str(tmp_path)])
        assert code == 1
        assert processed == ["a.mp4", "b.mp4"]  # второй файл обработан несмотря на ошибку.

    def test_unknown_model_lists_valid(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        config = tmp_path / "config.yaml"
        config.write_text(
            "providers:\n  p: {base_url: u, api_key_env: ''}\n"
            "stt:\n  aa: {backend: whisper, whisper_model: tiny, default: true}\n"
            "vision:\n  bb: {provider: p, default: true}\n"
            "llm:\n  cc: {provider: p, default: true}\n",
            encoding="utf-8",
        )
        code = main([str(tmp_path / "x.mp4"), "--config", str(config), "--stt", "nope"])
        assert code == 2
        err = capsys.readouterr().err
        assert "неизвестная модель 'nope'" in err
        assert "aa" in err

    def test_missing_config_file(self, capsys: pytest.CaptureFixture) -> None:
        code = main(["/tmp/whatever.mp4", "--config", "/nonexistent/config.yaml"])
        assert code == 2
        assert "не найден" in capsys.readouterr().err

    def test_empty_input_directory_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        code = main([str(tmp_path)])
        assert code == 2
        assert "медиафайлов" in capsys.readouterr().err
