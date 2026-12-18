"""Точка входа командной строки: разбор аргументов и запуск конвейера."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from absorbent.audio import AudioError, probe_audio_tracks
from absorbent.config import Config, ConfigError, load_config
from absorbent.events import Journal, JournalError
from absorbent.outputs import check_batch
from absorbent.slides import SlidesError, resolve_slide_sources
from absorbent.version import version_string

# Расширения, обрабатываемые при передаче директории на вход.
MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".avi", ".mov", ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mka", ".opus"}
)


def _positive_int(raw: str) -> int:
    """Разобрать положительный предел без молчаливого обрезания материалов."""
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("предел должен быть положительным целым числом")
    return value


def _track_speaker(raw: str) -> tuple[int, str]:
    """Разобрать привязку абсолютного индекса дорожки к единственному участнику."""
    index, separator, name = raw.partition("=")
    if not separator or not index.isdecimal() or not name.strip():
        raise argparse.ArgumentTypeError("нужна привязка INDEX=NAME с непустым именем")
    return int(index), name.strip()


def build_parser() -> argparse.ArgumentParser:
    """Собрать парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="absorbent",
        description="Превращает запись лекции (видео/аудио) в структурированный конспект Markdown.",
        epilog="Запуск без аргументов открывает интерактивный мастер.",
    )
    parser.add_argument("--version", action="version", version=version_string())
    parser.add_argument("input", nargs="?",
                        help="путь к медиафайлу или директории с медиафайлами "
                             "(без аргументов — интерактивный мастер)")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="искать записи также в подкаталогах, кроме кэша .absorbent")
    parser.add_argument("--config", metavar="PATH", help="путь к YAML-конфигурации")
    parser.add_argument("--stt", metavar="NAME", help="модель распознавания речи (по умолчанию — из конфига)")
    parser.add_argument("--vision-model", metavar="NAME", help="модель описания кадров (по умолчанию — из конфига)")
    parser.add_argument("--llm-model", metavar="NAME", help="модель синтеза конспекта (по умолчанию — из конфига)")
    parser.add_argument("--list-audio-tracks", action="store_true",
                        help="показать аудиодорожки файла как JSON и выйти без распознавания")
    parser.add_argument("--audio-track", type=int, action="append", metavar="INDEX",
                        help="абсолютный индекс ffprobe; повторите для нескольких дорожек; "
                             "при нескольких аудиодорожках выбор обязателен")
    parser.add_argument("--track-speaker", type=_track_speaker, action="append",
                        default=[], metavar="INDEX=NAME",
                        help="на выбранной дорожке говорит только NAME; "
                             "без привязки: Voxtral — диаризация, Whisper — говорящий неизвестен")
    parser.add_argument(
        "--language",
        choices=("ru", "en", "auto"),
        default="auto",
        help="подсказка языка для распознавания речи: ru, en или auto "
             "(по умолчанию auto; ru/en форсируют весь файл как один язык)",
    )
    parser.add_argument(
        "--output-language",
        choices=("ru", "en"),
        default="ru",
        help="язык итогового конспекта и промптов описания: ru или en (по умолчанию ru)",
    )
    parser.add_argument("--fps", type=float, default=1.0, metavar="N", help="частота извлечения кадров (по умолчанию 1)")
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=10,
        metavar="N",
        help="порог pHash-расстояния в битах: граница сцены и отсев похожих ядер, 0-64 (по умолчанию 10)",
    )
    parser.add_argument(
        "--min-scene-seconds",
        type=float,
        default=5.0,
        metavar="S",
        help="минимальная длительность сцены в секундах: более короткие отрезки считаются "
             "анимацией или промежуточным состоянием (по умолчанию 5)",
    )
    parser.add_argument(
        "--slides",
        action="append",
        default=[],
        metavar="PATH",
        help="материал к лекции: презентация — PDF, .pptx/.odp/... (конвертируется "
             "LibreOffice), или фотография доски (.png/.jpg/.jpeg/.webp); можно указать "
             "каталог с ними; флаг можно повторять",
    )
    parser.add_argument(
        "--slides-dpi",
        type=int,
        default=150,
        metavar="N",
        help="разрешение растеризации страниц презентации (по умолчанию 150; "
             "на фотографии не влияет)",
    )
    parser.add_argument(
        "--max-material-pages",
        type=_positive_int,
        metavar="N",
        help="максимальное суммарное число страниц материалов и фотографий",
    )
    parser.add_argument("--journal", metavar="PATH",
                        help="дописать машинный журнал этапов и HTTP-попыток в JSONL")
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        help="каталог результата для файла или корневой каталог результатов для набора записей",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="результат и сырой транскрипт рядом с входным файлом "
             "(<имя>.md, <имя>.json), кэш — в <каталог>/.absorbent/<имя>/",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="игнорировать кэш промежуточных результатов и перезапустить все этапы",
    )
    parser.add_argument("--skip-render", action="store_true",
                        help="пропустить постпроцессинг: выравнивание таблиц, HTML, PDF")
    return parser


def collect_inputs(raw: str, recursive: bool = False) -> list[Path]:
    """Развернуть аргумент input в список медиафайлов."""
    path = Path(raw)
    if not path.exists():
        raise ConfigError(f"входной путь не существует: {raw}")
    if path.is_file():
        return [path]
    files = []
    for directory, subdirs, names in path.walk():
        subdirs[:] = [name for name in subdirs if name != ".absorbent"] if recursive else []
        for name in names:
            candidate = directory / name
            if candidate.suffix.lower() in MEDIA_EXTENSIONS and candidate.is_file():
                files.append(candidate)
    files.sort()
    if not files:
        raise ConfigError(f"в директории {raw} не найдено медиафайлов с расширениями "
                          + ", ".join(sorted(MEDIA_EXTENSIONS)))
    return files


def _validate_models(cfg: Config, args: argparse.Namespace) -> None:
    """Ранняя проверка имён моделей: ошибка печатает допустимые имена категории."""
    cfg.resolve("stt", args.stt)
    cfg.resolve("vision", args.vision_model)
    cfg.resolve("llm", args.llm_model)


def main(argv: list[str] | None = None) -> int:
    """Точка входа; возвращает код завершения."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_audio_tracks:
        try:
            if args.input is None or not Path(args.input).is_file():
                raise AudioError("для --list-audio-tracks нужен путь к одному медиафайлу")
            print(json.dumps([asdict(track) for track in probe_audio_tracks(Path(args.input))],
                             ensure_ascii=False, indent=2))
            return 0
        except AudioError as exc:
            print(f"ошибка: {exc}", file=sys.stderr)
            return 2

    try:
        cfg = load_config(args.config)
        _validate_models(cfg, args)
        if args.input is None:
            # Мастер требует терминала: без TTY он завис бы на вводе.
            if not sys.stdin.isatty():
                parser.error("нужен путь к медиафайлу; интерактивный мастер доступен "
                             "только в терминале")
            # Импорт внутри функции, как и для pipeline.process_file: wizard
            # берёт из cli MEDIA_EXTENSIONS, иначе получился бы цикл импортов.
            from absorbent.wizard import run_wizard

            wizard_argv = run_wizard(cfg, args.config)
            if wizard_argv is None:
                print("отменено", file=sys.stderr)
                return 130
            # Мастер возвращает аргументы командной строки, а не Namespace:
            # проверки choices и значений остаются в одном месте — в парсере.
            initial_args = args
            args = parser.parse_args(wizard_argv)
            args.journal = args.journal or initial_args.journal
            if args.max_material_pages is None:
                args.max_material_pages = initial_args.max_material_pages
            _validate_models(cfg, args)
        inputs = collect_inputs(args.input, args.recursive)
        args.track_speakers = dict(args.track_speaker)
        if len(args.track_speakers) != len(args.track_speaker):
            raise AudioError("участник одной дорожки задан несколько раз")
        args.slides = resolve_slide_sources(args.slides)
        check_batch(inputs, args)
    except (ConfigError, SlidesError, AudioError, OSError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2

    journal = Journal(Path(args.journal)) if args.journal is not None else None
    if journal is not None:
        try:
            journal.open()
        except JournalError as exc:
            print(f"ошибка: {exc}", file=sys.stderr)
            return 2

    # Импорт внутри функции: позволяет --help работать без полного конвейера.
    from absorbent.pipeline import process_file

    exit_code = 0
    try:
        with journal if journal is not None else nullcontext():
            for input_path in inputs:
                try:
                    process_file(input_path, cfg, args)
                except JournalError:
                    raise
                except Exception as exc:  # ошибка этапа не должна ронять обработку остальных файлов.
                    print(f"ошибка обработки {input_path}: {exc}", file=sys.stderr)
                    exit_code = 1
            if journal is not None:
                journal.exit_code = exit_code
    except JournalError as exc:
        print(f"ошибка обработки: {exc}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
