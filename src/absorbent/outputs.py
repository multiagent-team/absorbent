"""Пути результата и проверка конфликтов до запуска обработки."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from absorbent.config import ConfigError


def _signature(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass(frozen=True)
class Outputs:
    source: Path
    notes: Path
    transcript: Path
    images: Path
    cache: Path

    @classmethod
    def for_input(cls, source: Path, args: argparse.Namespace) -> Outputs:
        stem = source.stem
        if stem in ('.', '..', '.absorbent'):
            raise ConfigError(f'переименуйте запись {source}: недопустимое имя для результата')
        root = Path(args.input) if getattr(args, 'input', None) else source
        if args.output_dir:
            directory = Path(args.output_dir)
            if root != source:
                directory /= source.parent.relative_to(root)
                if not args.flat:
                    directory /= stem
        else:
            directory = source.parent if args.flat else source.with_name(stem)
        if args.flat:
            return cls.flat(source, directory)
        cache = directory / '.absorbent'
        return cls(source, directory / 'notes.md', cache / 'transcript.json', directory / 'images', cache)

    @classmethod
    def flat(cls, source: Path, directory: Path) -> Outputs:
        stem = source.stem
        return cls(source, directory / f'{stem}.md', directory / f'{stem}.json',
                   directory / f'{stem}.images', source.parent / '.absorbent' / stem)

    @property
    def documents(self) -> tuple[Path, ...]:
        return self.notes, self.notes.with_suffix('.html'), self.notes.with_suffix('.pdf'), self.transcript

    @property
    def manifest(self) -> Path:
        return self.cache / 'outputs.json'

    def _conflict(self, path: Path) -> ConfigError:
        return ConfigError(f'{self.source}: нельзя перезаписать {path}. '
                           'Переименуйте запись или выберите другой --output-dir.')

    def _read(self) -> dict:
        if not self.manifest.exists():
            return {}
        try:
            data = json.loads(self.manifest.read_text(encoding='utf-8'))
        except ValueError as exc:
            raise self._conflict(self.manifest) from exc
        if not isinstance(data, dict) or not isinstance(data.get('files'), dict):
            raise self._conflict(self.manifest)
        return data

    def generated_pdf(self, path: Path) -> bool:
        """Не предлагать готовый конспект в качестве презентации в мастере."""
        return (path == self.notes.with_suffix('.pdf').resolve()
                and self._read().get('files', {}).get(path.name) == _signature(path))

    def _files(self):
        for path in self.documents:
            if path.exists() or path.is_symlink():
                yield path
        if self.images.exists():
            yield from self.images.iterdir()

    def check(self, args: argparse.Namespace) -> str | None:
        """Вернуть исходный хеш при ручной правке Markdown. Чужие файлы не трогать."""
        for directory in (self.notes.parent, self.cache, self.images):
            if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
                raise self._conflict(directory)
        if self.manifest.is_symlink():
            raise self._conflict(self.manifest)
        data = self._read()
        if data:
            if data.get('source') != str(self.source.resolve()) or data.get('notes') != str(self.notes.resolve()):
                raise self._conflict(self.cache)
        elif self.cache.exists() and any(self.cache.iterdir()):
            raise self._conflict(self.cache)
        files = data.get('files', {})
        edited = None
        for path in self._files():
            if not path.is_file() or path.is_symlink() or path.stat().st_nlink > 1:
                raise self._conflict(path)
            if path == self.notes:
                original = data.get('markdown')
                if not original:
                    raise self._conflict(path)
                if original != _digest(path):
                    if args.force:
                        raise self._conflict(path)
                    edited = original
            elif files.get(path.name) != _signature(path):
                raise self._conflict(path)
        return edited

    def record(self, original: str | None) -> None:
        """Сохранить принадлежность и после частично выполненного задания."""
        data = {
            'source': str(self.source.resolve()), 'notes': str(self.notes.resolve()),
            'markdown': original or (_digest(self.notes) if self.notes.is_file() else None),
            'files': {p.name: _signature(p) for p in self._files() if p != self.notes},
        }
        temporary = self.manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        temporary.replace(self.manifest)


def check_batch(inputs: list[Path], args: argparse.Namespace) -> None:
    """Проверить все назначения до открытия журнала и первого платного запроса."""
    owners: dict[Path, Path] = {}
    for source in inputs:
        outputs = Outputs.for_input(source, args)
        for path in (*outputs.documents, outputs.cache, outputs.images):
            target = path.resolve()
            if target in owners:
                raise ConfigError(f'{owners[target]} и {source}: общий путь {target}. '
                                  'Переименуйте одну из записей или обработайте их в разных каталогах.')
            owners[target] = source
        outputs.check(args)
    for target, source in owners.items():
        for parent in target.parents:
            if parent in owners and owners[parent] != source:
                raise ConfigError(f'{source}: путь внутри результата {owners[parent]}: {parent}')
    journal = Path(args.journal).resolve() if args.journal else None
    for path in (*inputs, *args.slides):
        target = path.resolve()
        if target == journal:
            raise ConfigError(f'укажите отдельный файл для --journal: {journal}')
        for item in (target, *target.parents):
            if item in owners:
                raise ConfigError(f'{path}: исходный файл внутри результата {owners[item]}: {item}')
    if journal and any(p in owners for p in (journal, *journal.parents)):
        raise ConfigError(f'укажите отдельный файл для --journal: {journal}')
