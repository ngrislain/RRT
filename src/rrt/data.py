"""Fetch or generate versioned UTF-8 corpora for byte-stream training."""

from __future__ import annotations

import bz2
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from io import RawIOBase
from pathlib import Path
from typing import BinaryIO
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZipFile


@dataclass(frozen=True)
class _Corpus:
    name: str
    version: str
    sha256: str
    english_size: int
    french_size: int

    @property
    def url(self) -> str:
        return f"https://object.pouta.csc.fi/OPUS-{self.name}/{self.version}/moses/en-fr.txt.zip"


_CORPORA = {
    "wikipedia-opus": _Corpus(
        "Wikipedia", "v1.0", "c7d3da20105780ce59afad83ef46b69e423ce65c7c1087725c0f57ca8f39bda2",
        113_467_549, 101_575_332,
    ),
    "tatoeba": _Corpus(
        "Tatoeba", "v2023-04-12", "be06c23bb4d5e477a6ae5c71ddcbacd8799cde4292b40e2a40fc616a0c7538e8",
        9_847_101, 11_673_819,
    ),
}
_CYCLIC_PATTERNS = (b"ab", b"abc", b"aabb", b"aaaaab")
_CYCLIC_ROWS = 1024
_CYCLIC_COLUMNS = 72
_CHUNK_SIZE = 1024 * 1024
_WIKIMEDIA_HEADERS = {"User-Agent": "RRT corpus loader (https://github.com/ngrislain/rrt)"}


def _write_cyclic(output: BinaryIO) -> None:
    for row in range(_CYCLIC_ROWS):
        pass_number, pattern_index = divmod(row, len(_CYCLIC_PATTERNS))
        pattern = _CYCLIC_PATTERNS[pattern_index]
        phase = pass_number % len(pattern)
        cycle = pattern[phase:] + pattern[:phase]
        output.write(cycle * (_CYCLIC_COLUMNS // len(cycle)) + b"\n")


def _extract(corpus: _Corpus, language: str, output: BinaryIO) -> None:
    with tempfile.TemporaryFile() as archive:
        digest = hashlib.sha256()
        try:
            with urlopen(corpus.url, timeout=30) as response:
                while chunk := response.read(_CHUNK_SIZE):
                    archive.write(chunk)
                    digest.update(chunk)
        except (OSError, HTTPException) as exc:
            raise OSError(f"could not download {corpus.url}: {exc}") from exc
        if digest.hexdigest() != corpus.sha256:
            raise ValueError(f"SHA-256 mismatch for {corpus.url}; retry the download")
        with ZipFile(archive) as source, source.open(f"{corpus.name}.en-fr.{language}") as text:
            shutil.copyfileobj(text, output)


class _CheckedReader(RawIOBase):
    def __init__(self, source: BinaryIO) -> None:
        super().__init__()
        self.source = source
        self.size = 0
        self.digest = hashlib.sha1()

    def read(self, size: int = -1, /) -> bytes:
        chunk = self.source.read(size)
        self.size += len(chunk)
        self.digest.update(chunk)
        return chunk


def _write_articles(source: bz2.BZ2File, output: BinaryIO) -> None:
    events = ElementTree.iterparse(source, events=("start", "end"))
    _, root = next(events)
    if not root.tag.endswith("}mediawiki"):
        raise ValueError("expected a Wikimedia XML article dump")
    namespace = root.tag.removesuffix("mediawiki")
    for event, page in events:
        if event != "end" or page.tag != f"{namespace}page":
            continue
        if page.findtext(f"{namespace}ns") == "0" and page.find(f"{namespace}redirect") is None:
            text = page.findtext(f"{namespace}revision/{namespace}text")
            if text:
                output.write(text.encode("utf-8"))
                output.write(b"\n\n")
        root.clear()


def _extract_wikipedia(language: str, snapshot: str, output: BinaryIO) -> None:
    base = f"https://dumps.wikimedia.org/{language}wiki/{snapshot}"
    filename = f"{language}wiki-{snapshot}-pages-articles.xml.bz2"
    url = f"{base}/{filename}"
    try:
        with urlopen(Request(f"{base}/dumpstatus.json", headers=_WIKIMEDIA_HEADERS), timeout=30) as response:
            job = json.load(response)["jobs"]["articlesdumprecombine"]
            if job["status"] != "done":
                raise ValueError(f"Wikipedia dump {language}/{snapshot} is not complete")
            metadata = job["files"][filename]
        with urlopen(Request(url, headers=_WIKIMEDIA_HEADERS), timeout=30) as response:
            archive = _CheckedReader(response)
            with bz2.BZ2File(archive) as source:
                _write_articles(source, output)
            if archive.size != metadata["size"] or archive.digest.hexdigest() != metadata["sha1"]:
                raise ValueError(f"size or SHA-1 mismatch for {url}")
    except BrokenPipeError:
        raise
    except (OSError, EOFError, HTTPException, ElementTree.ParseError, KeyError) as exc:
        raise OSError(f"could not extract {url}: {exc}") from exc


def load_corpus(
    name: str, language: str, data_dir: Path, *, refresh: bool = False,
    stream: BinaryIO | None = None, snapshot: str = "20261201",
) -> Path | None:
    """Return a cached corpus path, or write raw bytes to stream without using the cache.

    The snapshot date selects the official Wikipedia dump; OPUS corpora are versioned separately.
    The cyclic corpus is generated locally and is independent of language and snapshot.
    With refresh, replace the cache file only after a successful extraction or generation. Raise
    ValueError for unsupported selections or corrupt downloads, and OSError for I/O failures.
    """
    if language not in ("en", "fr"):
        raise ValueError("language must be en (English) or fr (French)")
    if name == "cyclic":
        filename = "cyclic-v1.txt"
        expected_size = _CYCLIC_ROWS * (_CYCLIC_COLUMNS + 1)
    elif name == "wikipedia":
        try:
            if datetime.strptime(snapshot, "%Y%m%d").strftime("%Y%m%d") != snapshot:
                raise ValueError
        except ValueError:
            raise ValueError("--snapshot must be a Wikimedia dump date in YYYYMMDD format") from None
        filename = f"wikipedia-{snapshot}-{language}.txt"
        expected_size = None
    else:
        if name not in _CORPORA:
            raise ValueError(f"corpus must be one of: cyclic, wikipedia, {', '.join(_CORPORA)}")
        corpus = _CORPORA[name]
        filename = f"{corpus.name.lower()}-{corpus.version}-{language}.txt"
        expected_size = corpus.english_size if language == "en" else corpus.french_size

    def extract(output: BinaryIO) -> None:
        if name == "cyclic":
            _write_cyclic(output)
        elif name == "wikipedia":
            _extract_wikipedia(language, snapshot, output)
        else:
            _extract(_CORPORA[name], language, output)

    if stream is not None:
        extract(stream)
        return None
    destination = data_dir / filename
    if not refresh and destination.exists():
        size = destination.stat().st_size
        if not destination.is_file() or size == 0 or (expected_size is not None and size != expected_size):
            raise ValueError(f"invalid cache file {destination}; use --refresh or another --data-dir")
        return destination

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
        staged = Path(temporary) / destination.name
        with staged.open("wb") as file:
            extract(file)
        if staged.stat().st_size == 0:
            raise ValueError(f"no text extracted for {name}/{language}")
        staged.replace(destination)
    return destination
