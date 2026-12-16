"""Where the data live, how the weather is fetched and checked, and how the released dataset is
downloaded and unpacked.

Everything the experiments read from disk is under one data directory: ``./data`` by default, or the
directory named by the ``CCGRL_DATA`` environment variable. The weather years are files under
``<data>/weather``. A training or evaluation spec never holds their paths: it names each year by
source (``knmi_344_2001``) and :func:`knmi_weather`, its loader, resolves the name in the process
that builds the environment. A spec written on one machine therefore runs unchanged on another.

The released dataset (:func:`load_dataset`) holds three archives: the evaluation records and the
trained policies, unpacked under ``./runs`` where the commands read them by default, and the
weather, unpacked into the data directory. :func:`download` fetches them from 4TU.ResearchData and
:func:`unpack` checks and unpacks an archive; nothing is unpacked unless its SHA-256 is the one this
package records.
"""

import hashlib
import json
import os
import re
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from http.client import HTTPResponse, HTTPSConnection
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

import yaml
from lettuce_greenhouse_gym.weather import WeatherSeries

from .protocol import config_path, load_weather

DATA_ENV = "CCGRL_DATA"
"""The environment variable that moves the data directory."""

KNMI_EPOCH_DAY = 1.0
"""The KNMI files start at 00:00 on 1 January."""


def data_dir() -> Path:
    """The data directory: ``$CCGRL_DATA`` if set, else ``./data``."""
    return Path(os.environ.get(DATA_ENV, "data"))


def weather_path(source: str, root: str | Path | None = None) -> Path:
    """The file of weather source ``source`` under ``root`` (the data directory by default)."""
    base = data_dir() if root is None else Path(root)
    return base / load_weather().directory / f"{source}.csv"


def knmi_weather(source: str) -> WeatherSeries:
    """The weather loader of every spec: one KNMI year, read from the data directory."""
    path = weather_path(source)
    if not path.exists():
        raise FileNotFoundError(
            f"weather file {path} is missing; run `ccgrl data fetch-weather` or set {DATA_ENV}"
        )
    return WeatherSeries.from_csv(path, KNMI_EPOCH_DAY, source)


def expected_weather_checksums() -> dict[str, str]:
    """SHA-256 of each weather file as the paper's experiments read it, by file name."""
    lines = config_path("data", "weather.sha256").read_text().splitlines()
    return {name: digest for digest, name in (line.split() for line in lines if line.strip())}


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FileCheck:
    """One file's state against its expected checksum."""

    name: str
    status: str  # "ok", "missing" or "differs"


def check_weather(root: str | Path | None = None) -> list[FileCheck]:
    """Every weather file the experiments read, checked against the paper's checksums."""
    base = data_dir() if root is None else Path(root)
    out = []
    for name, digest in expected_weather_checksums().items():
        path = base / load_weather().directory / name
        if not path.exists():
            out.append(FileCheck(name, "missing"))
        else:
            out.append(FileCheck(name, "ok" if sha256(path) == digest else "differs"))
    return out


def fetch_weather(root: str | Path | None = None, *, force: bool = False) -> list[FileCheck]:
    """Download every weather year from KNMI, convert it as the paper's files were converted, and
    check it against the paper's checksums. Nothing is downloaded when every file already matches,
    unless ``force``.

    KNMI occasionally revises archived observations; a file reported as ``differs`` was fetched
    correctly but no longer equals the one the paper used. The released data archive holds the
    original files.
    """
    from lettuce_greenhouse_gym import knmi

    base = data_dir() if root is None else Path(root)
    weather = load_weather()
    out_dir = base / weather.directory
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and all(c.status == "ok" for c in check_weather(base)):
        return check_weather(base)
    fetched = []
    for year in weather.years:
        name = f"{weather.source_name(year)}.csv"
        records = knmi.parse_hourly(knmi.fetch_hourly(weather.station, year))
        knmi.write_csv(records, out_dir / name, dt=300.0, co2_ppm=400.0)
        fetched.append((name, records))
    knmi.write_source_note(out_dir, fetched, dt=300.0, co2_ppm=400.0)
    return check_weather(base)


# --- the released dataset -----------------------------------------------------------------------

RUNS_ROOT = Path("runs")
"""Where the records and the policies are unpacked: the commands read ``runs/records``,
``runs/screens.json`` and ``runs/policies`` by default."""

API = "https://data.4tu.nl/v2/articles/{uuid}/versions/{version}"
"""The 4TU.ResearchData record of one version of a dataset, with the download link of each file."""

DOI_PATTERN = re.compile(
    r"10\.4121/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)

ArchiveName = Literal["records", "policies", "weather"]
ARCHIVES: tuple[ArchiveName, ...] = ("records", "policies", "weather")


@dataclass(frozen=True, slots=True)
class Archive:
    """One archive of the released dataset: its file name, checksum and size, and where it unpacks
    (``runs``: the runs root; ``data``: the data directory)."""

    name: ArchiveName
    file: str
    sha256: str
    size: int
    into: Literal["runs", "data"]

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"archive {self.name}: sha256 must be 64 hexadecimal digits")
        if self.into not in ("runs", "data"):
            raise ValueError(f"archive {self.name}: into must be 'runs' or 'data'")

    def target(self, runs_root: str | Path = RUNS_ROOT) -> Path:
        """The directory the archive unpacks into."""
        return Path(runs_root) if self.into == "runs" else data_dir()


@dataclass(frozen=True, slots=True)
class Dataset:
    """The released dataset: its DOI on 4TU.ResearchData, the version whose archives this package
    records, and those archives."""

    doi: str
    version: int
    archives: dict[ArchiveName, Archive]

    def location(self) -> tuple[str, int]:
        """The dataset's 4TU.ResearchData identifier, read from its DOI, and the version."""
        match = DOI_PATTERN.fullmatch(self.doi)
        if match is None:
            raise ValueError(f"{self.doi!r} is not a 4TU.ResearchData DOI (10.4121/<uuid>)")
        return match.group(1), self.version


def _load_dataset(path: Path) -> Dataset:
    d = yaml.safe_load(path.read_text())
    archives: dict[ArchiveName, Archive] = {}
    for name in ARCHIVES:
        a = d["archives"][name]
        archives[name] = Archive(
            name=name,
            file=str(a["file"]),
            sha256=str(a["sha256"]),
            size=int(a["size"]),
            into=a["into"],
        )
    if set(d["archives"]) != set(ARCHIVES):
        raise ValueError(f"{path}: the archives must be exactly {ARCHIVES}")
    return Dataset(
        doi=str(d["doi"]),
        version=int(d["version"]),
        archives=archives,
    )


@cache
def _packaged_dataset() -> Dataset:
    return _load_dataset(config_path("data", "dataset.yaml"))


def load_dataset(path: str | Path | None = None) -> Dataset:
    """The released dataset, from the packaged ``dataset.yaml`` or from ``path``."""
    return _packaged_dataset() if path is None else _load_dataset(Path(path))


def _extract(path: Path, target: Path) -> list[str]:
    """Extract every entry of the zip file ``path`` into ``target``; refuses an entry that would be
    written outside ``target``. Returns the entry names."""
    root = target.resolve()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for name in names:
            if name.startswith(("/", "\\")) or not (root / name).resolve().is_relative_to(root):
                raise ValueError(f"{path}: entry {name!r} would be written outside {target}")
        target.mkdir(parents=True, exist_ok=True)
        z.extractall(target)
    return names


def unpack(
    path: str | Path, *, runs_root: str | Path = RUNS_ROOT, dataset: Dataset | None = None
) -> Archive:
    """Check that ``path`` is one of the dataset's archives, by its SHA-256, and unpack it where the
    commands read it. Raises if the file is not one of them."""
    path = Path(path)
    dataset = load_dataset() if dataset is None else dataset
    digest = sha256(path)
    archive = next((a for a in dataset.archives.values() if a.sha256 == digest), None)
    if archive is None:
        raise ValueError(
            f"{path} is not an archive of the released dataset (SHA-256 {digest}); "
            "it may be damaged or from another version of the dataset"
        )
    _extract(path, archive.target(runs_root))
    return archive


@contextmanager
def _https_get(url: str, timeout: float = 60.0, redirects: int = 5) -> Iterator[HTTPResponse]:
    """The response to a GET of ``url``, following redirects; only https is spoken."""
    for _ in range(redirects + 1):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname:
            raise ValueError(f"refusing to fetch {url!r}: only https is used")
        connection = HTTPSConnection(parts.hostname, parts.port, timeout=timeout)
        try:
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            connection.request("GET", path or "/", headers={"User-Agent": "ccgrl"})
            response = connection.getresponse()
            location = response.getheader("Location")
            if response.status in (301, 302, 303, 307, 308) and location:
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise OSError(f"GET {url} answered {response.status} {response.reason}")
            yield response
            return
        finally:
            connection.close()
    raise OSError(f"GET {url}: more than {redirects} redirects")


def _fetch(url: str, out: Path, archive: Archive) -> None:
    """Stream ``url`` into ``out``, checking the size and the SHA-256 before the file is kept."""
    partial = out.with_name(out.name + ".part")
    digest, size = hashlib.sha256(), 0
    with _https_get(url) as response, partial.open("wb") as f:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            size += len(block)
            f.write(block)
    if size != archive.size or digest.hexdigest() != archive.sha256:
        partial.unlink()
        raise ValueError(
            f"{archive.file} from {url} is not the released archive "
            f"({size} bytes, SHA-256 {digest.hexdigest()})"
        )
    partial.replace(out)


def download(
    names: Sequence[ArchiveName] = ARCHIVES,
    *,
    to: str | Path = "downloads",
    runs_root: str | Path = RUNS_ROOT,
    dataset: Dataset | None = None,
) -> list[Archive]:
    """Download the archives ``names`` of the released dataset into ``to``, check them and unpack
    them. An archive already in ``to`` with the right checksum is not downloaded again."""
    dataset = load_dataset() if dataset is None else dataset
    uuid, version = dataset.location()
    try:
        with _https_get(API.format(uuid=uuid, version=version)) as response:
            record = json.loads(response.read())
    except OSError as e:
        raise OSError(
            f"{e}; is version {version} of {dataset.doi} published? "
            f"See https://doi.org/{dataset.doi}"
        ) from e
    links = {f["name"]: f["download_url"] for f in record["files"]}
    out_dir = Path(to)
    out_dir.mkdir(parents=True, exist_ok=True)
    unpacked = []
    for name in names:
        archive = dataset.archives[name]
        if archive.file not in links:
            raise ValueError(f"dataset {dataset.doi} holds no file {archive.file}")
        out = out_dir / archive.file
        if not (out.exists() and sha256(out) == archive.sha256):
            _fetch(links[archive.file], out, archive)
        unpacked.append(unpack(out, runs_root=runs_root, dataset=dataset))
    return unpacked
