import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from ccgrl import data
from ccgrl.cli import main
from ccgrl.data import (
    ARCHIVES,
    DATA_ENV,
    Archive,
    ArchiveName,
    Dataset,
    check_weather,
    data_dir,
    download,
    expected_weather_checksums,
    knmi_weather,
    load_dataset,
    unpack,
    weather_path,
)
from ccgrl.protocol import load_weather

UUID = "0b1c2d3e-4f50-6172-8394-a5b6c7d8e9f0"


def test_there_is_one_checksum_per_weather_year():
    w = load_weather()
    assert set(expected_weather_checksums()) == {f"{w.source_name(y)}.csv" for y in w.years}


def test_the_data_directory_follows_the_environment(monkeypatch, tmp_path: Path):
    monkeypatch.delenv(DATA_ENV, raising=False)
    assert data_dir() == Path("data")
    monkeypatch.setenv(DATA_ENV, str(tmp_path))
    assert weather_path("knmi_344_2001") == tmp_path / "weather" / "knmi_344_2001.csv"


def test_a_missing_weather_file_says_how_to_get_it(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(DATA_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="ccgrl data fetch-weather"):
        knmi_weather("knmi_344_2001")


def test_files_are_checked_against_the_papers_checksums(tmp_path: Path):
    weather = tmp_path / "weather"
    weather.mkdir()
    (weather / "knmi_344_2001.csv").write_text("0,0,0,0,0,400\n")
    status = {c.name: c.status for c in check_weather(tmp_path)}
    assert status["knmi_344_2001.csv"] == "differs"
    assert status["knmi_344_2002.csv"] == "missing"


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, content in entries.items():
            z.writestr(name, content)
    return buffer.getvalue()


def _dataset(archives: dict[ArchiveName, bytes]) -> Dataset:
    return Dataset(
        doi=f"10.4121/{UUID}",
        version=1,
        archives={
            name: Archive(
                name,
                f"{name}.zip",
                hashlib.sha256(b).hexdigest(),
                len(b),
                "data" if name == "weather" else "runs",
            )
            for name, b in archives.items()
        },
    )


def test_the_released_archives_are_recorded_with_their_checksums():
    dataset = load_dataset()
    assert tuple(dataset.archives) == ARCHIVES
    assert {a.into for a in dataset.archives.values()} == {"runs", "data"}
    assert dataset.location() == ("2b2a6761-2073-4593-a45b-c30995a74487", 1)


def test_the_doi_gives_the_dataset_and_its_version():
    assert Dataset(doi=f"10.4121/{UUID}", version=3, archives={}).location() == (UUID, 3)
    with pytest.raises(ValueError, match="not a 4TU"):
        Dataset(doi="10.5281/zenodo.123", version=1, archives={}).location()
    with pytest.raises(ValueError, match="64 hexadecimal"):
        Archive("records", "records.zip", "abc", 1, "runs")


def test_an_archive_is_unpacked_only_if_its_checksum_is_recorded(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(DATA_ENV, str(tmp_path / "data"))
    records = _zip({"records/regime.test.jsonl.gz": b"r", "screens.json": b"{}"})
    weather = _zip({"weather/knmi_344_2001.csv": b"w"})
    dataset = _dataset({"records": records, "weather": weather})
    for name, content in (("records.zip", records), ("weather.zip", weather)):
        (tmp_path / name).write_bytes(content)
        unpack(tmp_path / name, runs_root=tmp_path / "runs", dataset=dataset)
    assert (tmp_path / "runs" / "records" / "regime.test.jsonl.gz").read_bytes() == b"r"
    assert (tmp_path / "runs" / "screens.json").exists()
    assert (tmp_path / "data" / "weather" / "knmi_344_2001.csv").read_bytes() == b"w"
    (tmp_path / "other.zip").write_bytes(_zip({"records/x": b"x"}))
    with pytest.raises(ValueError, match="not an archive of the released dataset"):
        unpack(tmp_path / "other.zip", runs_root=tmp_path / "runs", dataset=dataset)


def test_an_entry_outside_the_target_is_refused(tmp_path: Path):
    evil = _zip({"../outside.txt": b"x"})
    (tmp_path / "records.zip").write_bytes(evil)
    with pytest.raises(ValueError, match="outside"):
        unpack(
            tmp_path / "records.zip",
            runs_root=tmp_path / "runs",
            dataset=_dataset({"records": evil}),
        )
    assert not (tmp_path / "outside.txt").exists()


def test_download_checks_every_archive_before_unpacking_it(monkeypatch, tmp_path: Path):
    records = _zip({"records/regime.test.jsonl.gz": b"r"})
    served = {
        data.API.format(uuid=UUID, version=1): json.dumps(
            {"files": [{"name": "records.zip", "download_url": "https://host/records"}]}
        ).encode(),
        "https://host/records": records,
    }
    fetched: list[str] = []

    @contextmanager
    def fake_get(url: str) -> Iterator[io.BytesIO]:
        fetched.append(url)
        yield io.BytesIO(served[url])

    monkeypatch.setattr(data, "_https_get", fake_get)
    dataset = _dataset({"records": records})

    def get() -> list[Archive]:
        return download(
            ["records"], to=tmp_path / "downloads", runs_root=tmp_path / "runs", dataset=dataset
        )

    assert [a.name for a in get()] == ["records"]
    assert (tmp_path / "runs" / "records" / "regime.test.jsonl.gz").read_bytes() == b"r"
    get()
    assert fetched.count("https://host/records") == 1  # kept, not fetched again
    served["https://host/records"] = b"tampered"
    (tmp_path / "downloads" / "records.zip").unlink()
    with pytest.raises(ValueError, match="not the released archive"):
        get()
    assert not (tmp_path / "downloads" / "records.zip").exists()


def test_the_data_commands_report_errors_without_a_traceback(capsys, tmp_path: Path):
    assert main(["data", "download", "nope"]) == 1
    assert "unknown archives" in capsys.readouterr().err
    (tmp_path / "x.zip").write_bytes(b"x")
    assert main(["data", "unpack", str(tmp_path / "x.zip")]) == 1
    assert "not an archive" in capsys.readouterr().err
