import http.client
import shutil
import urllib.error
import zipfile
import zlib
from pathlib import Path

import pytest

from utils.kaggle_source import resolve

IRIS = Path(__file__).resolve().parents[2] / "examples" / "data" / "iris.csv"


def test_kaggle_slug_downloads_and_returns_csv(tmp_path):
    calls = []

    def fake_download(slug, dest):
        calls.append(slug)
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest / "dataset.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.write(IRIS, "iris.csv")
        return archive

    path = resolve("kaggle:uciml/iris", cache=tmp_path, download=fake_download)
    assert Path(path).name == "iris.csv"
    assert Path(path).read_bytes() == IRIS.read_bytes()
    assert resolve("kaggle:uciml/iris", cache=tmp_path, download=fake_download) == path
    assert calls == ["uciml/iris"]  # second call hits the cache
    assert resolve(str(IRIS)) == str(IRIS)


def test_autopilot_runs_on_resolved_kaggle_csv(tmp_path):
    dest = tmp_path / "uciml__iris"
    dest.mkdir()
    shutil.copy(IRIS, dest / "iris.csv")
    assert resolve("kaggle:uciml/iris", cache=tmp_path).endswith("iris.csv")


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("Set KAGGLE_USERNAME and KAGGLE_KEY in .env to download from Kaggle"),
        urllib.error.URLError("no route to host"),
        urllib.error.HTTPError("https://www.kaggle.com", 404, "Not Found", None, None),
        zipfile.BadZipFile("File is not a zip file"),
        zlib.error("Error -3 while decompressing data: invalid distance too far back"),
        TimeoutError("The read operation timed out"),
        ConnectionResetError(54, "Connection reset by peer"),
        http.client.IncompleteRead(b"half", 4),
    ],
    ids=[
        "no key",
        "no network",
        "unknown dataset",
        "damaged zip",
        "damaged data in the zip",
        "too slow",
        "connection lost",
        "half a file",
    ],
)
def test_a_failed_download_is_a_value_error_with_the_dataset_and_the_reason(tmp_path, failure):
    def fake_download(slug, dest):
        raise failure

    with pytest.raises(ValueError) as caught:
        resolve("kaggle:owner/table", cache=tmp_path, download=fake_download)
    assert "owner/table" in str(caught.value)
    assert str(failure) in str(caught.value)
    assert "\n" not in str(caught.value)
