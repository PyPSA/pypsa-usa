"""Retrieval of the EFS load profiles from the Zenodo archive (#1011).

The nine EFS zips are read out of Catalyst Cooperative's archive on Zenodo
with HTTP range requests, without downloading all of it.
"""

import http.server
import os
import sys
import threading
import zipfile

import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import retrieve_databundles
from retrieve_databundles import efs_archive_member, retrieve_efs_from_archive

pytestmark = pytest.mark.fast

NREL_ZIP = "EFSLoadProfile_High_Rapid.zip"
INNER_ZIP = b"the bytes of EFSLoadProfile_High_Rapid.zip" * 10_000


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Serve files from the current directory, honouring ``Range: bytes=a-b``."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        with open(self.translate_path(self.path), "rb") as fh:
            body = fh.read()
        first, last = self.headers["Range"].removeprefix("bytes=").split("-")
        chunk = body[int(first) : int(last) + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


@pytest.fixture
def archive_url(tmp_path, monkeypatch):
    """URL of a local copy of the archive, with a decoy member before the wanted one."""
    with zipfile.ZipFile(tmp_path / "archive.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("nrelefs-load-profiles-efsloadprofile-high-slow.zip", b"decoy" * 10_000)
        archive.writestr("nrelefs-load-profiles-efsloadprofile-high-rapid.zip", INNER_ZIP)
    monkeypatch.chdir(tmp_path)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/archive.zip"
    server.shutdown()


def test_archive_member_name_follows_the_nrel_file_name():
    assert efs_archive_member(NREL_ZIP) == "nrelefs-load-profiles-efsloadprofile-high-rapid.zip"


def test_one_member_is_copied_out_of_the_remote_archive(archive_url, tmp_path):
    target = tmp_path / "EFS.zip"

    retrieve_efs_from_archive(NREL_ZIP, target, archive_url)

    assert target.read_bytes() == INNER_ZIP


def test_efs_is_retrieved_from_the_archive_and_extracted(tmp_path, monkeypatch):
    def from_archive(nrel_zip, file):
        assert nrel_zip == NREL_ZIP
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr("EFSLoadProfile_High_Rapid.csv", "State,LoadMW\n")

    monkeypatch.setattr(retrieve_databundles, "retrieve_efs_from_archive", from_archive)

    retrieve_databundles.download_repository(NREL_ZIP, tmp_path, "EFS")

    assert (tmp_path / "data" / "nrel_efs" / "EFSLoadProfile_High_Rapid.csv").exists()
