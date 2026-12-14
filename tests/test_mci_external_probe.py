"""External observations remain external even when downloads succeed."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.mci_external_probe import ITEM_ID, JSON_URL, XML_URL, run_probe


class Response:
    def __init__(self, body, status=200, headers=None, url=""):
        self.body = body
        self.status_code = status
        self.headers = headers or {}
        self.url = url
        self.closed = False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start:start + chunk_size]

    def close(self):
        self.closed = True


def getter_for(mapping):
    calls = []

    def get(url, **kwargs):
        assert kwargs["allow_redirects"] is False
        assert kwargs["stream"] is True
        calls.append(url)
        value = mapping[url]
        value.url = url
        return value

    return get, calls


def item_response(files, **extra):
    return Response(json.dumps(dict(id=ITEM_ID, files=files, **extra)).encode(),
                    headers={"Content-Type": "application/json"})


def xml_response():
    return Response(b"<metadata><idinfo><title>Luquillo</title></idinfo></metadata>",
                    headers={"Content-Type": "text/xml"})


class TestExternalProbe(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.directory = Path(self.tempdir.name)

    def test_http_403_is_unavailable_not_negative_observation(self):
        tmp_path = self.directory
        body = b"Your request was blocked."
        get, calls = getter_for({JSON_URL: Response(body, 403), XML_URL: Response(body, 403)})
        out = run_probe(tmp_path, download_files=True, get=get)
        assert set(calls) == {JSON_URL, XML_URL}
        assert out["status"] == "source_unavailable"
        assert out["validated_observation_rows"] == 0
        assert out["external_validation_executed"] is False
        assert out["release_ready"] is False
        assert out["downloads"] == []
        assert all(r["sha256"] == hashlib.sha256(body).hexdigest() for r in out["requests"])
        assert json.loads((tmp_path / "summary.json").read_text())["status"] == "source_unavailable"


    def test_only_metadata_attached_urls_downloaded_and_no_target_inferred(self):
        tmp_path = self.directory
        url = "https://www.sciencebase.gov/catalog/file/get/verified?f=actual"
        files = [dict(name="../../immersion.csv", url=url, size=30),
                 dict(name="invented_without_url.csv"),
                 dict(name="private.csv", url="http://127.0.0.1/private.csv"),
                 dict(name="camera.jpg", url="https://www.sciencebase.gov/image.jpg")]
        get, calls = getter_for({JSON_URL: item_response(files), XML_URL: xml_response(),
                                url: Response(b"time,cloud\n2018-01-01,1\n2018-01-02,0\n")})
        out = run_probe(tmp_path, download_files=True, get=get)
        assert set(calls) == {JSON_URL, XML_URL, url}
        acquired = [r for r in out["downloads"] if r["status"] == "downloaded"]
        assert len(acquired) == 1
        assert acquired[0]["file"] == "attachments/000_immersion.csv"
        assert acquired[0]["inspection"]["nonempty_csv_records"] == 3
        assert acquired[0]["inspection"]["first_record"] == ["time", "cloud"]
        assert acquired[0]["inspection"]["timezone"] is None
        assert acquired[0]["inspection"]["label_mapping"] is None
        assert out["status"] == "files_acquired_semantics_unverified"
        assert out["validated_observation_rows"] == 0
        assert out["used_for_training"] is False
        assert out["used_for_tuning"] is False
        assert out["external_validation_executed"] is False


    def test_stream_size_limit_rejects_file_without_complete_payload(self):
        tmp_path = self.directory
        url = "https://www.sciencebase.gov/catalog/file/get/verified?f=large"
        get, calls = getter_for({JSON_URL: item_response([dict(name="cloud.csv", url=url)]),
                                XML_URL: xml_response(), url: Response(b"x" * 200)})
        out = run_probe(tmp_path, download_files=True, max_file_bytes=100, get=get)
        rec = out["downloads"][0]
        assert rec["status"] == "size_limit"
        assert rec["bytes"] <= 100
        assert "inspection" not in rec
        assert out["acquired_files"] == 0
        assert not (tmp_path / "attachments/000_cloud.csv").exists()


    def test_total_cap_skips_second_declared_file(self):
        tmp_path = self.directory
        a = "https://www.sciencebase.gov/catalog/file/get/verified?f=a"
        b = "https://www.sciencebase.gov/catalog/file/get/verified?f=b"
        files = [dict(name="a.csv", url=a, size=60), dict(name="b.csv", url=b, size=60)]
        get, calls = getter_for({JSON_URL: item_response(files), XML_URL: xml_response(),
                                a: Response(b"x\n" * 30)})
        out = run_probe(tmp_path, download_files=True, max_file_bytes=100,
                        max_total_bytes=100, get=get)
        assert b not in calls
        assert out["acquired_files"] == 1
        assert any(x["status"] == "declared_size_exceeds_remaining_budget" for x in out["downloads"])


    def test_redirect_to_unapproved_host_is_not_followed(self):
        tmp_path = self.directory
        get, calls = getter_for({JSON_URL: Response(b"", 302, {"Location": "https://example.org/private"}),
                                XML_URL: Response(b"denied", 403)})
        out = run_probe(tmp_path, get=get)
        assert set(calls) == {JSON_URL, XML_URL}
        assert out["requests"][0]["status"] == "redirect_not_allowed"
        assert out["acquired_files"] == 0


    def test_wrong_sciencebase_item_id_does_not_acquire_files(self):
        tmp_path = self.directory
        url = "https://www.sciencebase.gov/catalog/file/get/unrelated"
        wrong = Response(json.dumps(dict(id="unrelated", files=[dict(name="x.csv", url=url)])).encode())
        get, calls = getter_for({JSON_URL: wrong, XML_URL: xml_response()})
        out = run_probe(tmp_path, download_files=True, get=get)
        assert url not in calls
        assert out["sciencebase_json_valid"] is False
        assert out["acquired_files"] == 0

    def test_malformed_attachment_url_is_logged_without_request(self):
        files = [dict(url="https://[malformed/immersion.csv")]
        get, calls = getter_for({JSON_URL: item_response(files), XML_URL: xml_response()})
        out = run_probe(self.directory, download_files=True, get=get)
        assert set(calls) == {JSON_URL, XML_URL}
        assert out["downloads"][0]["status"] == "url_not_allowed"
        assert out["acquired_files"] == 0
