"""Respostas simuladas, sem conexões ou dados de participantes."""

import hashlib
from unittest.mock import MagicMock

import pytest
import requests

from motor_imagery.datasets import download

NAME = "S2_Session_1.mat"
BODY = b"abcdef"


def response(*chunks, status=200, **headers):
    reply = MagicMock(status_code=status, headers=headers)
    reply.__enter__.return_value = reply
    reply.iter_content.return_value = iter(chunks)
    return reply


@pytest.fixture
def server(monkeypatch):
    item = dict(name=NAME, size=len(BODY), id=17, computed_md5=hashlib.md5(BODY).hexdigest())
    manifest = response()
    manifest.json.return_value = {
        "version": 1,
        "files": [dict(item, name="S2_Session_10.mat", id=18), item],
    }
    get = MagicMock(side_effect=[manifest, response(BODY)])
    monkeypatch.setattr(requests, "get", get)
    return get


def test_selective_cache_and_original_integrity(server, tmp_path):
    path = download.download_stieger(tmp_path, 2, 1)
    assert path == tmp_path / NAME and path.read_bytes() == BODY
    assert [call.args[0] for call in server.call_args_list] == [
        download.ARTICLE, download.FILES + "17"
    ]
    assert download.download_stieger(tmp_path, 2, 1) == path
    for damaged in (b"abc", b"xxxxxx"):
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match="Tamanho|MD5"):
            download.download_stieger(tmp_path, 2, 1)
        assert path.read_bytes() == damaged
    assert server.call_count == 2


@pytest.mark.parametrize("supports_range", [True, False])
def test_resume_or_restart(server, tmp_path, supports_range):
    def interrupted():
        yield BODY[:3]
        raise requests.ConnectionError()

    broken = response()
    broken.iter_content.return_value = interrupted()
    resume = response(BODY[3:], status=206, **{"Content-Range": "bytes 3-5/6"})
    server.side_effect = [next(server.side_effect), broken, resume if supports_range else response(BODY)]
    with pytest.raises(requests.ConnectionError):
        download.download_stieger(tmp_path, 2, 1)
    assert not (tmp_path / NAME).exists()
    assert download.download_stieger(tmp_path, 2, 1).read_bytes() == BODY
    assert server.call_args.kwargs["headers"]["Range"] == "bytes=3-"
    assert not (tmp_path / (NAME + ".part")).exists()


@pytest.mark.parametrize("reply, error", [
    (response(b"badbad"), "MD5"),
    (response(b"ab"), "Tamanho"),
    (response(BODY, status=206, **{"Content-Range": "bytes 1-5/6"}), "Content-Range"),
])
def test_invalid_response_not_published(server, tmp_path, reply, error):
    server.side_effect = [next(server.side_effect), reply]
    with pytest.raises(ValueError, match=error):
        download.download_stieger(tmp_path, 2, 1)
    assert not (tmp_path / NAME).exists()


def test_explicit_selection(server, tmp_path):
    for subject in (None, True, 0, "../1"):
        with pytest.raises(ValueError):
            download.download_stieger(tmp_path, subject, 1)
    server.assert_not_called()
    with pytest.raises(ValueError, match="Figshare"):
        download.download_stieger(tmp_path, 2, 3)
    assert server.call_count == 1


def test_never_resume_into_original(server, tmp_path):
    original = tmp_path / "source.mat"
    original.write_bytes(b"abc")
    (tmp_path / (NAME + ".part")).symlink_to(original)
    with pytest.raises(ValueError, match="link"):
        download.download_stieger(tmp_path, 2, 1)
    assert original.read_bytes() == b"abc"
