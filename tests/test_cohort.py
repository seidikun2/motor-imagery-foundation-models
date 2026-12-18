"""Seleção e cache com conteúdo fictício, sem acesso ao Figshare."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from motor_imagery.datasets import cohort


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbid_network(*args, **kwargs):
        pytest.fail("Acesso inesperado à rede")

    monkeypatch.setattr("requests.get", forbid_network)


def test_subject_ids():
    assert cohort.stieger_subjects() == list(range(1, 63))


@pytest.mark.parametrize("subject, session", [(0, 1), (63, 1), (True, 1), (1, 0), (1, "../2")])
def test_invalid_selection(tmp_path, subject, session):
    with pytest.raises(ValueError):
        cohort.local_stieger(tmp_path, subject, session, download=True)


def test_missing_first_session_never_substituted(tmp_path):
    later = tmp_path / "S62_Session_2.mat"
    later.write_bytes(b"local")
    (tmp_path / "S62_Session_1.mat.figshare.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="S62_Session_1.mat"):
        cohort.local_stieger(tmp_path, 62, 1)
    assert cohort.local_stieger(tmp_path, 62, 2) == later


def test_offline_manifest_checked(tmp_path):
    path = tmp_path / "S1_Session_1.mat"
    path.write_bytes(b"abc")
    item = dict(name=path.name, id=1, size=3, computed_md5=hashlib.md5(b"abc").hexdigest())
    path.with_suffix(".mat.figshare.json").write_text(json.dumps(item))
    assert cohort.local_stieger(tmp_path, 1, 1) == path
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="MD5"):
        cohort.local_stieger(tmp_path, 1, 1)


def test_explicit_download_delegates_only_one_session(tmp_path, monkeypatch):
    path = tmp_path / "S2_Session_3.mat"
    fetch = Mock(return_value=path)
    monkeypatch.setattr(cohort, "download_stieger", fetch)
    assert cohort.local_stieger(tmp_path, 2, 3, download=True) == path
    fetch.assert_called_once_with(tmp_path, 2, 3)


def test_download_requires_boolean(tmp_path):
    with pytest.raises(ValueError, match="booleano"):
        cohort.local_stieger(tmp_path, 1, 1, download="False")
