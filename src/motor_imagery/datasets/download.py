"""Download seletivo de uma sessão do Stieger 2021, com cache local."""

import hashlib
import json
import re
from pathlib import Path

import requests

ARTICLE = "https://api.figshare.com/v2/articles/13123148"
FILES = "https://ndownloader.figshare.com/files/"


def _metadata(path: Path) -> dict:
    """Fixar a versão observada para conferir também o cache sem rede."""
    manifest = path.with_suffix(".mat.figshare.json")
    if manifest.exists():
        item = json.loads(manifest.read_text())
    else:
        with requests.get(ARTICLE, timeout=60) as response:
            response.raise_for_status()
            article = response.json()
        matches = [f for f in article["files"] if f["name"] == path.name]
        if len(matches) != 1:
            raise ValueError(f"Esperado um único arquivo {path.name} no Figshare")
        item = {key: matches[0][key] for key in ("name", "id", "size", "computed_md5")}
        item["version"] = article["version"]
    if (
        item["name"] != path.name
        or not isinstance(item["id"], int) or item["id"] <= 0
        or not isinstance(item["size"], int) or item["size"] <= 0
        or not re.fullmatch(r"[a-fA-F0-9]{32}", item["computed_md5"])
    ):
        raise ValueError("Manifesto inválido")
    if not manifest.exists():
        with manifest.open("x") as f:
            json.dump(item, f, indent=2)
    return item


def _transfer(part: Path, item: dict) -> None:
    size = item["size"]
    if part.is_symlink() or (part.exists() and part.stat().st_nlink != 1):
        raise ValueError("O arquivo temporário não pode ser um link")
    offset = part.stat().st_size if part.exists() else 0
    if offset == size:
        return
    headers = {"Accept-Encoding": "identity"}
    if 0 < offset < size:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(
        FILES + str(item["id"]), headers=headers, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        if response.status_code == 206:
            expected = f"bytes {offset}-{size - 1}/{size}"
            if response.headers.get("Content-Range") != expected:
                raise ValueError("Content-Range incompatível com a retomada")
        elif response.status_code == 200:
            offset = 0  # Servidor ignorou Range. Reiniciar apenas o temporário.
        else:
            raise ValueError("Resposta inesperada do Figshare")
        with part.open("ab" if offset else "wb") as f:
            for chunk in response.iter_content(chunk_size=1024**2):
                if f.tell() + len(chunk) > size:
                    raise ValueError("Download maior que o tamanho publicado")
                f.write(chunk)


def download_stieger(directory: str | Path, subject: int, session: int) -> Path:
    """Baixar ou verificar uma sessão. Repetir a chamada retoma uma interrupção."""
    if any(type(n) is not int or n < 1 for n in (subject, session)):
        raise ValueError("Participante e sessão devem ser inteiros positivos")
    path = Path(directory) / f"S{subject}_Session_{session}.mat"
    path.parent.mkdir(parents=True, exist_ok=True)
    item = _metadata(path)
    source = path if path.exists() else path.with_suffix(".mat.part")
    if source != path:
        _transfer(source, item)
    if source.stat().st_size != item["size"]:
        raise ValueError(f"Tamanho incorreto de {source.name}")
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != item["computed_md5"].lower():
        if source != path:
            source.unlink()  # Descartar somente o temporário corrompido.
        raise ValueError(f"MD5 incorreto de {source.name}")
    if source != path:
        path.hardlink_to(source)  # Publicação atômica sem sobrescrever originais.
        source.unlink()
    return path
