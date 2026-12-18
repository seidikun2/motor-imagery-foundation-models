"""Seleção explícita de participantes e sessões do Stieger 2021."""

from pathlib import Path

from .download import download_stieger


def stieger_subjects() -> list[int]:
    """IDs definidos em MOABB Stieger2021.__init__ (ver docs/stieger.md)."""
    return list(range(1, 63))


def local_stieger(
    directory: str | Path, subject: int, session: int, download: bool = False
) -> Path:
    """Resolve o par exato, sem substituir uma sessão ausente pela seguinte.

    Sem download, aceita MAT fornecido localmente sem manifesto como não
    verificado. Se houver manifesto, confere tamanho e MD5 também offline.
    """
    if type(subject) is not int or subject not in stieger_subjects():
        raise ValueError("Participante Stieger deve ser um inteiro de 1 a 62")
    if type(session) is not int or session < 1:
        raise ValueError("Sessão Stieger deve ser um inteiro positivo")
    if type(download) is not bool:
        raise ValueError("download deve ser booleano")
    root = Path(directory).expanduser()
    path = root / f"S{subject}_Session_{session}.mat"
    if not download and not path.is_file():
        raise FileNotFoundError(f"{path.name} ausente no cache local (modo offline)")
    if download or path.with_suffix(".mat.figshare.json").exists():
        return download_stieger(root, subject, session)
    return path
