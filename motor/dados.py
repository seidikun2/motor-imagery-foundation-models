"""Uma linha por tentativa. EEG em µV, y=0 esquerda, y=1 direita."""
from pathlib import Path
import re
import mne
import numpy as np
import pandas as pd
import pooch
import requests
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly

FS = 200
MONT = mne.channels.make_standard_montage("colin27_1005")
NAMES = {n.upper(): n for n in MONT.ch_names}
mne.set_log_level("ERROR")


def preparar(x, fs):
    # Recorte antes da filtragem para não incluir o feedback seguinte.
    x = resample_poly(x, FS, int(fs), axis=-1)[..., :300]
    sos = butter(4, [5, 35], fs=FS, btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    if x.shape[-1] != 300 or not np.isfinite(x).all():
        raise ValueError("Época incompleta ou com NaN/Inf")
    return x.astype("float32")


def baixar(pasta, sujeito, sessao):
    nome = f"S{sujeito}_Session_{sessao}.mat"
    path = Path(pasta) / nome
    if path.exists():
        return path
    r = requests.get("https://api.figshare.com/v2/articles/13123148", timeout=60)
    r.raise_for_status()
    item = next((f for f in r.json()["files"] if f["name"] == nome), None)
    if not item:
        raise ValueError(f"{nome} ausente no Figshare")
    return pooch.retrieve(f"https://ndownloader.figshare.com/files/{item['id']}", "md5:" + item["computed_md5"],
                          fname=nome, path=pasta, progressbar=True)


def stieger(path, sujeito, sessao):
    b = loadmat(path, squeeze_me=True, struct_as_record=False)["BCI"]
    fs = int(b.SRATE)
    bad = np.atleast_1d(b.chaninfo.noisechan)
    canais = {i: NAMES[str(n).strip().upper()] for i, n in enumerate(b.chaninfo.label)
              if i+1 not in bad and str(n).strip().upper() in NAMES}
    x, meta = [], []
    for i, t in enumerate(b.TrialData):
        if t.tasknumber != 1 or t.targetnumber not in (1, 2) or t.artifact != 0:
            continue
        zero = np.argmin(np.abs(b.time[i]))
        if abs(b.time[i][zero]) > 1/fs or abs(zero-2*fs) > 1:
            raise ValueError("Confira a origem do tempo do Stieger")
        x.append(b.data[i][list(canais), zero+fs//2:zero+2*fs])
        meta.append([str(sujeito), sessao, str(t.runnumber), i+1, int(t.targetnumber == 1), ""])
    return preparar(np.array(x), fs), list(canais.values()), meta


def wap(master, sujeitos, sessoes, tipo):
    tab = pd.read_csv(master, dtype={"subject": str})
    tab = tab[tab.subject.isin(sujeitos) & (tab.type == tipo)].copy()
    tab["full_date"] = pd.to_datetime(tab.full_date, errors="raise")
    if tab.full_date.isna().any():
        raise ValueError("Corrija datas vazias no master")
    tab["session_nb"] = tab.groupby("subject").full_date.rank(method="dense").astype(int)
    tab = tab[tab.session_nb.isin(sessoes)]
    col = "final_repaired_file" if "final_repaired_file" in tab else "repaired_file"
    if tab[col].duplicated().any():
        raise ValueError("FIF repetido no master")
    for _, row in tab.iterrows():
        p = Path(row[col]).expanduser()
        if not p.is_absolute():
            p = Path(master).parent / p
        raw = mne.io.read_raw_fif(p, preload=True).pick("eeg", exclude="bads")
        raw.pick(raw.ch_names[:16])
        nomes = [NAMES.get(n.strip().upper()) for n in raw.ch_names]
        if None in nomes:
            raise ValueError(f"Revise nomes e montagem dos eletrodos: {raw.ch_names}")
        def codigo(desc):
            match = re.search(r"(\d+)\s*$", desc)
            return int(match[1]) if match and match[1] in ("769", "770") else None
        ev, _ = mne.events_from_annotations(raw, event_id=codigo)
        fs = raw.info["sfreq"]
        if fs != int(fs):
            raise ValueError("Esperava frequência inteira")
        ep = mne.Epochs(raw, ev, tmin=.5, tmax=2-1/fs, baseline=None,
                        reject_by_annotation=True, preload=True, proj=False)
        meta = [[row.subject, int(row.session_nb), str(row.recording_id),
                 int(e[0]), int(e[2] == 770), str(row.full_date.date())] for e in ep.events]
        if meta:
            yield preparar(ep.get_data()*1e6, fs), nomes, meta


def juntar(registros):
    registros = list(registros)
    if not registros:
        raise ValueError("Nenhum registro. Confira subject, session_nb e type.")
    nomes = [c for c in registros[0][1] if all(c in n for _, n, _ in registros)]
    if len(set(nomes)) < 6 or any(len(n)!=len(set(n)) for _,n,_ in registros):
        raise ValueError(f"Montagem incompatível: {nomes}")
    x = np.concatenate([a[:, [n.index(c) for c in nomes]] for a, n, _ in registros])
    df = pd.DataFrame([m for _, _, rows in registros for m in rows],
                      columns=["subject", "session", "run", "trial", "y", "date"])
    if df.duplicated(["subject","session","run","trial"]).any():
        raise ValueError("Tentativas duplicadas")
    return x, nomes, df


def demo():
    rng = np.random.default_rng(42)
    nomes = "FC3 FC4 C3 Cz C4 CP3 CP4".split()
    for s in [1, 2]:
        y = np.tile([0,1], 24)
        x = rng.normal(0, 3, (48, len(nomes), 300))
        for i, label in enumerate(y):
            x[i, 2+2*label] += rng.uniform(0,4)*np.sin(2*np.pi*10*np.arange(300)/FS)
        yield preparar(x, FS), nomes, [["demo", s, str(i//12), i, v, ""] for i,v in enumerate(y)]
