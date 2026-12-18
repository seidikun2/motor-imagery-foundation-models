"""Leitura de uma sessão MAT do Stieger 2021, sem recorte ou filtragem."""

import mne
import numpy as np
from scipy.io import loadmat

from .core import Trial


def _channel_info(channels, sfreq):
    labels = [str(name).strip() for name in np.atleast_1d(channels.label)]
    if not all(labels) or not labels or len(set(map(str.upper, labels))) != len(labels):
        raise ValueError("Rótulos de canais vazios ou duplicados")
    bad = np.atleast_1d(channels.noisechan)
    if not all(i in range(1, len(labels) + 1) for i in bad):
        raise ValueError("Índice MATLAB inválido em noisechan")

    montage = mne.channels.make_standard_montage("colin27_1005")
    standard = {name.upper(): name for name in montage.ch_names}
    picks = [i for i, label in enumerate(labels) if label.upper() in standard]
    if not picks:
        raise ValueError("Nenhum canal EEG reconhecido na montagem")
    names = [standard[labels[i].upper()] for i in picks]
    info = mne.create_info(names, sfreq, "eeg")
    info.set_montage(montage)
    info["bads"] = [name for i, name in zip(picks, names) if i + 1 in bad]
    return labels, picks, info


def _trial_metadata(record):
    """Preserva escalares de TrialData sem inferir a codificação do desfecho."""
    fields = {}
    for key in record._fieldnames:
        value = getattr(record, key)
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, int, float)):
            fields[key] = None if isinstance(value, float) and not np.isfinite(value) else value
    for key in ("tasknumber", "targetnumber", "runnumber", "artifact"):
        value = fields.get(key)
        if not isinstance(value, (float, int)) or int(value) != value:
            raise ValueError(f"TrialData.{key} ausente ou inválido")
        fields[key] = int(value)
    length = fields.get("triallength")
    if length is not None and (not isinstance(length, (int, float)) or length < 0):
        raise ValueError("triallength inválido")
    return fields


def _clock(time, sfreq, index):
    """Identifica a escala pela grade inteira, sem deslocar o zero nem o EEG."""
    context = f"BCI.time inválido na tentativa {index} (SRATE={sfreq:g}, n={time.size})"
    if time.size <= 2 * sfreq:
        raise ValueError(f"{context}: o vetor não alcança o zero esperado")
    if not np.isfinite(time).all():
        raise ValueError(f"{context}: valores não finitos")

    # A tolerância de 0,001 amostra vale nas duas escalas, inclusive para float32.
    expected = np.arange(time.size) / sfreq - 2
    for unit, scale in (("s", 1), ("ms", 1000)):
        seconds = time / scale
        if np.allclose(seconds, expected, rtol=0, atol=1e-3 / sfreq):
            return float(seconds[0]), unit, int(np.argmin(np.abs(seconds)))

    raise ValueError(
        f"{context}: início={time[0]:.10g}, fim={time[-1]:.10g}, "
        f"passo mediano={np.median(np.diff(time)):.10g}, "
        f"índice mais próximo de zero={np.argmin(np.abs(time))}, "
        f"esperado={2 * sfreq:g}. Confira a escala (s ou ms) e a continuidade."
    )


def read_stieger(path, subject, session, *, time_origin="unknown"):
    """Gera uma Trial por tentativa original, inclusive fora do recorte LR.

    O evento é targetnumber e a classe LR vem do alvo (2 esquerda, 1 direita).
    metadata mantém escalares de TrialData, inclusive triallength em segundos
    e campos de resultado quando presentes, além de canais originais e montagem
    de referência estimada. A conversão de µV para V segue o leitor do MOABB.
    time_origin apenas nomeia o zero de BCI.time, sem deslocar o sinal. O índice
    trial começa em 1 e corresponde à posição no arquivo antes das exclusões.
    """
    if time_origin not in ("unknown", "target", "feedback"):
        raise ValueError("time_origin deve ser unknown, target ou feedback")
    if not str(subject).isdecimal() or int(subject) < 1 or type(session) is not int or session < 1:
        raise ValueError("Participante e sessão devem ser inteiros positivos")
    bci = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["BCI"])["BCI"]
    sfreq = float(bci.SRATE)
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError("SRATE inválido")
    labels, picks, info = _channel_info(bci.chaninfo, sfreq)
    noise = [int(i) for i in np.atleast_1d(bci.chaninfo.noisechan)]
    records = np.atleast_1d(bci.TrialData)
    # squeeze_me também remove o eixo de tentativas em arquivos com uma só célula.
    data = [bci.data] if len(records) == 1 else bci.data
    times = [bci.time] if len(records) == 1 else bci.time
    if not len(records) or len(records) != len(data) or len(records) != len(times):
        raise ValueError("Contagem incompatível entre TrialData, data e time")

    for index, (record, eeg, time) in enumerate(zip(records, data, times), 1):
        time = np.asarray(time, dtype=float)
        eeg = np.atleast_2d(eeg)
        if time.ndim != 1 or eeg.shape != (len(labels), time.size):
            raise ValueError(f"Dimensões de EEG, canais e tempo incompatíveis na tentativa {index}")
        tmin, unit, zero_sample = _clock(time, sfreq, index)

        fields = _trial_metadata(record)
        task, target = fields["tasknumber"], fields["targetnumber"]
        reasons = []
        if task != 1:
            reasons.append("non_lr_task")
        elif target not in (1, 2):
            reasons.append("invalid_target")
        label = None if reasons else int(target == 1)
        if fields["artifact"]:
            reasons.append("artifact")
        if not np.isfinite(eeg[picks]).all():
            reasons.append("nonfinite")
        # resultind é um índice MATLAB. O instante é relativo ao zero do MAT.
        result = fields.get("resultind")
        if isinstance(result, (float, int)) and int(result) == result and zero_sample < result <= time.size:
            elapsed = (int(result) - 1 - zero_sample) / sfreq
            fields["result_time_s"] = elapsed
            if fields.get("triallength") is not None:
                fields["control_offset_s"] = round(elapsed - fields["triallength"], 9)
        yield Trial(
            dataset="stieger", subject=str(subject), session=int(session),
            run=str(fields["runnumber"]), trial=index,
            condition="LR" if task == 1 else f"task_{task}",
            event=target, label=label,
            data=None if reasons else eeg[picks] * 1e-6,
            info=info.copy(), tmin=tmin, time_origin=time_origin,
            exclusions=tuple(reasons),
            metadata={**fields, "time_unit": unit, "zero_sample": zero_sample,
                      "original_channels": labels, "noisechan": noise,
                      "montage": "colin27_1005"},
        )
