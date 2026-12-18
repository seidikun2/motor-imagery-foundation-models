from pathlib import Path
import numpy as np
import mne
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from dados import MONT, FS


def classicos():
    return {
        "CSP-LDA": make_pipeline(CSP(n_components=6, reg="oas", log=True), LDA()),
        "OAS-TS-SVM": make_pipeline(Covariances(estimator="oas"), TangentSpace(),
                                    StandardScaler(), SVC(C=1)),
        "OAS-TS-LR": make_pipeline(Covariances(estimator="oas"), TangentSpace(),
                                   StandardScaler(), LogisticRegression(max_iter=2000))
    }


def info_eeg(nomes):
    return mne.create_info(nomes, FS, "eeg").set_montage(MONT)


def posicoes(nomes):
    # Mesma transformação head -> MNI305 usada no neuralset.
    info = info_eeg(nomes)
    xyz = np.array([c["loc"][:3] for c in info["chs"]])
    path = Path(mne.__file__).parent / "data/fsaverage/fsaverage-trans.fif"
    return mne.transforms.apply_trans(mne.read_trans(path), xyz)


class UBM:
    def __init__(self, tamanho, nomes, device, batch, pooling):
        import torch
        from universal_brain import load_encoder
        self.net = load_encoder(tamanho, device="eeg").to(device).eval()
        self.pos = torch.tensor(posicoes(nomes), dtype=torch.float32, device=device)
        self.batch = batch
        self.pooling = pooling

    def features(self, x):
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(x), self.batch):
                a = np.clip((x[i:i+self.batch]-self.med)/self.iqr, -20, 20)
                z = torch.tensor(a, device=self.pos.device, dtype=torch.float32)
                tokens = self.net(x=z, channel_positions=self.pos.expand(len(z), -1, -1))
                features = tokens.flatten(1) if self.pooling=="flat" else tokens.mean(1)
                out.append(features.cpu().numpy())
        return np.concatenate(out)

    def fit(self, x, y):
        q1, self.med, q3 = np.percentile(x, [25,50,75], axis=(0,2), keepdims=True)
        self.iqr = np.maximum(q3-q1, 1e-6)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.clf.fit(self.features(x), y)
        return self

    def decision_function(self, x):
        return self.clf.decision_function(self.features(x))
