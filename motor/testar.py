"""Verifica eventos, ordem das datas, rótulos, exclusões e partições sem dados pessoais."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from scipy.io import savemat
from dados import demo, juntar, stieger, wap
from rodar import divisoes

x,n,d = juntar(demo())
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    rows = []
    for i, date in enumerate(["2025-02-01","2025-01-01"]):
        raw = mne.io.RawArray(np.random.default_rng(i).normal(0,1e-6,(7,2000)),
                              mne.create_info(n,200,"eeg"))
        raw.set_annotations(mne.Annotations([1,5],[0,0],["Stim/769","770"]))
        path = root/f"{i}_raw.fif"
        raw.save(path)
        rows.append(dict(subject="01",type="Trn1",full_date=date,session_nb=1,
                         recording_id=i,final_repaired_file=path))
    master = root/"final_master.csv"
    pd.DataFrame(rows).to_csv(master,index=False)
    a, _, tab = juntar(wap(master,["01"],[1,2],"Trn1"))
    assert a.shape==(4,7,300) and tab.y.tolist()==[0,1,0,1]
    assert tab.session.tolist()==[2,2,1,1]
    data, times, trials = [np.empty(4,object) for _ in range(3)]
    for i in range(4):
        data[i] = np.random.default_rng(i).normal(size=(7,5000))
        times[i] = np.arange(-2000,3000)/1000
        trials[i] = dict(tasknumber=3 if i==2 else 1,targetnumber=1+i%2,
                         artifact=int(i==3),runnumber=1)
    mat = root/"test.mat"
    savemat(mat,dict(BCI=dict(data=data,time=times,SRATE=1000,TrialData=trials,
               chaninfo=dict(label=np.array(n,object),noisechan=7))))
    a, _, tab = juntar([stieger(mat,1,1)])
    assert tab.y.tolist()==[1,0] and a.shape==(2,6,300)

for modo in ["intra","sessoes","loso"]:
    df = pd.concat([d,d.assign(subject="outro")],ignore_index=True)
    for tr,te in divisoes(df,modo):
        assert not set(tr)&set(te)
        key = {"intra":"run","sessoes":"session","loso":"subject"}[modo]
        assert not set(df.loc[tr,key])&set(df.loc[te,key])
print("OK nos formatos e nas divisões")
