import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from dados import demo, wap, stieger, baixar, juntar
from modelos import UBM, classicos
from interpretar import explicar, figura


def divisoes(df, modo):
    if modo == "loso":
        if df.subject.nunique()<2:
            raise ValueError("LOSO requer ao menos dois participantes")
        for s in df.subject.unique():
            yield df.index[df.subject!=s], df.index[df.subject==s]
        return
    for _, sub in df.groupby("subject"):
        if modo == "sessoes":
            primeira = sub.session.min()
            for _, teste in sub[sub.session!=primeira].groupby("session"):
                yield sub.index[sub.session==primeira], teste.index
        else:
            for _, sess in sub.groupby("session"):
                if sess.run.nunique()>1:
                    for r in sess.run.unique():
                        yield sess.index[sess.run!=r], sess.index[sess.run==r]
                else:
                    n = min(5, sess.y.value_counts().min())
                    cv = StratifiedKFold(n, shuffle=True, random_state=42)
                    for a,b in cv.split(sess, sess.y):
                        yield sess.index[a], sess.index[b]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fonte", choices=["demo","wap","stieger"])
    p.add_argument("--master")
    p.add_argument("--tipo", default="Trn1")
    p.add_argument("--pasta", default="dados/stieger")
    p.add_argument("--sujeitos", nargs="+", default=["1"])
    p.add_argument("--sessoes", nargs="+", type=int, default=[1,2])
    p.add_argument("--modo", choices=["sessoes","intra","loso"],default="sessoes")
    p.add_argument("--modelos", nargs="*", default=["tiny"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pooling", choices=["flat","mean"], default="flat")
    p.add_argument("--explicar", default="UBM-tiny", help="nome do pipeline, todos ou nenhum")
    p.add_argument("--saida", default="resultados")
    a = p.parse_args()
    out = Path(a.saida)
    if out.exists() and any(out.iterdir()):
        p.error("Escolha outra pasta --saida para preservar os resultados anteriores")
    out.mkdir(parents=True,exist_ok=True)
    if a.fonte=="demo":
        registros = demo()
    elif a.fonte=="wap":
        if not a.master:
            p.error("Informe --master final_master.csv")
        registros = wap(a.master,a.sujeitos,a.sessoes,a.tipo)
    else:
        registros = (stieger(baixar(a.pasta,s,t),s,t) for s in a.sujeitos for t in a.sessoes)
    x, nomes, df = juntar(registros)
    if a.fonte!="demo":
        ausentes = {(s,t) for s in a.sujeitos for t in a.sessoes} - set(zip(df.subject,df.session))
        if ausentes:
            raise ValueError(f"Sessões ausentes: {ausentes}")
    print(nomes, df.groupby(["subject","session","y"]).size(),flush=True)
    (out/"config.json").write_text(json.dumps(dict(vars(a),canais=nomes),indent=2))
    df.to_csv(out/"tentativas.csv",index=False)
    y = df.y.to_numpy()
    splits = list(divisoes(df,a.modo))
    if not splits:
        raise ValueError("Selecione mais sessões ou use --modo intra")
    for tr,te in splits:
        if len(set(y[tr]))<2 or len(set(y[te]))<2 or len(tr.intersection(te)):
            raise ValueError("Divisão inválida. Confira os rótulos e blocos")
    scores, pred, efeitos = [], [], []
    def executar():
        yield from classicos().items()
        for tamanho in a.modelos:
            yield "UBM-"+Path(tamanho).name, UBM(tamanho,nomes,a.device,a.batch,a.pooling)
    for nome, modelo in executar():
        for k,(tr,te) in enumerate(splits):
            inicio = perf_counter()
            modelo.fit(x[tr],y[tr])
            z = modelo.decision_function(x[te])
            chave = dict(modelo=nome,fold=k,subject=df.subject[te[0]],
                         session="todas" if a.modo=="loso" else df.session[te[0]])
            linha = dict(**chave,n_train=len(tr),n_test=len(te),
                         bacc=balanced_accuracy_score(y[te],z>0),
                         auc=roc_auc_score(y[te],z),segundos=perf_counter()-inicio)
            print(linha,flush=True)
            scores.append(linha)
            pred.append(df.loc[te].assign(modelo=nome,fold=k,score=z,pred=(z>0).astype(int)))
            pd.DataFrame(scores).to_csv(out/"metricas.csv",index=False)
            pd.concat(pred).to_csv(out/"predicoes.csv",index=False)
            if a.explicar in ("todos",nome):
                linhas = [dict(**chave,**r) for r in explicar(modelo,x[te],y[te],nomes,z)]
                efeitos.extend(linhas)
                pd.DataFrame(efeitos).to_csv(out/"interpretacao.csv",index=False)
                figura(pd.DataFrame(linhas),nomes,out/f"{nome}_fold{k}.png")
    if not efeitos and a.explicar!="nenhum":
        print("Nenhum modelo correspondeu a --explicar")

if __name__=="__main__":
    main()
