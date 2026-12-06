"""Cerca data leakage tra train ed eval. Va tenuto nella stessa cartella di audit_chat.py.
 
Uso:  python check_leak.py train.jsonl eval.jsonl --out risultati_leak
"""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
import audit_chat as a
 
LIVELLI = {1: "1 record identico", 2: "2 identico dopo normalizzazione",
           3: "3 quasi copia lessicale", 4: "4 sospetto semantico", 9: "nessun segnale"}
MINIMO = 30      # sotto questa lunghezza ("ok", "ciao") una coincidenza non conta
 
 
def prepara(percorso):
    df, errori = a.carica(percorso)
    if df.empty:
        raise SystemExit(f"Nessun record valido in {percorso}")
    df["chat"] = a.assegna_chat(df, 5)
    df["tipo"] = a.assegna_tipo(df)
    df["norm"] = [tuple(a.normalizza(t) for t in turni) for turni in df.turni]
    print(f"{percorso}: {len(df)} record, {df.chat.nunique()} elementi, {len(errori)} scartati")
    return df
 
 
def somiglianza(x, y, soglia):
    """x, y = ultimo record di due elementi. Restituisce (è una quasi copia?, punteggio)."""
    sx, sy = set(x.norm), set(y.norm)
    if x.tipo != y.tipo:                      # singolo contenuto in una chat
        singolo, chat = (x, sy) if x.tipo == "singolo" else (y, sx)
        dentro = len(singolo.norm[0]) >= MINIMO and singolo.norm[0] in chat
        return dentro, float(dentro)
    tx, ty = " ".join(x.norm), " ".join(y.norm)
    if min(len(tx), len(ty)) < MINIMO:
        return False, 0.0
    jaccard = len(sx & sy) / len(sx | sy) if x.tipo == "chat" else 0.0
    m = SequenceMatcher(None, tx, ty, autojunk=False)
    # quick_ratio è un limite superiore veloce: evita il calcolo completo se inutile
    caratteri = m.ratio() if m.quick_ratio() >= soglia else 0.0
    punteggio = max(jaccard, caratteri)
    return punteggio >= soglia, punteggio
 
 
def main():
    p = argparse.ArgumentParser(description="Controllo data leakage train/eval")
    p.add_argument("train")
    p.add_argument("eval")
    p.add_argument("--out", default="risultati_leak")
    p.add_argument("--soglia", type=float, default=0.8, help="soglia lessicale")
    p.add_argument("--soglia-sem", type=float, default=0.92, help="soglia coseno, da tarare")
    arg = p.parse_args()
    out = Path(arg.out)
    out.mkdir(parents=True, exist_ok=True)
 
    train, ev = prepara(arg.train), prepara(arg.eval)
 
    # Livelli 1 e 2: confronto di TUTTI i record (intercetta anche prefissi di chat)
    grezzi, normali = {}, {}
    for r in train.itertuples():
        grezzi.setdefault(r.state.strip(), []).append(r.Index)
        if len(" ".join(r.norm)) >= MINIMO:
            normali.setdefault(r.norm, []).append(r.Index)
 
    # Livelli 3 e 4: un rappresentante per elemento (ultimo record)
    ft = train.groupby("chat").tail(1).reset_index(drop=True)
    fe = ev.groupby("chat").tail(1).reset_index(drop=True)
    print("Embedding...")
    tutti = pd.concat([ft, fe], ignore_index=True)
    X = a.embedding_record(tutti, a.crea_encoder())
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Xt, Xe = X[:len(ft)], X[len(ft):]
    S = Xe @ Xt.T                              # coseno: righe = eval, colonne = train
 
    risultati, contaminate = [], set()         # chat del train da togliere (livelli 1-3)
    for i, e in enumerate(fe.itertuples()):
        trovati = []                           # (livello, indice in train)
        for r in ev[ev.chat == e.chat].itertuples():
            for livello, indice, chiave in ((1, grezzi, r.state.strip()), (2, normali, r.norm)):
                trovati += [(livello, j) for j in indice.get(chiave, [])]
        lessicale = 0.0
        for t in ft.itertuples():
            copia, punti = somiglianza(e, t, arg.soglia)
            lessicale = max(lessicale, punti)
            if copia:
                trovati.append((3, train.index[train.riga == t.riga][0]))
        contaminate.update(train.chat[j] for _, j in trovati)
 
        vicino = int(S[i].argmax())
        if trovati:
            livello, j = min(trovati)
        elif S[i, vicino] >= arg.soglia_sem:
            livello, j = 4, train.index[train.riga == ft.riga[vicino]][0]
        else:
            livello, j = 9, train.index[train.riga == ft.riga[vicino]][0]
        risultati.append({
            "livello": LIVELLI[livello], "tipo": e.tipo, "riga_eval": e.riga,
            "riga_train": train.riga[j], "somiglianza_lessicale": round(lessicale, 3),
            "similarita_semantica": round(float(S[i, vicino]), 3),
            "riga_train_semantica": ft.riga[vicino],
            "state_eval": e.state, "state_train": train.state[j],
            "state_train_semantico": ft.state[vicino]})
 
    ris = pd.DataFrame(risultati).sort_values(["livello", "similarita_semantica"],
                                              ascending=[True, False])
    ris.to_csv(out / "leak_report.csv", index=False)
    conteggi = ris.livello.value_counts().reindex(list(LIVELLI.values()), fill_value=0)
    print("\nElementi dell'eval per livello più grave:")
    for nome, n in conteggi.items():
        print(f"  {nome:34s} {n:5d}  ({100 * n / len(ris):.1f}%)")
 
    # train ripulito: si tolgono le chat intere coinvolte nei livelli 1-3
    tenute = set(train.riga[~train.chat.isin(contaminate)])
    with open(arg.train, encoding="utf-8-sig") as f, \
         open(out / "train_senza_leak.jsonl", "w", encoding="utf-8") as g:
        g.writelines(r.rstrip("\n") + "\n" for n, r in enumerate(f, 1) if n in tenute)
    print(f"Train: tolti {len(train) - len(tenute)} record su {len(train)}")
 
    # grafico: eval->train confrontato con train->train (escluso se stesso)
    T = Xt @ Xt.T
    np.fill_diagonal(T, -1)
    fig, (s, d) = plt.subplots(1, 2, figsize=(12, 4))
    s.barh(conteggi.index, conteggi.values, color="#2a78d6")
    s.bar_label(s.containers[0], padding=3)
    s.invert_yaxis()
    s.margins(x=0.12)
    s.set_title("Elementi dell'eval per livello", loc="left")
    tutte = np.concatenate([S.max(axis=1), T.max(axis=1)])
    bins = np.linspace(tutte.min(), 1.0001, 30)
    for valori, nome, colore in ((T.max(axis=1), "train → train", "#eb6834"),
                                 (S.max(axis=1), "eval → train", "#2a78d6")):
        d.hist(valori, bins=bins, density=True, histtype="step", linewidth=2,
               label=nome, color=colore)
    d.axvline(arg.soglia_sem, color="gray", linestyle="--", label="soglia semantica")
    d.set_title("Similarità col vicino più prossimo", loc="left")
    d.set_xlabel("coseno")
    d.set_ylabel("densità")
    d.legend()
    fig.tight_layout()
    fig.savefig(out / "leak.png", dpi=150)
    print(f"Report in: {out.resolve()}")
 
 
if __name__ == "__main__":
    main()
 