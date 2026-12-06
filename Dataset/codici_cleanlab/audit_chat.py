"""Audit Cleanlab per messaggi singoli e chat a record progressivi (5 per chat).

Uso:  python audit_chat.py dataset.jsonl --out risultati_audit

Idee di fondo:
  * un record isolato con un solo turno è un messaggio singolo, non un blocco incompleto;
  * i 5 record di una chat condividono l'inizio per costruzione: NON sono errori;
  * i duplicati si cercano solo tra chat DIVERSE, confrontandole per intero;
  * in cross-validation una chat (e le sue copie) sta in un solo fold;
  * l'embedding si fa turno per turno, così la fine della chat non viene troncata.
"""
import argparse
import json
import re
from difflib import SequenceMatcher
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # salva il grafico senza aprire finestre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cleanlab import Datalab
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

MODELLO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TARGET = ["attacco", "urgenza", "rischio"]
INIZIO_TURNO = re.compile(r"^\[[^\]]+\]:")          # es. "[Utente]:"


# ---------------------------------------------------------------- 1. lettura
def separa_turni(state):
    """Divide `state` in (intestazione, lista dei turni)."""
    intestazione, turni, liberi = [], [], []
    for riga in state.split("\n"):
        riga = riga.strip()
        if not riga:
            continue
        if INIZIO_TURNO.match(riga):
            turni.append(riga)
        elif turni:
            turni[-1] += " " + riga          # messaggio andato a capo
        elif riga.startswith("[Canale") and riga.endswith("]"):
            intestazione.append(riga)
        else:
            liberi.append(riga)              # testo senza mittente
    if liberi:                               # messaggio singolo "nudo", o testo prima dei turni
        turni.insert(0, " ".join(liberi))
    return " ".join(intestazione), turni


def carica(percorso):
    record, errori = [], []
    with open(percorso, encoding="utf-8-sig") as f:
        for n, riga in enumerate(f, start=1):
            if not riga.strip():
                continue
            try:
                r = json.loads(riga)
                intestazione, turni = separa_turni(r["state"])
                if not turni:
                    raise ValueError("record senza testo")
                record.append({"riga": n, "state": r["state"], "intestazione": intestazione,
                               "turni": turni, "domande": r["questions"],
                               **{t: r["expected"][t] for t in TARGET}})
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as e:
                errori.append({"riga": n, "problema": f"record scartato: {e!r}"})
    return pd.DataFrame(record), errori


# ---------------------------------------------------------------- 2. chat
def assegna_chat(df, dimensione):
    """Stesso gruppo se il record ripete all'inizio i turni del precedente."""
    ids, chat, lunghezza = [], 0, 1
    for i in range(len(df)):
        if i > 0:
            prima, ora = df.turni[i - 1], df.turni[i]
            # due messaggi singoli uguali e consecutivi restano due elementi distinti
            continua = (ora[:len(prima)] == prima and len(ora) > 1
                        and lunghezza < dimensione)
            chat, lunghezza = (chat, lunghezza + 1) if continua else (chat + 1, 1)
        ids.append(chat)
    return np.array(ids)


def assegna_tipo(df):
    """'singolo' = gruppo di un solo record con un solo turno."""
    solo = df.groupby("chat").chat.transform("size") == 1
    return np.where(solo & (df.turni.str.len() == 1), "singolo", "chat")


# ---------------------------------------------------------------- 3. regole
def controlla_regole(df, dimensione):
    problemi = []

    def segnala(riga, gravita, testo):
        problemi.append({"riga": riga, "gravita": gravita, "problema": testo})

    for r in df.itertuples():
        classi = list(r.domande.get("attacco", {}).get("criteria", {}))
        livelli = len(r.domande.get("urgenza", {}).get("criteria", []))
        if r.attacco not in classi:
            segnala(r.riga, "errore", f"attacco '{r.attacco}' non previsto dai criteri")
        if type(r.urgenza) is not int or not 0 <= r.urgenza < livelli:
            segnala(r.riga, "errore", f"urgenza non valida: {r.urgenza!r}")
        if type(r.rischio) is not bool:
            segnala(r.riga, "errore", f"rischio non booleano: {r.rischio!r}")
        if r.attacco == "innocuo" and (r.rischio is True or r.urgenza == 2):
            segnala(r.riga, "da rivedere", "innocuo ma con rischio true o urgenza critica")
        if r.attacco != "innocuo" and r.rischio is False and r.urgenza == 0:
            segnala(r.riga, "da rivedere", "attacco senza rischio né urgenza (ok solo nei primi prefissi)")

    for chat, g in df.groupby("chat"):
        prima_riga = int(g.riga.iloc[0])
        if g.tipo.iloc[0] == "chat" and len(g) != dimensione:
            segnala(prima_riga, "struttura", f"chat {chat}: {len(g)} record invece di {dimensione}")
        for a, b in zip(g.itertuples(), g.iloc[1:].itertuples()):
            if b.turni[:len(a.turni)] != a.turni:
                segnala(b.riga, "struttura", "non estende il record precedente")
            elif len(b.turni) == len(a.turni):
                segnala(b.riga, "struttura", "stessi turni del record precedente")
            if a.attacco != "innocuo" and b.attacco == "innocuo":
                segnala(b.riga, "da rivedere", f"la chat passa da {a.attacco} a innocuo")
            if a.rischio is True and b.rischio is False:
                segnala(b.riga, "da rivedere", "rischio passa da true a false")
        tipi = set(g.attacco) - {"innocuo"}
        if len(tipi) > 1:
            segnala(prima_riga, "da rivedere", f"chat {chat}: più tipi di attacco {sorted(tipi)}")
    return problemi


# ---------------------------------------------------------------- 4. copie tra chat
def normalizza(turno):
    """Toglie nome del mittente, link, IBAN e numeri: smaschera le copie 'a stampo'."""
    t = INIZIO_TURNO.sub("", turno).lower()
    t = re.sub(r"https?://\S+|www\.\S+", "<url>", t)
    t = re.sub(r"\bit\d{2}[a-z][a-z0-9]{20,24}\b", "<iban>", t)
    t = re.sub(r"\d+", "<num>", t)
    return " ".join(t.split())


def confronta_chat(df, soglia):
    """Confronta l'ultimo record (chat completa) di ogni coppia di chat."""
    finali = df.groupby("chat").tail(1).set_index("chat")
    norm = {c: [normalizza(t) for t in turni] for c, turni in finali.turni.items()}
    coppie = []
    for a, b in combinations(norm, 2):
        sa, sb = set(norm[a]), set(norm[b])
        jaccard = len(sa & sb) / len(sa | sb)       # turni condivisi / turni totali
        apertura = 0                                 # turni iniziali identici
        for x, y in zip(norm[a], norm[b]):
            if x != y:
                break
            apertura += 1
        singoli = [c for c in (a, b) if finali.tipo[c] == "singolo"]
        if len(singoli) == 2:                        # due messaggi: confronto a caratteri
            simile = SequenceMatcher(None, norm[a][0], norm[b][0], autojunk=False).ratio()
        else:
            simile = jaccard
        contenuto = (len(singoli) == 1 and len(norm[singoli[0]][0]) >= 30
                     and norm[singoli[0]][0] in (sa if singoli[0] == b else sb))
        if len(singoli) == 2 and simile >= soglia:
            tipo = "messaggi quasi identici"
        elif contenuto:
            tipo = "singolo contenuto in una chat"
        elif not singoli and jaccard >= soglia:
            tipo = "chat quasi identica"
        elif apertura >= 2:
            tipo = "solo apertura uguale"
        else:
            continue
        coppie.append({"chat_a": a, "chat_b": b,
                       "riga_finale_a": finali.riga[a], "riga_finale_b": finali.riga[b],
                       "tipo": tipo, "somiglianza": round(simile, 3), "turni_apertura_uguali": apertura,
                       "etichette_a": ", ".join(f"{t}={finali[t][a]}" for t in TARGET),
                       "etichette_b": ", ".join(f"{t}={finali[t][b]}" for t in TARGET)})
    colonne = ["chat_a", "chat_b", "riga_finale_a", "riga_finale_b", "tipo", "somiglianza",
               "turni_apertura_uguali", "etichette_a", "etichette_b"]
    return pd.DataFrame(coppie, columns=colonne)


def raggruppa_copie(chat_ids, coppie):
    """Union-find: chat copiate tra loro ricevono lo stesso gruppo."""
    padre = {c: c for c in np.unique(chat_ids)}

    def radice(c):
        if padre[c] != c:
            padre[c] = radice(padre[c])
        return padre[c]

    for p in coppie[coppie.tipo != "solo apertura uguale"].itertuples():
        padre[radice(p.chat_a)] = radice(p.chat_b)
    return np.array([radice(c) for c in chat_ids])


# ---------------------------------------------------------------- 5. embedding
def crea_encoder():
    from sentence_transformers import SentenceTransformer
    modello = SentenceTransformer(MODELLO)
    return lambda testi: modello.encode(testi, normalize_embeddings=True, show_progress_bar=True)


def embedding_record(df, encoder, parole=60):
    """Vettore = [media di tutti i turni, media degli ultimi 3, canale (peso 0.3)]."""
    def blocchi(testo):                       # spezza i turni lunghi per non troncarli
        p = testo.split()
        return [" ".join(p[i:i + parole]) for i in range(0, len(p), parole)]

    testi = [t for r in df.itertuples() for t in [r.intestazione or "canale ignoto"] + r.turni]
    unici = list(dict.fromkeys(b for t in testi for b in blocchi(t)))
    vettori = dict(zip(unici, np.asarray(encoder(unici))))      # ogni testo una volta sola

    def vettore(testo):
        return np.mean([vettori[b] for b in blocchi(testo)], axis=0)

    def unita(v):
        return v / (np.linalg.norm(v) + 1e-12)

    X = []
    for r in df.itertuples():
        v = np.array([vettore(t) for t in r.turni])
        canale = vettore(r.intestazione or "canale ignoto")
        X.append(np.concatenate([unita(v.mean(axis=0)), unita(v[-3:].mean(axis=0)),
                                 0.3 * unita(canale)]))
    return np.array(X)


# ---------------------------------------------------------------- 6. Cleanlab
def audit_etichette(df, X, target):
    """Probabilità out-of-sample con fold a gruppi, poi Datalab sulle etichette."""
    # un valore presente in un solo gruppo (es. un refuso) non è valutabile: si esclude
    quanti = df.groupby(df[target].astype(str)).gruppo.nunique()
    tieni = df[target].astype(str).isin(quanti[quanti >= 2].index)
    if not tieni.all():
        print(f"  [{target}] esclusi {(~tieni).sum()} record con valori presenti in un solo gruppo")
    df, X = df[tieni], X[tieni.to_numpy()]
    y = df[target].astype(str).to_numpy()
    gruppi = df.gruppo.to_numpy()
    classi, y_num = np.unique(y, return_inverse=True)
    # il numero di fold è limitato dalla classe presente in meno gruppi
    minimo = min((len(np.unique(gruppi[y == c])) for c in classi), default=0)
    if len(classi) < 2 or minimo < 2:
        print(f"  [{target}] saltato: servono 2+ classi, ognuna in 2+ gruppi di chat")
        return None
    cv = StratifiedGroupKFold(n_splits=min(5, minimo), shuffle=True, random_state=42)
    prob = np.zeros((len(df), len(classi)))
    for train, test in cv.split(X, y_num, gruppi):
        assert not set(gruppi[train]) & set(gruppi[test])      # nessun leakage
        if len(np.unique(y_num[train])) < len(classi):
            print(f"  [{target}] saltato: a un fold di training manca una classe")
            return None
        clf = LogisticRegression(max_iter=3000, C=4.0).fit(X[train], y_num[train])
        prob[test] = clf.predict_proba(X[test])

    lab = Datalab(data={"y": y.tolist()}, label_name="y", verbosity=0)
    lab.find_issues(pred_probs=prob, issue_types={"label": {}})
    ris = lab.get_issues("label")
    tabella = pd.DataFrame({
        "target": target, "riga": df.riga, "chat": df.chat, "tipo": df.tipo,
        "etichetta_data": y, "etichetta_predetta": classi[prob.argmax(axis=1)],
        "label_score": ris.label_score.to_numpy(),
        "segnalata": ris.is_label_issue.to_numpy(), "state": df.state})
    accuratezza = (prob.argmax(axis=1) == y_num).mean()
    print(f"  [{target}] accuratezza out-of-sample {accuratezza:.3f} | "
          f"etichette sospette {tabella.segnalata.sum()}")
    return tabella[tabella.segnalata].sort_values("label_score")


def audit_chat_intere(df, X, tipo):
    """Outlier e near duplicate: un vettore per chat o per messaggio singolo."""
    idx = df[df.tipo == tipo].groupby("chat").tail(1).index
    if len(idx) < 12:
        print(f"  [{tipo}] meno di 12 elementi: audit outlier/duplicati saltato")
        return None
    k = min(10, len(idx) - 1)
    lab = Datalab(data={"chat": df.chat[idx].tolist()}, verbosity=0)
    lab.find_issues(features=X[idx],
                    issue_types={"outlier": {"k": k}, "near_duplicate": {}})
    out = lab.get_issues("outlier")
    dup = lab.get_issues("near_duplicate")
    chat = df.chat[idx].to_numpy()
    return pd.DataFrame({
        "tipo": tipo, "chat": chat, "riga_finale": df.riga[idx].to_numpy(),
        "outlier": out.is_outlier_issue.to_numpy(),
        "outlier_score": out.outlier_score.to_numpy(),
        "near_duplicate": dup.is_near_duplicate_issue.to_numpy(),
        "chat_gemelle": [[int(chat[j]) for j in s] for s in dup.near_duplicate_sets],
        "distanza_vicino": dup.distance_to_nearest_neighbor.to_numpy(),
        "state": df.state[idx].to_numpy()}).sort_values("outlier_score")


# ---------------------------------------------------------------- 7. grafico
def grafico(df, coppie, etichette, chat_intere, percorso):
    fig, assi = plt.subplots(2, 2, figsize=(12, 8))

    def barre(ax, dati, titolo):
        ax.set_title(titolo, loc="left")
        if not dati:
            ax.text(0.5, 0.5, "nessun dato", ha="center", transform=ax.transAxes)
            ax.axis("off")
            return
        b = ax.barh([str(k) for k in dati], list(dati.values()), color="#2a78d6")
        ax.bar_label(b, padding=3)
        ax.invert_yaxis()
        ax.margins(x=0.12)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.set_xticks([])

    barre(assi[0, 0], df.attacco.astype(str).value_counts().to_dict(), "Record per classe di attacco")
    dimensioni = Counter(df[df.tipo == "chat"].groupby("chat").size())
    composizione = {f"chat da {k} record": v for k, v in sorted(dimensioni.items())}
    composizione["messaggi singoli"] = int((df.tipo == "singolo").sum())
    barre(assi[0, 1], composizione, "Composizione del dataset")
    copie = coppie.tipo.value_counts().to_dict()
    if chat_intere is not None:
        copie["segnalati da Cleanlab"] = int(chat_intere.near_duplicate.sum())
    barre(assi[1, 0], copie, "Somiglianze (coppie / elementi)")
    conteggi = {t: len(tab) for t, tab in etichette.items()}
    if chat_intere is not None:
        conteggi["outlier"] = int(chat_intere.outlier.sum())
    barre(assi[1, 1], conteggi, "Etichette sospette e outlier")
    fig.tight_layout()
    fig.savefig(percorso, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Audit Cleanlab per chat multiturno")
    p.add_argument("dataset")
    p.add_argument("--out", default="risultati_audit")
    p.add_argument("--dimensione", type=int, default=5, help="record per chat")
    p.add_argument("--soglia", type=float, default=0.8, help="somiglianza per dire 'copia'")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[1/5] Lettura")
    df, errori = carica(a.dataset)
    if df.empty:
        raise SystemExit(f"Nessun record valido. Primi errori: {errori[:3]}")
    df["chat"] = assegna_chat(df, a.dimensione)
    df["tipo"] = assegna_tipo(df)
    in_chat = df[df.tipo == "chat"]
    print(f"  {len(df)} record validi, {len(errori)} scartati")
    print(f"  {in_chat.chat.nunique()} chat, {(df.tipo == 'singolo').sum()} messaggi singoli")
    print(f"  record per chat: {dict(sorted(Counter(in_chat.groupby('chat').size()).items()))}")

    print("[2/5] Regole logiche e strutturali")
    regole = pd.DataFrame(errori + controlla_regole(df, a.dimensione),
                          columns=["riga", "gravita", "problema"])
    regole["gravita"] = regole.gravita.fillna("errore")
    regole.to_csv(out / "report_regole.csv", index=False)
    print(f"  {len(regole)} segnalazioni")

    print("[3/5] Confronto tra chat diverse")
    coppie = confronta_chat(df, a.soglia)
    coppie.to_csv(out / "report_chat_duplicate.csv", index=False)
    df["gruppo"] = raggruppa_copie(df.chat.to_numpy(), coppie)
    print(f"  coppie: {coppie.tipo.value_counts().to_dict()}")

    print("[4/5] Embedding turno per turno")
    X = embedding_record(df, crea_encoder())

    print("[5/5] Audit Cleanlab")
    etichette = {t: tab for t in TARGET if (tab := audit_etichette(df, X, t)) is not None}
    if etichette:
        pd.concat(etichette.values()).to_csv(out / "report_etichette.csv", index=False)
    parti = [audit_chat_intere(df, X, t) for t in ("chat", "singolo") if (df.tipo == t).any()]
    parti = [t for t in parti if t is not None]
    chat_intere = pd.concat(parti) if parti else None
    if chat_intere is not None:
        chat_intere.to_csv(out / "report_chat_intere.csv", index=False)
        print(f"  outlier {chat_intere.outlier.sum()} | "
              f"near duplicate {chat_intere.near_duplicate.sum()}")
    grafico(df, coppie, etichette, chat_intere, out / "riepilogo.png")
    print(f"Fatto. Report in: {out.resolve()}")


if __name__ == "__main__":
    main()