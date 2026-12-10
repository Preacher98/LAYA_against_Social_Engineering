# LAYA_against_Social_Engineering

Utilizzo del modello decisionale **LAYA** per il rilevamento di attacchi di Social Engineering.  
La repository è organizzata in tre cartelle principali che raccolgono i file e gli artefatti impiegati nella tesi sperimentale.

---

## Struttura della Repository

### 📁 Dataset
Contiene i dataset sintetici generati con Gemini Neon e gli script di validazione utilizzati prima dell'addestramento:

* `train_laya_900.jsonl`: dataset di addestramento iniziale (900 record) utilizzato per il fine-tuning del primo modello (`attack_rec_laya`).
* `train_senza_leak.jsonl`: dataset di addestramento ripulito da ridondanze, anomalie e sovrapposizioni con il set di valutazione (674 record).
* `eval_laya_300.jsonl`: dataset di valutazione utilizzato per testare le prestazioni post-addestramento di LAYA.
* `codici_cleanlab/`: sottocartella contenente gli script Python basati su Cleanlab:
  * `audit_chat.py`: per l'analisi qualitativa e la valutazione dei singoli dataset.
  * `checkleak.py`: per il rilevamento del data leakage tra train ed eval set e la pulizia del dataset di training (ridotto da 900 a 674 record utilizzabili).

[Under construction]
<!--
### 📱 Detective_laya
Contiene l'applicativo mobile sviluppato per i test su dispositivo:

* `Detective_laya.apk`: applicazione Android che integra il modello LAYA quantizzato per l'esecuzione in locale, utilizzata per effettuare benchmark su prestazioni, latenza e accuratezza su mobile.

### 🧠 Modelli_LAYA
Contiene i checkpoint dei modelli fine-tuned e il codice di addestramento:

* `attack_rec_laya/`: modello addestrato sul dataset completo (`train_laya_900.jsonl`), affetto da data leakage rispetto a `eval_laya_300.jsonl`.
* `attack_rec_laya_noleak/`: modello definitivo addestrato sul dataset ripulito (`train_senza_leak.jsonl`).
* `LAYA_training.ipynb`: notebook Google Colab utilizzato per il fine-tuning e la valutazione di entrambi i modelli.
-->
