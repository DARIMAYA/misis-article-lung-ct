"""Шаг 1. Выгрузка признаков узлов из LIDC-IDRI (pylidc) в attributes.csv.

Запуск там же, где собирали банк (pylidc уже настроен):  python extract_attributes.py
Ключ узла (pid, j): j - номер кластера аннотаций в исследовании (scan.cluster_annotations()).
ВАЖНО: порядок кластеров должен совпадать с порядком узлов в банке. Скрипт сверяет медианную оценку
злокачественности с колонкой банка (bank_meta.csv: pid, j, mal_median) и печатает долю совпадений.
Если совпадений меньше 95 %, нумерация расходится и признаки подставлять нельзя.
"""
import numpy as np, pandas as pd, pylidc as pl, sys

FEATS = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture", "malignancy"]
rows = []
for scan in pl.query(pl.Scan).all():
    for j, cl in enumerate(scan.cluster_annotations()):
        r = dict(pid=scan.patient_id, j=j, n_raters=len(cl))
        for f in FEATS:
            r[f] = float(np.median([getattr(a, f) for a in cl]))
        rows.append(r)
df = pd.DataFrame(rows).rename(columns={"malignancy": "mal_median_pylidc"})
df.to_csv("attributes.csv", index=False)
print("узлов:", len(df), "исследований:", df.pid.nunique())

if len(sys.argv) > 1:                                    # python extract_attributes.py bank_meta.csv
    bank = pd.read_csv(sys.argv[1])
    m = bank.merge(df, on=["pid", "j"], how="left")
    ok = (m.mal_median.round(1) == m.mal_median_pylidc.round(1))
    print(f"совпадение медианы злокачественности с банком: {ok.mean():.1%} ({ok.sum()} из {len(m)})")
