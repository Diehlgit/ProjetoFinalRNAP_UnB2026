"""Levantamento (só leitura) de observações elegíveis por espécie em recortes do Centro-Oeste.

Usa /observations/species_counts com os mesmos filtros de configs/dataset.yaml e a mesma
checagem de nativa do Cerrado (FloraBrasil.check). Contagem = observações com ao menos uma
foto de licença aceita (limite superior: a checagem foto a foto, a moderação e a
deduplicação do build reduzem um pouco). Executado em 2026-11-30; ver README.md.

Uso (na raiz do repositório, após um `build` que deixou a Flora e Funga em cache):
    python reports/levantamento_centro_oeste/levantamento.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

from cerrado_flora.data.dataset import load_config
from cerrado_flora.data.flora_brasil import FloraBrasil
from cerrado_flora.data.inaturalist import get_json, make_session

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
MIN = 50

REGIONS = {
    "DF": [12591],
    "capitais (GO+MT+MS)": [21076, 21478, 21588],
    "DF + capitais": [12591, 21076, 21478, 21588],
    "DF + GO": [12591, 12592],
    "DF + GO + MT + MS": [12591, 12592, 8239, 7555],
}

cfg = load_config(ROOT / "configs/dataset.yaml")
inat, native = cfg["inaturalist"], cfg["native"]
s = make_session(inat["user_agent"])
url = inat["api"].rstrip("/") + "/observations/species_counts"
base = {
    "taxon_id": inat["taxon_id"],
    "quality_grade": inat["quality_grade"],
    "photo_license": ",".join(inat["photo_licenses"]),
    "created_d2": str(inat["created_before"]),
    "rank": "species",
    "per_page": 500,
}

rows = []
for name, places in REGIONS.items():
    page = 1
    while True:
        r = get_json(s, url, {**base, "place_id": ",".join(map(str, places)), "page": page})
        res = r["results"]
        for x in res:
            rows.append({"region": name, "taxon_id": x["taxon"]["id"],
                         "inat_name": x["taxon"]["name"], "n_obs": x["count"]})
        time.sleep(1.0)
        if not res or res[-1]["count"] < MIN or page * 500 >= r["total_results"]:
            break
        page += 1
    print(name, "ok", file=sys.stderr)

df = pd.DataFrame(rows)
df = df[df["n_obs"] >= MIN]
flora = FloraBrasil.from_dwca(ROOT / f"outputs/dataset/work/flora_brasil_{native['version']}.zip")
checks = {n: flora.check(n, native.get("manual")) for n in df["inat_name"].unique()}


def status(n):
    c = checks[n]
    if c.match in ("ambiguo", "nao_encontrado") or not c.domains or not c.establishment:
        return "revisao_manual"
    return "incluida" if c.is_native(native["establishment"], native["domain"]) else "excluida"


df["status"] = df["inat_name"].map(status)
df.to_csv(OUT / "contagens_por_especie.csv", index=False)
print(json.dumps({"n_rows": len(df)}))
