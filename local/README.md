# ModelVinya en local (YOLO26n-seg + Qwen)

Això permet fer tot el procés al teu ordinador, des de VS Code, sense Colab:
convertir les anotacions, entrenar el model, comptar baies en fotos noves,
pre-etiquetar fotos amb Qwen i revisar les anotacions.

## Instal·lació

Una sola vegada (només cal si falta algun paquet):

```
uv pip install --python /home/paupl/projectes/yolo/bin/python pyyaml pytest
```

Per al pre-etiquetatge i la revisió amb Qwen cal tenir Ollama en marxa amb el model
`qwen3.5:4b` (`ollama pull qwen3.5:4b`).

## Les 5 tasques de VS Code

Obre la paleta d'ordres (`Ctrl+Shift+P`) > **Tasks: Run Task** i tria una tasca `MV: ...`.
Cada tasca et demana les rutes (hi ha valors per defecte sota `local/data/`).
Tot el que es genera va a `local/data/`, que no es puja a git.

| # | Tasca | Què fa | On deixa el resultat |
|---|---|---|---|
| 1 | **MV: convert** | Converteix el JSON de l'anotador en un dataset YOLO (80 % entrenament, 20 % validació). Si el JSON no porta les imatges incrustades, indica la carpeta de fotos. | `data/dataset/` (i `data.yaml`) |
| 2 | **MV: train** | Entrena el model (per defecte 150 èpoques; pots posar-ne menys per provar). | `data/models/best.pt` (registre a `data/runs/`) |
| 3 | **MV: predict** | Compta baies i raïms de fotos noves, mesura el diàmetre (mm, si hi ha escala al JSON) i estima el total corregit per oclusió (des del terminal, amb `--calib fitxer.csv`). | `data/predictions/prediccions.csv` i `data/predictions/overlays/` |
| 4 | **MV: prelabel** | Qwen troba els raïms, SAM n'afina el contorn i el model marca les baies. Genera un JSON per obrir a l'anotador i corregir. | `data/prelabel/projecte_prelabel.json` |
| 5 | **MV: review** | Busca errors a les anotacions (baies fora del raïm, duplicades, mides estranyes, diferències amb el model) i les verifica amb Qwen. | `data/review/report.html` i `report.csv` |

També hi ha `MV: tests` (proves de Python), `MV: tests JS` (proves de l'anotador) i
`MV: servidor anotador` (vegeu més avall).

Les mateixes ordres es poden executar des del terminal, dins de `local/`:
`/home/paupl/projectes/yolo/bin/python -m mvlocal --help`.
Si falta un fitxer, l'ordre ho diu en català (p. ex. «No s'ha trobat el model: ...») i s'atura.

## Memòria de la GPU (VRAM)

Qwen i l'entrenament **no poden estar actius alhora** (no hi caben a la GPU).
Abans d'entrenar, allibera Qwen:

```
ollama stop qwen3.5:4b
```

I no facis *prelabel* ni *review* amb Qwen mentre s'entrena. Si Ollama no està disponible,
*prelabel* i *review* t'ho avisen i continuen sense Qwen.

## Calibrar `qwen.coord_mode` (una sola vegada)

Qwen dóna les caixes dels raïms en un sistema de coordenades que pot variar segons la versió.
Per comprovar-ho:

1. Executa **MV: prelabel** sobre 2 fotos de camp reals.
2. Obre `data/prelabel/projecte_prelabel.json` a l'anotador.
3. Mira si els contorns dels raïms coincideixen amb els raïms de la foto.
4. Si surten desplaçats o amb una mida equivocada, edita `local/config.yaml` i canvia
   `coord_mode: norm1000` per:

```
qwen:
  coord_mode: pixels
```

i torna a executar *prelabel*.

## Obrir l'anotador en local

Des de l'arrel del repositori (o amb la tasca **MV: servidor anotador**):

```
python3 -m http.server 8000
```

i obre <http://localhost:8000> al navegador.

## Proves

Aquests resultats són d'una **execució sintètica** (6 imatges de 256x256 amb cercles verds, 1 època,
`imgsz: 256`), només per demostrar que tota la cadena funciona. **Els resultats amb dades reals
encara estan pendents.**

| Ordre | Sortida | Temps |
|---|---|---|
| `convert --project p.json` | 5 train, 1 val, 0 omeses | < 1 s |
| `train --epochs 1` | `data/models/best.pt` | 17 s |
| `predict --images fotos --project p.json` | 6 imatges, 0 bayes visibles (1 època no n'aprèn) | 4 s |
| `prelabel --images fotos` (Ollama actiu) | 6 imatges, 0 bayes, 3 raïms, 0 avisos | 7 s (30 s la primera vegada: baixa SAM) |
| `review --project p.json --qwen` | 42 incidències (diferencia_comptatge 6, sense_prediccio 36) | 25 s |

Totes les ordres van sortir amb codi 0.
