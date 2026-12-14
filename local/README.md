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

## Primer ús (carpetes i fitxers)

Tot el que es genera va a `local/data/`, que no existeix fins que la crees (no es puja a git).
Cal fer-ho una sola vegada:

1. Crea les carpetes: des de la carpeta `local/`, `mkdir -p data/fotos`.
2. Copia les teves fotos a `local/data/fotos/`.
3. A l'anotador, desa el projecte (botó de desar): es baixa com a `modelvinya_proyecto.json`
   a la carpeta de Descàrregues de Windows. Des de WSL és a
   `/mnt/c/Users/<el-teu-nom>/Downloads/modelvinya_proyecto.json`. Copia'l a `local/data/`:

```
cp /mnt/c/Users/<el-teu-nom>/Downloads/modelvinya_proyecto.json data/projecte.json
```

Les tasques ja proposen `data/projecte.json` i `data/fotos`. Les demés carpetes
(`data/dataset`, `data/models`, `data/predictions`, ...) les crea el programa sol.

Quan una tasca et demana una ruta **opcional** (indicada com «deixa-ho buit si no en tens»),
pots deixar-la buida i prémer Enter: vol dir «no n'hi ha».

## Les 5 tasques de VS Code

Obre la paleta d'ordres (`Ctrl+Shift+P`) > **Tasks: Run Task** i tria una tasca `MV: ...`.
Cada tasca et demana les rutes (hi ha valors per defecte sota `local/data/`).
Tot el que es genera va a `local/data/`, que no es puja a git.

| # | Tasca | Què fa | On deixa el resultat |
|---|---|---|---|
| 1 | **MV: convert** | Converteix el JSON de l'anotador en un dataset YOLO (80 % entrenament, 20 % validació). Si el JSON no porta les imatges incrustades, indica la carpeta de fotos. | `data/dataset/` (i `data.yaml`) |
| 2 | **MV: train** | Entrena el model (per defecte 150 èpoques; pots posar-ne menys per provar). | `data/models/best.pt` (registre a `data/runs/`) |
| 3 | **MV: predict** | Compta baies i raïms de fotos noves, mesura el diàmetre (mm, si hi ha escala al JSON) i estima el total corregit per oclusió (des del terminal, amb `--calib fitxer.csv`). Si una foto falla, ho avisa, la marca a la columna `error` i continua amb les altres. | `data/predictions/prediccions.csv` (una fila per foto), `data/predictions/bayas.csv` (una fila per baia: `nombre, idx, cx, cy, diam_px, diam_mm, conf`; `diam_mm` buit si no hi ha escala) i `data/predictions/overlays/`. Els CSV s'obren bé amb Excel (accents) i s'escriuen foto a foto. |
| 4 | **MV: prelabel** | Qwen troba els raïms, SAM n'afina el contorn i el model marca les baies. Genera JSON per obrir a l'anotador i corregir. Les fotos que no es poden llegir s'ometen amb un avís. Cada JSON porta 30 fotos (canvia-ho amb `--per-file N`) perquè un sol fitxer amb centenars de fotos és massa gros per a l'anotador. | `data/prelabel/projecte_prelabel_01.json`, `_02.json`, ... (sempre amb número, encara que només n'hi hagi un). **Obre'ls a l'anotador d'un en un**, corregeix i desa cadascun. Cal tenir un model entrenat o Qwen en marxa; si no, l'ordre s'atura. |
| 5 | **MV: review** | Busca errors a les anotacions (baies fora del raïm, duplicades, mides estranyes, diferències amb el model) i les verifica amb Qwen. | `data/review/report.html` i `report.csv` |

També hi ha `MV: tests` (proves de Python), `MV: tests JS` (proves de l'anotador) i
`MV: servidor anotador` (vegeu més avall).

Les mateixes ordres es poden executar des del terminal, dins de `local/`:
`/home/paupl/projectes/yolo/bin/python -m mvlocal --help`.
Cada ordre mostra el progrés (`[3/120] IMG_0003.jpg`). Si una foto està trencada, l'ordre
avisa amb el nom de la foto i continua amb les altres (res del que ja s'ha fet es perd).
`--out` de *prelabel* és una **carpeta**. Un valor buit (`--images ""`, `--project ""`, `--model ""`,
`--calib ""`) vol dir «no indicat».
Si falta un fitxer, l'ordre ho diu en català (p. ex. «No s'ha trobat el model: ...») i s'atura.

## Exportar a ONNX (`train --onnx`)

Atenció: l'ONNX de YOLO26 té una sortida «end-to-end» (`[1,300,38]` més proteïnes) que el
botó **Detectar (IA)** de l'anotador **no sap llegir**. Per tant, no carreguis aquest `best.onnx`
a l'anotador; per comptar baies fes servir **MV: predict** (el `best.pt`).

Opcional: a `local/config.yaml` pots afegir `train.workers` (processos de càrrega de dades)
si l'entrenament va lent o es queda sense memòria; si no, s'usa el valor d'ultralytics.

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
2. Obre `data/prelabel/projecte_prelabel_01.json` a l'anotador.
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
