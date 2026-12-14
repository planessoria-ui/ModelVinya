# Demo TALPO · comptar baies en vídeo

Demo per a l'entrevista amb TalpTech. Fa servir el model YOLOv11 de ModelVinya (0 = baya, 1 = racimo) per a dues coses:

- **Fotos:** baies i racims per foto, total estimat amb el factor d'oclusió (FO), diàmetre mitjà, full de contactes i CSV.
- **Vídeo:** seguiment de cada baia amb un ID. Compara la suma per fotograma (compta la mateixa baia moltes vegades) amb les baies úniques. És el problema de comptar fruit des d'un tractor en moviment.

## Posar-ho en marxa (Codespaces, sense instal·lar res)

1. A GitHub, branca `demo-talpo`: **Code → Codespaces → Create codespace on demo-talpo**.
2. Espera que acabi la configuració (uns 3-5 minuts la primera vegada; instal·la PyTorch per a CPU, Ultralytics i ffmpeg).
3. Arrossega els fitxers a l'explorador de VS Code:
   - el `best.pt` → `demo/models/`
   - les fotos → `demo/data/fotos/`
   - el vídeo → `demo/data/video/` (el nom per defecte és `raim.mp4`)

Aquests fitxers no es pugen al repositori (són al `.gitignore`).

## Executar

Amb **Terminal → Run Task…** tens tres tasques preparades: fotos, vídeo amb BoT-SORT i vídeo amb ByteTrack.

O des del terminal:

```bash
cd demo
python demo_talpo.py --images data/fotos --fo 1.35
python demo_talpo.py --video data/video/raim.mp4
python demo_talpo.py --video data/video/raim.mp4 --tracker bytetrack.yaml
```

Opcions útils: `--mm-per-px 0.08` dona el diàmetre en mm; `--conf 0.35` fa el detector més exigent; `--max-frames 300` limita el vídeo per anar més de pressa.

## Resultats

A `demo/resultats/`:

| Carpeta | Què hi ha |
|---|---|
| `fotos/` | `imatges_anotades/`, `full_de_contactes.jpg`, `recompte_imatges.csv` |
| `video_botsort/`, `video_bytetrack/` | vídeo anotat amb IDs, `captura_video.jpg`, `seguiment_video.csv` |

Per descarregar-ho: clic dret sobre la carpeta → **Download…**

## Taula per a la presentació

| | Baies |
|---|---|
| Suma per fotograma (sense seguiment) | |
| Baies úniques amb BoT-SORT | |
| Baies úniques amb ByteTrack | |
| Visibles en una foto × FO | |
| Recompte real a mà | |
