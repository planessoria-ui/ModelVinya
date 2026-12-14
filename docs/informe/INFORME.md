---
title: "ModelVinya: oclusió, temps real i escalat"
date: 2026-12-15
tags: [modelvinya, oclusio, yolo26, segmentacio, informe]
---

# ModelVinya: oclusió, temps real i pla per escalar

**Data:** 15/12/2026 · **Branca:** `docs/informe-oclusio` · **Estat del sistema:** provat amb dades sintètiques, pendent de fotos reals.

> **Resum.** ModelVinya compta les baies de cada racim, en mesura el diàmetre amb una referència d'escala i corregeix les baies que no es veuen. Aquest informe recull què s'ha construït, què diu la literatura sobre l'oclusió i com resoldre-la en el nostre cas. També analitza com fer-ho en temps real amb vídeo, a partir de la velocitat mesurada a la GPU local, i proposa un pla pas a pas per escalar. Hi ha tres conclusions principals. Primera: un factor d'oclusió constant és la pitjor opció de les tres que hem simulat. Segona: amb 2–4 vistes del mateix racim es veu el 77–88 % de les baies, davant del 44 % amb una sola foto (simulació). Tercera: el YOLO26n-seg va a 73 fps a 1024 px a la GPU local, prou per processar vídeo en temps real.

## 1. Què hem construït fins ara

![Figura 1. Flux complet del sistema actual. Blau: cadena principal. Verd: bucle d'etiquetatge assistit. Taronja: correcció d'oclusió.](figures/fig1_pipeline.png)

| Peça | Què fa | On és | Estat |
|---|---|---|---|
| Anotador web | Baies com a cercles, diversos racims per foto, escala amb línia, fitxa del racim i veritat de camp | `index.html`, `js/` | Fet; cal provar-lo al navegador |
| `convert` | Converteix el JSON en un dataset YOLO-seg: cada cercle es converteix en polígon i cada racim, en un polígon | `local/mvlocal/convert.py` | Fet + tests |
| `train` | Entrena el YOLO26n-seg a la GPU local i desa `best.pt` | `local/mvlocal/train.py` | Fet (prova d'1 època) |
| `predict` | Genera màscares, compta les baies visibles i en calcula el diàmetre en mm a partir del cercle mínim que conté cada màscara | `local/mvlocal/predict.py` | Fet + tests |
| Oclusió | Factor FO = Σ total / Σ visibles, o regressió lineal si guanya (amb ≥ 5 racims) | `local/mvlocal/occlusion.py` | Fet + tests |
| `prelabel` | El YOLO proposa les baies, Qwen local proposa les capses dels racims i SAM 2.1 en traça el contorn | `local/mvlocal/prelabel.py` | Fet; cal calibrar Qwen |
| `review` | Busca incidències: regles (duplicats, radis anòmals), comparació amb el model i Qwen opcional | `local/mvlocal/review.py` | Fet; té un error obert |

En total: 113 tests de Python i 7 de JS, tots en verd. Tot s'executa des de VS Code amb les tasques `MV: ...`.

**Error obert.** `review` diu "0 incidències" quan se salta fotos mal formades. S'ha d'arreglar abans d'unir la branca a `main`.

\pagebreak

## 2. El problema: tres oclusions diferents

![Figura 2. Esquema de l'oclusió en un racim sintètic. Una sola foto només veu la cara frontal.](figures/fig2_esquema_oclusio.png)

1. **Autooclusió del racim.** Les baies del darrere i de l'interior no surten mai en una foto feta des d'un sol costat. És la causa principal de l'error en el recompte. La segmentació **no** la resol, perquè no pot segmentar el que no es veu.
2. **Oclusió parcial entre baies.** Una baia es veu a mitges perquè en té una altra al davant. Afecta sobretot el **diàmetre**. Aquí la segmentació sí que ajuda: separa les baies que es toquen, i el cercle sencer, que és la màscara *amodal*, dona la mida real. Zabawa et al. (2020) separen les baies que es toquen afegint una classe "vora" i detecten el 94 % de les baies en espatllera.
3. **Oclusió per fulles, rames o altres racims.** Té poc pes en les fotos de racim sol amb fons (el nostre protocol), però és el problema principal de les imatges de camp fetes des d'un vehicle.

**Una observació important del nostre cas.** L'anotador desa cada baia com un **cercle sencer**, encara que estigui mig tapada. Per tant, el YOLO26-seg que entrenem ja aprèn màscares **amodals** per a les baies parcialment visibles. És la mateixa idea que Gené-Mola et al. (2023), però sense haver d'anotar contorns a mà.

## 3. Què diu la literatura

### 3.1 Baies visibles → totals amb regressió
- **Torres-Lomas et al. 2024.** Van segmentar unes 3.500 imatges de racim amb SAM sense entrenament (r² = 0,96 amb el recompte humà de visibles). Van corregir el biaix visible → total amb una **regressió lineal** (R² ajustat = 0,87). També remarquen que **l'angle de la foto** canvia molt el recompte.
- **Aquino et al. 2018 (vitisBerry).** És una app d'Android que compta les baies per racim des del quallat fins al tancament del racim. Té una exhaustivitat (*recall*) de 0,88–0,91 i una precisió de 0,94–0,95 sobre 144 imatges de 12 varietats.
- **Palacios et al. 2022.** Treballa per cep i en camp. Segmenta les baies amb SegNet i afegeix **variables del fullatge** a una regressió SVR. Obté R² = 0,83 (NRMSE 25 %) fins a 60 dies abans de la verema.
- **Victorino et al. 2020, 2022.** A nivell de racim i fulla: la porositat del fullatge i l'àrea de racim visible permeten estimar la fracció de racim exposada (R² ≈ 0,80). L'**àrea projectada** del racim és millor predictor que el recompte.

### 3.2 Reconstrucció 3D a partir d'una sola imatge
- **Liu et al. 2015** i **3DBunch (Liu et al. 2020).** Reconstrueixen un model 3D del racim a partir d'una foto d'un sol costat i compten les baies d'aquest model. Necessiten un **factor de densitat** (*sparsity*) per a racims més o menys compactes. Obtenen R² = 0,85 (2015) i un 91 % d'encert en 291 racims (2020), amb uns 7,5 s per imatge en un iPad.
- **Woo et al. 2023.** Proposen un model 3D del racim amb cada baia identificada, pensat per a l'aclarida en raïm de taula.

### 3.3 Diverses vistes, vídeo i seguiment (*tracking*)
- **Santos et al. 2020 (dataset WGISD).** Detecten i segmenten els racims amb Mask R-CNN i YOLO, i els associen en 3D entre fotogrames per **no comptar-los dues vegades** (F1 fins a 0,91).
- **Shen et al. 2023.** Fan servir un YOLOv5s podat amb el *tracker* SORT per comptar racims en vídeo, amb una exactitud del recompte del 84,9 % i **fins a 50,4 fps**.
- **Ariza-Sentís et al. 2022, 2024 (GrapeMOTS).** Datasets de vídeo des de dron. Les **diverses perspectives** són la seva estratègia contra l'oclusió.
- **Woo et al. 2026.** Fan un model 3D de cada baia a partir de **vídeo de mà al camp**: seguiment geomètric (restriccions epipolars i de radi) i refinament diferenciable. Arriben a un F1 de 0,79–0,89, però amb 1,8–5,1 min per racim: no és temps real.

### 3.4 Segmentació amodal (predir la part amagada)
- **Gené-Mola et al. 2023.** Una xarxa calcula alhora la màscara **modal** (la part visible) i l'**amodal** (la forma sencera) de les pomes. El diàmetre té un MAE de 4,5 mm. Si només es mesuren els fruits amb **> 60 % de visibilitat**, l'error baixa a 2,93 mm (R² = 0,91). El dataset i el codi són públics.
- **Kim et al. 2025.** Fan servir models de desoclusió (Amodal Mask2Former, ORCNN) i entrenen amb fulles sintètiques generades per difusió. Obtenen un MAE de 4–5 mm en melons, però la generació de dades sintètiques no funciona per sobre del 70 % d'oclusió.
- **pix2gestalt (Ozguroglu et al., CVPR 2024).** Un model de difusió que "completa" objectes tapats sense entrenament específic (*zero-shot*). És pesat i no funciona en temps real.

### 3.5 Generar el que hi ha darrere de les fulles
- **Kierdorf et al. 2022 ("Behind the leaves").** Una cGAN genera baies plausibles en les zones que tapen les fulles. Així el recompte s'acosta més al real que aplicant un factor fix, i s'adapta a les condicions locals.

### 3.6 Profunditat i volum
- **Parr et al. 2023.** Fan servir un mòbil amb càmera de profunditat (ToF) per detectar baies i fer models 3D del racim (R² = 0,946 entre les baies visibles a la imatge RGB i les detectades pel YOLO).
- **Devanna et al. 2025.** Fan servir RGB-D des d'un robot, agrupant per profunditat i reconstruint la forma 3D per estimar el volum i el pes. L'error és d'un 12 % en el recompte de racims i < 30 % en el pes.
- **Lanza et al. 2024.** En la seva validació metrològica, **la meitat de la incertesa** del volum ve de la distància entre la càmera i el racim i del factor visible/total. La nostra referència d'escala resol la primera part.
- **Depth Anything V2 (Yang et al. 2024).** Estima la profunditat a partir d'una sola imatge RGB. Hi ha una versió petita amb llicència Apache-2.0.

![Figura 3. R² publicat per a tres maneres d'estimar les baies totals. No és comparable directament (datasets i nivells diferents).](figures/fig4_literatura.png)

| Enfocament | Què necessita | Temps real? | Encaix amb ModelVinya |
|---|---|---|---|
| Regressió visible → total | Recompte destructiu d'una mostra | Sí (és una fórmula) | **Ara mateix.** Millor amb més variables |
| Model 3D a partir d'1 foto | Forma del racim + factor de densitat | Gairebé (segons) | Bona variable per a la regressió |
| Vídeo multivista + seguiment | Gravar girant el racim | **Sí** (fps mesurats) | **Següent pas** |
| Segmentació amodal + % visibilitat | Màscares modals d'una mostra | Sí | Ja la tenim per a les baies parcials. Falta el % de visibilitat |
| Generativa (cGAN, difusió) | Molta dada i GPU | No | Recerca; útil sobretot amb fulles |
| Profunditat (ToF, RGB-D, monocular) | Sensor o model extra | Parcial | Opcional per al volum i el pes |

\pagebreak

## 4. Simulació pròpia: per què el factor constant falla i quantes vistes calen

Per tenir números abans de disposar de dades reals, s'ha simulat geomètricament 60 racims. Cada racim té de 40 a 320 esferes dins un el·lipsoide, amb forma i compacitat variables. Es "fotografien" amb un z-buffer, i una baia compta com a visible si se'n veu ≥ 25 % del disc. **Són dades simulades, no reals.**

![Figura 4. Esquerra: baies totals respecte a visibles en una sola foto. Dreta: percentatge de baies vistes almenys un cop segons el nombre de vistes. Simulació.](figures/fig3_simulacio.png)

| Model (1 vista) | MAE (baies) | MAPE |
|---|---|---|
| FO constant (×2,34) | 19,1 | 14,5 % |
| Lineal | 14,6 | 8,2 % |
| Potencial N = 0,65·Nv^1,29 | 14,9 | 8,0 % |

**Lectura.**
1. **El factor constant comet gairebé el doble d'error** que els models que tenen en compte la mida del racim. La raó és geomètrica: les baies visibles creixen amb la *superfície* del racim i les totals, amb el *volum*. Per això l'exponent surt > 1 i la proporció d'amagades augmenta en els racims grans. El nostre codi ja escull la regressió quan guanya, però amb dades reals caldria provar també el model **potencial** (log-log) i afegir l'**àrea del racim** i el **diàmetre mitjà**.
2. **La segona vista és la que aporta més.** Amb una vista es veu el 44 % de les baies, amb 2 vistes oposades el 77 %, amb 4 el 88 % i amb 8 el 94 %. Amb poques baies sense veure, l'error de la correcció es redueix molt. Això justifica capturar **vídeo o 4 fotos girant el racim**.

## 5. Temps real i fotogrames per segon en el nostre cas

![Figura 5. Velocitat mesurada a la GPU local (mediana de 60 execucions, incloent el pre i el postprocés). Benchmark: docs/informe/bench_gpu.py.](figures/fig5_fps.png)

| Model | ms/imatge | fps | Ús proposat |
|---|---|---|---|
| YOLO26n-seg 640 px | 10,8 | 93 | Vista prèvia al mòbil |
| YOLO26n-seg 1024 px | 13,6 | 73 | **Comptar i mesurar** |
| YOLO26n-seg 1280 px | 17,1 | 58 | Baies petites (quallat) |
| + ByteTrack 1024 px | 16,4 | 61 | **Vídeo multivista** |
| SAM 2.1-b (1 capsa) | 149,6 | 6,7 | Només fora de línia (pre-etiquetatge) |

El pic de memòria de vídeo ha estat de 794 MiB, de manera que hi cap amb Qwen carregat. **Avís:** s'ha mesurat amb el model preentrenat (COCO) sobre una imatge de prova. Amb 150–300 baies per imatge, el postprocés de màscares serà més lent, i caldrà tornar-ho a mesurar amb el model entrenat.

**Arquitectura proposada per al temps real:**
1. **Captura.** Un vídeo de 5–10 s girant el racim, o movent el mòbil en un arc de 180°, amb la referència d'escala visible.
2. **Per a cada fotograma:** YOLO26n-seg a 1024 px seguit de **ByteTrack**, que dona un identificador a cada baia. Amb 61 fps es pot processar cada fotograma d'un vídeo de 30 fps.
3. **Filtre de qualitat.** Es descarten els fotogrames moguts (variància del laplacià) i els que no tenen l'escala ben detectada.
4. **Recompte.** Es comptem les baies **úniques** de tot el vídeo i s'aplica una regressió calibrada per a vídeo: la fracció amagada és molt més petita que amb una sola foto.
5. **Diàmetre.** Per a cada baia seguida, es pren la mediana del diàmetre als fotogrames on és més visible: la màscara més gran amb una confiança alta. Segons Gené-Mola, filtrar per visibilitat redueix molt l'error.
6. **Fora de línia:** SAM i Qwen només s'utilitzen per pre-etiquetar i revisar, perquè són massa lents per a vídeo.

**Riscos.** Les baies són gairebé idèntiques entre si, i el seguiment per aparença pot canviar-ne l'identificador i comptar-les dues vegades. Hi ha tres mitigacions: girar lentament, processar tots els fotogrames i afegir restriccions geomètriques de posició i radi (com Woo et al. 2026). La velocitat al mòbil (exportant a TFLite, CoreML o ONNX) **no s'ha mesurat**, i s'ha de provar amb el model entrenat.

\pagebreak

## 6. Com resoldre l'oclusió en el nostre cas, per ordre

1. **Ara: regressió amb més informació.** N total = f(N visibles, àrea del racim en mm², diàmetre mitjà, compacitat, varietat, fase fenològica). Cal provar el model lineal, el potencial i un multivariant. La validació s'ha de fer **agrupada per varietat i data**, perquè no es filtri informació entre les dades d'entrenament i les de validació. Requisit: recompte destructiu (`N_total_real`) d'una mostra de racims. El camp ja existeix a l'anotador.
2. **Una variable física: el volum.** A partir de la silueta del racim (com a sòlid de revolució) i el diàmetre de baia mesurat: N ≈ φ·V / (π·d³/6), on φ és la fracció d'ocupació calibrada per varietat. És la idea del model 3D de Liu i 3DBunch, que es pot fer servir com a variable de la regressió.
3. **Següent: 4 fotos o vídeo multivista** amb seguiment (secció 5).
4. **Després: percentatge de visibilitat.** Cal anotar la màscara modal d'una mostra, per exemple amb SAM a partir del cercle. Així es podrà donar un percentatge de visibilitat per baia i mesurar el diàmetre només de les més visibles.
5. **Recerca: generativa i profunditat,** si es passa a imatges de camp amb fulles.

## 7. Pla pas a pas per escalar

![Figura 6. Full de ruta orientatiu. La verema és una finestra única a l'any: cal planificar les campanyes de dades.](figures/fig6_full_de_ruta.png)

| Fase | Què | Criteri per passar a la següent |
|---|---|---|
| 0. Validar | Provar l'anotador al navegador, fer una prova de principi a fi amb 20–30 fotos reals, calibrar `coord_mode` de Qwen i arreglar l'error de `review` | Tot funciona amb fotos reals sense errors |
| 1. Dades | ≥ 300 racims de tots els estadis (del quallat a la verema), de diverses varietats i parcel·les. Cada racim fotografiat des de 4 costats, amb recompte i pes destructius | Dataset amb divisió entrenament/validació/prova **per parcel·la o data** |
| 2. Regressió | Comparar FO, lineal, potencial i multivariant amb validació creuada agrupada. Calcular MAE, RMSE i MAPE per varietat i estadi | Error estable entre grups (sense sobreajust) |
| 3. Vídeo | Prototip de seguiment i baies úniques, tornant a mesurar els fps amb el model entrenat | Recompte multivista millor que el d'una sola foto |
| 4. Visibilitat | Màscares modals d'una mostra i diàmetre filtrat per visibilitat | MAE del diàmetre per sota del de la fase 2 |
| 5. App de camp | Exportar el model al mòbil, captura guiada i resultats al moment | ≥ 15 fps al mòbil (objectiu orientatiu) |
| 6. Pes | Diàmetre → volum → pes de baia i de racim, calibrat amb pesades | Error del pes acceptable per a la previsió de collita |

**Bones pràctiques per evitar el sobreajust:**
- Dividir les dades per **grup** (parcel·la, data, varietat), mai per foto solta.
- Fer *early stopping* (ja hi ha `patience: 30`).
- Fer augmentació de color i de llum.
- Mantenir un conjunt de prova congelat que no es toqui fins al final.
- Informar sempre de l'error **per estadi fenològic**.

## 8. On és tot (GitHub, VS Code, Obsidian)

- **GitHub:**
  - `main`: l'anotador publicat a GitHub Pages;
  - `local-yolo26-seg`: la cadena local YOLO26-seg (encara sense unir a `main`);
  - `docs/informe-oclusio`: aquest informe.
- **VS Code:**
  - `MV: generar informe PDF` regenera les figures i el PDF;
  - `MV: copiar docs a Obsidian` copia la documentació a Obsidian.
- **Obsidian:** carpeta `Documents/Obsidian/ModelVinya`. A Obsidian, obre-la amb *Open folder as vault*.
- **Reproduir l'informe:** `uv run docs/informe/build_informe.py`. Les dades de la simulació són a `simulacio.json` i les del benchmark, a `bench_gpu.json`.

## Referències

- Aquino A. et al. (2018). vitisBerry: an Android-smartphone application to early evaluate the number of grapevine berries by means of image analysis. *Computers and Electronics in Agriculture* 148:19–28. [AGRIS](https://agris.fao.org/search/en/records/65de79a3b766d82b18fd8f7b)
- Ariza-Sentís M. et al. (2024). GrapeMOTS: UAV vineyard dataset with MOTS grape bunch annotations recorded from multiple perspectives. *Data in Brief*. [Consensus](https://consensus.app/papers/details/w:01be8de0-2a29-4207-a027-b289436ebae1/?utm_source=claude_code)
- Devanna R. P. et al. (2025). Yield estimation in precision viticulture by combining deep segmentation and depth-based clustering. *Computers and Electronics in Agriculture*. [Consensus](https://consensus.app/papers/details/w:e6793dae-ab81-469e-b52a-5204e210209d/?utm_source=claude_code)
- Gené-Mola J. et al. (2023). Looking behind occlusions: a study on amodal segmentation for robust on-tree apple fruit size estimation. *Computers and Electronics in Agriculture* 209:107854. [IRTA](https://repositori.irta.cat/handle/20.500.12327/2363)
- Kierdorf J. et al. (2022). Behind the leaves: estimation of occluded grapevine berries with conditional generative adversarial networks. *Frontiers in AI*. [Consensus](https://consensus.app/papers/details/w:de8b8883-67cd-4a34-b544-1c175bf75a1a/?utm_source=claude_code)
- Kim S. et al. (2025). De-occlusion models and diffusion-based data augmentation for size estimation of on-plant oriental melons. *Plant Phenomics*. [Consensus](https://consensus.app/papers/details/w:0e459376-3b25-4dde-8cb3-15085c490aa3/?utm_source=claude_code)
- Lanza B. et al. (2024). A stride toward wine yield estimation from images: metrological validation of grape berry number, radius, and volume estimation. *Sensors*. [Consensus](https://consensus.app/papers/details/w:66ebe0ef-3a0a-44a6-b3c6-ed24f61977fb/?utm_source=claude_code)
- Liu S. et al. (2015). A lightweight method for grape berry counting based on automated 3D bunch reconstruction from a single image. [Consensus](https://consensus.app/papers/details/w:2705bd28-f2ac-4455-a455-6be252d95e29/?utm_source=claude_code)
- Liu S., Zeng X., Whitty M. (2020). 3DBunch: a novel iOS-smartphone application to evaluate the number of grape berries per bunch using image analysis techniques. *IEEE Access* 8:114663–114674. [DOAJ](https://doaj.org/article/627443fb070c41e29e83c6aa0044bbc1)
- Ozguroglu E. et al. (2024). pix2gestalt: amodal segmentation by synthesizing wholes. *CVPR 2024*. [arXiv 2401.14398](https://arxiv.org/abs/2401.14398)
- Palacios F. et al. (2022). Deep learning and computer vision for assessing the number of actual berries in commercial vineyards. *Biosystems Engineering*. [Consensus](https://consensus.app/papers/details/w:dbd700a4-5fab-4653-8f5e-f3ee21db2b5b/?utm_source=claude_code)
- Parr B. et al. (2023). Grape yield estimation with a smartphone's colour and depth cameras using machine learning and computer vision techniques. *Computers and Electronics in Agriculture*. [Consensus](https://consensus.app/papers/details/w:684bda4a-908a-486d-a3fe-4932a62c3de6/?utm_source=claude_code)
- Ravi N. et al. (2024). SAM 2: segment anything in images and videos. [arXiv 2408.00714](https://arxiv.org/abs/2408.00714)
- Santos T. T. et al. (2020). Grape detection, segmentation, and tracking using deep neural networks and three-dimensional association. *Computers and Electronics in Agriculture* 170:105247. [arXiv 1907.11819](https://arxiv.org/abs/1907.11819)
- Shen L. et al. (2023). Real-time tracking and counting of grape clusters in the field based on channel pruning with YOLOv5s. *Computers and Electronics in Agriculture*. [Aberdeen](https://abdn.elsevierpure.com/en/publications/real-time-tracking-and-counting-of-grape-clusters-in-the-field-ba/)
- Torres-Lomas E. et al. (2024). Segment Anything for comprehensive analysis of grapevine cluster architecture and berry properties. *Plant Phenomics*. [Consensus](https://consensus.app/papers/details/w:673694b6-0dbe-497c-9543-9a4a2c6fea46/?utm_source=claude_code)
- Victorino G. et al. (2020). Yield components detection and image-based indicators for non-invasive grapevine yield prediction at different phenological phases. *OENO One*. [Consensus](https://consensus.app/papers/details/w:850d2899-a049-4189-a6f4-3e6d3817475c/?utm_source=claude_code)
- Victorino G. et al. (2022). Overcoming the challenge of bunch occlusion by leaves for vineyard yield estimation using image analysis. *OENO One*. [Consensus](https://consensus.app/papers/details/w:884d14bc-35eb-42c9-a265-8bff4531f689/?utm_source=claude_code)
- Woo Y. S. et al. (2023). 3D grape bunch model reconstruction from 2D images. *Computers and Electronics in Agriculture*. [Consensus](https://consensus.app/papers/details/w:8929b71d-7ee7-4f97-81a2-997bcef3a12c/?utm_source=claude_code)
- Woo Y. S. et al. (2026). Geometry-driven triangulation and differentiable semantic Gaussian refinement for 3D grape bunch model reconstruction in the field. *ICICT*. [Consensus](https://consensus.app/papers/details/w:a63c8042-3be1-4e47-9c78-5c6d1d9d8b6d/?utm_source=claude_code)
- Yang L. et al. (2024). Depth Anything V2. *NeurIPS 2024*. [arXiv 2406.09414](https://arxiv.org/abs/2406.09414)
- Zabawa L. et al. (2020). Counting of grapevine berries in images via semantic segmentation using convolutional neural networks. *ISPRS J. Photogramm. Remote Sens.* 164:73–83. [arXiv 2004.14010](https://arxiv.org/abs/2004.14010)
