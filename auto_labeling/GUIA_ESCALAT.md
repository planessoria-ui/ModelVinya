# 🍇 Guia per escalar ModelVinya (anotació + entrenament)

> Alternativa local a Colab (entrenar, predir i pre-etiquetar amb la teva GPU des de VS Code): vegeu [`../local/README.md`](../local/README.md).

Basat en el consens de la literatura de detecció de raïm amb IA: per **escalar**, entrena amb
**imatges senceres** i **totes les baies i racims visibles**, amb molta **diversitat**. Anotar
un sol racim aïllat i repetir-ho **no escala** (dona un model estret).

## 1. Dos conjunts de fotos (dues finalitats)

| Conjunt | Com | Serveix per a |
|---|---|---|
| **Camp** | Planta/carrera sencera, fons de fulles | **Comptar** (detector de racims + baies) |
| **Primer pla / safata** | Baies sobre fons blanc amb regle | **Diàmetre/calibre** i comptatge dens |

Mantén-los **separats**: són dominis diferents (fons blanc vs fulles).

> **Regla d'or:** per al model que escala, **fotos amb varis racims i marcant-ho tot**; guarda els
> **primers plans individuals** per al diàmetre i per afegir varietat. **No entrenis només amb
> racims aïllats.**

## 1-bis. Guia de captura de fotos

### 📷 Camp (per COMPTAR) — el conjunt principal
- **Enquadrament:** planta / tros de carrera amb **varis racims** a la vez (2–6 racims per foto).
  No enquadris només un racim aïllat.
- **Distància:** prou a prop perquè les **baies es vegin clares i separables** (si les baies
  surten diminutes/borroses, no es poden marcar bé → el model aprèn malament). Regla: si a ull no
  distingeixes baies individuals, estàs massa lluny.
- **Angle:** frontal al racim, càmera estable. Fes també algunes **lleugerament laterals** per
  donar varietat (evita sempre el mateix angle).
- **Llum:** difusa millor que sol dur (menys ombres i brillantors). Fes matí **i** tarda.
- **Fons:** natural (fulles, filferros) — és el que trobarà el model de veritat.
- **Quantitat:** apunta a **≥ 15–30 fotos per varietat** i per estadi fenològic; com més i més
  variades, millor (desenes-centenars en total).

### 🔬 Primer pla / safata (per DIÀMETRE) — conjunt secundari
- Baies **soltes sobre fons blanc** amb un **regle/referència** ben visible i pla (mateix pla que
  les baies, sense inclinació → escala correcta).
- Il·luminació uniforme; evita ombres que "engreixin" les baies.
- No cal el racim; aquí importa la **mida** de cada baia.

### ✅ Checklist ràpid abans de disparar
1. Es veuen les baies **prou grans** per marcar-les? (si no → acosta't)
2. Hi ha **varietat** (angle/llum/distància) respecte a les altres fotos?
3. Per a diàmetre: **regle pla** i visible?
4. Anota quina **varietat / estadi** és (per omplir la fitxa després).

## 2. Protocol d'anotació (la clau)

- **Marca TOT el que és visible** a cada foto: totes les **baies** (⭕) i el **racim** (⬠).
- **No mig-marcar:** una baia visible sense marcar li ensenya al model que és "fons" → es penalitza sol.
- **Consistència > quantitat:** millor 80 fotos ben marcades que 300 a mitges.
- **Diversitat:** varietats, estadis fenològics (quallat→maduració), cares (est/oest), hores (matí/tarda), distàncies.
- Objectiu: **desenes-centenars** de fotos.
- Guarda la **verdad de camp** (comptatge manual real) en algunes → per calibrar l'oclusió.

## 3. Classes YOLO

L'anotador ja exporta **2 classes**:

```
0 = baya      (un quadrat per cada cercle)
1 = racimo    (caixa englobant del polígon del racim)
```

Així pots entrenar el detector de racims (etapa 1) i el de baies (etapa 2) alhora.

## 4. Model en 2 etapes (recomanat)

1. **Racim** (classe 1): localitza cada racim a la imatge sencera → ignora fulles/fons.
2. **Baya** (classe 0): compta baies visibles dins de cada racim → `N_visible`.
3. **Factor d'oclusió:** `N_total ≈ N_visible × FO`, amb `FO` regressat des de la verdad de camp.
4. **Diàmetre/pes:** dels primers plans amb regle (escala) → CSV de l'anotador.

Per començar, un **sol model de 2 classes** ja et serveix. Si barreges safata i camp, considera
**2 models separats** (un per domini).

## 5. Flux complet

1. **Capturar** (camp sencer + primers plans).
2. **Etiquetar** a l'anotador (safata → `safata_opencv.ipynb`; camp → SAM 3 Opció B) i **revisar a mà**.
3. **Exportar** YOLO `.zip` (un per lot) + CSV (diàmetres).
4. **Entrenar** amb [`train_yolo.ipynb`](https://colab.research.google.com/github/planessoria-ui/ModelVinya/blob/main/auto_labeling/train_yolo.ipynb) (accepta diversos `.zip`).
5. **Avaluar** amb error de comptatge (MAE) i R² de la regressió, no només el mAP.
6. **Desplegar** el model (al navegador amb ONNX per escalar sense servidor, o API serverless GPU).

## 6. Mètriques que importen

- **Detecció:** mAP (referència).
- **El que de veritat mesura l'objectiu:** error de comptatge `|real − predit|` (MAE), i **R²**
  de la calibració d'oclusió i de diàmetre.
- Reserva sempre un conjunt de **test** (fotos no vistes) per mesurar-ho de debò.

## Predir amb el teu model (comptar + oclusió)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/planessoria-ui/ModelVinya/blob/main/auto_labeling/predict.ipynb)

Amb el `best.pt` entrenat, `predict.ipynb` detecta racims i baies en fotos noves, compta i estima el total amb el factor d'oclusió (calibrat des del CSV de l'anotador).
