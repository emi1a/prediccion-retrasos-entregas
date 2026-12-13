# Predicción de retrasos en entregas de una tienda en línea

Proyecto académico de **Algoritmos de aprendizaje automático** (Universidad TecMilenio, septiembre 2026).
Modelo de clasificación binaria para anticipar qué pedidos se entregarán con retraso (≈16 % de los casos) y priorizar su seguimiento logístico.

> **Autoría:** Emiliano Muñoz de la Rosa
>

## Resumen

- Se comparan **10 modelos** sobre la misma partición estratificada (556 / 139 / 299) y el mismo pipeline de preprocesamiento: referencia trivial, regresión logística, árbol de decisión, Random Forest, Gradient Boosting (original y optimizado con `RandomizedSearchCV`), SVM, KNN, Naive Bayes y un perceptrón multicapa.
- Se complementa con análisis de importancia de características y agrupamiento K-Means (sin usar la variable objetivo).
- Con clases desbalanceadas, **el ajuste del umbral de decisión pesó más que el algoritmo**: tres modelos empataron en ROC-AUC ≈ 0.70.
- **Modelo final:** Gradient Boosting optimizado con umbral 0.20, evaluado una sola vez en el conjunto de prueba.

| Métrica (prueba) | Valor |
|---|---|
| ROC-AUC | 0.675 |
| Recall | 0.404 (19 de 47 retrasos detectados) |
| Precision | 0.284 |
| F1 | 0.333 |

La red neuronal no superó al azar (ROC-AUC 0.469). El modelo se plantea como **herramienta de priorización con revisión humana**, no como sistema de decisión automática.

## Limitaciones

Dataset sintético de un solo periodo, sin variables externas (clima, transportista); capacidad discriminativa moderada; posible data drift. Detalle completo, análisis de sesgos por grupo, ficha del modelo y plan de monitoreo en el reporte.

## Estructura

```
notebooks/   Notebook completo con resultados (Parte2_ModeloClasificacion.ipynb)
docs/        Reporte en PDF (Proyecto_final_Parte2.pdf)
data/        Dataset sintético 03_retrasos_entregas.csv
```

## Cómo ejecutarlo

```bash
git clone https://github.com/emi1a/prediccion-retrasos-entregas.git
cd prediccion-retrasos-entregas
pip install -r requirements.txt
cp data/03_retrasos_entregas.csv notebooks/   # el notebook lo lee desde su carpeta
jupyter notebook notebooks/Parte2_ModeloClasificacion.ipynb
```

## Tecnologías

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn
