# Predicción de Riesgo de Baneo en TikTok (`tiktok-ban-risk`)

Modelo de clasificación binaria en Python y SQL para identificar cuentas con alto riesgo de sanción (*Trust & Safety* / moderación de contenido) a partir de métricas de interacción y metadatos de videos reportados en TikTok.

**Resultado principal:** El modelo ganador de Regresión Logística balanceada (8 variables) detecta al **86.3% de las cuentas baneadas** en datos nunca vistos (**Recall = 0.8631**, **F1-score = 0.2885**, **Accuracy = 0.6072**), demostrando una generalización consistente frente a validación (**Recall CV = 87.2%**, **F1 CV = 0.3070**).

## 1. Problema de negocio
En plataformas con millones de publicaciones diarias, revisar manualmente todos los reportes es inviable. El objetivo de este proyecto es construir un modelo interpretable que priorice la cola de moderación maximizando la detección de cuentas sancionadas (**Recall**) y manteniendo un equilibrio útil con las falsas alarmas (**F1-score**), evitando la trampa del *accuracy* en datos desbalanceados (~90% activos vs. ~10% baneados).

## 2. Datos y limpieza (SQL + SQLite)
- **Fuente:** Dataset público de reportes de TikTok en Kaggle (`raminhuseyn/dataset-from-tiktok`), descargado con la API de Kaggle `src/download_data.py` (`kagglehub`).
- **Volumen original:** 19,382 filas y 12 columnas.
- **Auditoría y limpieza en SQL:**
  - Se eliminaron **298 registros incompletos** (~1.5%) en los que faltaban simultáneamente `claim_status`, `video_transcription_text` y todas las métricas de interacción.
  - Se excluyó la categoría ambigua `under review` en `author_ban_status` para definir una variable objetivo binaria estricta: `target_ban` (`0 = active`, `1 = banned`).
  - Se codificaron variables categóricas binarias (`claim_status_number`: `0 = opinion`, `1 = claim`; `verified_status_number`: `0 = not verified`, `1 = verified`).
- **Dataset limpio final:** **17,018 filas** guardadas en `data/processed/tiktok_clean.csv`.

## 3. Hallazgos principales del EDA
1. **Tipo de contenido (`claim_status`):** Los videos clasificados como afirmaciones (`claim`) presentan una tasa de autores baneados casi **9 veces mayor (~18%)** que las opiniones (`opinion`, ~2%).
2. **Estado de verificación (`verified_status`):** Las cuentas no verificadas registran una tasa de baneo considerablemente superior (**~10%**) frente a las cuentas verificadas (**~3%**).
3. **Interacción vs. duración:** Las 5 métricas de engagement (`views`, `likes`, `shares`, `downloads`, `comments`) separan fuertemente a activos de baneados (por ejemplo, mediana de ~460,000 vistas en baneados frente a una mediana cercana a 0 en activos), mientras que `video_duration_sec` no muestra diferencia relevante (mediana ~32–33 s en ambos grupos).
4. **Estructura de colinealidad:** Los diagramas de dispersión entre métricas de engagement (como *likes* vs. vistas y comentarios vs. descargas) revelan fronteras triangulares superiores muy nítidas ($Y \le k \cdot X$), indicando fuerte correlación proporcional y una posible generación sintética jerárquica del dataset.

### Visualizaciones del EDA

#### Distribución de variables numéricas (Activos vs. Baneados)
| Vistas | Likes |
| :---: | :---: |
| ![Boxplot de vistas](reports/figures/boxplot_vistas.png) | ![Boxplot de likes](reports/figures/boxplot_likes.png) |

| Compartidos | Descargas |
| :---: | :---: |
| ![Boxplot de compartidos](reports/figures/boxplot_compartidos.png) | ![Boxplot de descargas](reports/figures/boxplot_descargas.png) |

| Comentarios | Duración |
| :---: | :---: |
| ![Boxplot de comentarios](reports/figures/boxplot_comentarios.png) | ![Boxplot de duración](reports/figures/boxplot_duracion.png) |

#### Relación entre métricas de engagement (colinealidad)
| Visualizaciones vs. Likes | Descargas vs. Compartidos |
| :---: | :---: |
| ![Visualizaciones vs likes](reports/figures/Visaulizaciones_vs_likes.png) | ![Descargas vs compartidos](reports/figures/Descargas_vs_compartidos.png) |

| Comentarios vs. Descargas | Comentarios vs. Compartidos |
| :---: | :---: |
| ![Comentarios vs descargas](reports/figures/Comentarios_vs_descargas.png) | ![Comentarios vs compartidos](reports/figures/Comentarios_vs_compartidos.png) |

#### Tasa de baneo por variables categóricas
| Según tipo de información (`claim_status`) | Según tipo de cuenta (`verified_status`) |
| :---: | :---: |
| ![Baneo según información](reports/figures/baneo_segun_informacion.png) | ![Baneo según cuenta](reports/figures/baneo_segun_cuenta.png) |

## 4. Metodología y modelado
- **Partición sin fuga de datos:** 60% entrenamiento (10,210 filas), 20% validación (`X_cv`) y 20% prueba (`X_prueba`).
- **Escalado:** Estandarización Z-score (`StandardScaler`) ajustada **exclusivamente** sobre el conjunto de entrenamiento (`fit_transform`) y aplicada con `.transform()` a validación y prueba.
- **Manejo de desbalanceo:** Se entrenaron tres variantes con `class_weight="balanced"` para equilibrar la función de pérdida (*log-loss*).

### Comparación de modelos en validación (`X_cv`)

| Modelo | Variables incluidas | Accuracy (CV) | F1-score (CV) | Recall (CV) |
| :--- | :--- | :---: | :---: | :---: |
| Modelo 1 | 6 continuas | 0.7159 | 0.2874 | 58.2% |
| **Modelo 2 (Ganador)** | **8 totales (6 continuas + `claim_status` + `verified_status`)** | **0.6128** | **0.3070** | **87.2%** |
| Modelo 3 | 4 continuas reducidas | 0.7136 | 0.2847 | 57.9% |

Incorporar `claim_status` y `verified_status` incrementó el **Recall en casi +30 puntos porcentuales** y alcanzó el mayor **F1-score**, confirmando el valor de las variables categóricas detectadas en el EDA.

### Evaluación final en conjunto de prueba (`X_prueba`) — Modelo 2

| Métrica | Validación (`X_cv`) | Prueba (`X_prueba`) |
| :--- | :---: | :---: |
| **Recall (clase `banned`)** | 0.8716 (87.2%) | **0.8631 (86.3%)** |
| **F1-score** | 0.3070 | **0.2885** |
| **Accuracy** | 0.6128 | **0.6072** |

La cercanía entre las métricas de validación y prueba confirma ausencia de sobreajuste (*overfitting*).

## 5. Estructura del proyecto
```text
tiktok-ban-risk/
├── data/
│   ├── raw/                 # Dataset original (descargado vía script, ignorado en Git)
│   └── processed/           # Dataset limpio (ignorado en Git)
├── notebooks/
│   ├── 1.-Limpieza.ipynb
│   ├── 2.-Exploracion_de_datos.ipynb
│   └── 3.-Regresion_logistica.ipynb
├── reports/
│   └── figures/             # Gráficas finales para documentación
├── src/
│   ├── __init__.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Cómo reproducir este proyecto
```bash
# 1. Clonar el repositorio
git clone [https://github.com/R-R-Scientist/tiktok-ban-risk.git](https://github.com/R-R-Scientist/tiktok-ban-risk.git)
cd tiktok-ban-risk

# 2. Crear y activar entorno virtual
python3 -m venv .venv
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar los notebooks en orden en JupyterLab
jupyter lab
```

## 7. Trabajo futuro
- **NLP sobre transcripciones (`video_transcription_text`):** Extraer sustantivos lematizados con `spaCy` y vectorizarlos mediante `TfidfVectorizer` dentro de un `Pipeline` de `scikit-learn` para identificar qué temas textuales aumentan el riesgo de baneo.
- **Optimización y modelos no lineales:** Evaluar regularización (`C`), expansión polinomial (`PolynomialFeatures`), modelos basados en árboles (*LightGBM* / *XGBoost*) con interpretabilidad mediante valores SHAP.
- **Modelado multiclase:** Incluir la categoría `under review` para evaluar un esquema de riesgo en tres niveles (`active`, `under review`, `banned`).
