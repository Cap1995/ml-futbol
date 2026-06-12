# ⚽ Predicción de Partidos de Fútbol con Machine Learning

Proyecto desarrollado en Python para estimar resultados de partidos internacionales utilizando datos históricos de selecciones nacionales.

## Características

* Predicción de victoria, empate o derrota.
* Estimación de goles esperados.
* Probabilidades mediante distribución de Poisson.
* Ranking FIFA histórico.
* Sistema ELO calculado a partir de resultados reales.
* Forma de los últimos 10 partidos.
* Interfaz web con Streamlit.

## Dataset

El proyecto utiliza:

* Resultados internacionales de selecciones nacionales (1994-2024).
* Ranking FIFA histórico.
* Estadísticas derivadas de rendimiento reciente.

## Modelos utilizados

### Clasificación

* Random Forest Classifier

Predice:

* Victoria
* Empate
* Derrota

### Regresión

* Random Forest Regressor (Goles a favor)
* Random Forest Regressor (Goles en contra)

Los goles esperados son utilizados posteriormente en una distribución de Poisson para obtener probabilidades de marcadores.

## Variables utilizadas

* Forma últimos 10 partidos
* Victorias últimos 10 partidos
* Empates últimos 10 partidos
* Derrotas últimos 10 partidos
* Promedio de goles a favor
* Promedio de goles en contra
* Diferencia ELO
* Ranking FIFA
* Diferencia Ranking FIFA
* Diferencia de puntos FIFA
* Localía
* Importancia del torneo

## Resultados obtenidos

### Clasificación

* Accuracy: ~60%

### Regresión de goles

* MAE ≈ 0.91
* RMSE ≈ 1.20
* R² ≈ 0.30

## Tecnologías

* Python
* Pandas
* NumPy
* Scikit-Learn
* Joblib
* Streamlit

## Estructura del proyecto

```text
ml-futbol/
│
├── data/
│   └── team_matches_features_v4.csv
│
├── models/
│   ├── model_resultado.pkl
│   ├── model_gf.pkl
│   └── model_gc.pkl
│
├── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecutar aplicación

```bash
streamlit run app.py
```

## Ejemplo

Entrada:

```text
Argentina
Spain
```

Salida:

```text
Gana Argentina: 45.7%
Empate: 25.1%
Gana Spain: 29.2%

Marcadores más probables:
1-1
1-0
2-1
2-0
```

## Autor

Elías Concha

Proyecto desarrollado con fines educativos para aprendizaje de Machine Learning aplicado al fútbol.
