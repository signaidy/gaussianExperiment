# GaussianNB con diferentes distancias

Este ejercicio reproduce el generador del notebook compartido y entrena un clasificador `GaussianNB` de `sklearn.naive_bayes` con:

- generacion de dataset sintético
- division `70%` entrenamiento y `30%` prueba
- evaluacion del `accuracy` para varias distancias entre la clase roja y la azul
- grafica del `decision boundary` para cada distancia

## Archivo principal

`gaussian_nb_experiment.py`

## Setup con venv

Crear el entorno virtual:

```powershell
py -m venv .venv
```

Activarlo en PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```powershell
pip install -r requirements.txt
```

## Uso

```powershell
python gaussian_nb_experiment.py
```

Para definir distancias manualmente:

```powershell
python gaussian_nb_experiment.py --distances 0 0.5 1 1.5 2 3
```

## Salidas

Se crean dentro de `outputs/`:

- `summary.csv`: tabla con distancia, tamano de entrenamiento, tamano de prueba y accuracy
- `accuracy_vs_distance.png`: grafica del accuracy segun la distancia
- `datasets/`: un CSV generado por cada distancia
- `boundaries/`: una imagen del decision boundary por distancia

## Nota

El generador base fue tomado del notebook `generator.ipynb` descargado desde el enlace de Colab y adaptado para variar el parametro `d`, que separa verticalmente ambos conjuntos.
