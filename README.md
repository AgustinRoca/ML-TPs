# Repositorio TPs Machine Learning

Trabajos prácticos de la materia Machine Learning (ITBA, 2022).

- `TP1`: clasificador bayesiano ingenuo y red bayesiana.
- `TP2`: árboles de decisión ID3, random forest, KNN y KNN ponderado.
- `TP3`: perceptrón simple y máquinas de vectores de soporte, con detección de subimágenes.
- `TP4`: regresión logística, k-means, agrupamiento jerárquico y redes de Kohonen.
- `Ejercicios`: ejercicios de clase (estadística descriptiva, regresión lineal simple y múltiple).
- `shared`: lo que usan varios TPs (matriz de confusión, validación cruzada, KNN, completar datos faltantes).

## Instalación

Requiere Python 3.10. Desde la raíz del repositorio:

```bash
source createVirtualEnv.sh
```

crea el entorno virtual en `.env`, lo activa e instala las dependencias.

## Correr

Antes de correr, si todavía no lo hiciste en esta terminal:

```bash
source addEnvVars
```

Cada TP se corre desde su carpeta:

```bash
cd TP1
python main.py 1 Datos/PreferenciasBritanicos.xlsx  # bayesiano ingenuo
python main.py 2 Datos/Noticias_argentinas.xlsx     # clasificación de noticias (tarda unos minutos)
python main.py 3 Datos/binary.csv [tablas]          # red bayesiana; con un tercer argumento muestra las tablas

cd TP2
python main.py 1 Data/german_credit.csv      # ID3 y random forest (tarda varios minutos)
python main.py 2 Data/reviews_sentiment.csv  # KNN y KNN ponderado

cd TP3
python main.py 1           # perceptrón simple y SVM con datos generados
python main.py 2           # SVM que clasifica los píxeles de Data/cow.jpg (tarda mucho)
python detect_subimage.py  # busca vaca.jpg, pasto.jpg y cielo.jpg en cow.jpg

cd TP4
python main.py impute Data/acath.csv    # completa los datos faltantes y escribe Data/acath_no_nan.csv
python main.py 1 Data/acath.csv         # regresión logística
python main.py 2 Data/acath_no_nan.csv  # k-means (2-0: sólo hombres, 2-1: sólo mujeres)
python main.py 3 Data/acath.csv         # agrupamiento jerárquico, con las filas sin datos faltantes
python main.py 4 Data/acath_no_nan.csv  # redes de Kohonen

cd Ejercicios
python CLASE_1/ej_clase_1.py [ej1|ej2|ej3]  # sin argumento corre los tres
cd CLASE_12
python main.py Data/Advertising.csv <ejercicio>  # 1 a 6
```

Las validaciones cruzadas informan la media y el desvío de los folds, y la matriz de confusión de todos los folds
juntos. Los datos faltantes se completan con la fila más cercana según otras columnas, nunca según la clase a predecir:
en el TP2 por `wordcount` y `sentimentValue`, en el TP4 por sexo, edad y `cad.dur`.

## Tests

```bash
pip install pytest
python -m pytest tests
```

En cada push, GitHub Actions corre los tests y cada ejercicio como se indica arriba, sin abrir ventanas
(`MPLBACKEND=Agg`), salvo `TP3/main.py 2`, que los tests prueban con menos píxeles. También verifica que
`TP4/Data/acath_no_nan.csv` sea el que escribe `main.py impute`.

## Datos

- `TP2/Data/german_credit.csv`: [Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data),
  UCI Machine Learning Repository, CC BY 4.0, en su versión numérica con nombres de columnas.
- `TP1/Datos/binary.csv`: ejemplo de admisiones de [UCLA OARC](https://stats.oarc.ucla.edu/r/dae/logit-regression/).
- `TP2/Data/juega_tenis.csv`: el ejemplo de jugar al tenis de Quinlan (1986) y Mitchell, *Machine Learning* (1997).
- `TP2/Data/reviews_sentiment.csv`: del tutorial de KNN de [Aprende Machine Learning](https://www.aprendemachinelearning.com/clasificar-con-k-nearest-neighbor-ejemplo-en-python/)
  (Juan Ignacio Bagnato).
- `TP4/Data/acath.csv`: Duke University Cardiovascular Disease Databank, distribuido por
  [Frank Harrell](https://hbiostat.org/data/).
- `Ejercicios/CLASE_12/Data/Advertising.csv`: de [*An Introduction to Statistical Learning*](https://www.statlearning.com/)
  (James, Witten, Hastie y Tibshirani).
- `TP3/Data/cows_google.jpg`: origen no identificado; por su nombre, de una búsqueda en Google, con autor y licencia
  desconocidos.

## Licencia

[MIT](LICENSE) para el código. Los datos tienen las licencias de sus fuentes.
