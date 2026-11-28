<!-- PORTADA: docs/generar_word.py arma la portada del Word con estos mismos datos -->
<div align="center">

**UNIVERSIDAD PRIVADA ANTENOR ORREGO**

Facultad de Ingeniería  
Escuela Profesional de Ingeniería de Computación y Sistemas – Ingeniería de Sistemas e Inteligencia Artificial

<img src="img/logo-upao.jpg" alt="Logo UPAO" width="180">

**PROYECTO DE APRENDIZAJE ESTADÍSTICO**

**“Predicción de la demanda y análisis de patrones de venta de productos de un supermercado mediante técnicas de aprendizaje estadístico”**

**Curso:** Aprendizaje Estadístico  
**Docente:** Dr. Teobaldo Hernan Sagastegui Chigne

**Integrantes:**  
Cusquisiban Alcantara, Josue  
Marceliano Más, Yeral  
Garcia Minga, Abraham Edson

Trujillo – Perú  
2026 - 02

</div>

# Resumen

El presente proyecto desarrolla un modelo de aprendizaje supervisado de regresión para predecir la demanda de productos de un supermercado a partir del dataset público *Corporación Favorita Grocery Sales Forecasting* (Kaggle). El modelo principal es **Random Forest Regressor**, planteado y explorado en **WEKA** y desarrollado en **Python** (módulos en src/ ejecutados desde un cuaderno de Google Colab). La variable objetivo es unit_sales (unidades vendidas de un producto en una tienda y fecha). Se trabajó con una submuestra documentada de 3 tiendas y 80 productos (142 320 registros útiles) y una separación cronológica de entrenamiento (124 080 registros) y prueba (18 240 registros). Los hiperparámetros del modelo de Python (max_depth = 14, min_samples_leaf = 10) se eligieron mediante validación cruzada temporal sobre una rejilla de 12 configuraciones, lo que redujo el tamaño del modelo en memoria de unos 926 MB a unos 28 MB sin perder desempeño. En el conjunto de prueba, WEKA obtuvo una correlación de 0.9358 (R² ≈ 0.876) y Python obtuvo MAE = 11.88, RMSE = 28.45, RMSLE = 0.5657 y R² = 0.8720. La validación cruzada temporal de 5 folds arrojó un R² promedio de 0.8012 ± 0.0882, y el modelo superó a los modelos de referencia sin aprendizaje (MAE de 11.88 frente a 15.65 de la mejor referencia). El objetivo de R² ≥ 0.85 se cumplió en el conjunto de prueba (no así en 3 de los 5 folds de validación); el objetivo de RMSLE < 0.40 no se alcanzó, resultado que se reporta de forma honesta junto con sus limitaciones. Se documenta además el diseño del despliegue del sistema como aplicación web en Streamlit, publicada desde un repositorio de GitHub.

**Palabras clave:** predicción de demanda, Random Forest, aprendizaje supervisado, series de tiempo, retail, WEKA, scikit-learn, despliegue web, Streamlit, GitHub.

# I. Introducción

## 1.1 Título del Proyecto

“Predicción de la demanda y análisis de patrones de venta de productos de un supermercado mediante técnicas de aprendizaje estadístico”

## 1.2 Antecedentes

**Definición del tema y características.**

El presente proyecto aborda la predicción de la demanda de productos en el sector *retail* (supermercados). Las transacciones registradas diariamente en los puntos de venta (POS) generan volúmenes masivos de datos que contienen información clave sobre el comportamiento de compra de los consumidores. Las características principales de este entorno analítico son:

- **Alta dimensionalidad y volumen:** miles de productos comercializados de manera simultánea en diversas sucursales.
- **Dependencia temporal y estacionalidad:** comportamiento de ventas fluctuante según el día de la semana, la época del año o las quincenas.
- **Influencia de factores exógenos:** sensibilidad directa hacia promociones comerciales, feriados locales/nacionales y variaciones macroeconómicas (como el precio internacional del petróleo).

**Investigadores que han estudiado el tema y sus aportes de solución.**

La problemática del pronóstico de demanda ha sido ampliamente investigada en la literatura de ciencia de datos y aprendizaje estadístico:

- Hyndman y Athanasopoulos (2021) han demostrado que los enfoques analíticos clásicos (como promedios móviles y suavizado exponencial) presentan limitaciones severas al trabajar con series temporales complejas y no lineales, ya que asumen comportamientos estacionarios que no reflejan la realidad del comercio minorista.
- Bozos et al. (2023) abordaron la solución mediante técnicas de *Machine Learning* supervisado, concluyendo que los algoritmos basados en árboles de decisión y ensambles logran capturar las interacciones no lineales entre las variables del entorno y la demanda real con un margen de error menor al de los métodos estáticos tradicionales.
- Breiman (2001) propuso el bosque aleatorio (*Random Forest*), un ensamble de árboles de decisión que, mediante el muestreo *bootstrap* y la selección aleatoria de atributos, reduce la varianza y el sobreajuste de un árbol individual, y que se ha convertido en una referencia robusta para problemas de regresión con relaciones no lineales.

Asimismo, análisis de competencias internacionales de alto nivel, como la “Corporación Favorita Grocery Sales Forecasting”, respaldan que la integración de bases de datos relacionales (ventas, tiendas, productos y factores macroeconómicos) permite construir modelos predictivos capaces de adaptarse a patrones cambiantes de consumo.

## 1.3 Problema a resolver

En la gestión operativa de un supermercado, la falta de herramientas analíticas para predecir la demanda futura genera desequilibrios en la cadena de suministro. La toma de decisiones basada en estimaciones empíricas o lineales provoca dos problemas críticos:

- **Quiebres de stock (falta de inventario):** ocurren cuando la demanda supera las unidades disponibles, lo que genera insatisfacción en los clientes y pérdida directa de ingresos.
- **Exceso de inventario (sobre-stock):** ocurre cuando se almacenan más unidades de las requeridas, incrementando los costos logísticos de almacenamiento y provocando la merma o pérdida de productos perecibles por vencimiento.

**Abordamos una solución.**

Para resolver esta problemática se propone desarrollar un modelo predictivo basado en aprendizaje supervisado de regresión que procese el registro histórico de transacciones e integre variables exógenas (promociones, feriados y contexto económico) para estimar las unidades vendidas (unit_sales) de un producto en una tienda y fecha determinadas. El modelo principal de esta entrega es **Random Forest Regressor**. El análisis de patrones de venta mediante técnicas no supervisadas (por ejemplo, agrupamiento) se plantea únicamente como una línea complementaria y **no** forma parte del modelo predictivo central de esta entrega.

La problemática se sintetiza en la siguiente pregunta de investigación:

> *¿De qué manera el análisis de los datos históricos de ventas y la aplicación de un modelo de aprendizaje estadístico supervisado (Random Forest Regressor) permiten predecir la demanda de productos de un supermercado con un nivel de error competitivo?*

## 1.4 Objetivos

**Objetivo general.**

Analizar los datos históricos de ventas de Corporación Favorita y desarrollar un modelo de aprendizaje supervisado de regresión (Random Forest Regressor) para predecir la demanda de productos (unit_sales), evaluando su desempeño con las métricas MAE, RMSE, RMSLE y R² sobre un conjunto de prueba separado temporalmente. Como referencia se plantea alcanzar un coeficiente de determinación (R²) superior a 0.85; el nivel de error se reporta con los valores realmente obtenidos.

**Objetivos específicos.**

1. **Ingesta y limpieza de datos:** extraer, limpiar e integrar los registros transaccionales históricos con datasets exógenos (tiendas, productos, feriados, transacciones y precio del petróleo), garantizando la consistencia relacional de la información.
2. **Ingeniería de características (feature engineering):** construir variables predictivas temporales (rezagos y promedios móviles) y características de calendario y promociones que capturen la dinámica de la serie de tiempo, evitando la fuga de información (*data leakage*).
3. **Modelado predictivo supervisado:** diseñar y entrenar un modelo de regresión supervisado (**Random Forest Regressor**) para la predicción del volumen de ventas (unit_sales), tanto en su planteamiento y exploración en **WEKA** como en su implementación en **Python (Google Colab)**.
4. **Evaluación de desempeño:** evaluar el rendimiento estadístico del modelo mediante métricas de regresión (MAE, RMSE, RMSLE, R²) utilizando una separación cronológica de entrenamiento y prueba (*Time-Series Split*).
5. **Segmentación no supervisada (complementaria y opcional):** explorar el agrupamiento (*clustering*) de tiendas o familias de productos como línea de trabajo futura, sin constituir el modelo predictivo principal de esta entrega.

# II. Requerimientos

## 2.1 Definición del Dominio

El proyecto se desarrolla en el dominio de *Retail Analytics* y *Time-Series Forecasting* para el comercio minorista. El estudio utiliza la base de datos pública de “Corporación Favorita Grocery Sales Forecasting” (Ecuador) publicada en Kaggle, la cual consolida las ventas registradas entre los años 2013 y 2017 en 54 sucursales.

Los elementos principales del dominio son:

- **Productos:** artículos comercializados identificados por código (item_nbr), familia (family), clase (class) y condición de perecible (perishable).
- **Tiendas:** sucursales minoristas caracterizadas por ciudad (city), provincia (state), tipo de tienda (type) y clúster operativo (cluster).
- **Ventas / Transacciones:** registros diarios que conectan producto, tienda y fecha (date), expresados en unidades vendidas (unit_sales) e indicando la presencia de promociones (onpromotion).
- **Factores contextuales:** información externa compuesta por eventos y feriados (holidays_events.csv), transacciones por tienda (transactions.csv) y la variación del precio diario del petróleo (oil.csv).

## 2.2 Determinación de Requisitos (Requerimientos)

### 2.2.1 Requerimientos Funcionales (RF)

- **RF-01 Ingesta e integración multi-tabla:** el sistema debe integrar la tabla principal de ventas con los catálogos de productos, tiendas e indicadores externos mediante sus claves relacionales (store_nbr, item_nbr, date).
- **RF-02 Preprocesamiento y limpieza:** el *pipeline* debe imputar datos faltantes (como valores NaN en promociones) y gestionar los registros con valores negativos de unit_sales correspondientes a devoluciones.
- **RF-03 Generación de variables temporales:** el sistema debe derivar automáticamente variables de ventana (lag_1, lag_7, lag_14, promedios móviles) e indicadores calendáricos a partir de la fecha.
- **RF-04 Modelado de regresión supervisado:** debe permitir el entrenamiento de un modelo de aprendizaje supervisado de regresión (**Random Forest Regressor**) para estimar la demanda, configurable tanto en WEKA como en Python.
- **RF-05 Módulo de clustering (complementario):** se contempla, como extensión opcional, la incorporación de técnicas de agrupamiento no supervisado (K-Means) para segmentar tiendas o productos con patrones de venta similares. No forma parte del modelo predictivo principal.
- **RF-06 Reporte de métricas:** el sistema debe calcular y mostrar el desempeño del modelo a través de las métricas MAE, RMSE, RMSLE y R².

### 2.2.2 Requerimientos No Funcionales (RNF)

- **RNF-01 Calidad de predicción (R² ≥ 0.85):** el modelo supervisado debería explicar al menos el 85 % de la varianza de la demanda en el conjunto de prueba.
- **RNF-02 Tolerancia al error:** se plantea como referencia un RMSLE lo más bajo posible; el valor obtenido se reporta de forma explícita en la sección V.
- **RNF-03 Eficiencia y escalabilidad:** el *pipeline* de datos debe procesar de forma eficiente grandes volúmenes de registros optimizando el uso de memoria RAM (mediante el ajuste de tipos de datos en Pandas o el uso de motores como DuckDB durante el preprocesamiento).
- **RNF-04 Prevención de fuga de información (data leakage):** todos los procesos de imputación e ingeniería de atributos deben calcularse utilizando únicamente los datos disponibles antes de la fecha a predecir.

# III. Planteamiento del Data-Set, Pre-Procesamiento y Normalización

El proyecto se plantea principalmente bajo un enfoque de aprendizaje **supervisado**, específicamente como un problema de **regresión**, debido a que se busca predecir una variable numérica: la cantidad de unidades vendidas de los productos. La variable objetivo será unit_sales. De manera complementaria y opcional, en etapas posteriores podrán aplicarse técnicas no supervisadas para analizar patrones de venta.

## 3.1 Medidas, Datos, Bases de Datos para la elaboración del Data-Set

Los datos provienen del repositorio de la competencia “Corporación Favorita Grocery Sales Forecasting” de Kaggle (Kaggle, s.f.-a). La estructura de los campos analizados se clasifica a continuación:

*Tabla 1. Estructura de los campos del dataset Corporación Favorita*

| **Archivo fuente** | **Atributo / Variable** | **Tipo de dato** | **Clasificación ML** | **Descripción técnica** |
|:---|:---|:---|:---|:---|
| train.csv | id | Numérico (Int) | Identificador | Código único del registro transaccional. |
| train.csv | date | Fecha (YYYY-MM-DD) | Temporal / Key | Fecha en la que ocurrió la venta. |
| train.csv | store_nbr | Categoría (Int) | Predictor categórico | Identificador de la tienda. |
| train.csv | item_nbr | Categoría (Int) | Predictor categórico | Identificador del producto. |
| train.csv | unit_sales | Numérico (Float) | Variable objetivo (Target) | Unidades vendidas. Valores decimales indican venta por peso. Negativos representan devoluciones. |
| train.csv | onpromotion | Booleano / Cat | Predictor categórico | Indica si el producto estaba en promoción (1: Sí, 0: No). Presenta nulos. |
| items.csv | family | Categórico (Text) | Predictor categórico | Categoría o familia comercial del producto. |
| items.csv | class | Numérico (Int) | Predictor categórico | Clase interna del producto. |
| items.csv | perishable | Binario (0/1) | Predictor categórico | Flag de perecibilidad (1: Perecible, 0: No perecible). |
| stores.csv | city, state, type, cluster | Categórico | Predictor categórico | Ubicación geográfica y clasificación operativa de cada sucursal. |
| oil.csv | dcoilwtico | Numérico (Float) | Predictor continuo | Precio diario del petróleo WTI (indicador macroeconómico). |
| transactions.csv | transactions | Numérico (Int) | Predictor continuo | Número de transacciones de la tienda en la fecha. |
| holidays_events.csv | type, locale, locale_name, transferred | Categórico / Booleano | Predictor categórico | Eventos y feriados usados para construir el indicador is_holiday. |

El archivo principal para el aprendizaje es train.csv. Según la documentación oficial, contiene las variables id, date, store_nbr, item_nbr, unit_sales y onpromotion. La variable unit_sales representa las unidades vendidas y se utiliza como variable objetivo. Puede contener valores enteros o decimales, debido a que algunos productos se venden por unidad y otros por peso; los valores negativos representan devoluciones (Kaggle, s.f.-a).

**Verificación sobre el dataset original.** Al procesar los datos se confirmó que train.csv contiene **125 497 040 registros**, **54 tiendas** y **4 036 productos**, con fechas entre el **1 de enero de 2013** y el **15 de agosto de 2017**. Aproximadamente el **17 %** de los valores de onpromotion son nulos y existen **7 795 registros** con unit_sales negativo (devoluciones). Asimismo, train.csv no incluye filas para combinaciones producto-tienda-fecha con cero unit_sales, por lo que no es posible determinar directamente si una ausencia se debe a falta de demanda o a falta de inventario (Kaggle, s.f.-a).

**Submuestra utilizada.** Debido al volumen del dataset (más de 125 millones de registros), el experimento se realizó sobre una **submuestra documentada**, de acuerdo con el requerimiento RNF-03:

- **Tiendas:** 1, 24 y 44 (representan tipos D y A y clústeres distintos).
- **Productos:** los 80 ítems con mayor cantidad de unidades vendidas en todo el dataset.
- **Periodo:** del 1 de enero de 2016 al 15 de agosto de 2017 (se cargó historia previa desde el 1 de noviembre de 2015 para calcular los rezagos).
- **Registros útiles:** 142 320 filas (124 080 de entrenamiento y 18 240 de prueba).

Los resultados obtenidos sobre esta submuestra ilustran el procedimiento y **no deben presentarse como el desempeño sobre el dataset completo**.

## 3.2 Normalización y/o Filtrado de Datos

**A. Tratamiento de inconsistencias y valores nulos.**

- **Imputación de onpromotion:** los valores nulos (NaN) se sustituyen por 0 (Falso), asumiendo que la ausencia de registro corresponde a un estado sin promoción activa (Kaggle, s.f.-a).
- **Imputación del precio del petróleo (dcoilwtico):** los faltantes (fines de semana y días no laborables) se imputan mediante interpolación lineal hacia adelante (*forward-fill*), manteniendo la continuidad de la tendencia económica.
- **Tratamiento de devoluciones:** los registros con unit_sales < 0 (devoluciones) se reemplazan por 0 para enfocar el modelo en la predicción de la demanda real acumulada.
- **Completado de fechas ausentes:** como train.csv no registra las combinaciones sin ventas, la submuestra se construyó sobre una rejilla completa tienda–producto–fecha y los días sin fila se consideran ventas iguales a 0.

**B. Transformación logarítmica de la variable objetivo.**

Debido a la presencia de sesgo positivo en las ventas (muchos registros con pocas unidades y algunos picos elevados), se aplica la transformación logarítmica sobre unit_sales para estabilizar la varianza:

*y = log(1 + unit_sales)*

Se suma 1 para evitar la indefinición matemática del logaritmo en cero. El modelo se entrena sobre y y, al generar las predicciones, se aplica la transformación inversa exp(ŷ) − 1, truncando en 0 los valores negativos.

**C. Normalización de variables continuas.**

El modelo principal es un bosque aleatorio, basado en particiones por umbral, por lo que **no requiere estandarización** de las variables continuas; por este motivo **no se aplicó** una normalización Z-score en el experimento reportado. Si en el futuro se incorporan modelos lineales (por ejemplo, una línea base *Ridge*), la estandarización debería calcularse exclusivamente sobre el conjunto de entrenamiento.

## 3.3 Planteamiento del Data-Set (Entrenamiento, Validación y Pruebas)

Debido a que las ventas constituyen una serie de tiempo, el uso de particiones aleatorias (*K-Fold* tradicional) generaría contaminación de información del futuro en el pasado (*data leakage*). Por lo tanto, la división se realiza respetando de forma estricta la secuencia cronológica mediante un esquema de *Time-Series Split*.

### 3.3.1 Data-Set de Entrenamiento (Training)

- **Periodo:** 1 de enero de 2016 – 31 de mayo de 2017.
- **Registros:** 124 080 filas de la submuestra.
- **Descripción:** contiene los datos históricos requeridos para que el modelo aprenda los patrones de demanda, estacionalidades y el impacto de los factores exógenos sobre la variable unit_sales.

### 3.3.2 Data-Set de Validación (Cross-Validation)

Para evaluar la estabilidad del modelo antes de la prueba final se aplicó validación cruzada temporal (*Time-Series Cross-Validation*) por ventanas expansivas sobre el conjunto de entrenamiento, con TimeSeriesSplit de scikit-learn (5 folds). En cada fold el modelo se entrena con todas las fechas anteriores y se valida con los 60 días siguientes. La división se hace por fechas y no por filas, de modo que un mismo día no queda repartido entre entrenamiento y validación, y el conjunto de prueba (1 de junio a 15 de agosto de 2017) no interviene en ningún momento de este procedimiento.

Los resultados por fold, obtenidos con los hiperparámetros finales de la sección 4.2.1 (max_depth = 14, min_samples_leaf = 10), se muestran a continuación; los gráficos correspondientes se presentan en la Figura 8 (sección 6.1). Esta misma validación cruzada se utilizó para elegir los hiperparámetros (sección 4.2.1), por lo que sus resultados son una medida de estabilidad y no una estimación independiente del desempeño futuro.

*Tabla 2. Resultados de la validación cruzada temporal por fold*

| **Fold** | **Periodo de validación** | **Registros entren.** | **Registros valid.** | **MAE** | **RMSE** | **RMSLE** | **R²** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | 2016-08-05 a 2016-10-03 | 52 080 | 14 400 | 13.1110 | 27.9966 | 0.5529 | 0.9062 |
| 2 | 2016-10-04 a 2016-12-02 | 66 480 | 14 400 | 15.8211 | 40.6351 | 0.6159 | 0.8110 |
| 3 | 2016-12-03 a 2017-01-31 | 80 880 | 14 400 | 19.1054 | 46.4987 | 0.8379 | 0.7365 |
| 4 | 2017-02-01 a 2017-04-01 | 95 280 | 14 400 | 14.2872 | 31.1702 | 0.5999 | 0.8614 |
| 5 | 2017-04-02 a 2017-05-31 | 109 680 | 14 400 | 14.0520 | 50.2415 | 0.6105 | 0.6908 |

Resumen de la validación cruzada:

*Tabla 3. Resumen de la validación cruzada temporal*

| **Métrica** | **Promedio** | **Desviación estándar** |
|:------------|:------------:|:-----------------------:|
| MAE | 15.2753 | 2.3518 |
| RMSE | 39.3084 | 9.5810 |
| RMSLE | 0.6434 | 0.1115 |
| R² | 0.8012 | 0.0882 |

El R² varía entre 0.6908 (fold 5) y 0.9062 (fold 1) y el RMSLE entre 0.5529 (fold 1) y 0.8379 (fold 3, que corresponde al periodo del 3 de diciembre de 2016 al 31 de enero de 2017 e incluye las fiestas de fin de año, lo que podría explicar parte del mayor error). Esta validación se empleó para dos fines: comparar las configuraciones de hiperparámetros (sección 4.2.1) y evaluar la estabilidad del modelo elegido. El conjunto de prueba no intervino en ninguno de los dos.

### 3.3.3 Data-Set de Pruebas (Test)

- **Periodo:** 1 de junio de 2017 – 15 de agosto de 2017.
- **Registros:** 18 240 filas de la submuestra.
- **Descripción:** representa un conjunto no observado durante el entrenamiento. Sirve para evaluar de manera objetiva la capacidad de generalización del modelo final y calcular las métricas estadísticas de rendimiento (MAE, RMSE, RMSLE y R²).

# IV. Aprendizaje

## 4.1 Planteamiento del Modelo de Aprendizaje

El sistema propuesto utiliza un modelo de aprendizaje **supervisado** para la predicción de la demanda de productos del supermercado. Este enfoque permite entrenar al algoritmo con registros históricos en los que ya se conoce la venta real (unit_sales), con el objetivo de identificar patrones asociados a la estacionalidad, las promociones, los feriados y el contexto económico.

El problema es de **regresión**, ya que consiste en estimar una variable numérica: la cantidad de unidades vendidas de cada producto en cada tienda y fecha.

### 4.1.1 Modelo seleccionado: Random Forest Regressor

**¿En qué consiste?** Random Forest (Breiman, 2001) construye un conjunto (*ensamble*) de árboles de decisión durante el entrenamiento. Cada árbol se entrena sobre una muestra *bootstrap* de los datos y, en cada división, solo considera un subconjunto aleatorio de las variables. Para una tarea de regresión, el modelo combina las estimaciones de todos los árboles mediante su **promedio**, lo que produce una predicción final. Esta combinación reduce la varianza y la inestabilidad de un árbol individual y permite representar relaciones **no lineales** entre las variables de entrada y la cantidad vendida.

**Variable objetivo:** unit_sales (en escala logarítmica log(1 + unit_sales) durante el entrenamiento).

**Variables de entrada empleadas:**

- **De calendario:** dow (día de la semana), month (mes), day (día del mes) e is_weekend.
- **De la tienda:** store_nbr, city, state, type, cluster.
- **Del producto:** item_nbr, family, class, perishable.
- **De contexto:** is_holiday (feriado), onpromotion (promoción), oil (precio del petróleo).
- **Históricas** (calculadas solo con información anterior a la fecha a predecir): lag_1, lag_7, lag_14 (ventas de 1, 7 y 14 días antes), ma_7, ma_14, ma_28 (promedios móviles) y transactions_lag1 (transacciones de la tienda del día anterior).

**¿Por qué elegir Random Forest?**

- Se adapta a un problema de regresión con variable objetivo numérica.
- Captura relaciones no lineales y combinaciones entre promociones, fechas, productos y ventas.
- Es más estable que un árbol de decisión individual por combinar múltiples árboles.
- Es relativamente fácil de explicar y permite obtener la importancia de las variables.
- Está disponible tanto en **WEKA** como en **Python** (RandomForestRegressor de scikit-learn), lo que permite conectar los puntos 4.1 y 4.2.

No se afirma que sea el modelo más preciso: su elección se justifica por su adecuación al problema y por su disponibilidad en ambas herramientas. La comparación con otros modelos (Ridge, árbol individual, Gradient Boosting/LightGBM/XGBoost, K-Means) **no se realizó de forma experimental** en esta entrega.

### 4.1.2 Exploración del modelo en WEKA

Para el punto 4.1 se exploró el modelo en **WEKA** (versión 3.8.6). El procedimiento fue:

1. **Preparación del archivo:** se generó un archivo en formato **ARFF** con la submuestra descrita en la sección 3.1 (variables predictoras codificadas y la columna objetivo unit_sales como atributo numérico). Se generaron dos archivos: weka_train.arff (124 080 instancias) y weka_test.arff (18 240 instancias).
2. **Preprocess:** se abrió weka_train.arff en la pestaña *Preprocess* de WEKA Explorer para revisar atributos, tipos de datos y número de registros.
3. **Classify:** se seleccionó el clasificador **trees.RandomForest**, estableciendo unit_sales como atributo objetivo (*class*).
4. **Evaluación:** para respetar el orden temporal se usó un **conjunto de entrenamiento y otro de prueba separados cronológicamente** (opción *Supplied test set*), en lugar de una división aleatoria.
5. **Parámetros:** se usaron 100 árboles (-I 100), profundidad máxima ilimitada (valor por defecto 0) y 1 instancia mínima por hoja. La ejecución se realizó mediante la interfaz de línea de comandos de WEKA sobre el mismo archivo, lo que permite reproducir el resultado de la GUI; los resultados se guardaron en weka_resultados.txt.

![Figura 1. Pestaña Preprocess de WEKA](img/fig01-weka-preprocess.png)

*Figura 1. Pestaña Preprocess de WEKA Explorer con el dataset favorita_muestra cargado: 124 080 instancias, 24 atributos y unit_sales como atributo de clase. Se observa la lista de atributos (incluyendo lag_1, lag_7, lag_14, ma_7, ma_14, ma_28, transactions_lag1).*

![Figura 2. Pestaña Classify de WEKA](img/fig02-weka-classify-setup.png)

*Figura 2. Pestaña Classify de WEKA con el clasificador RandomForest seleccionado (RandomForest -P 100 -I 100 -num-slots 1 -K 0 -M 1.0 -V 0.001 -S 1) y unit_sales como variable objetivo.*

**Resultados de la exploración (submuestra):**

*Tabla 4. Resultados de WEKA en los conjuntos de entrenamiento y prueba*

| **Conjunto**            | **Correlación** | **MAE** | **RMSE** | **RAE**   | **RRSE** |
|:------------------------|:----------------|:--------|:---------|:----------|:---------|
| Entrenamiento (124 080) | 0.9877          | 5.76    | 15.85    | 11.56 %   | 16.48 %  |
| Prueba (18 240)         | 0.9358          | 12.3349 | 28.1132  | 26.3662 % | 35.217 % |

En WEKA el coeficiente de determinación se obtiene elevando al cuadrado la correlación reportada; para el conjunto de prueba resulta **R² = 0.9358² ≈ 0.876**. El tiempo de construcción del modelo en la GUI fue de 83.26 segundos y la evaluación sobre el conjunto de prueba de 1.94 segundos.

La importancia de variables calculada por WEKA situó en los primeros lugares a family, class, perishable, item_nbr y type, seguidas de los promedios móviles (ma_7, ma_28, ma_14).

![Figura 3. Resultados de WEKA con Supplied test set](img/fig03-weka-resultados.png)

*Figura 3. Resultados de la ejecución en WEKA con Supplied test set: se observa el modo de prueba, el tiempo de construcción (83.26 s) y el resumen de la evaluación sobre 18 240 instancias (correlación 0.9358, MAE 12.3349, RMSE 28.1132, RAE 26.3662 %, RRSE 35.217 %).*

## 4.2 Desarrollo e Implementación del Modelo

La implementación se realizó en Python, con las siguientes bibliotecas: pandas y numpy para el manejo de datos, y scikit-learn (Pedregosa et al., 2011) para la codificación, el modelo RandomForestRegressor y las métricas. El código está organizado en módulos dentro de la carpeta src/: features.py (carga de la muestra y construcción de variables), train.py (separación cronológica, codificación, entrenamiento y exportación), tuning.py (selección de hiperparámetros), evaluate.py (métricas), predict.py (predicción para una tienda, un producto y una fecha) y reporte.py (cálculo de la evaluación y generación de las figuras 5 a 11). El cuaderno de **Google Colab** (notebooks/proyecto_favorita_random_forest.ipynb) reutiliza estos módulos, de modo que el entrenamiento, la evaluación y el sistema desplegado ejecutan la misma lógica (la organización del código para el despliegue se detalla en el capítulo VII). El flujo es el siguiente:

1. **Importación de bibliotecas** (pandas, numpy, matplotlib, RandomForestRegressor, OrdinalEncoder y métricas).
2. **Carga de la muestra:** se lee data/muestra_favorita.csv.gz (submuestra de la sección 3.1). En Google Colab, el cuaderno clona el repositorio de GitHub e instala las versiones fijadas antes de cargarla.
3. **Limpieza de datos:** se reemplazan las devoluciones (unit_sales < 0) por 0 y se verifica la ausencia de valores nulos (nulos = 0).
4. **Ingeniería de características:** por cada combinación tienda–producto se calculan los rezagos lag_1, lag_7, lag_14, los promedios móviles ma_7, ma_14, ma_28 (con shift(1) para no usar la venta del mismo día) y transactions_lag1. Los rezagos usan solo información anterior a la fecha a predecir, evitando la fuga de información (RNF-04).
5. **Codificación de variables categóricas:** store_nbr, item_nbr, family, city, state y type se codifican con OrdinalEncoder (adecuado para modelos de árboles); las variables numéricas se usan directamente.
6. **Separación cronológica:** entrenamiento con las fechas hasta 2017-05-31 y prueba desde 2017-06-01.
7. **Selección de hiperparámetros:** con solo el conjunto de entrenamiento y validación cruzada temporal se compararon 12 configuraciones de max_depth y min_samples_leaf (sección 4.2.1).
8. **Entrenamiento:** se entrena RandomForestRegressor con los hiperparámetros elegidos, únicamente con el conjunto de entrenamiento.
9. **Predicción y métricas:** se predice sobre el conjunto de prueba, se aplica la transformación inversa expm1 y se truncan en 0 los negativos; se calculan MAE, RMSE, RMSLE y R².

**Configuración del modelo en Python:**

*Tabla 5. Hiperparámetros del modelo final en Python*

| **Parámetro**     | **Valor** | **Descripción**                          |
|:------------------|:----------|:-----------------------------------------|
| n_estimators      | 100       | Número de árboles del bosque.            |
| max_depth         | 14        | Profundidad máxima de cada árbol (elegida por validación cruzada). |
| min_samples_split | 2         | Mínimo de muestras para dividir un nodo. |
| min_samples_leaf  | 10        | Mínimo de muestras por hoja (elegido por validación cruzada). |
| n_jobs            | -1        | Uso de todos los núcleos disponibles.    |
| random_state      | 42        | Semilla para reproducibilidad.           |

Los resultados obtenidos se reportan en la sección V. El entorno de ejecución fue Python 3.12.13 y scikit-learn 1.9.1. Las diferencias con la exploración en WEKA (WEKA usa los parámetros por defecto de la herramienta, mientras que el modelo de Python usa hiperparámetros seleccionados por validación cruzada, y además emplean distinto codificador de variables categóricas) se declaran explícitamente; ambos usan el mismo tipo de modelo, la misma variable objetivo y la misma separación temporal.

**Enlace al cuaderno de Google Colab:** <https://colab.research.google.com/github/J05U307/prediccion-demanda-favorita/blob/main/notebooks/proyecto_favorita_random_forest.ipynb>

![Figura 4. Colab: carga de la muestra y limpieza](img/fig04-colab-carga-limpieza.png)

*Figura 4. Cuaderno de Google Colab: carga de la muestra (156 960 filas en total, incluida la historia previa) y resultado de la limpieza (8 devoluciones reemplazadas por 0, 0 valores nulos, rango de fechas 2015-11-01 a 2017-08-15).*

### 4.2.1 Selección de hiperparámetros

La primera versión del modelo de Python se entrenó con los valores por defecto de scikit-learn (max_depth = None, min_samples_leaf = 1). Ese modelo ocupaba unos 926 MB en memoria, lo que impedía desplegarlo, y, como se muestra más abajo, resultó ser la peor de las configuraciones evaluadas en validación cruzada. Por ello se seleccionaron los hiperparámetros con el módulo src/tuning.py, siguiendo este procedimiento:

- **Rejilla:** max_depth ∈ {sin límite, 20, 14} × min_samples_leaf ∈ {1, 5, 10, 20} (12 configuraciones), con 100 árboles y el resto de parámetros fijos.
- **Validación:** la misma validación cruzada temporal de 5 folds (ventanas expansivas con 60 días de validación) de la sección 3.3.2, aplicada solo al conjunto de entrenamiento; el conjunto de prueba no se utilizó.
- **Criterio:** menor RMSLE promedio de validación, porque el modelo se entrena en escala logarítmica. Entre configuraciones prácticamente empatadas se eligió la más liviana.

El mejor RMSLE de validación (0.6423) lo obtuvo la configuración sin límite de profundidad y min_samples_leaf = 10, pero la configuración max_depth = 14 y min_samples_leaf = 10 alcanzó 0.6434, una diferencia de 0.0011 muy inferior a la desviación estándar del RMSLE entre folds (0.1115), con un tamaño en memoria de 27.9 MB frente a 79.7 MB. Por ese motivo se eligió **max_depth = 14 y min_samples_leaf = 10**. El modelo original (sin límite y min_samples_leaf = 1) quedó en el último lugar (0.6548) y ocupaba 925.9 MB. La memoria se estimó a partir del número de nodos de los árboles del modelo ajustado con todo el entrenamiento.

**Configuraciones evaluadas** (ordenadas por RMSLE de validación; en negrita, la elegida; la configuración 12 es el modelo original):

*Tabla 6. Configuraciones evaluadas en la búsqueda de hiperparámetros*

| **N.º** | **max_depth** | **min_samples_leaf** | **RMSLE (CV)** | **R² (CV)** | **Memoria (MB)** |
|:--:|:--|:--:|:--:|:--:|:--:|
| 1 | Sin límite | 10 | 0.6423 | 0.8021 | 79.7 |
| 2 | 20 | 10 | 0.6423 | 0.8020 | 68.1 |
| 3 | 20 | 5 | 0.6427 | 0.8036 | 112.7 |
| 4 | Sin límite | 5 | 0.6429 | 0.8031 | 162.6 |
| **5** | **14** | **10** | **0.6434** | **0.8012** | **27.9** |
| 6 | 14 | 5 | 0.6436 | 0.8021 | 34.9 |
| 7 | Sin límite | 20 | 0.6447 | 0.8000 | 39.5 |
| 8 | 20 | 20 | 0.6448 | 0.8001 | 37.8 |
| 9 | 14 | 20 | 0.6455 | 0.7997 | 21.1 |
| 10 | 14 | 1 | 0.6526 | 0.7973 | 55.1 |
| 11 | 20 | 1 | 0.6539 | 0.7983 | 301.6 |
| 12 | Sin límite | 1 | 0.6548 | 0.7962 | 925.9 | 

![Figura 5. Búsqueda de hiperparámetros](img/fig05-busqueda-hiperparametros.png)

*Figura 5. Búsqueda de hiperparámetros: barras del RMSLE de validación cruzada y del tamaño en memoria de cada una de las 12 configuraciones. En azul se señala la configuración final (max_depth = 14, min_samples_leaf = 10) y en rojo la configuración original (sin límite de profundidad, min_samples_leaf = 1).*

El modelo final se exportó con joblib (compresión nivel 3) en un archivo de 10.13 MB, que ocupa unos 28 MB en memoria, por lo que puede publicarse en un repositorio de GitHub y cargarse en un hosting gratuito.

# V. Comprobación

## 5.1 Aplicación al Modelo: uso del Data-Set de Entrenamiento y de Prueba

Este apartado demuestra que el modelo se aplicó y que se comprobó su desempeño sobre datos no vistos.

1. **Dataset utilizado:** Corporación Favorita Grocery Sales Forecasting (Kaggle). Sobre el dataset original (125 497 040 registros) se trabajó con la submuestra de la sección 3.1: 3 tiendas, 80 productos y el periodo 2016-01-01 a 2017-08-15, con 142 320 registros útiles tras la limpieza.
2. **Conjunto de entrenamiento:** 124 080 registros, del 1 de enero de 2016 al 31 de mayo de 2017. Fue el único conjunto usado para ajustar el modelo.
3. **Conjunto de prueba:** 18 240 registros, del 1 de junio de 2017 al 15 de agosto de 2017. No se usó durante el entrenamiento ni para elegir parámetros.
4. **Procedimiento:** el modelo Random Forest Regressor se ajustó con el conjunto de entrenamiento y generó predicciones para el conjunto de prueba. Las predicciones, obtenidas en escala logarítmica, se devolvieron a unidades vendidas mediante la transformación inversa.
5. **Resultados reales (conjunto de prueba):**

*Tabla 7. Métricas del Random Forest en el conjunto de prueba (Python y WEKA)*

| **Modelo**                   | **MAE** | **RMSE** | **RMSLE** | **R²** |
|:-----------------------------|:--------|:---------|:----------|:-------|
| Random Forest (Python)       | 11.88   | 28.45    | 0.5657    | 0.8720 |
| Random Forest (WEKA)         | 12.33   | 28.11    | —         | 0.876  |

En WEKA no se calculó RMSLE de forma directa (WEKA no la incluye entre sus métricas), por eso aparece como “—”.

**Significado de las métricas:**

- **MAE** (error absoluto medio): promedio del error en unidades vendidas.
- **RMSE** (raíz del error cuadrático medio): penaliza más los errores grandes.
- **RMSLE** (error cuadrático medio logarítmico): mide el error en escala logarítmica, útil cuando importan los errores relativos.
- **R²** (coeficiente de determinación): proporción de la varianza de la demanda explicada por el modelo (1 sería perfecto).

**Interpretación**

- Ambos modelos coinciden en un desempeño cercano a **R² ≈ 0.87** (0.8720 en Python y 0.876 en WEKA), lo que indica que el modelo reproduce razonablemente la magnitud de la demanda. El objetivo **R² ≥ 0.85** planteado en RNF-01 **sí se alcanzó** en el conjunto de prueba (la validación cruzada de la sección 6.1 muestra, sin embargo, que depende del periodo evaluado).
- El **RMSLE obtenido (0.5657)** es superior a la referencia de 0.40 mencionada originalmente como meta; ese objetivo **no se cumplió**. Esto se explica en parte porque muchos registros corresponden a días con demanda baja o nula, donde pequeñas diferencias absolutas generan errores logarítmicos grandes, y porque la submuestra pierde información de productos y tiendas de baja rotación.
- La variable más importante en Python resultó ser el promedio móvil ma_7 (importancia ≈ 0.83), seguida de lag_7 (0.0395) y lag_1 (0.0232); es decir, el modelo se apoya fuertemente en el nivel reciente de ventas del propio producto en la tienda. En WEKA destacaron además las variables categóricas de producto (family, class, perishable). La promoción (onpromotion, 0.0022) y el feriado (is_holiday, 0.0011) tienen un peso muy bajo.
- El **error absoluto** es mayor en productos de alta rotación y en fechas con promoción, mientras que el **error relativo** (RMSLE) es mayor en feriados y en días de venta nula o baja (secciones 6.2.2 y 6.2.3).

**Importancia de variables (Python, top 12):**

*Tabla 8. Importancia de las variables del modelo (12 principales)*

| **Variable**      | **Importancia** |
|:------------------|:----------------|
| ma_7              | 0.8337          |
| lag_7             | 0.0395          |
| lag_1             | 0.0232          |
| ma_28             | 0.0191          |
| lag_14            | 0.0164          |
| transactions_lag1 | 0.0132          |
| day               | 0.0123          |
| ma_14             | 0.0106          |
| dow               | 0.0075          |
| month             | 0.0053          |
| item_nbr          | 0.0040          |
| oil               | 0.0036          |

**Evidencias**

- Tabla de métricas anterior.
- Salida de la ejecución en WEKA (weka_resultados.txt) y capturas de la interfaz de WEKA (Figuras 1, 2 y 3).
- Código del sistema en la carpeta src/ y cuaderno de Colab ejecutado (notebooks/proyecto_favorita_random_forest.ipynb) con la captura de la carga de la muestra (Figura 4), la búsqueda de hiperparámetros (Figura 5) y los gráficos de importancia y de real frente a predicho (Figura 6).

**Cuaderno en línea:** <https://colab.research.google.com/github/J05U307/prediccion-demanda-favorita/blob/main/notebooks/proyecto_favorita_random_forest.ipynb>

- Resultados de la evaluación del modelo y del sistema (métricas en entrenamiento y prueba, validación cruzada, modelos de referencia, error por segmento y residuos): Figuras 7 a 11 (sección VI).
- Ejemplo de comparación real vs. predicho (primeras 10 filas del conjunto de prueba):

*Tabla 9. Ventas reales y predichas en los primeros 10 registros de prueba*

| **#** | **unit_sales real** | **unit_sales predicho** |
|:-------|:--------------------|:------------------------|
| 0      | 3.0                | 3.60                    |
| 1      | 10.0               | 4.03                    |
| 2      | 4.0                | 5.09                    |
| 3      | 0.0                | 2.16                    |
| 4      | 6.0                | 4.36                    |
| 5      | 3.0                | 4.27                    |
| 6      | 5.0                | 3.75                    |
| 7      | 15.0               | 3.69                    |
| 8      | 6.0                | 4.92                    |
| 9      | 4.0                | 4.95                    |

![Figura 6. Importancia de variables y real vs. predicho](img/fig06-importancia-real-vs-predicho.png)

*Figura 6. Importancia de las 12 variables más relevantes del modelo final (izquierda) y dispersión de los valores reales frente a los predichos en el conjunto de prueba (derecha). Gráfico generado con src/reporte.py a partir del modelo final.*

**Limitaciones y trabajo pendiente**

- Los resultados provienen de una **submuestra** (3 tiendas, 80 productos); no representan necesariamente el dataset completo.

- Los hiperparámetros se eligieron por validación cruzada temporal sobre una rejilla pequeña de 12 configuraciones (sección 4.2.1); no se exploraron otros parámetros (por ejemplo, max_features o el número de árboles) ni otros algoritmos. Como la misma validación cruzada sirvió para elegir los hiperparámetros y para medir la estabilidad, sus resultados son algo optimistas.
- El código está en la carpeta src/ y el cuaderno de Colab que lo ejecuta se comparte mediante el enlace público indicado en la sección 4.2, de modo que los resultados pueden reproducirse.

# VI. Evaluación

Este capítulo evalúa el modelo Random Forest Regressor y el sistema de predicción en su conjunto. En la sección 6.1 se analizan las métricas de desempeño y el control de sobreajuste; en la sección 6.2 se evalúa el desempeño del sistema frente a modelos de referencia, por segmentos de datos, mediante el análisis de residuos y frente a los requisitos del proyecto. Todos los resultados provienen de la evaluación implementada en src/reporte.py, que el cuaderno de Google Colab ejecuta con el modelo final, y, salvo que se indique lo contrario, se calcularon sobre el conjunto de prueba.

## 6.1 Métricas y Evaluación del Modelo

Las métricas utilizadas (MAE, RMSE, RMSLE y R²) se definieron en la sección 5.1. A continuación se comparan sus valores en el conjunto de entrenamiento y en el de prueba para detectar un posible sobreajuste.

*Tabla 10. Métricas en los conjuntos de entrenamiento y prueba*

| **Conjunto**  | **MAE** | **RMSE** | **RMSLE** | **R²** |
|:--------------|:-------:|:--------:|:---------:|:------:|
| Entrenamiento | 13.3951 | 42.1869  |  0.5449   | 0.8078 |
| Prueba        | 11.8764 | 28.4496  |  0.5657   | 0.8720 |

![Figura 7. Métricas en entrenamiento y prueba](img/fig07-entrenamiento-vs-prueba.png)

*Figura 7. Métricas del modelo final en los conjuntos de entrenamiento y de prueba: barras de MAE, RMSE, RMSLE y R² para cada conjunto.*

**Interpretación**

- El modelo explica el 80.8 % de la varianza en entrenamiento y el 87.2 % en prueba. El R² de entrenamiento (0.8078) es menor que el de prueba (0.8720): **ya no existe la brecha de sobreajuste** que mostraba el modelo original sin restricciones (R² de 0.9184 en entrenamiento frente a 0.8665 en prueba).
- El MAE (13.40 frente a 11.88) y el RMSE (42.19 frente a 28.45) son mayores en entrenamiento que en prueba, y el RMSLE es similar (0.5449 frente a 0.5657). Esto se explica en parte porque el periodo de entrenamiento (enero de 2016 a mayo de 2017) incluye picos de venta, como diciembre y las fiestas de fin de año, que elevan su error absoluto, mientras que el periodo de prueba (junio a agosto de 2017) es más regular. La validación cruzada de la sección siguiente apunta en el mismo sentido: el fold que incluye diciembre es el de mayor error.
- La limitación de la profundidad (max_depth = 14) y el mínimo de 10 muestras por hoja evitan que los árboles memoricen las series de entrenamiento, y el RMSLE de prueba se mantiene en 0.5657, por encima de la referencia de 0.40 (sección 6.2.4). Los hiperparámetros se eligieron por validación cruzada temporal (sección 4.2.1).

**Validación cruzada temporal**

La validación cruzada temporal (sección 3.3.2) permite juzgar si el resultado de la prueba es representativo de otros periodos. La Figura 8 muestra el R² y el RMSLE de cada fold frente al valor obtenido en el conjunto de prueba (línea de referencia).

![Figura 8. Validación cruzada temporal](img/fig08-validacion-cruzada.png)

*Figura 8. Validación cruzada temporal de 5 folds del modelo final: R² y RMSLE por fold, con una línea que indica el valor obtenido en el conjunto de prueba (R² = 0.8720; RMSLE = 0.5657).*

- El R² promedio es de 0.8012 ± 0.0882 (rango de 0.6908 a 0.9062) y el RMSLE promedio de 0.6434 ± 0.1115 (rango de 0.5529 a 0.8379).
- El desempeño en validación es inferior al de la prueba (R² de 0.8012 frente a 0.8720; RMSLE de 0.6434 frente a 0.5657). Solo 2 de los 5 folds superan R² = 0.85 (folds 1 y 4, con 0.9062 y 0.8614); los folds 2, 3 y 5 quedan por debajo (0.8110, 0.7365 y 0.6908).
- La variabilidad no sigue el tamaño del entrenamiento (el fold 1, con menos historia, obtiene el mayor R²), lo que sugiere que depende más del periodo evaluado, por su estacionalidad y sus picos de venta, que de la cantidad de datos. El fold 3 (diciembre de 2016 a enero de 2017) presenta el mayor RMSLE (0.8379).
- Por tanto, el R² de 0.8720 del conjunto de prueba debe interpretarse como un resultado favorable dentro de un rango de variación, y no como un desempeño garantizado para cualquier periodo.

## 6.2 Evaluación de desempeño del Sistema de AP del Proyecto

Esta sección evalúa si el sistema aporta valor frente a alternativas simples, en qué casos se equivoca más, si sus errores presentan algún sesgo sistemático y si cumple los requisitos planteados en la sección II.

### 6.2.1 Comparación con modelos de referencia

El Random Forest se comparó, sobre el mismo conjunto de prueba, con tres predictores que no aprenden nada: repetir las ventas de hace 7 días (ingenuo estacional), repetir las de ayer (ingenuo) y usar el promedio móvil de los últimos 7 días.

*Tabla 11. Comparación con modelos de referencia sin aprendizaje*

| **Modelo** | **MAE** | **RMSE** | **RMSLE** | **R²** |
|:---|:--:|:--:|:--:|:--:|
| Ingenuo estacional (ventas de hace 7 días) | 15.6493 | 36.7544 | 0.7754 | 0.7863 |
| Ingenuo (ventas de ayer) | 20.2566 | 46.1993 | 0.7860 | 0.6624 |
| Promedio móvil de 7 días | 15.9372 | 35.6982 | 0.6512 | 0.7984 |
| **Random Forest (modelo)** | **11.8764** | **28.4496** | **0.5657** | **0.8720** |

![Figura 9. Comparación con modelos de referencia](img/fig09-linea-base.png)

*Figura 9. Comparación del Random Forest con los tres modelos de referencia: barras de MAE, RMSE y RMSLE de cada modelo en el conjunto de prueba.*

- Frente a la mejor referencia de cada métrica, el Random Forest reduce el MAE en 24.1 % (11.88 frente a 15.65, ingenuo estacional), el RMSE en 20.3 % (28.45 frente a 35.70, promedio móvil) y el RMSLE en 13.1 % (0.5657 frente a 0.6512, promedio móvil). Su R² (0.8720) también supera al de la mejor referencia (0.7984).
- Un simple promedio móvil de 7 días, sin entrenamiento alguno, ya alcanza R² = 0.7984. Esto confirma que gran parte de la capacidad predictiva proviene del nivel reciente de ventas (coherente con la importancia de ma_7) y que el aporte del modelo es la mejora adicional, de entre 13.1 % y 24.1 % en el error.

### 6.2.2 Error por segmento

Se calcularon el MAE y el RMSLE por tienda, familia de producto, día de la semana, promoción y feriado (Figura 10). Las tablas siguientes resumen los resultados por tienda, por familia y por condición (promoción y feriado).

*Tabla 12. Error del modelo por tienda*

| **Tienda** | **Registros** | **Venta media** | **MAE** | **RMSLE** |
|:--|:--:|:--:|:--:|:--:|
| 1 | 6 080 | 19.20 | 6.32 | 0.5752 |
| 24 | 6 080 | 32.72 | 9.84 | 0.6252 |
| 44 | 6 080 | 82.33 | 19.47 | 0.4882 |

*Tabla 13. Error del modelo por familia de productos*

| **Familia** | **Registros** | **Venta media** | **MAE** | **RMSLE** |
|:--|:--:|:--:|:--:|:--:|
| PRODUCE | 2 736 | 122.35 | 22.77 | 0.4338 |
| FROZEN FOODS | 228 | 54.93 | 17.73 | 0.4415 |
| BEVERAGES | 5 928 | 39.53 | 13.22 | 0.6491 |
| POULTRY | 1 368 | 28.67 | 12.96 | 0.7824 |
| DAIRY | 228 | 61.61 | 10.26 | 0.3516 |
| BREAD/BAKERY | 456 | 36.14 | 9.13 | 0.6072 |
| MEATS | 912 | 23.97 | 7.48 | 0.3294 |
| GROCERY I | 5 928 | 23.52 | 6.71 | 0.5220 |
| PERSONAL CARE | 228 | 15.75 | 4.75 | 0.3789 |
| EGGS | 228 | 0.00 | 0.00 | 0.0002 |

*Tabla 14. Error del modelo según promoción y feriado*

| **Condición** | **Registros** | **Venta media** | **MAE** | **RMSLE** |
|:--|:--:|:--:|:--:|:--:|
| Sin promoción | 16 600 | 41.54 | 11.18 | 0.5730 |
| Con promoción | 1 640 | 77.19 | 18.89 | 0.4862 |
| Día normal | 17 840 | 45.02 | 11.92 | 0.5627 |
| Feriado | 400 | 32.83 | 9.84 | 0.6872 |

![Figura 10. Error por segmento](img/fig10-error-segmentos.png)

*Figura 10. Error absoluto medio (MAE) por familia de producto, por tienda y por día de la semana en el conjunto de prueba.*

- **Por tienda:** el error absoluto crece con el volumen de ventas (MAE de 6.32 en la tienda 1, con venta media de 19.20, a 19.47 en la tienda 44, con 82.33). En error relativo ocurre lo contrario: la tienda 44 es la mejor (RMSLE de 0.4882) y la 24 la peor (0.6252).
- **Por familia:** PRODUCE concentra el mayor MAE (22.77; venta media de 122.35) pero tiene un RMSLE bajo (0.4338). POULTRY (0.7824) y BEVERAGES (0.6491) presentan el mayor error relativo, mientras que MEATS (0.3294) y DAIRY (0.3516) presentan el menor. EGGS no registra ventas en el periodo de prueba (venta media de 0.00), por lo que su error prácticamente nulo no es informativo.
- **Por día de la semana:** el error es estable. El MAE es mayor el sábado (13.80) y el domingo (12.97), días de mayor venta media (53.10 y 53.06), y menor el jueves (10.11); el RMSLE se mantiene entre 0.5501 y 0.5971.
- **Por promoción:** con promoción el MAE es mayor (18.89 frente a 11.18), pero el RMSLE es menor (0.4862 frente a 0.5730); es decir, el modelo se equivoca más en unidades, aunque menos en proporción, porque las ventas con promoción son mayores (77.19 frente a 41.54).
- **Por feriado:** el error relativo es mayor en feriados (RMSLE de 0.6872 frente a 0.5627 en días normales), con solo 400 registros, lo que es coherente con la baja frecuencia de estos eventos en los datos de entrenamiento. En unidades el MAE es menor en feriados (9.84 frente a 11.92), porque la venta media también lo es (32.83 frente a 45.02).

### 6.2.3 Análisis de residuos

La Figura 11 presenta el histograma de los residuos en escala logarítmica (la misma en la que se entrenó el modelo y se calcula el RMSLE), el residuo frente a la predicción y los valores reales frente a los predichos.

![Figura 11. Análisis de residuos](img/fig11-residuos.png)

*Figura 11. Análisis de residuos del modelo final en escala logarítmica: histograma de residuos (izquierda), residuo frente a la predicción (centro) y valores reales frente a predichos (derecha).*

- **Sesgo:** el sesgo medio es de +3.674 unidades (el modelo subestima en promedio), pero el residuo medio en escala logarítmica es de −0.0127, prácticamente nulo. Esto sugiere que no existe un sesgo sistemático en términos relativos y que la subestimación en unidades se concentra en unos pocos productos de alta venta.
- **Magnitud del error:** la mediana del error absoluto es de 5.24 unidades y el percentil 90 de 27.44. El 48.8 % de los registros tiene un error de 5 unidades o menos y el 68.5 % de 10 unidades o menos.
- **Distribución:** el histograma está centrado en cero, con colas largas hacia ambos lados. En el gráfico de residuo frente a predicción, la dispersión disminuye al aumentar la predicción; es decir, el error relativo es menor en productos de mayor venta.
- **Días de venta nula o baja:** las líneas diagonales en la parte inferior izquierda del gráfico de residuos, y las columnas verticales en log1p(real) = 0 del gráfico real frente a predicho, corresponden a días con venta real igual a cero (o muy baja) en los que el modelo predice un valor positivo. Esta sobreestimación contribuye de forma importante al RMSLE de 0.5657.

### 6.2.4 Cumplimiento de requisitos

La siguiente tabla contrasta los resultados con los requisitos no funcionales de la sección 2.2.2 y con dos criterios operativos adicionales definidos para este informe (superar a la línea base y mantener un R² de validación cruzada cercano al de prueba, con una diferencia menor a 0.05).

*Tabla 15. Cumplimiento de requisitos*

| **Requisito** | **Criterio** | **Valor obtenido** | **Estado** |
|:---|:---|:---|:---|
| RNF-01 | R² ≥ 0.85 en el conjunto de prueba | 0.8720 | **Cumplido** |
| RNF-02 | RMSLE < 0.40 (referencia planteada) | 0.5657 | **No cumplido** |
| RNF-04 | Sin fuga de información (rezagos con shift y separación cronológica) | Por diseño | **Cumplido** |
| Validez | El modelo mejora a la mejor línea base (RMSLE y MAE) | RMSLE 0.5657 vs 0.6512; MAE 11.88 vs 15.65 | **Cumplido** |
| Estabilidad | R² de validación cruzada cercano al de prueba (diferencia < 0.05) | CV 0.8012 ± 0.0882 vs prueba 0.8720 (diferencia de 0.0708) | **No cumplido** |

El requisito RNF-03 (eficiencia y escalabilidad) no se midió de forma cuantitativa: se abordó reduciendo el volumen de datos mediante una submuestra documentada (sección 3.1); como referencia, la construcción del modelo en WEKA tomó 83.26 segundos.

### 6.2.5 Valoración global del sistema

**Fortalezas**

- Supera a todos los modelos de referencia sin aprendizaje en las cuatro métricas (mejora de 13.1 % a 24.1 % en el error).
- Cumple el requisito R² ≥ 0.85 en el conjunto de prueba (0.8720) y no presenta sesgo relativo apreciable (residuo medio logarítmico de −0.0127).
- La mitad de las predicciones (48.8 %) tiene un error de 5 unidades o menos, y el 68.5 % de 10 unidades o menos.
- Tras la selección de hiperparámetros por validación cruzada, el modelo ya no muestra sobreajuste (R² de 0.8078 en entrenamiento frente a 0.8720 en prueba) y es unas 33 veces más liviano que el original (unos 28 MB frente a unos 926 MB en memoria; 10.13 MB exportado), lo que permite desplegarlo.

**Debilidades y limitaciones**

- No alcanza la referencia de RMSLE < 0.40 (obtuvo 0.5657).
- Su desempeño varía según el periodo: el R² de validación cruzada osciló entre 0.6908 y 0.9062, solo 2 de los 5 folds superaron 0.85 y la diferencia entre el R² de validación y el de prueba (0.0708) incumple el requisito de estabilidad.
- Sobreestima los días de venta nula o baja, su error absoluto crece con el volumen de ventas y su error relativo es mayor en feriados.
- El dataset publicado por Corporación Favorita identifica los productos únicamente con un código numérico (item_nbr), una familia y una clase; no incluye nombres comerciales, por lo que el sistema no puede mostrarlos y los resultados se presentan por código de producto.
- La promoción (importancia de 0.0022) y el feriado (0.0011) tienen un peso muy bajo en el modelo frente a las variables de ventas recientes (ma_7 concentra 0.8337 de la importancia); por ello, en muchos productos, cambiar estas condiciones casi no altera la predicción.

En conclusión, el sistema resulta útil como estimador del nivel de demanda, porque mejora de forma consistente a las alternativas simples, pero no cumple la meta de error relativo, no garantiza R² ≥ 0.85 en cualquier periodo y responde poco a cambios de promoción o feriado. Los resultados corresponden a una submuestra (3 tiendas y 80 productos) y no deben extrapolarse al dataset completo.

# VII. Despliegue (Deploy) del Sistema del Proyecto de Aprendizaje Estadístico

Este capítulo documenta el despliegue del sistema como una aplicación web de acceso gratuito. El proyecto se publicó en un repositorio público de GitHub y la aplicación se desplegó en Streamlit Community Cloud, donde está disponible en línea:

- **Repositorio:** https://github.com/J05U307/prediccion-demanda-favorita
- **Aplicación web:** https://prediccion-demanda-favorita.streamlit.app/

## 7.1 Publicación del Proyecto y del Sistema en GITHUB

El proyecto se publicó en el repositorio público **prediccion-demanda-favorita** (https://github.com/J05U307/prediccion-demanda-favorita). El repositorio cumple tres funciones: documentar el proyecto, permitir reproducir sus resultados y servir de origen para el despliegue, ya que la plataforma de hosting se conecta a él y publica la aplicación a partir de su contenido.

Para que el repositorio sea liviano y reproducible, solo contiene código, configuración, la muestra de datos comprimida y el modelo exportado. Los archivos originales de Kaggle, el entorno virtual, los archivos ARFF de WEKA y el documento Word quedan fuera mediante el archivo .gitignore.

Estructura del repositorio:

*Tabla 16. Estructura del repositorio en GitHub*

| **Ruta** | **Contenido** |
|:---|:---|
| README.md | Portada del proyecto: descripción, resultados, estructura, enlace a la aplicación e instrucciones de ejecución. |
| data/ | muestra_favorita.csv.gz: submuestra de 3 tiendas y 80 productos (2.1 MB comprimida). |
| src/ | Lógica del sistema: features.py, train.py, tuning.py, evaluate.py, predict.py y reporte.py. |
| models/ | rf_favorita.joblib (modelo y codificador, 10.13 MB), metadata.json, tuning.csv y evaluacion.json. |
| app/ | streamlit_app.py (aplicación web). |
| tests/ | Pruebas automáticas T1 a T6 con pytest. |
| .github/workflows/ | pruebas.yml: ejecución automática de las pruebas con GitHub Actions. |
| notebooks/ | proyecto_favorita_random_forest.ipynb: cuaderno de Google Colab que ejecuta el flujo completo. |
| docs/ | Informe del proyecto (informe.md), figuras (img/) y el script que genera la versión Word. |
| weka/ | Script de lanzamiento de WEKA y su salida (weka_resultados.txt). |
| scripts/ | Generación de la muestra desde los datos de Kaggle, del cuaderno y de los diagramas. |
| requirements.txt | Dependencias con versiones fijadas (Python 3.12). |

Estas áreas se corresponden con las pestañas de la aplicación web (sección 7.2.5).

### 7.1.1 Pestaña de Documentación del Proyecto

Reúne lo necesario para entender el proyecto sin ejecutar código: el archivo README.md y la carpeta docs/. El README.md contiene:

- Título, integrantes y curso.
- Problema que resuelve el sistema.
- Dataset utilizado, su fuente en Kaggle y la submuestra (3 tiendas, 80 productos y 142 320 registros útiles).
- Resultados principales en el conjunto de prueba (R² = 0.8720, MAE = 11.88, RMSE = 28.45 y RMSLE = 0.5657) frente a la mejor referencia sin aprendizaje, la validación cruzada (R² promedio de 0.8012) y las limitaciones.
- Estructura del repositorio y enlaces a la aplicación y al informe.
- Instrucciones para instalar, ejecutar las pruebas, reproducir el modelo y generar el informe en Word.

La carpeta docs/ contiene este informe en formato Markdown (docs/informe.md), que GitHub muestra con sus figuras, y el script docs/generar_word.py, que produce la versión Word a partir del mismo archivo.

### 7.1.2 Pestaña de Código del Sistema

El código del cuaderno se reorganizó en módulos reutilizables, de modo que el entrenamiento, la evaluación, el cuaderno de Colab y la aplicación web ejecuten exactamente la misma lógica y no existan dos versiones distintas del cálculo de las variables:

*Tabla 17. Módulos del sistema*

| **Módulo** | **Función** |
|:---|:---|
| src/features.py | Carga y limpieza de la muestra; variables de rezago (lag_1, lag_7, lag_14), promedios móviles (ma_7, ma_14, ma_28) y calendario, usando solo información anterior a la fecha a predecir; separación cronológica. |
| src/tuning.py | Selección de hiperparámetros con validación cruzada temporal (sección 4.2.1). |
| src/train.py | Codificación de las variables categóricas, entrenamiento del Random Forest (random_state = 42) y exportación del modelo y del codificador en un solo archivo, junto con sus métricas y versiones. |
| src/evaluate.py | Cálculo de MAE, RMSE, RMSLE y R². |
| src/reporte.py | Evaluación completa del capítulo VI y generación de sus figuras. |
| src/predict.py | Predicción usada por la aplicación: comprobación de una fecha del periodo de prueba frente a la venta real y pronóstico del día siguiente con su rango probable. |
| app/streamlit_app.py | Interfaz web con tres pestañas (sección 7.2.5). |
| notebooks/ | Cuaderno de Google Colab que ejecuta el flujo completo con los módulos anteriores. |

- **Versiones fijadas.** requirements.txt fija las versiones de numpy, pandas, scikit-learn, joblib, streamlit, matplotlib y pytest. El modelo exportado con joblib solo se carga de forma fiable con la misma versión de scikit-learn con la que se entrenó (1.9.1, con Python 3.12), por lo que el entorno de desarrollo y el de despliegue usan las mismas versiones.
- **Datos.** El repositorio incluye la submuestra comprimida, citando su fuente (Corporación Favorita, Kaggle) y su uso académico, para que cualquier persona pueda reproducir los resultados sin descargar el dataset completo.
- **Tamaño de los archivos.** GitHub advierte cuando un archivo supera los 50 MiB y bloquea los de más de 100 MiB (GitHub, s.f.). Los archivos más pesados del repositorio son el modelo (10.13 MB) y la muestra (2.1 MB).

### 7.1.3 Pestaña de Ejecución y Pruebas del Sistema

Ejecución local:

1. Clonar el repositorio e instalar las dependencias con pip install -r requirements.txt (Python 3.12).
2. Ejecutar las pruebas con pytest.
3. Iniciar la aplicación con streamlit run app/streamlit_app.py y abrirla en el navegador.
4. (Opcional) Reproducir el modelo y la evaluación con python -m src.tuning, python -m src.train y python -m src.reporte.

Pruebas automáticas (pytest):

*Tabla 18. Pruebas automáticas del sistema*

| **ID** | **Prueba** | **Resultado esperado** |
|:---|:---|:---|
| T1 | Rezagos sin fuga de información | El lag_1 de una fecha es la venta del día anterior y el ma_7 no incluye el día actual (requisito RNF-04). Se verifica además que las series diarias son continuas. |
| T2 | Separación cronológica | La fecha máxima de entrenamiento es menor que la fecha mínima de prueba, con 124 080 y 18 240 registros. |
| T3 | Métricas | El RMSLE, el MAE y el R² coinciden con valores calculados a mano en un caso simple. |
| T4 | Predicción válida | La predicción es un número no negativo y se devuelve un único valor por consulta, en ambos modos. |
| T5 | Entradas inválidas | Una tienda, un producto o una fecha inexistentes producen un mensaje claro sin que la aplicación falle. |
| T6 | Regresión del modelo | El modelo exportado reproduce en el conjunto de prueba las métricas registradas (MAE ≈ 11.88, R² ≈ 0.8720), con tolerancia de 0.001. |

Las seis pruebas pasan. GitHub Actions las ejecuta automáticamente con cada cambio subido al repositorio (Figura 15), y la aplicación permite ejecutarlas desde la pestaña Documentación.

## 7.2 Deploy del APP o Web del Sistema de Predicción

### 7.2.1 Tipo de sistema y alcance

El sistema desplegado es de **predicción** (regresión): estima las unidades vendidas (unit_sales) de un producto en una tienda a partir del modelo Random Forest entrenado. Se publica como una **aplicación web con interfaz gráfica**, y no solo como una API, para que cualquier persona pueda consultar el sistema desde un navegador o un celular sin instalar nada. La interfaz está pensada para público general: explica cada resultado en lenguaje común. El alcance es académico y se limita a la submuestra del proyecto (3 tiendas y 80 productos).

Como el modelo depende de las ventas de los días anteriores, la aplicación ofrece dos tipos de consulta:

- **Predecir el día siguiente:** estima la venta del 16 de agosto de 2017, el día posterior al último dato disponible, según si habrá promoción o feriado.
- **Comprobar con un día pasado:** compara la predicción con la venta real en un día del periodo de prueba (1 de junio a 15 de agosto de 2017), que el modelo no vio durante el entrenamiento; así la comparación no resulta optimista.

### 7.2.2 Flujo de despliegue

Google Colab y el equipo local son entornos de desarrollo y no el servidor del sistema: allí se entrena y evalúa el modelo, pero no pueden atender usuarios de forma permanente. El sistema en producción es una aplicación aparte que carga el modelo ya entrenado. El flujo, que muestra la Figura 12, es el siguiente:

1. **Datos.** La submuestra comprimida (data/muestra_favorita.csv.gz) es la fuente de todos los cálculos.
2. **Entrenamiento.** Los módulos de src/ seleccionan los hiperparámetros, entrenan el modelo final, lo exportan a models/rf_favorita.joblib (modelo y codificador) y generan la evaluación. Se pueden ejecutar en el equipo local o desde el cuaderno de Google Colab.
3. **Publicación (GitHub).** El código, los datos, el modelo y la aplicación se suben al repositorio con git push; GitHub Actions ejecuta las pruebas.
4. **Despliegue (Streamlit Community Cloud).** La plataforma está conectada al repositorio: instala las dependencias de requirements.txt y ejecuta app/streamlit_app.py. Cada nueva subida a la rama main actualiza la aplicación.
5. **Uso.** El usuario entra a https://prediccion-demanda-favorita.streamlit.app/; la aplicación carga el modelo una sola vez y responde las consultas.

![Figura 12. Flujo de despliegue](img/fig12-flujo-despliegue.png)

*Figura 12. Flujo de despliegue: los datos y el código de src/ producen el modelo, que se publica en GitHub junto con la aplicación; Streamlit Community Cloud la despliega y el usuario la consulta por HTTPS.*

Para actualizar el modelo se vuelve a ejecutar el entrenamiento, se reemplazan los archivos de models/ y se suben al repositorio; la aplicación se redespliega sola.

### 7.2.3 Alternativas de hosting evaluadas

El despliegue debía realizarse en un hosting gratuito. Con base en su documentación oficial (consultada en noviembre de 2026) se compararon las siguientes opciones:

*Tabla 19. Alternativas de hosting evaluadas*

| **Opción** | **Dónde se ejecuta el Python** | **Evaluación** |
|:---|:---|:---|
| A. Streamlit Community Cloud | Servidor de Streamlit | **Elegida.** Es gratuita, publica directamente desde un repositorio público de GitHub y permite construir toda la interfaz solo con Python (Streamlit, s.f.-a). |
| B. Vercel (página HTML + API con FastAPI o Flask) | Función Python de Vercel | Posible, pero el entorno Python está en versión beta y el paquete (librerías y modelo) tiene un límite de 250 MB sin comprimir según su documentación; un anuncio posterior lo eleva a 500 MB, sin que se haya confirmado su aplicación al plan gratuito (Vercel, s.f.-a; s.f.-b). Exigiría programar la interfaz en HTML y JavaScript. |
| C. Vercel o Netlify con Streamlit | — | No es viable: según el foro de Streamlit, Vercel no soporta aplicaciones Streamlit (Foro de Streamlit, s.f.), y las funciones de Netlify admiten JavaScript, TypeScript y Go, sin Python (Netlify, s.f.). |
| D. Hugging Face Spaces | Servidor de Hugging Face | Descartada: en su documentación actual, los Spaces con Gradio o Docker requieren un plan de pago y Streamlit no figura entre los SDK disponibles (Hugging Face, s.f.). |

Se eligió la **opción A** porque cumple el requisito de hosting gratuito con el menor esfuerzo y permite construir la interfaz completa en Python.

### 7.2.4 Arquitectura de la aplicación

La Figura 13 muestra la arquitectura. El navegador del usuario se comunica con la aplicación mediante HTTPS. Al iniciarse, la aplicación lee del repositorio el modelo, el codificador y la muestra de datos, y los mantiene en memoria con st.cache_resource, de modo que no se recargan en cada consulta (Streamlit, s.f.-b). Cada predicción sigue el flujo formulario, cálculo de variables (src/predict.py con src/features.py), Random Forest, transformación inversa y presentación del resultado con su rango probable y un gráfico. El rango probable va del percentil 10 al 90 de las predicciones de los 100 árboles del bosque: indica cuánto discrepan entre sí y no es un intervalo de confianza formal.

![Figura 13. Arquitectura de la aplicación web](img/fig13-arquitectura-app.png)

*Figura 13. Arquitectura de la aplicación web: pestañas de la interfaz, flujo de una consulta en la pestaña Predecir y archivos del repositorio que se cargan al iniciar.*

### 7.2.5 Interfaz: pestañas de la web

La aplicación organiza su contenido en tres pestañas. La primera es la de predicción, porque es lo que el usuario busca al abrir la aplicación:

*Tabla 20. Pestañas de la aplicación web*

| **Pestaña** | **Contenido en la web** | **Equivalente en GitHub** |
|:---|:---|:---|
| Predecir (Ejecución del Sistema) | Selección de tienda, tipo de producto (familias en español con su nombre original) y producto; dos modos de consulta; promoción y feriado. Muestra la cantidad estimada (en kilogramos para los productos a granel), su rango probable, una frase que la interpreta frente al promedio de la última semana, el efecto de la promoción y del feriado, un indicador de acierto (muy cercano, aproximado o lejano) al comprobar con la venta real y un gráfico de los últimos 30 días con una guía de lectura. | app/ y src/predict.py |
| Documentación (Documentación del Proyecto y Pruebas) | Explicación en lenguaje sencillo del problema, los datos, el funcionamiento, el desempeño y los límites; detalles técnicos plegables (métricas, validación cruzada y figuras) y la sección «¿Cómo sabemos que el sistema funciona?» con las pruebas T1 a T6 y un botón para ejecutarlas. | README.md, docs/, tests/ y pestaña Actions |
| Código (Código del Sistema) | Enlace al repositorio y tarjetas que llevan a cada parte: datos, lógica del sistema, modelo, aplicación, pruebas e informe; instrucciones para ejecutarlo localmente. | src/, models/, notebooks/ y app/ |

La interfaz usa iconos en lugar de emojis y se adapta al ancho de un celular.

### 7.2.6 Pasos del despliegue

1. Entrenar y exportar el modelo final con python -m src.train, registrando en models/metadata.json las versiones de Python, scikit-learn, pandas y numpy.
2. Fijar esas versiones en requirements.txt.
3. Verificar que ningún archivo supere los límites de GitHub (sección 7.2.7) y subir el contenido al repositorio público con git push.
4. En Streamlit Community Cloud (https://share.streamlit.io), iniciar sesión con la cuenta de GitHub propietaria del repositorio (Streamlit, s.f.-a) y crear la aplicación indicando el repositorio J05U307/prediccion-demanda-favorita, la rama main, el archivo principal app/streamlit_app.py y, en la configuración avanzada, Python 3.12.
5. Esperar la instalación de las dependencias y obtener la URL pública: https://prediccion-demanda-favorita.streamlit.app/.
6. Registrar la URL en el README.md y en este informe, y capturar las evidencias (sección 7.2.8).
7. Mantenimiento: cada git push a la rama main actualiza la aplicación de forma automática.

### 7.2.7 Riesgos y limitaciones

- **Tamaño del modelo.** GitHub bloquea archivos de más de 100 MiB (GitHub, s.f.). El modelo final (100 árboles, max_depth = 14, min_samples_leaf = 10) se exportó con joblib (compresión nivel 3) en un archivo de 10.13 MB y ocupa unos 28 MB en memoria, por debajo de esos límites; el modelo original sin restricciones ocupaba unos 926 MB y no habría podido desplegarse (sección 4.2.1).
- **Recursos limitados.** La plataforma gratuita impone límites de recursos y una aplicación que los supera es detenida (Streamlit, s.f.-b); por eso el modelo y los datos se cargan una sola vez. En pruebas locales, la aplicación usó unos 370 MB de memoria.
- **Inactividad.** Streamlit Community Cloud pone en reposo las aplicaciones sin visitas durante un tiempo; al abrirlas de nuevo tardan unos segundos en reactivarse.
- **Compatibilidad de versiones.** El modelo exportado debe cargarse con la misma versión de scikit-learn con la que se entrenó; por ello las versiones se fijan en requirements.txt y la aplicación se despliega con Python 3.12.
- **Modelo estático.** La aplicación no se reentrena sola; la actualización del modelo es manual (sección 7.2.2).
- **Horizonte de predicción.** Solo se predice el día siguiente al último dato disponible, porque el modelo necesita las ventas de los días anteriores.
- **Alcance y uso.** El modelo se entrenó con una submuestra (3 tiendas y 80 productos), obtuvo un RMSLE de 0.5657 y tiene fines académicos; sus predicciones no deben usarse para decisiones reales de inventario.
- **Datos.** La submuestra se publica con fines académicos, citando su fuente; el dataset no incluye nombres comerciales de los productos, por lo que la aplicación los identifica por su código y su posición en ventas dentro de su familia.

### 7.2.8 Verificación del despliegue y evidencias

Una vez publicada la aplicación se realizaron las siguientes verificaciones:

*Tabla 21. Verificación del despliegue*

| **ID** | **Verificación** | **Resultado** |
|:---|:---|:---|
| V1 | La URL pública abre la aplicación | **Cumplida.** https://prediccion-demanda-favorita.streamlit.app/ muestra la aplicación con sus tres pestañas, sin mensajes de error (Figura 16). |
| V2 | Predicción de ejemplo | **Cumplida.** Para la tienda 44, el producto 1503844 y el 15/08/2017, la aplicación publicada predice 591.3 kg frente a 615.7 kg reales, el mismo valor que el cuaderno de Colab y la ejecución local. |
| V3 | Entradas inválidas (prueba T5) | **Cumplida.** La interfaz solo ofrece tiendas, productos y fechas válidos, y el módulo de predicción responde con un mensaje claro ante valores fuera de rango (prueba T5). |
| V4 | Pruebas automáticas (T1 a T6) | **Cumplida.** GitHub Actions muestra todas las ejecuciones en verde (Figura 15). |
| V5 | Actualización | **Configurada.** La aplicación está vinculada a la rama main del repositorio, por lo que Streamlit Community Cloud la vuelve a desplegar con cada git push. |

![Figura 14. Repositorio del proyecto en GitHub](img/fig14-repositorio-github.png)

*Figura 14. Repositorio del proyecto en GitHub (https://github.com/J05U307/prediccion-demanda-favorita): estructura de carpetas y README.*

![Figura 15. Pruebas automáticas en GitHub Actions](img/fig15-github-actions.png)

*Figura 15. Pestaña Actions de GitHub: cada cambio subido al repositorio ejecuta las pruebas T1 a T6, y todas las ejecuciones terminan en verde.*

![Figura 16. Aplicación web desplegada](img/fig16-app-desplegada.png)

*Figura 16. Aplicación web desplegada (https://prediccion-demanda-favorita.streamlit.app/): pestaña Predecir con el pronóstico del 16/08/2017 para el producto más vendido de frutas y verduras en la tienda 44, su rango probable, la frase de interpretación y el gráfico de los últimos 30 días.*

**Estado actual:** el repositorio y la aplicación web están publicados y en funcionamiento.

# VIII. Conclusiones y Recomendaciones

## Conclusiones

1. Se implementó con éxito un modelo de aprendizaje supervisado de regresión (Random Forest Regressor) capaz de predecir la demanda (unit_sales) de productos de un supermercado a partir de variables de calendario, de producto, de tienda, de promoción, de feriados y de historial de ventas.

2. El modelo fue planteado y explorado en **WEKA** y desarrollado en **Python** (módulos de src/ ejecutados desde Google Colab), obteniendo resultados consistentes entre ambas herramientas (R² ≈ 0.87), lo que valida la coherencia del enfoque.

3. El requerimiento RNF-01 (**R² ≥ 0.85**) se cumplió en el conjunto de prueba de la submuestra (0.8720), aunque solo 2 de los 5 folds de la validación cruzada lo superaron; el objetivo de referencia **RMSLE < 0.40** no se alcanzó (0.5657), lo que evidencia que aún queda margen de mejora en el error relativo.

4. La ingeniería de características temporales (especialmente los promedios móviles como ma_7, con importancia de 0.8337) resultó determinante: el modelo se apoya principalmente en el nivel reciente de ventas del producto en la tienda.
5. La separación cronológica de entrenamiento y prueba evitó la fuga de información, asegurando una evaluación realista de la capacidad de generalización.

6. La validación cruzada temporal de 5 folds mostró un R² promedio de 0.8012 ± 0.0882 (entre 0.6908 y 0.9062), inferior al de la prueba (0.8720); la diferencia de 0.0708 incumple el requisito de estabilidad y el cumplimiento de R² ≥ 0.85 depende del periodo evaluado, por lo que no debe considerarse garantizado.

7. El modelo supera a las referencias sin aprendizaje: reduce el MAE en 24.1 %, el RMSE en 20.3 % y el RMSLE en 13.1 % frente a la mejor referencia de cada métrica, aunque el promedio móvil de 7 días por sí solo ya alcanza R² = 0.7984.

8. La selección de hiperparámetros por validación cruzada temporal (max_depth = 14, min_samples_leaf = 10) eliminó el sobreajuste y el problema de tamaño del modelo original (unos 926 MB en memoria, la peor de las 12 configuraciones evaluadas): el modelo final ocupa unos 28 MB (10.13 MB exportado) con R² de 0.8078 en entrenamiento y 0.8720 en prueba. El error de entrenamiento es mayor porque incluye picos como diciembre. El error absoluto crece con el volumen de ventas (MAE de 6.32 en la tienda 1 a 19.47 en la tienda 44) y el error relativo es mayor en feriados y en días de venta nula o baja, donde el modelo tiende a sobreestimar.
9. El dataset publicado por Corporación Favorita identifica los productos solo con un código numérico, una familia y una clase; no incluye nombres comerciales, por lo que el sistema no puede mostrarlos.
10. La promoción (importancia de 0.0022) y el feriado (0.0011) pesan muy poco en el modelo frente a las variables de ventas recientes (ma_7 domina), por lo que, en muchos productos, cambiar esas condiciones casi no altera la predicción.

11. El sistema se desplegó como una aplicación web en Streamlit Community Cloud, un hosting gratuito, a partir de un repositorio público de GitHub con el código, los datos, el modelo y pruebas automáticas que se ejecutan con cada cambio. La aplicación (https://prediccion-demanda-favorita.streamlit.app/) permite a cualquier persona, desde un navegador o un celular, obtener la predicción del día siguiente o comprobarla frente a la venta real, con explicaciones en lenguaje común.

## Recomendaciones

- Ampliar la submuestra a más tiendas y productos para mejorar la representatividad y reducir el RMSLE.

- Incorporar variables de promoción más ricas (porcentaje de descuento, duración o tipo de promoción) y de contexto, de modo que el modelo responda mejor a promociones y feriados, cuyo peso actual es muy bajo.
- Probar variables adicionales (precios, ventanas de rezago más largas) y comparar con modelos de *gradient boosting* (LightGBM/XGBoost) en un trabajo futuro.
- Desarrollar, como línea complementaria, la segmentación no supervisada (K-Means) de tiendas y familias de productos.
- Tratar de forma específica los días de venta nula o baja (por ejemplo, estimando primero la probabilidad de venta y luego la cantidad) y los feriados, que concentran el mayor error relativo.

- Ampliar el horizonte de la aplicación más allá del día siguiente (por ejemplo, con predicción recursiva a varios días) e incorporar datos de ventas más recientes para que el pronóstico sea útil en la práctica.

# IX. Referencias Bibliográficas
- Bozos, K., Evgeniou, T., & Masini, R. (2023). Machine learning for retail demand forecasting: A comprehensive benchmark. *International Journal of Forecasting, 39*(2), 712–728. https://doi.org/10.1016/j.ijforecast.2022.04.005
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Foro de Streamlit. (s.f.). *How can I deploy Streamlit app in Vercel?*. Streamlit Community Forum. Recuperado el 21 de noviembre de 2026, de https://discuss.streamlit.io/t/deploy-streamlit-in-vercel/38070
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow: Concepts, Tools, and Techniques to Build Intelligent Systems* (2nd ed.). O’Reilly Media.
- GitHub. (s.f.). *About large files on GitHub*. GitHub Docs. Recuperado el 21 de noviembre de 2026, de https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- Hugging Face. (s.f.). *Spaces overview*. Hugging Face Hub documentation. Recuperado el 21 de noviembre de 2026, de https://huggingface.co/docs/hub/en/spaces-overview
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
- Kaggle. (s.f.-a). *Corporación Favorita Grocery Sales Forecasting: Data*. Kaggle Competition. Recuperado el 29 de septiembre de 2026, de https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data
- Kaggle. (s.f.-b). *Corporación Favorita Grocery Sales Forecasting: Overview*. Kaggle Competition. Recuperado el 29 de septiembre de 2026, de https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/overview
- Netlify. (s.f.). *Netlify Functions*. Recuperado el 21 de noviembre de 2026, de https://www.netlify.com/functions
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Streamlit. (s.f.-a). *Status and limitations of Community Cloud*. Streamlit Docs. Recuperado el 21 de noviembre de 2026, de https://docs.streamlit.io/deploy/streamlit-community-cloud/status
- Streamlit. (s.f.-b). *Argh. This app has gone over its resource limits*. Streamlit Docs. Recuperado el 21 de noviembre de 2026, de https://docs.streamlit.io/knowledge-base/deploy/resource-limits
- Vercel. (s.f.-a). *Python runtime*. Vercel Docs. Recuperado el 21 de noviembre de 2026, de https://docs.vercel.com/docs/functions/runtimes/python
- Vercel. (s.f.-b). *Python Vercel Functions bundle size limit increased to 500MB*. Vercel Changelog. Recuperado el 21 de noviembre de 2026, de https://vercel.com/changelog/python-vercel-functions-bundle-size-limit-increased-to-500mb
