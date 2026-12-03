# Monitor de Sentimientos ante noticias financieras

>*Resumen (Estrella):*

Es una app interactiva hecha en **Python** que analiza el tono de las noticias financieras de Expansión México **(positivas, negativas o neutrales)** coincide con los movimientos cotidianos en la bolsa. Usa inteligencia artificial para leer titulares, los compara con los precios del mercado y muestra gráficas fáciles de explorar en una pantalla. Su fin es aprender y explorar datos, no dar consejos de inversión.

>*Problema (Estrella):*

En sí, nuestra idea es simple; es ver cuando hay malas noticias baja la bolsa, pero en la práctica se presentan varios tropiezos:

•	**Confundir coincidencia con causa** – Que colinden una noticia y una caída pasen el mismo día no significa que una sea causa de la otra. A veces el mercado cae por tasas de interés, inflación o miedo global, o a veces la caída ocurre primero y salen los titulares negativos.

•	**Horarios distintos** – Las noticias se difunden a cualquier hora (incluso en días festivos o fines de semana) mientras que en contraparte la bolsa tiene horarios fijos. 

•	**Datos incompletos o ruidosos** – Los canales de noticias solo muestran noticias recientes, a veces faltan fechas o hay anuncios, y una inteligencia artificial puede cometer errores con el sarcasmo, palabras ambiguas o cuando solo se lee el titular y no toda la nota.


>*Objetivos (Daniela):*


Este proyecto le interesa recopilar las noticias financieras utilizando inteligencia artificial para saber si el tono es bueno, malo o normal además de compararlo con la bolsa para ver si existe alguna relación. Su intención no es buscar predecir en el mercado.


La intención es lograr juntar las noticias, es decir, el programa jala solo de Expansión y retira los repetidos en vez de copiar a mano los titulares, igualmente la IA escoge si alguna noticia es buena o mala, y qué tan segura es. Sobre todo, hace mucho énfasis en la bolsa en: cómo le fue a la bolsa, revisa si ese día subió o bajó, y cuánto.


También compara poniendo calificación a cada día, de -1(puras malas) a +1 (puras buenas), y ve si va de la mano con la bolsa. Todo sale en una página con gráficas, aclarando hasta dónde se le puede creer. Además, que lo presenta todo en una página interactiva y aclara todo lo que no se puede incluir.


Ejemplo: si en un día hay 6 noticias positivas, 2 negativas y 2 neutrales, el tono es (6 − 2) / 10 = +0.4, o sea, más bien optimista.


>*Instrucciones de instalación (Gisela): *

1-	Descargar el repositorio como archivo zip.

2-	Descomprimir el archivo zip en una carpeta de tu computadora.

3-	Abrir la terminal desde la ruta del archivo descargado.

4-	Abrir entorno virtual con el siguiente comando:

<img width="264" height="44" alt="image" src="https://github.com/user-attachments/assets/6a3b963e-c618-4d9a-815f-ec1a9c0e1dab" />


<img width="570" height="345" alt="image" src="https://github.com/user-attachments/assets/b4599d04-002f-493b-bf92-e366ec765d64" />

5-Una vez que este activado instala las siguientes dependencias:

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

6-	Ejecuta la app con:

python -m streamlit run app.py

7-	Te aparecerá un mensaje como este y te dará una lista de URLS 

<img width="886" height="104" alt="image" src="https://github.com/user-attachments/assets/42680342-cfef-4123-99f8-72c1e1bf7b27" />

8-	Copia alguna de las URLS en tu navegador (de preferencia que no sea Google)

*Recomendable usar la URL local.

9- Listo ahora puedes ver el programa en tu buscador.

<img width="848" height="464" alt="image" src="https://github.com/user-attachments/assets/e9bbf191-4dc9-4181-93d9-d9cd69310914" />

>*Explicación (Gisela)*

Lo que buscamos con este programa es poder tomar un conjunto de datos, en este caso noticias financieras de una fuente de información (respetando políticas de uso)
Lo primero fue definir que fuentes usaríamos, nos decidimos por RSS’s de de Expansión Mexico que nos da noticias de negocios, economía y política. 

Tambien queríamos que usara la librería de yfinance para la recabación de datos, tomando en cuenta que los datos de esta librería provienen de yahoo finance, esta fue otra de las fuente de información a la que recurrimos.

Hugging face para que con ayuda de IA, clasificará el sentimiento del mercado en base a los titulares.

Pandas para que organizara los datos. 

Streamlit para ejecutar la interfaz y nos dirigiera a la pantalla observable para el usuario.

Feedparcer para que organizara los datos de los RSS.

Date time para la organización de fechas 

Una vez que definimos los datos generamos el prompt para que Deepseek generara la aplicación. 


>*EL PROMPT QUE METIMOS A DEEPSEEK FUE EL SIGUIENTE:* 


# ROL Y OBJETIVO

Actúa como un desarrollador senior especializado en Python, Data Science, procesamiento de lenguaje natural (NLP), análisis financiero, Machine Learning y desarrollo de aplicaciones con Streamlit.

Quiero que desarrolles un proyecto completo, funcional y profesional llamado:

**Financial News Sentiment Monitor**

El proyecto debe analizar el sentimiento de las noticias financieras publicadas por Expansión México y compararlo con el comportamiento de un índice bursátil utilizando datos obtenidos mediante yfinance.

No quiero únicamente ejemplos de código ni fragmentos aislados. Quiero que construyas un repositorio completo de GitHub, con todos los archivos necesarios para instalar, ejecutar, comprender y mantener el proyecto.

El código debe ser limpio, modular, comentado y reproducible.

# 1. DESCRIPCIÓN DEL PROYECTO

El objetivo es desarrollar una herramienta de análisis económico-financiero que:

1. Recopile automáticamente titulares financieros mediante RSS de Expansión México.
2. Extraiga información como título, fecha, enlace y fuente.
3. Procese los titulares mediante técnicas de procesamiento de lenguaje natural.
4. Clasifique cada noticia en tres categorías:
   - Positiva.
   - Negativa.
   - Neutral.
5. Obtenga información histórica del mercado bursátil mediante yfinance.
6. Calcule el rendimiento porcentual diario del índice seleccionado.
7. Compare el sentimiento agregado de las noticias con los movimientos del mercado.
8. Genere indicadores y visualizaciones interactivas.
9. Presente los resultados en un dashboard desarrollado con Streamlit.

El enfoque económico debe relacionarse con:

- Economía conductual.
- Expectativas de los agentes económicos.
- Sentimiento del mercado.
- Ruido informativo.
- Reacciones de los inversionistas ante nueva información.

# 2. TECNOLOGÍAS OBLIGATORIAS

Utiliza las siguientes bibliotecas:

**Lenguaje principal:**
- Python 3.11 o superior.

**Recopilación de noticias:**
- feedparser.
- requests, cuando sea necesario.
- BeautifulSoup únicamente si se requiere procesar páginas permitidas por sus condiciones de acceso.

**Procesamiento de datos:**
- pandas.
- numpy.

**Procesamiento de lenguaje natural:**
- transformers.
- torch.
- nltk o herramientas auxiliares si son necesarias.

Para el análisis de sentimiento utiliza preferentemente un modelo especializado en noticias financieras:

ProsusAI/finbert

Si los titulares están en español, evalúa su compatibilidad lingüística antes de utilizarlo. No asumas que FinBERT clasifica correctamente noticias en español.

En caso de que no resulte adecuado, utiliza un modelo multilingüe de sentimiento compatible con español y documenta la elección.

**Datos bursátiles:**
- yfinance.

**Visualizaciones:**
- plotly.
- matplotlib (solo si es necesario).

**Interfaz:**
- streamlit.

**Análisis estadístico:**
- scipy.
- statsmodels.

**Pruebas:**
- pytest.

# 3. FUENTE DE NOTICIAS: EXPANSIÓN MÉXICO

La fuente principal y obligatoria de noticias debe ser Expansión México.

Página principal:
https://expansion.mx/

Debes investigar y verificar el endpoint RSS oficial de Expansión México para sus secciones de economía, mercados o negocios.

No inventes URLs de RSS.

Si no puedes verificar un RSS específico:
1. Busca las fuentes RSS oficiales disponibles.
2. Documenta cuáles funcionan.
3. Implementa una configuración sencilla para cambiar la URL del feed.
4. No sustituyas silenciosamente la fuente por otra publicación.

El programa debe utilizar feedparser para obtener los titulares.

Por cada noticia intenta obtener:

- Título.
- Fecha de publicación.
- URL.
- Fuente.
- Descripción, si está disponible.
- Categoría, si está disponible.

Implementa mecanismos para:
- Evitar noticias duplicadas.
- Identificar noticias sin fecha.
- Manejar errores de conexión.
- Detectar titulares vacíos.
- Filtrar noticias fuera del periodo seleccionado.

Respeta las condiciones de uso y las restricciones de acceso de Expansión México. No implementes mecanismos para evadir bloqueos, paywalls o controles de acceso.

No es necesario copiar el contenido completo de los artículos. El análisis debe trabajar principalmente con los titulares y las descripciones disponibles legalmente.

# 4. OBTENCIÓN DE DATOS FINANCIEROS CON YFINANCE

Utiliza exclusivamente yfinance para obtener las cotizaciones bursátiles.

El usuario debe poder seleccionar entre:

- S&P 500: ticker ^GSPC.
- IPC de México: ticker ^MXX.

Utiliza una configuración que permita cambiar el índice desde Streamlit.

Obtén las siguientes variables:

- Fecha.
- Precio de apertura.
- Precio máximo.
- Precio mínimo.
- Precio de cierre.
- Volumen.
- Rendimiento porcentual diario.

Calcula el rendimiento diario mediante:

Rendimiento diario = ((Cierre actual / Cierre anterior) - 1) × 100

Considera los días sin operaciones bursátiles y las diferencias entre días naturales y días hábiles.

No inventes datos cuando yfinance no devuelva información.

Incluye manejo de errores cuando el ticker no esté disponible.

# 5. MODELO DE ANÁLISIS DE SENTIMIENTO

Implementa una función independiente que reciba un titular y devuelva:

- Clasificación: positivo, negativo o neutral.
- Puntuación positiva.
- Puntuación negativa.
- Puntuación neutral.
- Confianza de la clasificación.

Si el modelo devuelve probabilidades, consérvalas para el análisis posterior.

Construye un indicador agregado diario de sentimiento:

Sentimiento diario = (Noticias positivas - Noticias negativas) / Total de noticias clasificadas.

El indicador debe oscilar entre -1 y +1.

Interpretación:
- Cercano a +1: predominio de noticias positivas.
- Cercano a -1: predominio de noticias negativas.
- Cercano a 0: sentimiento equilibrado.

También calcula:

- Número total de noticias.
- Porcentaje de noticias positivas.
- Porcentaje de noticias negativas.
- Porcentaje de noticias neutrales.
- Sentimiento promedio diario.
- Distribución de noticias por categoría.

Permite excluir noticias con una confianza de clasificación inferior a un umbral configurable.

Documenta que la clasificación automática puede equivocarse, especialmente ante ironía, negaciones, titulares ambiguos y noticias con implicaciones económicas diferentes según el contexto.

# 6. ANÁLISIS ECONÓMICO Y ESTADÍSTICO

Esta sección es fundamental.

Une los datos de noticias y los datos bursátiles utilizando la fecha.

Construye un DataFrame final con:

- Fecha.
- Sentimiento diario.
- Número de noticias.
- Porcentaje de noticias positivas.
- Porcentaje de noticias negativas.
- Porcentaje de noticias neutrales.
- Precio de cierre del índice.
- Rendimiento diario del índice.

Calcula:

1. Correlación de Pearson.
2. Correlación de Spearman.
3. Correlación entre sentimiento y rendimiento bursátil.
4. Correlaciones con rezagos de sentimiento, cuando los datos lo permitan.
5. Regresión lineal sencilla entre sentimiento y rendimiento.

Incluye una explicación económica de los resultados.

IMPORTANTE:

No afirmes que las noticias causan los movimientos bursátiles simplemente porque exista una correlación.

Considera:
- Diferencias horarias entre publicación de noticias y cierre del mercado.
- Noticias publicadas después del cierre.
- Días sin actividad bursátil.
- Número reducido de titulares.
- Posibles variables omitidas.
- Problemas de simultaneidad y causalidad inversa.

Si no hay suficientes observaciones, muestra un mensaje explicativo en lugar de generar resultados estadísticos engañosos.

# 7. DASHBOARD CON STREAMLIT

Desarrolla una interfaz profesional, moderna y sencilla.

Nombre:
Financial News Sentiment Monitor

Diseño:
- Estética financiera.
- Fondo oscuro opcional.
- Gráficas interactivas.
- Navegación intuitiva.
- Indicadores claros.
- Diseño adaptable.

Organiza el dashboard en las siguientes secciones:

**A. Resumen general**

Mostrar:
- Índice bursátil seleccionado.
- Rendimiento diario.
- Sentimiento agregado.
- Número de noticias analizadas.
- Distribución de sentimiento.

**B. Noticias financieras**

Mostrar una tabla con:
- Fecha.
- Titular.
- Sentimiento.
- Confianza.
- Enlace a la noticia.

Permitir filtrar noticias por sentimiento y fecha.

**C. Evolución del sentimiento**

Crear una gráfica de líneas con la evolución diaria del sentimiento.

**D. Comportamiento del mercado**

Mostrar la evolución histórica del índice bursátil y sus rendimientos diarios.

**E. Sentimiento vs. mercado**

Crear una visualización que permita comparar ambas variables.

**F. Análisis estadístico**

Mostrar:
- Pearson.
- Spearman.
- Regresión lineal.
- Número de observaciones.
- Interpretación económica automatizada y prudente.

**G. Metodología**

Incluir una sección que explique:
- De dónde vienen los datos.
- Cómo se clasifican las noticias.
- Cómo se calcula el sentimiento.
- Cómo se calcula el rendimiento bursátil.
- Qué limitaciones tiene el modelo.

# 8. ESTRUCTURA DEL REPOSITORIO GITHUB

Crea la siguiente estructura:

financial-news-sentiment-monitor/

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

├── .env.example

├── LICENSE

├── config/

│   └── settings.py

├── data/

│   ├── raw/

│   ├── processed/

│   └── .gitkeep

├── src/

│   ├── __init__.py

│   ├── news_collector.py

│   ├── data_processor.py

│   ├── sentiment_analyzer.py

│   ├── market_data.py

│   ├── economic_analysis.py

│   └── visualizations.py

├── tests/

│   ├── test_news_collector.py

│   ├── test_sentiment_analyzer.py

│   ├── test_market_data.py

│   └── test_economic_analysis.py

└── notebooks/

    └── exploratory_analysis.ipynb

Cada módulo debe tener una responsabilidad específica.

No concentres todo el proyecto en app.py.

# 9. REQUISITOS DE PROGRAMACIÓN

El código debe cumplir con lo siguiente:

- Utilizar funciones reutilizables.
- Utilizar nombres de variables descriptivos.
- Incluir comentarios explicativos.
- Incluir docstrings.
- Manejar excepciones.
- Evitar código duplicado.
- Separar la lógica del diseño visual.
- Evitar rutas absolutas.
- Utilizar pathlib cuando corresponda.
- Evitar dependencias innecesarias.
- Implementar caché en Streamlit.
- Permitir actualizar los datos manualmente.
- Guardar los resultados históricos para no descargar todo nuevamente.
- Evitar que el programa falle si una fuente RSS no está disponible.

Implementa una estrategia de almacenamiento local mediante CSV o Parquet.

El sistema debe conservar el historial de noticias y cotizaciones.

No descargues repetidamente los mismos datos si ya existen y siguen siendo válidos.

# 10. README.MD PROFESIONAL

El README debe estar escrito en español y contener:

1. Nombre y descripción del proyecto.
2. Objetivo general.
3. Objetivos específicos.
4. Justificación económica.
5. Conceptos económicos relacionados.
6. Tecnologías utilizadas.
7. Arquitectura del proyecto.
8. Estructura de carpetas.
9. Instalación paso a paso.
10. Configuración del entorno virtual.
11. Ejecución del programa.
12. Descripción de las funcionalidades.
13. Metodología de análisis.
14. Limitaciones.
15. Posibles mejoras futuras.

Incluye ejemplos de comandos para Windows PowerShell.

El README debe permitir que alguien que descargue el repositorio pueda ejecutar el proyecto sin tener que preguntarme cómo hacerlo.

# 11. INSTALACIÓN Y EJECUCIÓN

El proyecto debe poder ejecutarse localmente con:

python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements.txt

streamlit run app.py

Incluye instrucciones alternativas para macOS y Linux.

No requieras claves API de pago para la versión inicial.

# 12. PRUEBAS Y VALIDACIÓN

Incluye pruebas con pytest para verificar:

- Extracción de noticias.
- Eliminación de duplicados.
- Procesamiento de fechas.
- Clasificación de sentimiento.
- Descarga y cálculo de rendimientos.
- Construcción del DataFrame final.
- Cálculo de correlaciones.

Las pruebas no deben depender obligatoriamente de una conexión a internet.

Utiliza datos simulados cuando sea necesario para probar las funciones.

# 13. RESTRICCIONES IMPORTANTES

No quiero que:

- Inventes endpoints RSS.
- Inventes datos bursátiles.
- Utilices datos simulados como si fueran reales.
- Presentes correlaciones como relaciones causales.
- Coloques todo el código en un solo archivo.
- Utilices APIs de pago obligatorias.
- Dejes funciones incompletas.
- Utilices pseudocódigo en lugar de implementaciones reales.
- Ocultes errores importantes.
- Incluyas credenciales o tokens en el repositorio.

Si alguna funcionalidad no puede implementarse por una limitación técnica, explícala claramente y proporciona una alternativa funcional.

# 14. FORMA DE TRABAJO Y ENTREGA

Quiero que desarrolles el proyecto de manera ordenada.

Primero:
1. Define la arquitectura.
2. Verifica la disponibilidad del RSS de Expansión México.
3. Justifica el modelo NLP seleccionado.
4. Confirma la compatibilidad de yfinance con los índices solicitados.
5. Presenta la estructura definitiva del repositorio.

Después:
6. Genera todos los archivos completos.
7. Comprueba que los imports sean correctos.
8. Comprueba que las funciones estén conectadas correctamente.
9. Ejecuta las pruebas disponibles.
10. Corrige los errores que encuentres.

Si tienes acceso a herramientas para crear archivos, crea directamente el repositorio con todos sus archivos en lugar de limitarte a mostrar fragmentos de código.

Si trabajas mediante Claude Code, crea los archivos directamente en el directorio del proyecto.

Al terminar, proporciona:
- El repositorio completo.
- Instrucciones para ejecutarlo.
- Comandos para subirlo a GitHub.
- Un resumen de las funcionalidades implementadas.
- Las limitaciones que todavía existan.
- Una lista de mejoras recomendadas para una segunda versión.

**CRITERIO DE CALIDAD FINAL**

El resultado debe parecer un proyecto real de Data Science y análisis económico-financiero desarrollado por un estudiante de Economía con interés en programación, análisis de datos y mercados financieros.

Debe ser suficientemente profesional para presentarlo en un portafolio académico o profesional, pero también debe tener una estructura pedagógica que me permita comprender y explicar cada parte del código.

Prioriza que funcione correctamente antes que agregar funcionalidades innecesarias.

No declares que el proyecto está terminado hasta haber verificado su ejecución y documentado las limitaciones que permanezcan.


>*Referencias (Daniela):*


La información sale de las siguientes referencias:

•	Expansión México, que pone las noticias.

•	Yahoo Finance, que pone los números de la bolsa.

•	Un modelo de IA entrenado con temas financieros en español, que es el que juzga el tono.


Hay ideas muy importantes detrás como: las expectativas, si se lee que viene algo malo, a lo mejor vendes antes de que te pegue. Las emociones pesan ya la gente que invierte también se asusta o se emociona de más. El mercado es muy rápido porque cuando se lee la noticia, puede que el precio ya haya cambiado y a veces la bolsa cae y por eso salen noticias malas, no al revés.

