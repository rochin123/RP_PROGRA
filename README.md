# Monitor de Sentimientos ante noticias financieras

>*Resumen*:

Es una app interactiva hecha en **Python** que analiza el tono de las noticias financieras de Expansión México **(positivas, negativas o neutrales)** coincide con los movimientos cotidianos en la bolsa. Usa inteligencia artificial para leer titulares, los compara con los precios del mercado y muestra graficas fáciles de explorar en una pantalla. Su fin es aprender y explorar datos, no dar consejos de inversión.

>*Problema:*

En si nuestra idea es simple es ver cuando hay malas noticias baja la bolsa, pero en la practica se presentan varios tropiezos:

•	**Confundir coincidencia con causa** – Que colinden una noticia y una caída pasen el mismo día no significa que una sea causa de la otra. A veces el mercado cae por tasas de interés, inflación o miedo global, o a veces la caída ocurre primero y salen los titulares negativos.

•	**Horarios distintos** – Las noticias se difunden a cualquier hora (incluso en días festivos o fines de semana) mientras que en contraparte la bolsa tiene horarios fijos. 

•	**Datos incompletos o ruidosos** – Los canales de noticias solo muestran noticias recientes, a veces faltan fechas o hay anuncios, y una inteligencia artificial puede cometer errores con el sarcasmo, palabras ambiguas o cuando solo se lee el titular y no toda la nota.


>*Objetivos (Daniela):*


Este proyecto le interesa recopilar las noticias financieras utilizando inteligencia artificial para saber si el tono es bueno, malo o normal además de compararlo con la bolsa para ver si existe alguna relación. Su intención no es buscar predecir en el mercado.


La intención es lograr juntar las noticias, es decir, el programa jala solo de Expansión y retira los repetidos en vez de copiar a mano los titulares, igualmente la IA escoge si alguna noticia es buena o mala, y qué tan segura es. Sobre todo, hace mucho énfasis en la bolsa en: cómo le fue a la bolsa, revisa si ese día subió o bajó, y cuánto.


También compara poniendo calificación a cada día, de -1(puras malas) a +1 (puras buenas), y ve si va de la mano con la bolsa. Todo sale en una página con gráficas, aclarando hasta dónde se le puede creer. Además, que lo presenta todo en una página interactiva y aclara todo lo que no se puede incluir.


Ejemplo: si en un día hay 6 noticias positivas, 2 negativas y 2 neutrales, el tono es (6 − 2) / 10 = +0.4, o sea, más bien optimista.


Instrucciones de instalación (Gisela)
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





Explicación (Gisela)

>*Referencias (Daniela):*


La información sale de las siguientes referencias:

•	Expansión México, que pone las noticias.

•	Yahoo Finance, que pone los números de la bolsa.

•	Un modelo de IA entrenado con temas financieros en español, que es el que juzga el tono.


Hay ideas muy importantes detrás como: las expectativas, si se lee que viene algo malo, a lo mejor vendes antes de que te pegue. Las emociones pesan ya la gente que invierte también se asusta o se emociona de más. El mercado es muy rápido porque cuando se lee la noticia, puede que el precio ya haya cambiado y a veces la bolsa cae y por eso salen noticias malas, no al revés.

