# Bitácora 01 — Plan de Análisis y Decisiones en el Camino

Esta es mi bitácora de trabajo para analizar los registros reales de *Anopheles* levantados por el Instituto Nacional de Salud (Ahumada et al., 2023 – Proyecto VectorLink Colombia, en `occurrence.txt` y `eml.xml`). Aquí dejo escritas mis tres decisiones centrales, cómo revisé los datos antes de confiar en ellos, qué preguntas me hice y **qué cosas cambié sobre la marcha cuando los datos me obligaron a replantear mi plan inicial**.

---

## 1. Mis tres decisiones fundamentales

### 1) ¿Qué cuenta como una observación?
En el archivo original hay `1,502` filas, pero cada fila es una especie capturada dentro de una campaña (si una especie no apareció, simplemente no hay fila). Por eso decidí agrupar los registros por **`eventID`**: así cada observación es **una vivienda muestreada durante una campaña mensual**.
- En total obtengo **`879` eventos** (`229,394` mosquitos hembra) repartidos en **`27` localidades** de tres municipios: **Timbiquí**, **Guapi** y **Santa Bárbara**.
- Trabajar por evento me permite tener en una sola fila el esfuerzo real de esas noches y el conteo de las tres especies (*An. neivai*, *An. albimanus* y *An. apicimacula*), reconociendo los ceros explícitamente.

### 2) ¿Qué voy a predecir?
Voy a predecir el **total de mosquitos capturados en una vivienda durante una campaña** (`total_mosquitos`), siempre acompañado de un **rango de incertidumbre del 80% (`P10` a `P90`)**.
- Para no mezclar abundancia real con duración del muestreo, primero predigo la **tasa de picadura por persona-hora** en escala logarítmica ($\log(1 + \text{tasa})$) y luego multiplico esa tasa por las **`persona_horas`** que el equipo planea trabajar (`noches × horas por noche × 2 colectores`).
- Usar el logaritmo es clave porque los conteos tienen picos muy altos y mucha dispersión (`varianza / media = 305.8`).

### 3) ¿Cómo voy a saber si la predicción realmente sirve?
Definí dos reglas claras antes de cerrar cualquier modelo:
- **Evaluar en campañas futuras que el modelo nunca vio:** entrené con **2021 y 2022 (`765` eventos)** y dejé todo **2023 (`114` eventos, enero a marzo)** reservado como prueba ciega final. Nunca mezclé campañas al azar porque volver a la misma casa mes tras mes crea dependencia en el tiempo.
- **Comparar contra dos referencias sencillas:** mi **estimación inicial antes de ver los datos** (`1.25 mosq/persona-hora`) y un **baseline muy simple** (usar la mediana histórica de esa misma casa en meses anteriores). Para juzgar el resultado miro el error medio en mosquitos (**MAE**), el error típico (**MedAE**), el error que castiga sorpresas grandes (**RMSE**), el ajuste relativo (**RMSLE** y $R^2$ en escala log) y que el rango `P10–P90` cubra cerca del **80%** de las campañas reales de 2023.

---

## 2. Cómo organicé la revisión de los datos antes de confiar en ellos

Antes de sacar conclusiones, audité cada problema del archivo y distinguí con cuidado entre **«no se capturó nada»** y **«faltó el dato»**:

1. **Ceros que no están escritos («no se capturó»):** sobre `879` eventos × `3` especies (`2,637` combinaciones posibles), solo hay `1,502` filas. Las otras **`1,135` ausencias (`43%`)** significan conteo `0`, y las reconstruí explícitamente al consolidar los eventos.
2. **Coordenadas anuladas (`92` filas, `6.1%`):** en *Las Peñas* y *Micaelita* (Guapi) el curador borró las coordenadas porque caían fuera del municipio y dejó la explicación en `georeferenceRemarks`. No borré esos eventos; los conservé marcándolos con una bandera (`sin_coords = 1`) e imputando su distancia aproximada a la costa usando solo datos de entrenamiento.
3. **Columna `municipality` vacía en Nariño (`125` filas, `8.3%`):** todo Santa Bárbara aparece sin dato en `municipality`, pero `county` está completo al `100%`. Por eso trabajé siempre con `county`.
4. **Fechas invertidas o de dos meses (`15` eventos):** `12` eventos tenían la fecha final antes que la inicial en `verbatimEventDate` (por ejemplo `Chete1-20` y `Coteje2-21`) y `2` cruzaban entre dos meses. Recuperé año y mes al `100%` de forma directa a partir del texto original.
5. **Mes sin salidas:** en **junio (mes 6)** no hay ni un solo registro en ningún año. Eso es ausencia de muestreo, no que desaparecieran los mosquitos.
6. **Elevación poco informativa:** la elevación del archivo solo repite dos valores fijos por municipio (`4 m` y `7 m`), así que no sirve para hablar de relieve local.

---

## 3. Cómo respondí las preguntas clave del recorrido

- **¿Cómo comparar campañas de distinta duración?** En el archivo hay salidas de `1` a `5` noches y jornadas de `7`, `12` o `14` horas. Confirmé en `eml.xml` que siempre trabajan **2 colectores simultáneos** (uno adentro y uno afuera). Al dividir el total por `persona_horas = noches × horas × 2`, la tasa de picadura deja de depender del tiempo muestreado (su correlación con el esfuerzo baja de `0.38` a `0.09`).
- **¿Realmente era "temporada de lluvias"?** Consulté el comportamiento histórico del **IDEAM** para Guapi y Timbiquí: esta región es superhúmeda (`5,000 a > 7,000 mm` al año) y **no tiene una temporada seca real**. Los picos más fuertes de lluvia son marzo–mayo y septiembre–diciembre, con pausas relativas en enero–febrero y junio–agosto. Además, **todo el periodo `2021–2023` ocurrió bajo el fenómeno de La Niña** (con `20%` a `50%` más lluvia que un año normal).
- **Si pudiera tomar mediciones adicionales en campo, ¿cuáles elegiría?**
  1. **Condiciones medioambientales locales:** **temperatura, humedad relativa y presión atmosférica** medidas durante la noche de captura (junto con lluvia acumulada de los últimos 14 días y nivel del río/marea), ya que modulan directamente la actividad de vuelo del mosquito y explicarían buena parte de los picos repentinos que hoy quedan como incertidumbre.
  2. **Información de los cebos humanos (colectores):** registrar el identificador y perfil de cada colector en cada turno para comprobar si existe un **nivel individual de propensión o atracción a las picaduras** (por calor corporal, CO₂ u olor) y separar ese efecto del efecto vivienda.
  3. **Desagregación operativa:** guardar los conteos **hora por hora y separados entre adentro y afuera de la casa** junto con el brazo de intervención (`MILD` vs. `RRI`), datos que existían en el protocolo de `eml.xml` pero se perdieron al consolidar la tabla pública.
- **¿Qué preguntas NO puedo responder con estos datos?**
  - No puedo probar causalmente un gradiente ecológico desde la costa hacia el interior (solo tengo `25` localidades con coordenadas, apenas `2` más allá de `18 km` —Cheté y Coteje— y ningún dato de criaderos ni salinidad). Por eso lo dejé explícitamente como una **hipótesis exploratoria**.
  - Tampoco puedo comparar mosquitos adentro vs. afuera de la vivienda, verificar horas pico nocturnas ni medir el efecto de mosquiteros (MILD) vs. rociado (RRI) porque esas columnas no vienen en la tabla.

---

## 4. Qué decidí cambiar en el camino (y por qué)

Esta fue, para mí, la parte más valiosa del ejercicio: no aferrarme al plan inicial cuando la evidencia mostró algo distinto.

| Lo que pensé al principio | Lo que cambié durante el análisis | Por qué tomé esa decisión |
| :--- | :--- | :--- |
| Trabajar y modelar solo con **Cheté** (`44` eventos). | Usar Cheté como caso de contraste, pero **analizar y modelar todo el dataset (`879` eventos)**. | `44` eventos son apenas el `5%` de los datos y solo dejan `6` eventos en 2023. Con todo el dataset tengo `114` campañas futuras de prueba, veo la estacionalidad real y confirmo que el efecto vivienda ocurre en todo el Pacífico. |
| Suponer jornadas de `6` horas y casas parecidas entre sí. | Usar el esfuerzo real de `12–14` horas (`persona_horas`) e incluir siempre la vivienda (`sitio`) como variable central. | El protocolo en `eml.xml` trabaja toda la noche y los datos probaron diferencias de `2×` hasta `6.6×` entre casas vecinas. |
| Explicar Cheté y Coteje como un gradiente ecológico comprobado. | Dejarlo claramente planteado como una **hipótesis abierta**. | Dos localidades interiores sin datos de criaderos no alcanzan para probar causalidad; es mejor ser honesto con el límite de los datos. |
| Volver interactivas todas las gráficas del análisis. | Dejar **solo el mapa OpenStreetMap interactivo** y hacer las demás gráficas estáticas con una paleta fija (`chart-palette`) y cuadrícula discontinua (`--`, `alpha=0.7`). | El zoom con la rueda del mouse en tantas gráficas estorbaba la lectura, y un mapa interactivo bien hecho en Leaflet aporta valor real sin recargar la página. |
| Esperar que modelos complejos (Random Forest, XGBoost, LightGBM) ganaran el pronóstico. | Quedarme con **Huber Robusto en escala logarítmica** + banda calibrada Conformal al `80%`. | Con tantos picos extremos, los árboles sobreajustaron; Huber Robusto logró el menor error en 2023 (`MAE = 111.1`, `RMSE = 148.4`) y una cobertura real del `86.0%`. |
