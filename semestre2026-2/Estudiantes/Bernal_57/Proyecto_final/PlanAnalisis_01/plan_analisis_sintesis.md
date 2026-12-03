# Síntesis del Plan de Análisis (Bitácora Resumida)

Este resumen condensa en menos de dos páginas mis decisiones principales para analizar y modelar los registros de *Anopheles* del Pacífico colombiano (`2021–2023`). El detalle completo está en [`plan_analisis.md`](plan_analisis.md) y mi diseño de registro en campo en [`hoja_de_campo.md`](hoja_de_campo.md).

---

## 1. Mis tres decisiones centrales

1. **Qué es una observación:** cada campaña mensual en una vivienda fija (`eventID`). Agrupar las `1,502` filas originales me da **`879` eventos** (`229,394` mosquitos en `27` localidades de Timbiquí, Guapi y Santa Bárbara) con ceros explícitos por especie.
2. **Qué voy a predecir:** el **total de mosquitos por vivienda y campaña** con su **rango de incertidumbre al 80% (`P10–P90`)**. Para separar abundancia de duración, predigo $\log(1 + \text{tasa\_persona\_hora})$ y multiplico por las `persona_horas` planeadas (`noches × horas × 2 colectores`).
3. **Cómo sé si funciona:** evaluando en campañas futuras que no se usaron para entrenar (**todo 2023, `114` eventos**), comparando `MAE`, `MedAE`, `RMSE`, `RMSLE`, $R^2$ (log) y cobertura real del intervalo `P10–P90` frente a mi **estimación inicial (`1.25 mosq/p-h`)** y un **baseline sencillo** (mediana histórica de cada vivienda).

## 2. Datos reservados y cuidado contra fugas

- **Entrenamiento:** `ene 2021 – dic 2022` (`765` eventos, `87%`; usando `sep–dic 2022` para calibrar la banda de incertidumbre).
- **Prueba ciega final:** `ene – mar 2023` (`114` eventos, `13%`).
- Ninguna variable histórica mira el presente ni el futuro: todos los promedios y rezagos por vivienda o localidad se calculan solo con meses anteriores (`fecha < fecha_actual`).

## 3. Revisión de calidad y datos faltantes

- **No se capturó (`1,135` ceros implícitos, `43%`):** si una especie no apareció en un evento, no tiene fila; se reconstruyen como `0`.
- **Faltó el dato (todos explicables):**
  - `92` filas sin coordenadas en *Las Peñas* y *Micaelita* (Guapi), anuladas por el curador al caer fuera del municipio (`georeferenceRemarks`) $\rightarrow$ se marca `sin_coords = 1`.
  - `125` filas con `municipality` vacío en Santa Bárbara $\rightarrow$ uso `county` (`0` nulos).
  - `15` eventos con fechas invertidas o de dos meses $\rightarrow$ recuperados al `100%` desde `verbatimEventDate`.
  - **Junio (mes 6):** `0` campañas registradas (no hubo muestreo ese mes).

## 4. Qué pruebas hice y qué límites acepté

- **Pruebas en el EDA:** tasa de picadura (HBR), comparación en **5 cohortes** (Global, Global sin Cheté/Coteje, Cheté, Coteje, Cheté+Coteje), relación exploratoria con la cercanía a la costa, estacionalidad contrastada con lluvias históricas del **IDEAM** (clima superhúmedo + **La Niña `2020–2023`**), y pruebas de robustez (Bootstrap, Kruskal-Wallis y `5,000` permutaciones) confirmando que el efecto vivienda (`2×` a `6.6×`) sigue en pie bajo distintas métricas y filtros.
- **Límites claros:** no puedo demostrar causalmente un gradiente ecológico costa → interior (pocas localidades interiores y sin datos de criaderos, así que queda como **hipótesis**), ni separar capturas adentro vs. afuera, ni evaluar mosquiteros vs. rociado.
- **Si pudiera medir algo más en campo:** condiciones medioambientales nocturnas (**temperatura, humedad relativa, presión atmosférica**, lluvia acumulada de 14 días y nivel de río/marea), datos de los **cebos humanos** para evaluar propensión individual a las picaduras, y conteos horarios separados intra/peridomicilio.

## 5. Decisiones que cambié en el camino

1. **De solo Cheté (`44` ev.) a todo el dataset (`879` ev.):** Cheté fue útil para empezar, pero tenía muy pocos datos para modelar y validar.
2. **De `6 h` homogéneas a `12–14 h` con efecto vivienda:** el protocolo real dura toda la noche y la casa elegida cambia el conteo hasta `6.6` veces.
3. **De gradiente afirmado a hipótesis exploratoria:** corregí la interpretación para no decir más de lo que los datos sostienen.
4. **Modelo elegido:** `Huber Robusto (log tasa)` superó a modelos de árboles complejos en 2023 (`MAE = 111.1`, `RMSE = 148.4`, cobertura `P10–P90 = 86.0%`), evitando sobreajustar los picos extremos.
