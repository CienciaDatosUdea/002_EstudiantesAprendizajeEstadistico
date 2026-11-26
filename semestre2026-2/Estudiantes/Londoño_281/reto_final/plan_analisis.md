# Plan de análisis y bitácora de Cheté

## 1. Propósito y estado del proyecto

Queremos anticipar cuántos individuos del género **Anopheles** se registrarían en una campaña de captura de cuatro noches en Cheté, localidad del municipio de Timbiquí. Un género es un grupo taxonómico que reúne especies relacionadas; *Anopheles albimanus* es una de ellas. El recurso no contiene todos los géneros de mosquitos ni un censo de la población del territorio.

Este documento conserva una secuencia general de análisis y después registra cómo se ejecutó y qué decisiones cambiaron. Es una reorganización del trabajo realizado, no una afirmación de que todas las decisiones se fijaron antes de conocer los datos. La estimación inicial de Fermi se conserva por separado.

**Estado actual:** exploración, comparación de modelos, evaluación final y notebook de síntesis terminados. La reserva **ya fue evaluada**. El candidato elegido por desarrollo no superó a la referencia histórica por conglomerado en la prueba final. Quedan la presentación, las reflexiones individuales, la comprobación del orden de las entregas iniciales en GitHub y la definición logística de una futura campaña real.

La lectura principal es [04_sintesis_chete.ipynb](../SintesisFinal_02/04_sintesis_chete.ipynb). El [notebook 02](../notebooks/02_exploracion_chete.ipynb) desarrolla la exploración y el [03](../notebooks/03_modelado_chete.ipynb) conserva los experimentos y la secuencia de evaluación. [plan_accion.md](plan_accion.md) organiza el cierre y [plan_analisis_sintesis.md](plan_analisis_sintesis.md) resume este documento.

## 2. Plan inicial general

El análisis exploratorio revisa origen, estructura, calidad, distribuciones y relaciones para entender qué permiten afirmar los datos. La siguiente secuencia sirve también para otros conjuntos; las decisiones concretas se justifican con evidencia.

| Etapa | Preguntas y trabajo | Producto |
|---|---|---|
| A. Problema y procedencia | Precisar la pregunta, el uso de la respuesta, la fuente y el método de medición. | Objetivo y alcance explícitos. |
| B. Estructura | Definir qué significa una fila, los identificadores, unidades y relaciones entre registros. | Diccionario y unidad de observación. |
| C. Calidad | Revisar faltantes, ceros, duplicados, fechas, unidades y coherencia. | Incidencias y reglas de conservación o exclusión. |
| D. Descripción | Resumir conteos, esfuerzo, especies y cobertura espacial y temporal. | Tablas y figuras con unidades y tamaños de muestra. |
| E. Relaciones | Formular preguntas sobre grupos, lugar y tiempo, reconociendo observaciones relacionadas. | Hallazgos e hipótesis sin atribuir causalidad por asociación. |
| F. Incertidumbre y sensibilidad | Cuantificar variación de estimaciones y repetir un hallazgo bajo otras decisiones razonables. | Evidencia de estabilidad y límites. |
| G. Predicción | Elegir objetivo, entradas conocidas antes de predecir, referencias y evaluación temporal. | Comparación reproducible de procedimientos. |
| H. Síntesis | Volver a Fermi, responder una pregunta propia y valorar utilidad práctica. | Notebook integrado, plan actualizado y presentación. |

Antes de utilizar las respuestas para construir el procedimiento debe separarse la evaluación final. El **desarrollo** permite explorar y comparar decisiones; la **reserva** permite comprobar el procedimiento una vez fijado. Esa separación fue parte del diseño aplicado; en el estado actual conocemos también el resultado reservado.

## 3. Definiciones y tres decisiones centrales

| Término | Significado en este proyecto |
|---|---|
| Registro u ocurrencia | Fila de una especie con un conteo y datos asociados. `occurrenceID` identifica esa fila; no equivale a un mosquito individual. |
| Evento o campaña de muestreo local | Capturas de un conglomerado durante un periodo, agrupadas mediante `eventID`. Puede incluir noches no consecutivas. |
| Conglomerado | Grupo de viviendas entre las que se selecciona una para capturar. En Cheté interpretamos Chete1 y Chete2, valores de `parentEventID`, como conglomerados a partir de metodología y coordenadas estables. No conocemos sus límites ni la vivienda exacta elegida en cada campaña. |
| Localidad | Lugar denominado, registrado en `locality`; aquí Cheté. En la tabla utilizada `county` contiene Timbiquí para seleccionar el ámbito municipal. |
| Ronda operativa | Agrupación analítica de Chete1-j y Chete2-j por sufijo y fechas próximas. Conserva juntos dos eventos relacionados; no es predictor ni pareja de colectores. |
| Esfuerzo nominal | Actividad de captura calculada bajo supuestos explícitos sobre colectores, horas y noches. |
| Tasa de captura | Individuos divididos entre esfuerzo. Describe rendimiento de captura, no densidad poblacional. |
| Predictor o entrada | Información que el modelo puede conocer al emitir una predicción. |
| Machine Learning | Ajustar un algoritmo con ejemplos para predecir una respuesta numérica en ejemplos posteriores. |
| Referencia | Predicción sencilla con la que se compara un algoritmo más elaborado. |
| Sensibilidad | Repetir un cálculo bajo otra decisión razonable para comprobar cuánto depende de ella. |

**Observación:** un evento agregado, no una fila de especie. **Variable objetivo:** individuos registrados de todas las especies de Anopheles del evento. **Criterio de evaluación:** error absoluto medio, o **MAE**, en individuos por evento, comparado con referencias en los mismos eventos posteriores. Un procedimiento útil debía reducir el error frente a la referencia por sitio y mostrar estabilidad; no se fijó un umbral logístico de error tolerable para materiales.

Una visita con ambos conglomerados reúne dos eventos. Su error total se calcula después de sumar ambas predicciones y observaciones, no sumando los MAE de los sitios.

## 4. Bitácora de ejecución y decisiones

### B01. Procedencia y comparación con el diseño inicial

**Evidencia:** `occurrence.txt` contiene registros tabulados; `meta.xml` enlaza los campos al estándar Darwin Core; `eml.xml` describe el estudio. La fuente es Ahumada ML et al., Instituto Nacional de Salud, recurso v1.0, DOI [10.15472/kftrcn](https://doi.org/10.15472/kftrcn), licencia CC BY-NC 4.0.

**Decisión:** interpretar los registros mediante la metodología, no solo por el nombre de sus columnas. El estudio usa **atrayente humano protegido (AHP)**, con personal entrenado y aspirador bucal. Describe un colector dentro de la vivienda y otro fuera, con rotación horaria. Interpretamos los conteos publicados como agregados de intradomicilio y peridomicilio, es decir, interior y entorno exterior. No recuperamos esa separación de las filas de Cheté.

**Consecuencia:** Fermi inicial y la hoja propia suponían trampas automáticas y seis horas por noche; el estudio utiliza habitualmente doce horas y jornadas iniciales de catorce. No se equiparan rendimientos de trampa-hora y colector-hora. Tampoco sabemos cuántas viviendas o parejas de colectores abarca realmente cada evento.

### B02. Agregación, esfuerzo y calidad

**Evidencia:** las 58 filas de desarrollo de Cheté producen **34 eventos, 17 rondas y 5571 individuos**. Los conteos son enteros no negativos, sin identificadores repetidos ni duplicados exactos en ese subconjunto. Albimanus aporta 5495 individuos, aproximadamente 98,64 %; neivai aporta 72 y apicimacula 4.

**Decisión:** pasar de estudiar solo albimanus a sumar el género por evento. Se toma inicio mínimo, final máximo y máximo de noches entre especies. No se suman esfuerzos de especies que compartieron sesiones. Las horas por noche son uniformes dentro de cada evento de Cheté.

Se supone que alguna especie, especialmente albimanus, aproxima la cobertura completa de noches. Que las noches publicadas representen solo capturas exitosas no está confirmado. Para describir tasas se adopta un escenario nominal de dos colectores simultáneos: esfuerzo = 2 × horas por noche × noches. Una persona recolectando durante una hora equivale a una colector-hora.

**Límites:** no se inventan ceros para eventos ausentes ni fechas para noches no enumeradas. Dos eventos de desarrollo declaran varias noches con una fecha puntual y se marcan. Un valor faltante es desconocido; un cero sería una ausencia de capturas observada. La longitud del intervalo no equivale al número de noches muestreadas.

**Productos:** `resultados/exploracion_chete/eventos_anopheles_chete.csv` y `resultados/modelado_chete/eventos_desarrollo.csv`; el notebook 04 reconstruye los eventos desde originales.

### B03. Reserva y alcance municipal

**Diseño aplicado:** corte temporal **2022-11-01**, con 34 eventos de desarrollo y diez reservados de Cheté. La exploración y elección de modelos utilizaron desarrollo; la reserva se evaluó después del cierre. Rehacer la exploración no cambió ese corte.

**Ampliación:** se auditó Timbiquí para comparar entrenamiento local y municipal sobre los mismos objetivos de Cheté. La clave municipal combina `county`, `locality` y `eventID`. Se exige final anterior al corte, método y género compatibles, conteos y esfuerzos válidos, horas uniformes y un padre por evento. Dos eventos con especies repetidas se excluyen del entrenamiento principal por ambigüedad y se estudian en sensibilidad.

**Resultado:** **271 eventos municipales** para el ajuste de cierre, incluyendo los eventos elegibles de Cheté. Añadir localidades aporta ejemplos y también heterogeneidad. Fuera de Cheté no se da por hecho que cada código padre represente un único punto físico; se conservan las incidencias espaciales.

### B04. Pregunta propia, incertidumbre y sensibilidad

**Pregunta:** ¿persiste la diferencia entre Chete1 y Chete2 al considerar el esfuerzo nominal? Las tasas acumuladas de desarrollo son **3,32** y **0,85 individuos por colector-hora nominal**; la conjunta es **2,14**. Chete1 supera la tasa de Chete2 en **16 de 17 rondas**. La razón acumulada, una tasa dividida por otra, es **3,92**.

**Método:** bootstrap, remuestreo con reemplazo de fragmentos observados. Se mantienen juntos los dos sitios de cada ronda y se eligen bloques de dos rondas consecutivas hasta completar 17, en 10 000 réplicas. Los percentiles 2,5 y 97,5 producen intervalos exploratorios del 95 %: tasa conjunta **1,76–2,51** y razón **2,67–6,44**. Un percentil deja una proporción dada de réplicas por debajo de su valor.

**Sensibilidad:** bloques de una y tres rondas, exclusión de jornadas de catorce horas, exclusión de la incidencia de fechas y retirada de una ronda a la vez. La razón es **4,77** usando solo rondas de doce horas y **3,92** sin la incidencia; al retirar una ronda varía aproximadamente entre **3,49 y 4,34**. La dirección del hallazgo persiste; su magnitud depende de la selección.

**Límites:** hay pocos bloques, separaciones irregulares y posible cambio temporal. El bootstrap describe resúmenes históricos bajo sus supuestos; no predice una nueva captura ni incorpora incertidumbre sobre el esfuerzo real o ceros omitidos. Dos puntos no demuestran una relación espacial general ni su causa. La cobertura mensual desigual tampoco establece estacionalidad o temporada lluviosa.

**Evidencia:** notebook 02, secciones 9–10; notebook 04, sección 5.

### B05. Entradas y familias de modelos

Una **familia** es un tipo de algoritmo. Se compararon Poisson regularizado, Random Forest, Gradient Boosting y un perceptrón multicapa o **MLP**, red neuronal pequeña. Regularizar limita magnitudes o complejidad para reducir el **sobreajuste**, aprendizaje de detalles que no funcionan en campañas posteriores. Random Forest promedia árboles; Gradient Boosting combina árboles que corrigen errores sucesivos.

| Entrada o variante | Decisión aplicada |
|---|---|
| Conglomerado | Categoría espacial; en Cheté sus coordenadas fijas serían redundantes. |
| Fecha de inicio | Tiempo desde un origen fijo; sustituye al contador de rondas. |
| Noches | Entrada para el esfuerzo previsto; los valores publicados sirven como sustitutos retrospectivos del plan. |
| Última tasa disponible | Capturas/esfuerzo del último evento terminado del mismo sitio. Se congela para todo el bloque pronosticado. |
| Mes cíclico | Se probó seno y coseno del mes, sin conservarlo en el candidato. No mide lluvia ni demuestra un ciclo. |
| Horas por noche | Se conservan para auditoría, referencias y sensibilidad, sin introducirlas como predictor separado. |

Se excluyen identificador completo de evento, número de ronda, capturas o especies del propio objetivo y resultados posteriores. Usarlos sería **fuga de información**, incorporar algo desconocido al emitir el pronóstico. Se supone que el conteo histórico está disponible al finalizar el evento; la demora real de laboratorio no está documentada.

Las **referencias** son tasa histórica global, histórica por sitio y última tasa por sitio, multiplicadas por el esfuerzo objetivo. Se recalculan solo con el pasado permitido de cada corte.

### B06. Validación temporal y elección del candidato

**Entrenamiento** ajusta parámetros internos. La **validación interna** compara configuraciones de hiperparámetros, como la penalización `alpha`; la **rejilla** es su lista de configuraciones candidatas. Un **bloque externo** es un futuro dentro de desarrollo para medir el procedimiento de selección sin elegir la configuración con sus propias respuestas. La reserva es una comprobación posterior del método finalmente elegido.

Se construyeron cinco bloques externos: entrenar con 7, 9, 11, 13 y 15 rondas y pronosticar las dos siguientes. Se mantienen juntos los dos sitios de cada ronda y se exige que cualquier entrenamiento haya terminado antes del inicio objetivo. Dentro del pasado de cada bloque, se empieza con cuatro rondas y se valida en la siguiente, ampliando sucesivamente. En conjunto se evalúan **20 eventos**.

Las escalas y el relleno de faltantes se aprenden solo del entrenamiento; cada ejemplo usa antecedentes anteriores a su propio inicio. Para los objetivos de un bloque se congela el historial al corte común. Las familias y variantes se ampliaron al examinar desarrollo: sus resultados externos ayudaron a elegir el candidato y no sustituyen la evaluación final.

**Resultado de desarrollo:** Poisson municipal con última tasa tuvo MAE **48,86**, frente a **55,00** de la histórica por sitio, una reducción aproximada del **11,17 %**. Poisson municipal base tuvo 52,96; el MLP local, 85,25, y el municipal, 138,99. Todos estos errores corresponden a objetivos de Cheté; «municipal» describe entrenamiento, no una evaluación sobre todo Timbiquí.

**Sensibilidad de duración:** retirar solo las jornadas de catorce horas de Cheté conservó la ventaja, pero retirarlas de todo el municipio la eliminó: MAE 76,83 frente a 54,32 de la referencia. Se mantuvo la política declarada de conservar jornadas válidas de doce y catorce horas, sin elegirla por reserva.

**Cierre:** Poisson municipal con última tasa, `alpha = 0,1`, ajustado con 271 eventos. La preparación, coeficientes, antecedentes y referencias se guardaron en `resultados/modelado_chete/procedimiento_cerrado.json`, con huella del contenido. Poisson usa enlace logarítmico y exponencial para volver a individuos; no impone la ecuación inicial de Fermi ni demuestra una distribución Poisson de los errores.

### B07. Evaluación final: reserva ya examinada

Se fijaron modelo, preparación y últimas tasas al corte original para pronosticar las cinco rondas, sin actualizarlos con las capturas reservadas. Los pronósticos se guardaron antes de leer las respuestas. En la reproducción se verifican huellas y coincidencias numéricas sin sobrescribir esos archivos; una huella detecta cambios de contenido, pero no prueba por sí sola la cronología histórica.

**Auditoría:** `Chete1-20` contiene una fila sin fecha, resuelta con otras filas del mismo evento. `Chete2-20` repite albimanus con identificadores distintos; se conservan sus conteos en la suma, según la regla fijada, y se marca la ambigüedad. No se retiran objetivos por tener errores grandes.

| Método | MAE de desarrollo | MAE en diez eventos reservados |
|---|---:|---:|
| Poisson municipal con última tasa | 48,86 | 140,15 |
| Histórica por sitio | 55,00 | 86,27 |
| Última por sitio | 96,09 | 88,30 |
| Histórica global | 116,67 | 135,45 |

El candidato predijo **2823,84 individuos** y se observaron **1847**, con sesgo medio **+97,68 individuos por evento**. El sesgo es el promedio de predicción menos observación; positivo indica sobreestimación. El **RMSE**, raíz del error cuadrático medio, penaliza más los errores grandes y se reporta como métrica secundaria.

| Sitio | MAE de desarrollo del candidato | MAE reservado del candidato |
|---|---:|---:|
| Chete1 | 71,01 | 224,53 |
| Chete2 | 26,71 | 55,77 |

La prueba final llega a 125 días desde un corte único; los bloques de desarrollo anticipaban dos rondas y llegaban a 21–45 días. Se hizo un **desglose posterior**, conservando todos los resultados, para las primeras dos rondas reservadas: hasta 35 días, MAE del candidato **131,73**, frente a **117,75** de las referencias histórica y última por sitio. En las primeras tres, hasta 72 días, obtuvo **112,36**, frente a **86,80** y **84,00**. No superó esas referencias en ninguno de los tres horizontes examinados.

**Conclusión:** no se ha demostrado una mejora práctica que justifique sustituir la referencia histórica por sitio. Los subconjuntos posteriores no son nuevas pruebas independientes ni reemplazan el resultado completo. La reserva ya no puede usarse para elegir cambios y después presentarlos como evaluación independiente.

### B08. Cómo comunicar la incertidumbre

Presentamos el **MAE como descripción aproximada del error absoluto observado**, separando desarrollo y reserva. No tiene porcentaje de cobertura, no garantiza un rango para una campaña y no se suma entre sitios para construir un margen del total.

Un **intervalo predictivo** describiría incertidumbre de una observación futura con una interpretación de cobertura; no es el intervalo bootstrap de una tasa histórica. Se exploraron intervalos durante el modelado, pero la presentación elegida conserva el MAE descriptivo. No se presenta «predicción ± MAE» como intervalo de confianza o predictivo. Los archivos anteriores de calibración quedan como antecedentes, no como regla vigente.

### B09. Revisión de Fermi y escenario de cuatro noches

Fermi aproxima una cantidad mediante factores y supuestos. El archivo inicial queda intacto: **912 mosquitos totales, 273,6 Anopheles**, con rango de escenarios **60–850 Anopheles**. Su diseño usa trampas automáticas y no es directamente comparable con las campañas AHP. El recurso tampoco permite comprobar el 30 % supuesto de Anopheles entre todos los mosquitos ni separar el rendimiento exterior.

La **Fermi revisada** usa tasa histórica de cada conglomerado × esfuerzo previsto, sumando los sitios. Coincide con la referencia histórica por sitio; no es otra prueba independiente.

El notebook 04 fija un ejercicio retrospectivo: emitir e iniciar el **2022-11-01**, cuatro noches de doce horas, una pareja de colectores por conglomerado trabajando ambos en paralelo. Son **96 colector-horas por sitio y 192 en total**. Con tasas y modelo de desarrollo produce **399,47 individuos** mediante Fermi revisada y **525,38** mediante Poisson. No son un pronóstico de una expedición actual ni evidencia de mayor exactitud de uno de esos números por sí solo.

Los errores del total de ronda se calculan después de sumar los dos sitios. En reserva el MAE de ese total fue **273,17** para el candidato y **166,89** para la histórica por sitio; se refieren a las rondas observadas, no exclusivamente a campañas de cuatro noches. La fecha, el despliegue y el error logístico tolerable de una visita real siguen por definir.

### B10. Serie completa, hipótesis y nueva hoja de campo

La serie contiene **44 eventos, 22 por conglomerado y 7418 individuos**, incluyendo reserva. Se muestran conteos y tasas nominales. Chete1 presenta un pico al inicio de reserva seguido de capturas menores y variables. Esa variación persiste al considerar esfuerzo nominal; pocos eventos no establecen una tendencia permanente.

Con sitio, noches y antecedente congelados, el crecimiento de las predicciones del candidato viene de la fecha. Explica el comportamiento numérico, no la causa ecológica. La ausencia de condiciones ambientales y detalles de muestreo es una hipótesis explicativa; no está demostrada como causa del error.

La [hoja de campo mejorada](../propuestas/propuesta_hoja_campo_chete.xlsx) prioriza vivienda con código estable; ambiente; colectores, intervalos e interrupciones; sesiones sin capturas; agua cercana, inundación y cobertura; intervenciones; lluvia previa, temperatura y humedad con fuente. Distingue datos disponibles antes de pronosticar de los conocidos durante o después de la campaña.

La antigüedad de la última observación y resúmenes de tasas recientes se calcularían a partir del historial disponible. Las ventanas climáticas de 7 y 30 días son candidatas a comprobar, no retrasos biológicos establecidos. No se confirma temporada lluviosa con el mes ni se añaden ahora entradas para mejorar el resultado de la reserva conocida.

## 5. Organización reproducible y pendientes

| Archivo o carpeta | Papel actual |
|---|---|
| `EstimacionFermi_00/` | Estimación inicial conservada. |
| `PlanAnalisis_01/` | Este plan y bitácora, síntesis, acciones, hoja inicial e inventario de particiones. |
| `notebooks/01_entender_datos_chete.ipynb` | Antecedente del primer acercamiento, centrado principalmente en albimanus. |
| `notebooks/02_exploracion_chete.ipynb` | Exploración detallada de desarrollo. Sus frases de estado pertenecen a esa etapa. |
| `notebooks/03_modelado_chete.ipynb` | Experimentos, cierre del procedimiento, evaluación y conclusiones. |
| `SintesisFinal_02/04_sintesis_chete.ipynb` | Lectura principal autocontenida y ejecutada. |
| `resultados/modelado_chete/` | Pronósticos, configuraciones y métricas históricas. |
| `resultados/sintesis_chete/` | Tablas regeneradas por el notebook 04. |
| `propuestas/` | Registro de campo mejorado. |

El notebook 04 reconstruye eventos y bootstrap desde originales, repite los cinco bloques del candidato y reproduce la evaluación con el estado congelado. Recalcula errores de las otras familias desde sus predicciones guardadas, sin repetir todos sus entrenamientos. Se ejecutaron sus **17 celdas de código** sin errores. El paquete reproducible incluye entradas y dependencias; no requiere ejecutar manualmente 02 o 03.

**Pendientes de entrega:** preparar presentación y sustentación; completar reflexiones individuales; comprobar contribuciones y trazabilidad de las entregas iniciales en GitHub; fijar la logística de una campaña real si se solicita una previsión operativa. No se inventan antecedentes de entrega. La [verificación de requisitos](../SintesisFinal_02/verificacion_entrega.md) y el plan de acción concretan estos pendientes.

**Extensión posterior:** reunir clima y nuevas mediciones, definir pocas variantes y evaluarlas con datos posteriores o un diseño independiente. Los resultados reservados actuales pueden describir lo ocurrido, pero no validar de forma independiente cambios elegidos después de verlos.
