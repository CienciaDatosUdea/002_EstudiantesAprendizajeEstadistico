# Síntesis del plan y del recorrido de Cheté

## Objetivo, observación y fuente

Buscamos anticipar individuos del género Anopheles en una campaña de cuatro noches en Cheté, Timbiquí. Un género reúne especies relacionadas; albimanus es una de ellas. La observación es el **evento**, campaña local de un conglomerado durante un periodo, identificado por `eventID`. Un conglomerado agrupa viviendas; interpretamos Chete1 y Chete2, valores de `parentEventID`, a partir de metodología y coordenadas estables, sin conocer la vivienda elegida en cada visita. Una ronda operativa reúne los dos eventos relacionados; no es predictor.

Fuente: Instituto Nacional de Salud, recurso v1.0, DOI 10.15472/kftrcn, licencia CC BY-NC 4.0. `occurrence.txt` contiene filas por especie; `meta.xml` describe campos y `eml.xml`, métodos. El estudio utiliza atrayente humano protegido, con colectores dentro y fuera de viviendas; interpretamos sus conteos como agregados de ambos ambientes.

## Plan general y preparación

El recorrido fue: procedencia → estructura → calidad → descripción → relaciones espaciales y temporales → incertidumbre y sensibilidad → predicción → síntesis. El plan completo funciona como bitácora, diferenciando evidencia, decisiones y límites; no presenta todas las decisiones como previas al conocimiento del recurso.

Sumamos especies por evento y tomamos el máximo de noches declarado, suponiendo que alguna especie aproxima la cobertura completa. No sumamos esfuerzos compartidos ni equiparamos noches con días entre fechas. El esfuerzo nominal es dos colectores × horas por noche × noches; desconocemos su cobertura real de viviendas. No inventamos ceros para registros ausentes ni fechas faltantes.

El desarrollo contiene **34 eventos, 17 rondas y 5571 individuos**; la reserva posterior al corte **2022-11-01** contiene diez eventos y ya está evaluada. La serie completa tiene 44 eventos y 7418 individuos. Albimanus aporta el 98,64 % del desarrollo; conservamos el género completo como objetivo.

## Hallazgo propio e incertidumbre

Preguntamos si la diferencia entre conglomerados persiste considerando esfuerzo. Chete1 supera la tasa de Chete2 en 16 de 17 rondas. Su razón acumulada es **3,92**, con intervalo bootstrap exploratorio del 95 % **2,67–6,44**. Bootstrap remuestrea con reemplazo; usamos 10 000 réplicas de bloques de dos rondas, manteniendo los sitios juntos. La dirección persiste con bloques de una y tres, exclusión de jornadas iniciales y retirada de rondas. El intervalo describe tasas históricas, no la próxima captura; pocos bloques y esfuerzo supuesto limitan su interpretación.

## Modelado y prueba final

Comparamos referencias de tasa global, histórica por sitio y última por sitio con Poisson regularizado, Random Forest, Gradient Boosting y una red neuronal pequeña. Entrenamos solo con Cheté o con el pasado municipal, evaluando siempre objetivos de Cheté. Tras auditoría, el ajuste municipal de cierre usa 271 eventos.

El candidato fue **Poisson municipal con última tasa**: entradas de sitio, fecha, noches y tasa del último evento terminado. No conserva mes cíclico, coordenadas redundantes, horas como entrada separada ni número de ronda. Fecha y noches publicadas sustituyen retrospectivamente las planificadas. Se supone disponibilidad del conteo al terminar el evento.

La validación interna compara hiperparámetros, configuraciones como la penalización. Cinco bloques externos de desarrollo miden esa selección: entrenar con 7, 9, 11, 13 y 15 rondas y predecir las dos siguientes, conservando sitios juntos. Se evalúan 20 eventos sin usar respuestas futuras. El **MAE** es el promedio del error absoluto en individuos por evento.

El candidato obtuvo MAE **48,86** frente a **55,00** de la histórica por sitio. Cerrado con penalización 0,1, se evaluó en reserva sin actualizar modelo ni antecedentes: MAE **140,15** frente a **86,27**. Por sitio, el candidato pasó de **71,01 a 224,53** en Chete1 y de **26,71 a 55,77** en Chete2. Tampoco ganó en las primeras dos rondas: 131,73 frente a 117,75. Ese desglose posterior no es otra prueba independiente. No se justifica sustituir la referencia por el candidato bajo el uso evaluado.

## Fermi, entrega y siguientes pasos

Fermi inicial dio unos **270 Anopheles**, con escenarios 60–850, mediante trampas automáticas. No se equipara ese método con colectores. La revisión usa tasa histórica por sitio × esfuerzo: coincide con la referencia por sitio. En el ejercicio retrospectivo de cuatro noches, doce horas y una pareja por sitio, ambos en paralelo, el esfuerzo es **96 colector-horas por sitio, 192 en total**: la revisión da **399,47** individuos y Poisson **525,38**. No son un pronóstico de una expedición actual.

Presentamos MAE descriptivo, separando desarrollo y reserva; no es intervalo con cobertura ni se suma entre sitios. La variación de Chete1 persiste al considerar esfuerzo nominal. Clima, agua cercana, intervenciones y vivienda son hipótesis, no causas demostradas. La nueva hoja de campo prioriza esos datos y esfuerzo efectivo, distinguiendo información previa de observaciones posteriores.

El notebook **04** está ejecutado y autocontenido; **02** conserva exploración y **03**, experimentos. Quedan presentación, reflexiones individuales, verificación de entregas iniciales en GitHub y logística de una campaña real. La reserva conocida no validará independientemente cambios futuros.
