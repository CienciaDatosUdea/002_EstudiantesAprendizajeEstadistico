# Estimación de Fermi: cuatro noches de captura en Cheté

## Objetivo y diseño

Estimamos el total de mosquitos capturados, $N$, y cuántos pertenecerían al género *Anopheles*, $N_A$, en una campaña de cuatro noches durante la temporada lluviosa.

Consideramos tres viviendas por noche, con una trampa automática en el interior y otra en el exterior de cada vivienda. Las seis trampas funcionan de 17:00 a 23:00, sin interrupciones ni saturación. Las tasas representan el rendimiento promedio supuesto en cada ambiente, sin especificar un modelo de trampa.

## Esfuerzo de captura

Una trampa-hora equivale a una trampa funcionando durante una hora. Cada ambiente acumula:

$$
E_i=E_e=4\ \text{noches}\times3\ \text{trampas}\times6\ \frac{\text{horas}}{\text{noche}}
=72\ \text{trampa-horas}.
$$

El esfuerzo total es **144 trampa-horas**: seis trampas funcionando simultáneamente durante las 24 horas de captura de la campaña. Suponemos que continúan operando mientras llueve.

## Supuestos

Construimos tres escenarios con valores de Fermi, sin ajustarlos a la tabla de capturas. Las tasas se expresan en mosquitos por trampa-hora; los multiplicadores indican la fracción de la tasa sin lluvia que se mantiene al llover.

| Parámetro | Pocas capturas | Central | Muchas capturas |
|---|---:|---:|---:|
| Horas de lluvia por noche, $h$ | 5 | 4 | 3 |
| Tasa interior sin lluvia, $r_i$ | 3 | 6 | 12 |
| Tasa exterior sin lluvia, $r_e$ | 5 | 10 | 20 |
| Multiplicador interior con lluvia, $a_i$ | 0.75 | 1 | 1 |
| Multiplicador exterior con lluvia, $a_e$ | 0.25 | 0.50 | 0.75 |
| Proporción de *Anopheles* en ambos ambientes, $p$ | 0.20 | 0.30 | 0.40 |

El escenario central supone un mosquito cada diez minutos en interior y uno cada seis minutos en exterior cuando no llueve. Representamos la temporada lluviosa con cuatro horas de lluvia por noche. Durante ellas mantenemos la tasa interior y reducimos a la mitad la exterior. Estas decisiones son hipótesis intuitivas, no rendimientos comprobados ni una caracterización meteorológica de Cheté.

Las tasas son promedios entre horas, viviendas y noches. La proporción de *Anopheles* describe las capturas y se supone igual en interior y exterior, con y sin lluvia, dentro de cada escenario. El escenario central usa el 30 %. Las tasas sin lluvia de los escenarios bajo y alto son, respectivamente, la mitad y el doble de las centrales; las horas de lluvia varían una hora a cada lado del valor central.

## Modelo y estimación central

Para cada ambiente $j$, con $j=i$ para interior y $j=e$ para exterior:

$$
\widehat N_j=4\times3\times r_j\big[(6-h)+a_jh\big].
$$

El término $(6-h)$ representa las horas sin lluvia y $h$ las horas con lluvia por noche. El total y la parte correspondiente a *Anopheles* son:

$$
\widehat N=\widehat N_i+\widehat N_e,
\qquad
\widehat N_A=p(\widehat N_i+\widehat N_e)=p\widehat N.
$$

Con dos horas sin lluvia y cuatro con lluvia por noche, la tasa exterior pasa de 10 a 5 mosquitos por trampa-hora al llover:

$$
\widehat N_i=12\big[2(6)+4(6)\big]=432,
$$

$$
\widehat N_e=12\big[2(10)+4(5)\big]=480.
$$

Por tanto:

$$
\widehat N=912,
\qquad
\widehat N_A=0.30(432+480)=273.6.
$$

Redondeamos según la precisión de los supuestos: **unos 900 mosquitos en total, incluidos unos 270 Anopheles**.

## Rango y sensibilidad

| Capturas en cuatro noches | Pocas | Centrales | Muchas |
|---|---:|---:|---:|
| Interior | 171 | 432 | 864 |
| Exterior | 135 | 480 | 1260 |
| Total | 306 | 912 | 2124 |
| *Anopheles*, redondeados | 61 | 274 | 850 |

El rango aproximado es **300–2100 mosquitos totales y 60–850 Anopheles**. Es un rango de escenarios, no un intervalo de confianza ni una garantía de cobertura.

Para identificar el supuesto más influyente, variamos un parámetro a la vez y conservamos los demás en su valor central:

| Parámetro | Variación | Efecto sobre el total $\widehat N$ |
|---|---|---|
| Tasa exterior sin lluvia | De 5 a 20 | Aumenta de 672 a 1392 |
| Tasa interior sin lluvia | De 3 a 12 | Aumenta de 696 a 1344 |
| Horas de lluvia por noche | De 3 a 5 | Disminuye de 972 a 852 |

**La tasa exterior es el supuesto prioritario para contrastar**, entre los parámetros y rangos comparados: las capturas exteriores aportan aproximadamente el 53 % del total central. Para $N_A$, también influye la composición de las capturas: variar únicamente la proporción común $p$ de 0.20 a 0.40 cambia la estimación de aproximadamente 182 a 365 *Anopheles*.

## Alcance y transparencia

La estimación corresponde al diseño hipotético descrito; su comparación con otros muestreos requiere considerar método, horario y esfuerzo. Las tasas, el efecto de la lluvia y las proporciones de *Anopheles* son supuestos de Fermi, no resultados empíricos. Durante la preparación se consultaron metadatos descriptivos del archivo del estudio e información general sobre métodos de captura, pero no se abrió la tabla de capturas. Por ello, la estimación no se presenta como completamente ciega a las fuentes.
