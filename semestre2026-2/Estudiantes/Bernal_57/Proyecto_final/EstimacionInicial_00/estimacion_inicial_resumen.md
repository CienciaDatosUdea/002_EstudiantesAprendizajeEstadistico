# Bitácora 00 — Estimación Inicial Antes de Ver los Datos

Antes de abrir cualquier base de datos real, me senté a pensar en la pregunta práctica del equipo: **si vamos cuatro noches a Cheté en temporada de lluvias, ¿cuántos mosquitos *Anopheles* vamos a traer?** De esa respuesta dependía cuántos frascos empacar, cuánta sílica gel llevar y cuántas horas de laboratorio apartar.

El código de esta simulación está en [`1_estimacion.ipynb`](1_estimacion.ipynb) y las notas biológicas previas en [`0_base_biologica_anopheles.md`](0_base_biologica_anopheles.md).

---

## 1. Cómo planteé el escenario

Imaginé una salida realista para un equipo pequeño:
- **3 viviendas por noche durante 4 noches** (`12 casas-noche` en total), con **2 colectores por casa**: uno adentro (intradomicilio) y otro afuera (peridomicilio).
- **Jornada de 6 horas por noche (`18:00` a `00:00 h`)**, pensando en concentrar el esfuerzo en las primeras horas de la noche y evitar fatiga extrema.
- Como la actividad de los mosquitos cambia a lo largo de las 12 horas de oscuridad, representé el reparto horario con dos curvas suaves (distribuciones Beta):
  - **Afuera de la casa (peridomicilio):** pico más temprano (~20:24 h), por lo que en 6 horas cubriríamos **`89.06%`** de la actividad.
  - **Adentro de la casa (intradomicilio):** pico algo más tarde (~22:48 h), cubriendo **`65.62%`** en esas 6 horas.

Con eso armé una fórmula sencilla para el total capturado:

$$\text{Total} = 12 \cdot N_{\text{local}} \cdot \theta \cdot \big(p_{\text{peri}} \cdot 0.8906 + p_{\text{intra}} \cdot 0.6562\big)$$

## 2. Los supuestos que puse a prueba

Como todavía no tenía datos reales, no quise fijar un único número para la biología del mosquito. A cada uno de los cuatro factores inciertos le asigné un rango con **mínimo, valor más probable y máximo** (distribución triangular):

| Qué representa | Mínimo | Más probable | Máximo | Por qué elegí este rango |
| :--- | :---: | :---: | :---: | :--- |
| **Mosquitos cerca de cada casa (`N_local`)** | 200 | 500 | 1200 | Hembras en el radio de atracción (50–100 m), favorecidas por lluvias y cercanía al río. |
| **Fracción buscando sangre esa noche (`theta`)** | 0.25 | 0.35 | 0.50 | Si el ciclo entre picaduras dura de 2 a 4 días, cada noche sale a picar entre un cuarto y la mitad. |
| **Eficiencia afuera (`p_peri`)** | 0.04 | 0.10 | 0.18 | Proporción que llega al cebo humano al aire libre y se logra aspirar. |
| **Eficiencia adentro (`p_intra`)** | 0.02 | 0.06 | 0.12 | Algo menor adentro por paredes, puertas y posible efecto repelente de mosquiteros o insecticidas. |

## 3. Mi cifra inicial, el rango y lo que empacaría

Corrí `100,000` escenarios combinando al azar los cuatro rangos (simulación Monte Carlo):
- **Número esperado (mediana `P50`):** **`359` mosquitos** en las 4 noches (si uso solo los valores más probables da `270`; la tasa equivalente es de **`1.25 mosquitos por persona-hora`**).
- **Rango razonable (`P5` a `P95`):** entre **`169` y `697` mosquitos**.
- **Logística que sugerí antes de viajar:** llevar **`400` viales** para el escenario esperado y **`750` viales** de respaldo (`P95`, poniendo 1 a 2 mosquitos por tubo para no dañar alas ni escamas), al menos **`1.5 kg` de sílica gel** por la humedad alta, y reservar entre **`18` y `30` horas de laboratorio** (hasta `58` horas en un escenario alto).

## 4. El supuesto que más mueve el resultado

Al mover un solo parámetro a la vez de su mínimo a su máximo (análisis de sensibilidad), vi claramente cuál es el punto más delicado:
1. **`N_local` (cuántos mosquitos rondan cada casa):** mueve el total en **`539` mosquitos** (de `108` a `647`). Es lo primero que necesito contrastar cuando vea datos reales.
2. **`p_peri` (eficiencia afuera):** mueve el total en **`262` mosquitos**.
3. **`theta` (frecuencia de picadura):** mueve **`193` mosquitos**.
4. **`p_intra` (eficiencia adentro):** mueve **`138` mosquitos**.
