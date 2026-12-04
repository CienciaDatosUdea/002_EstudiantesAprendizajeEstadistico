# Bitácora de Uso de Inteligencia Artificial

## 1. Herramientas utilizadas
- **Asistente de IA:** Gemini (Google) a través de **Antigravity CLI**.
- **Mi rol en todo el proyecto:** yo definí el rumbo del análisis, qué pruebas hacer, qué hipótesis mantener con cautela, qué gráficos aceptar o corregir y cómo plantear el modelado global. Usé la IA para acelerar la escritura de código, ejecutar validaciones, consultar referencias externas y estructurar la entrega final.

---

## 2. Fase 1 — Estimación inicial antes de abrir los datos
En esta primera etapa usé la IA únicamente como apoyo para revisar biología general de mosquitos *Anopheles* en ecosistemas húmedos neotropicales, poniendo la restricción estricta de **no consultar ni citar datos reales de la zona de estudio** para mantener una estimación limpia antes de abrir el archivo del INS:
- Revisión general de comportamiento del vector (vuelo, ciclo entre picaduras, actividad nocturna adentro vs. afuera de la casa).
- Ideas generales sobre cómo las lluvias, los animales domésticos y los mosquiteros/insecticidas pueden afectar las capturas.
- Apoyo en la codificación de la simulación Monte Carlo y del análisis de sensibilidad OAT en [`1_estimacion.ipynb`](1_estimacion.ipynb).

---

## 3. Línea cronológica de mis instrucciones y decisiones (Fases 2 y 3: EDA y Modelado Global)

A medida que avancé con los datos reales, fui dando instrucciones puntuales y corrigiendo el rumbo en cada paso:

1. **Revisar a fondo la simulación previa y las métricas del EDA:**
   - Pedí explicaciones claras sobre cómo funcionaba la simulación Monte Carlo, la distribución triangular en cada parámetro biológico y el diagrama de Tornado.
   - Al revisar la matriz de correlación de Spearman en Cheté, pregunté qué significaba Cheté dentro del dataset, cómo se define exactamente la **tasa de picadura (HBR)** y pedí comprobar en qué archivo oficial del INS estaba documentado el protocolo con cebo humano y 2 colectores (`occurrence.txt` y `eml.xml`).

2. **Proponer el mapa geográfico y el gráfico por localidad (y corregir lo que no funcionó):**
   - Sugerí aprovechar las coordenadas del dataset para incluir un mapa interactivo con zoom y además pedí añadir un gráfico de capturas totales por localidad.
   - Cuando vi que el mapa hecho con Plotly aparecía en blanco en el visor del notebook, le pedí cambiarlo a un mapa de **OpenStreetMap** donde sí pudiera acercarme y alejarme, quitar el panel duplicado de la derecha y eliminar el botón de zoom a Cheté por innecesario.

3. **Definir mi propia paleta visual y reglas de estilo (`chart-palette`):**
   - Le di las instrucciones exactas para crear una skill reutilizable (`.agents/skills/chart-palette/SKILL.md`) con tres colores principales, neutros sin negro ni blanco puros, soporte claro/oscuro y pruebas de contraste.
   - Definí mi estilo personal de cuadrícula discontinua (`--`) con `alpha=0.7` y ordené revisar todo el proyecto para aplicarlo de manera uniforme.
   - Probé tener todas las gráficas interactivas, pero al notar que el zoom interfería al leer el notebook, decidí dejar **únicamente el mapa OpenStreetMap como visualización interactiva** y todas las demás gráficas estáticas en Matplotlib.

4. **Indicar las pruebas específicas que quería en el EDA:**
   - Pedí analizar si las picaduras cambian según la **cercanía a la costa** o al ir más hacia el interior del país.
   - Solicité analizar las variables numéricas de **Coteje y Cheté** para entender por qué ahí se invierte el mosquito dominante.
   - Pedí hacer un análisis completo de **datos nulos y faltantes** (explícitos e implícitos).
   - Definí exactamente las **5 cohortes** cuyas distribuciones numéricas quería comparar: Global, Global aislando Cheté y Coteje, Cheté individual, Coteje individual, y Cheté + Coteje juntos.
   - Al notar que la tabla de contraste salía recortada (`...`) como DataFrame, pedí pasarla a una tabla Markdown completa y bien explicada.

5. **Dar las instrucciones para pasar de Cheté al modelado de todo el dataset:**
   - Al revisar los resultados iniciales con Cheté, concluí que **44 eventos eran muy pocos datos** para construir un modelo sólido, aunque servían como buena aproximación inicial. Por eso di la instrucción explícita de **mantener las conclusiones comparativas con Cheté, pero escalar el análisis y el modelado a todo el dataset (`879` eventos)**.
   - Para el modelo global, el enfoque se diseñó siguiendo mis criterios y razones:
     - **Por qué todo el dataset:** ganar poder estadístico (`20×` más eventos), capturar la estacionalidad mensual del Pacífico y tener un conjunto de prueba futuro de tamaño serio (`114` eventos en 2023 en vez de `6`).
     - **Por qué modelar tasa por `persona_horas` y luego escalar:** porque el equipo sí sabe cuántas noches y horas va a muestrear antes de salir, y estandarizar elimina el sesgo de duración.
     - **Por qué validar en orden temporal (`2021–2022` $\rightarrow$ `2023`) y sin fuga de datos:** porque las visitas a una misma vivienda se repiten en el tiempo; usar solo promedios y rezagos estrictamente pasados garantiza una prueba honesta de la próxima visita.
     - **Por qué comparar varios modelos y exigir intervalos de incertidumbre (`P10–P90`):** porque al equipo no le basta un número suelto; necesita un rango confiable para empacar viales y reservar laboratorio sin quedarse corto, y comprobar si un modelo realmente supera a la estimación inicial y a un baseline sencillo.

6. **Ejercer control científico, pedir contexto climático y armar la entrega web:**
   - Al ver las conclusiones sobre la distancia a la costa, frené la interpretación y pedí **dejar el posible gradiente ecológico únicamente como una hipótesis**, porque con pocas localidades interiores y sin datos de criaderos no hay evidencia suficiente para afirmarlo.
   - Pedí consultar registros históricos del **IDEAM** sobre temporadas de lluvias y periodos menos lluviosos en el Pacífico caucano (incluyendo La Niña `2020–2023`) para entender mejor la estacionalidad encontrada.
   - Pedí unificar la terminología eliminando referencias innecesarias y, finalmente, organizar todo el entregable en la carpeta `entregable/` (incluyendo un solo notebook ejecutable de principio a fin, los documentos en tono de bitácora personal y una **página web lista para GitHub Pages** en lugar de diapositivas, usando el logo de `resources/`).
