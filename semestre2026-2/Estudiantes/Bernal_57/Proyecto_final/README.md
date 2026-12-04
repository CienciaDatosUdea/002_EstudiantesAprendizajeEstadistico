# Entregable Final — Mi Bitácora del Proyecto

En esta carpeta dejé organizados todos los archivos del proyecto en formato de bitácora personal, incluyendo el notebook único ejecutable de principio a fin y la **página web lista para publicar en GitHub Pages (`docs/`)**.

## Qué contiene `entregable/`

```text
entregable/
├── README.md                                  # Esta guía general y pasos para subir a GitHub Pages
├── EstimacionInicial_00/                      # Momento 1: Antes de ver los datos
│   ├── estimacion_inicial_resumen.md          # Mi estimación inicial en formato bitácora (≤ 2 páginas)
│   ├── 0_base_biologica_anopheles.md          # Notas biológicas previas
│   └── 1_estimacion.ipynb                     # Simulación Monte Carlo y análisis de sensibilidad
├── PlanAnalisis_01/                           # Momento 2: Mi plan y hoja de campo
│   ├── plan_analisis.md                       # Bitácora completa del plan y decisiones que cambié
│   ├── plan_analisis_sintesis.md              # Versión resumida (≤ 2 páginas)
│   └── hoja_de_campo.md                       # Hoja de campo propia y comparación con el INS
├── SintesisFinal_02/                          # Momento 3: Notebook único reproducible
│   ├── notebook_completo.ipynb                # Un solo notebook que corre de principio a fin (52 celdas)
│   ├── mapa_capturas_pacifico.html            # Mapa interactivo OpenStreetMap
│   └── declaracion_uso_ia.md                  # Bitácora cronológica de uso de IA y mis instrucciones
└── docs/                                      # Página web entregable lista para GitHub Pages (.github.io)
    ├── index.html                             # Página principal (reemplaza las diapositivas)
    ├── styles.css                             # Estilos con variables CSS de chart-palette (claro/oscuro)
    ├── mapa_capturas_pacifico.html            # Mapa interactivo embebido en la página
    ├── .nojekyll                              # Evita que Jekyll interfiera en GitHub Pages
    └── assets/
        ├── mosquito_log.png                   # Logo del proyecto
        └── charts/                            # 17 gráficas en alta resolución exportadas del notebook
```

---

## Cómo ver la página localmente antes de subirla

Desde la carpeta `entregable/docs/`:
```bash
python3 -m http.server 8000
```
Luego abre `http://localhost:8000` en tu navegador.

## Cómo subir la página a GitHub Pages (`<tu-usuario>.github.io`)

Tienes dos formas sencillas:

### Opción A — En tu repositorio de proyecto (ej. `https://<tu-usuario>.github.io/<nombre-repo>/`)
1. Crea un repositorio en GitHub (público) y sube el contenido de `entregable/` a la rama `main` (asegurándote de que la carpeta `docs/` quede en la raíz del repositorio).
2. En GitHub entra a **Settings → Pages → Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main` · **Folder:** `/docs`
   - Haz clic en **Save**. En ~1 minuto quedará publicada.

### Opción B — Directo en la raíz de tu sitio personal (`https://<tu-usuario>.github.io/`)
1. Crea (o usa) el repositorio llamado exactamente `<tu-usuario>.github.io`.
2. Sube el **contenido interior de `entregable/docs/`** (`index.html`, `styles.css`, `.nojekyll`, `mapa_capturas_pacifico.html` y `assets/`) a la raíz de la rama `main`.
3. GitHub Pages lo publica automáticamente en `https://<tu-usuario>.github.io/`.
