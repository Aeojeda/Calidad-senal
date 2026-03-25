# 📡 Análisis de Calidad de Señal — Dashboard Interactivo

> Dashboard desarrollado con **Dash + Plotly**, containerizado con **Docker** y desplegado en **Render**.

---

## 📋 Contenido del Dashboard

| Tab | Contenido |
|-----|-----------|
| 📊 **EDA** | Introducción · Inspección · Estadísticas descriptivas · Balance de clases · Distribuciones (Histograma / Boxplot / Violin) · Dispersión interactiva · Categóricas vs Target · Correlaciones (Pearson + V de Cramér) · Outliers · Importancia de variables |
| 🎯 **Clasificación** | Naive Bayes · K-NN · Logistic L1/L2 · Random Forest · SVM · XGBoost — Matriz de Confusión · Curvas ROC · Radar de métricas · Comparación global |
| 📈 **Regresión** | K-NN · Regresión Lineal · Ridge — Real vs Predicho · ACF Residuos · Histograma + Normal teórica · Residuos vs Ajustados |

---

## 🗂 Estructura del Proyecto

```
proyecto/
├── app.py              ← Aplicación Dash principal
├── datos2.xlsx         ← Dataset (200 obs · 10 variables)
├── requirements.txt    ← Dependencias Python (versiones fijadas)
├── Dockerfile          ← Imagen Docker de producción
├── docker-compose.yml  ← Orquestación local
├── render.yaml         ← Configuración de despliegue en Render
├── .dockerignore       ← Exclusiones del build Docker
└── .gitignore          ← Exclusiones de Git
```

---

## 🚀 Opción 1 — Ejecución Local (sin Docker)

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar
python app.py

# 3. Abrir en el navegador
# http://localhost:8050
```

---

## 🐳 Opción 2 — Docker Local

### Prerrequisitos
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado y corriendo.

```bash
# Construir la imagen
docker build -t calidad-senal .

# Correr el contenedor
docker run -p 8050:8050 calidad-senal

# O con docker compose (recomendado)
docker compose up --build

# Abrir en el navegador
# http://localhost:8050
```

### Comandos útiles

```bash
docker compose up -d          # Modo background
docker compose logs -f        # Ver logs en tiempo real
docker compose down           # Detener
docker compose ps             # Ver estado
```

---

## ☁️ Opción 3 — Despliegue en Render (link público)

### Paso 1 — Subir el código a GitHub

```bash
# Inicializar repositorio
git init
git add .
git commit -m "feat: dashboard calidad de señal"

# Crear repositorio en github.com y luego:
git remote add origin https://github.com/TU_USUARIO/calidad-senal.git
git branch -M main
git push -u origin main
```

### Paso 2 — Conectar con Render

1. Ir a **[render.com](https://render.com)** → `New +` → **Web Service**
2. Conectar tu cuenta de **GitHub**
3. Seleccionar el repositorio `calidad-senal`
4. Render detecta automáticamente el `Dockerfile` y el `render.yaml`
5. Configurar:
   - **Name:** `calidad-senal-dashboard`
   - **Region:** `Oregon (US West)`
   - **Plan:** `Free`
6. Click **Create Web Service**

### Paso 3 — Esperar el despliegue

El primer build toma ~3-5 minutos. Render mostrará el link:

```
https://calidad-senal-dashboard.onrender.com
```

> ⚠️ **Nota Free Tier:** El servicio se "duerme" tras 15 min de inactividad.  
> El primer request tarda ~30s en "despertar". Para el profesor, abre el link  
> unos minutos antes de la presentación.

---

## 🔧 Arquitectura Técnica

```
Browser
   │  HTTP
   ▼
Gunicorn (WSGI)          ← 2 workers × 4 threads
   │
   ▼
Flask / Dash App         ← app.py
   │
   ├── Plotly (figuras)
   ├── scikit-learn (modelos)
   ├── scipy / numpy / pandas
   └── datos2.xlsx
```

| Componente | Tecnología |
|------------|------------|
| Framework  | Dash 2.18 + Flask |
| Servidor   | Gunicorn 21.2 (gthread) |
| Visualización | Plotly 5.24 |
| ML         | scikit-learn 1.5 + XGBoost 2.1 |
| Container  | Docker (python:3.11-slim) |
| Deploy     | Render.com |

---

## 📦 Variables de Entorno

| Variable | Valor | Descripción |
|----------|-------|-------------|
| `PYTHONUNBUFFERED` | `1` | Logs en tiempo real |
| `DASH_DEBUG` | `false` | Modo producción |

---

## 👤 Autor

Proyecto de visualización y modelado predictivo — 2026
