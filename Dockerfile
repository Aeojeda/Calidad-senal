# =============================================================================
# Dockerfile — Análisis de Calidad de Señal
# Base: python:3.11-slim  |  Servidor: Gunicorn + Dash/Flask
# =============================================================================

FROM python:3.11-slim AS base

# Metadata
LABEL maintainer="proyecto-señal"
LABEL description="Dashboard de Análisis de Calidad de Señal — Dash + Plotly"

# Variables de entorno de producción
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ── Dependencias del sistema ──────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ── Directorio de trabajo ─────────────────────────────────────────────────────
WORKDIR /app

# ── Dependencias Python (capa separada para cache de Docker) ──────────────────
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ── Código fuente y datos ─────────────────────────────────────────────────────
COPY app.py .
COPY datos2.xlsx .

# ── Usuario no-root (buena práctica de seguridad) ────────────────────────────
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

# ── Puerto expuesto ───────────────────────────────────────────────────────────
EXPOSE 8050

# ── Health check ─────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8050/')" || exit 1

# ── Comando de inicio: Gunicorn WSGI ─────────────────────────────────────────
# workers = (2 × CPU) + 1  →  para Render Free Tier usamos 2
CMD ["gunicorn", \
     "--bind", "0.0.0.0:8050", \
     "--workers", "2", \
     "--threads", "4", \
     "--worker-class", "gthread", \
     "--timeout", "120", \
     "--keep-alive", "5", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "--log-level", "info", \
     "app:server"]
