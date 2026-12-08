FROM python:3.11-slim

# Pas de fichiers .pyc, et des logs affichés tout de suite dans `docker logs`
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Les dépendances d'abord : tant que requirements.txt ne change pas,
# Docker réutilise cette couche et le build suivant prend quelques secondes
COPY requirements.txt .
# Les suites de tests embarquées par scipy, pandas et scikit-learn pèsent ~120 Mo
# et ne servent pas à l'exécution : on les retire dans la même couche que l'installation
# (supprimées dans une couche suivante, elles resteraient dans l'image)
RUN pip install --no-cache-dir -r requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name tests -prune -exec rm -rf {} +

# Puis le code et le modèle, qui changent plus souvent
COPY app/ app/
COPY model/ model/

# Le service ne tourne pas en root ; il doit pouvoir écrire dans logs/ (tâche 4)
RUN useradd --create-home appuser \
    && mkdir logs \
    && chown appuser:appuser logs
USER appuser

EXPOSE 8000

# python:3.11-slim n'a pas curl : on interroge /health avec Python.
# urlopen lève une erreur si la réponse n'est pas un 2xx, donc code de sortie ≠ 0.
# --start-period laisse le temps au lifespan de charger le modèle.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]

# 0.0.0.0 : écouter sur toutes les interfaces, sinon l'API est injoignable depuis l'hôte
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
