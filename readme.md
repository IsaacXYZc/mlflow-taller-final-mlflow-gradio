1. Entrenar el modelo con `mlflow run .\project --experiment-name=winequality-experiment -P max_iter=900 -P solver=liblinear`
2. Copiar el contenido de `.env.example` a `.env`.
2. Ejecutar la interfaz de gradio con `python gradio_app/app.py`
3. (Opcional para ver los experimentos) Abrir la interfaz de mlflow con `mlflow ui`

## Evidencias en el folder de `capturas`