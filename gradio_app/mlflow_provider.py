import mlflow
from mlflow.tracking import MlflowClient

_mlflow_client = MlflowClient()

def load_model(model_name: str, version: str = None):
    # Cargar el modelo registrado en la etapa "Production"
    model_uri = f"models:/{model_name}/{version}"
    
    # Opcion B: con la nueva versión de mlflow
    # model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@Production")
    model = mlflow.sklearn.load_model(model_uri)
    
    return model

def _get_metrics_for_run(run_id):
    try:
        run = _mlflow_client.get_run(run_id)
        return dict(run.data.metrics)
    except Exception:
        return {}
    
def get_available_models(model_name: str = "wine_quality_model"):
    # filtrar solo los datos que nos interesan (nombre, version, metricas 
    available_models = []

    versions = _mlflow_client.search_model_versions(f"name='{model_name}'")
    for version in versions:
        metrics = _get_metrics_for_run(version.run_id)  
        label = f"{version.name} v{version.version} [{version.current_stage.upper()}] - 📈{metrics} - 🔎{version.params}"
        available_models.append({
            "name": version.name,
            "label": label,
            "version": version.version,
            "metrics": metrics,
            "run_id": version.run_id,
            "params": version.params,
            "stage": version.current_stage,
        })
    return available_models

def save_explanation_as_artifact(entry_data, explanation: str):
    mlflow.set_experiment("winequality-experiment-gemini-explanations")
    with mlflow.start_run(run_name="winequality-prediction-explanation") as run:
        text = f"Input Data: {entry_data}\n\nExplanation: {explanation}"
        mlflow.log_text(text, "explanation.txt")
    return True
    
    
if __name__ == "__main__":
    print("*"*100)
    print(get_available_models())
    print("*"*100)
    model = load_model("wine_quality_model", "production")
    print(model)