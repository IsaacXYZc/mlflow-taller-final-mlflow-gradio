import mlflow
import argparse
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Función para parsear argumentos de línea de comandos
def parse_args():
    parser = argparse.ArgumentParser(description="Ejecutar el proyecto")
    parser.add_argument("--max_iter", type=int, default=100, help="Número máximo de iteraciones")
    parser.add_argument("--solver", type=str, default="liblinear", help="Algoritmo de optimización")
    parser.add_argument("--path", type=str, default="../data/winequality-white-prepared.csv", help="Ruta al archivo de entrenamiento")
    return parser.parse_args()

# mlflow.set_experiment("wine-quality_expe")
def main():
    args = parse_args()
    print(f"Parametros: {args}")


    # No llames set_experiment(); registra parámetros/artefactos en la run del entorno o crea una run nested:
    with mlflow.start_run() as run:
        # Log de los parámetros
        mlflow.log_param("max_iter", args.max_iter)
        mlflow.log_param("solver", args.solver)
        
        df = pd.read_csv(args.path)
        X = df.drop("higth_qualitty", axis=1)
        y = df["higth_qualitty"]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(max_iter=args.max_iter, solver=args.solver))
        ])
        
        pipe.fit(X_train, y_train)
        
        # Log del modelo
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            registered_model_name="wine_quality_model"
        )
        
        y_predict = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_predict)
        print("=" * 80)
        print(f"Modelo entrenado con exito")
        print(f"Precisión (Accuracy): {acc:.4f}")
        
        # Log de la métrica
        mlflow.log_metric("accuracy", acc)
        
        # Guardar los datos como artefactos
        # data = pd.DataFrame(data=df, columns=df.columns)
        # data.to_csv("winequality-white-prepared.csv", index=False)
    print("Run ID:", run.info.run_id)
    print("=" * 80)
        
if __name__ == "__main__":
    main()
        