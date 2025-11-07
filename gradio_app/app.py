import gradio as gr
import mlflow
import pandas as pd

REGISTERED_MODEL_NAME = "wine_quality_model"

def load_production_model():
    # Cargar el modelo registrado en la etapa "Production"
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/Production"
    
    # Opcion B: con la nueva versión de mlflow
    # model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@Production")
    print(model_uri)
    model = mlflow.sklearn.load_model(model_uri)
    print(model)
    return model
 
model = load_production_model()

def individual_prediction(*features):
    predict = model.predict([features])
    return ("Vino de alta calidad [higth_quality: 1]" if predict[0]==1 else "Vino de baja calidad [higth_quality: 0]")

def batch_prediction_text(text_input):
    rows = text_input.split("\n")
    data = []
    for row in rows:
        # detectar si estan separados por comas o punto y coma
        if ";" in row:
            values = [float(x.strip()) for x in row.split(";")]
        else:
            values = [float(x.strip()) for x in row.split(",")]
        if len(values) == len(feature_names):
            data.append(values)
        elif len(values) > len(feature_names):
            data.append(values[:len(feature_names)])
            
        

    df = pd.DataFrame(data, columns=feature_names)
    
    y_predict = model.predict(df)
    
    result = ""
    for i in range(len(y_predict)):
        result += f"higth_quality: { "Yes" if y_predict[i]==1 else "No"} \n"
    return result

def batch_prediction_csv(input_csv):
    df = pd.read_csv(input_csv.name)
    y_predict = model.predict(df)
    
    result = ""
    for i in range(len(y_predict)):
        result += f"higth_quality: { "Yes" if y_predict[i]==1 else "No"} \n"
    return result
    
    
feature_names = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol"
]


with gr.Blocks() as demo:
    gr.Markdown("# Predicción de calidad de vino")
    with gr.Tab("Ingresar datos manualmente"):
        with gr.Row(scale=1):
            inputs = [gr.Number(label=f, scale=0, min_width=160) for f in feature_names]
    
            
        with gr.Column(scale=1):
            output = gr.Textbox(label="Predicción", placeholder="Resultado aqui...", lines=1, interactive=False)
        
        # Botón de entrenamiento
        button_predict = gr.Button("Predecir")
        
        button_predict.click( individual_prediction, inputs=inputs, outputs=output)
    
    with gr.Tab("Ingresar datos como texto"):
        text_input = gr.Textbox(
            label="Ingrese el texto a predecir: \n[fixed acidity;volatile acidity;citric acid;residual sugar;chlorides;free sulfur dioxide;total sulfur dioxide;density;pH;sulphates;alcohol]",
            lines=5, 
            placeholder="ej: 7;0.27;0.36;20.7;0.045;45;170;1.001;3;0.45;8.8"
        )
        output = gr.Textbox(label="Predicción", placeholder="Resultado aqui...", lines=10, interactive=False)
        
        button_predict = gr.Button("Predecir")
        
        button_predict.click(batch_prediction_text, inputs=text_input, outputs=output)
    
    with gr.Tab("Ingresar datos como csv"):
        file_input = gr.File(label="Sube archivo CSV con datos de vinos")
        output = gr.Textbox(label="Predicción", placeholder="Resultado aqui...", lines=10, interactive=False)
        
        button_predict = gr.Button("Predecir")
        
        button_predict.click(batch_prediction_csv, inputs=file_input, outputs=output)


if __name__ == "__main__":
    demo.launch()