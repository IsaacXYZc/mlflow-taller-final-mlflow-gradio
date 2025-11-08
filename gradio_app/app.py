import gradio as gr
import mlflow_provider as mlf
import pandas as pd

REGISTERED_MODEL_NAME = "wine_quality_model"
AVAILABLE_MODELS = mlf.get_available_models(REGISTERED_MODEL_NAME)


def load_models_options():
    AVAILABLE_MODELS = mlf.get_available_models(REGISTERED_MODEL_NAME)
    print("Modelos disponibles:", AVAILABLE_MODELS)
    
    model_labels = [model["label"] for model in AVAILABLE_MODELS]
    return model_labels


def get_model_from_label(model_label):
    # buscar el nombre y la versión del modelo con ese label
    if model_label is None:
        # si no se especificó ningún modelo, se carga el modelo de producción
        model = mlf.load_model(REGISTERED_MODEL_NAME, version="Production")
    else:
        selected_model_info = next((m for m in AVAILABLE_MODELS if m["label"] == model_label), None)
        if not selected_model_info:
                raise ValueError(f"No se encontró un modelo con la etiqueta '{model_label}'")
        model = mlf.load_model(
            selected_model_info['name'],
            selected_model_info['version']
        )
    return model

def individual_prediction(*features, model_label):
    model = get_model_from_label(model_label)
    predict = model.predict([features])
    return ("Vino de alta calidad [higth_quality: 1]" if predict[0]==1 else "Vino de baja calidad [higth_quality: 0]")

def batch_prediction_text(text_input, model_label):
    model = get_model_from_label(model_label)
    rows = text_input.split("\n")
    data = []
    for row in rows:
        # detectar si estan separados por comas o punto y coma
        if row == "":
            continue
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
    
    output = df.copy()
    output.insert(0, "high_quality prediction",["Yes" if y_predict[i]==1 else "No" for i in range(len(y_predict))])


    return output

def batch_prediction_csv(input_csv, model_label):
    model = get_model_from_label(model_label)
    df = pd.read_csv(input_csv.name)
    y_predict = model.predict(df)
        
    output = df.copy()
    output.insert(0, "high_quality prediction",["Yes" if y_predict[i]==1 else "No" for i in range(len(y_predict))])


    return output
    
    
feature_names = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol"
]
 

with gr.Blocks() as demo:
    gr.Markdown("# Predicción de calidad de vino")
    
    model_dropdown = gr.Dropdown(choices=load_models_options(), label="Seleccione modelo", value=None, interactive=True)
    with gr.Tab("Ingresar datos manualmente"):
        with gr.Row(scale=1):
            inputs = [gr.Number(label=f, scale=0, min_width=160) for f in feature_names]
    
            
        with gr.Column(scale=1):
            output = gr.Textbox(label="Predicción", placeholder="Resultado aqui...", lines=1, interactive=False)
        
        # Botón de entrenamiento
        button_predict = gr.Button("Predecir")
        
        button_predict.click( individual_prediction, inputs=[*inputs, model_dropdown], outputs=output)
    
    with gr.Tab("Ingresar datos como texto"):
        text_input = gr.Textbox(
            label="Ingrese el texto a predecir: \n[fixed acidity;volatile acidity;citric acid;residual sugar;chlorides;free sulfur dioxide;total sulfur dioxide;density;pH;sulphates;alcohol]",
            lines=5, 
            placeholder="ej: 7;0.27;0.36;20.7;0.045;45;170;1.001;3;0.45;8.8",
            max_lines=8
        )
        output = gr.DataFrame(label="Predicción",max_chars=10, wrap=True, interactive=False)
        
        button_predict = gr.Button("Predecir")
        
        button_predict.click(batch_prediction_text, inputs=[text_input, model_dropdown], outputs=output)
    
    with gr.Tab("Ingresar datos como csv"):
        file_input = gr.File(label="Sube archivo CSV con datos de vinos")
        output = gr.DataFrame(label="Predicción",max_chars=10, wrap=True, interactive=False)
        
        button_predict = gr.Button("Predecir")
        
        button_predict.click(batch_prediction_csv, inputs=[file_input, model_dropdown], outputs=output)

   
    
if __name__ == "__main__":
    demo.launch()