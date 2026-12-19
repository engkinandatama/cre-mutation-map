import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load model (placeholder - nanti kita isi setelah training berhasil)
# tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-100m-multi-species")
# model = AutoModelForSequenceClassification.from_pretrained("./results/final_model")

def predict(sequence):
    # Process sequence
    # return prediction
    return "Enhancer Activity Score: 0.85"

iface = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=5, label="Enter DNA Sequence (200bp)"),
    outputs=gr.Label(label="Prediction"),
    title="CRE Mutation Map",
    description="Predict regulatory variant effect"
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
