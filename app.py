import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image

model_name = "Salesforce/blip-vqa-base"

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForQuestionAnswering.from_pretrained(model_name)

def vqa(image, question):
    inputs = processor(image, question, return_tensors="pt")
    out = model.generate(**inputs)
    return processor.decode(out[0], skip_special_tokens=True)

gr.Interface(
    fn=vqa,
    inputs=[
        gr.Image(type="pil"),
        gr.Textbox(label="Ask a question")
    ],
    outputs="text"
).launch()
