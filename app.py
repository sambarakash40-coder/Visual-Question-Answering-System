
import gradio as gr
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image

model_name = "Salesforce/blip-vqa-base"

print("Loading BLIP model...")

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForQuestionAnswering.from_pretrained(model_name)

print("Model loaded successfully!")

def vqa(image, question):
    if image is None:
        return "Please upload an image."
    if not question:
        return "Please enter a question."

    inputs = processor(
        image,
        question,
        return_tensors="pt"
    )

    out = model.generate(**inputs)

    return processor.decode(
        out[0],
        skip_special_tokens=True
    )

demo = gr.Interface(
    fn=vqa,
    inputs=[
        gr.Image(type="pil", label="Upload Image"),
        gr.Textbox(label="Ask a Question")
    ],
    outputs=gr.Textbox(label="Answer"),
    title="Visual Question Answering System",
    description="Upload an image and ask a question about it."
)

demo.launch(share=True)
