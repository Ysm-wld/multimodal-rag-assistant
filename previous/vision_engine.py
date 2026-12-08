from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# Load model once to avoid reloading on every request (Global cache)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def analyze_image(image_file, user_prompt="describe this image"):
    """
    Generates a caption or answers a question about the image.
    """
    raw_image = Image.open(image_file).convert('RGB')
    
    # Conditional generation: If the user asks a question, we feed it into the model
    # If just a description is needed, we usually don't provide text, but BLIP is flexible.
    
    if "describe" in user_prompt.lower() or user_prompt.strip() == "":
        # Standard Captioning
        inputs = processor(raw_image, return_tensors="pt")
    else:
        # Visual Question Answering (VQA)
        inputs = processor(raw_image, user_prompt, return_tensors="pt")

    out = model.generate(**inputs)
    response = processor.decode(out[0], skip_special_tokens=True)
    
    return response