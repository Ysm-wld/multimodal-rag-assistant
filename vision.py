import base64
from io import BytesIO
from PIL import Image
from langchain_community.llms import Ollama

def process_image(image_file):
    """
    Converts a Streamlit uploaded file (BytesIO) into the format LLaVA expects.
    """
    # Convert BytesIO to PIL Image
    img = Image.open(image_file)
    
    # Convert PIL Image to Base64 string for the model
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return img_str

def get_vision_response(user_question, image_file, model_name="llava"):
    """
    Sends image + text to the LLaVA model via LangChain/Ollama.
    """
    # 1. Initialize the Multimodal LLM
    llm = Ollama(model=model_name)
    
    # 2. Process the image
    image_b64 = process_image(image_file)
    
    # 3. Bind the image data to the model call
    # LLaVA via Ollama expects the image as a 'images' list in the bind method
    llm_with_image = llm.bind(images=[image_b64])
    
    # 4. Invoke the model
    try:
        response = llm_with_image.invoke(user_question)
        return response
    except Exception as e:
        return f"Error processing image: {str(e)}"