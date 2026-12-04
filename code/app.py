import streamlit as st
import torch
import numpy as np
from PIL import Image
import os
import sys
import cv2

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import project modules
from model.vit import create_vit_model
from data.transforms import get_transforms
from utils.config import get_fashion_mnist_config

# Set page config
st.set_page_config(page_title="Vision Transformer Demo", layout="wide")

@st.cache_resource
def load_model():
    """Load the trained Vision Transformer model"""
    # Get configuration
    config = get_fashion_mnist_config()
    
    # Ensure the model dimensions match the checkpoint
    config.model.hidden_dim = 512  # Match the checkpoint's dimension
    
    # Create model
    model = create_vit_model(config)
    
    # Load the saved weights
    model_path = "outputs/best_model.pth"
    if os.path.exists(model_path):
        # Import all potential custom classes from your config module
        from utils.config import Config, DataConfig, ModelConfig, TrainingConfig
        
        # Register all custom classes for safe loading
        torch.serialization.add_safe_globals([Config, DataConfig, ModelConfig, TrainingConfig])
        
        try:
            # Now load with weights_only=True for security
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            st.sidebar.success("Model loaded successfully!")
        except Exception as e:
            # If still encountering issues, fall back to weights_only=False with warning
            st.sidebar.warning("Secure loading failed. Falling back to standard loading.")
            st.sidebar.info("This is safe if you trust the source of the model file.")
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            st.sidebar.success("Model loaded successfully!")
    else:
        st.sidebar.error(f"Model file not found at {model_path}")
    
    # Set model to evaluation mode
    model.eval()
    
    return model

def convert_to_mnist_like(image):
    """Convert image to MNIST-like grayscale format"""
    # Convert to grayscale
    if image.mode != 'L':
        gray_img = image.convert('L')
    else:
        gray_img = image
    
    # Convert to numpy array
    img_array = np.array(gray_img)
    
    # Apply thresholding to make it more binary-like (similar to MNIST)
    # Gaussian blur for smoother results
    img_blur = cv2.GaussianBlur(img_array, (5, 5), 0)
    # Otsu's thresholding
    _, img_threshold = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Create a PIL image from the processed array
    mnist_like_image = Image.fromarray(img_threshold)
    
    return mnist_like_image

def preprocess_image(image):
    """Preprocess image for model input using the original working transformation"""
    # Convert to MNIST-like grayscale first
    mnist_like_image = convert_to_mnist_like(image)
    
    # Get transforms for test data (original working transformation)
    transform = get_transforms(dataset_name="fashion_mnist", split="test")
    
    # Apply transformations
    image_tensor = transform(mnist_like_image)
    
    # Add batch dimension
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor, mnist_like_image

def main():
    st.title("Vision Transformer Image Classifier")
    
    # Class names for Fashion MNIST
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                  'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    # Image input options
    st.subheader("Upload an image or take a photo")
    
    tab1, tab2 = st.tabs(["Upload Image", "Take Photo"])
    
    with tab1:
        uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])
        image_file = uploaded_file
    
    with tab2:
        camera_image = st.camera_input("Take a picture")
        if camera_image:
            image_file = camera_image
    
    # Process the image if available
    if image_file is not None:
        # Load the image
        image = Image.open(image_file).convert('RGB')
        
        # Create two columns for display
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            # Fix: Replace deprecated parameter
            st.image(image, use_container_width=True)
        
        # Preprocess image
        try:
            # Load model
            model = load_model()
            
            # Preprocess image
            image_tensor, mnist_like_image = preprocess_image(image)
            
            # Display processed image
            with col1:
                st.subheader("MNIST-like Processed Image")
                # Fix: Replace deprecated parameter
                st.image(mnist_like_image, use_container_width=True)
            
            # Get prediction
            with torch.no_grad():
                outputs = model(image_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                predicted_class = torch.argmax(probabilities).item()
            
            with col2:
                st.subheader("Prediction")
                st.success(f"Predicted Class: {class_names[predicted_class]}")
                
                # Display top-3 predictions
                st.subheader("Top 3 Predictions")
                top3_prob, top3_indices = torch.topk(probabilities, 3)
                
                # Create a bar chart for the top predictions
                chart_data = {
                    "Class": [class_names[idx] for idx in top3_indices],
                    "Probability": [prob.item() * 100 for prob in top3_prob]
                }
                
                st.bar_chart(
                    chart_data, 
                    x="Class", 
                    y="Probability",
                    height=300
                )
                
                # Display the probabilities as text as well
                for i in range(len(top3_indices)):
                    class_idx = top3_indices[i].item()
                    prob = top3_prob[i].item() * 100
                    st.write(f"{class_names[class_idx]}: {prob:.2f}%")
                
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")
            st.info("Make sure the model is properly loaded and the image format is supported.")
    
    # Information about the model
    with st.expander("About this model"):
        st.write("""
        This Vision Transformer (ViT) model was trained on the Fashion MNIST dataset, which contains 
        grayscale images of clothing items in 10 different categories.
        
        This app now uses MNIST-like image processing to:
        - Convert images to grayscale
        - Apply adaptive thresholding for better feature extraction
        
        For best results:
        - Use images with a clean background
        - Center the clothing item in the image
        - Use good lighting
        
        The model may struggle with complex backgrounds, unusual perspectives, or clothing items 
        that differ significantly from the training data.
        """)

if __name__ == "__main__":
    # Fix for torch.classes error
    # This tries to prevent Streamlit from inspecting torch.classes paths
    # by controlling how modules are imported for file watching
    import builtins
    original_import = builtins.__import__
    
    def custom_import(name, *args, **kwargs):
        module = original_import(name, *args, **kwargs)
        # Add a safe __path__ accessor for torch._classes to prevent errors
        if name == "torch._classes":
            if not hasattr(module, "__path__"):
                class SafePath:
                    @property
                    def _path(self):
                        return []
                module.__path__ = SafePath()
        return module
    
    # Apply the patch only if running directly
    if os.environ.get("STREAMLIT_PATCHED") != "1":
        os.environ["STREAMLIT_PATCHED"] = "1"
        builtins.__import__ = custom_import
        
    main()