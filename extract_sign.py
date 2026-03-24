import cv2
import numpy as np
from PIL import Image

def remove_background(image_path, output_path):
    """
    Remove background from an image, keeping the foreground content.
    Works best for images with contrasting foreground (like signatures/text).
    """
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply threshold to create a binary image
    # Adjust the threshold value (127) if needed based on your image
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    # Optional: Apply morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Create alpha channel from the binary mask
    alpha = binary
    
    # Convert original image to BGRA
    b, g, r = cv2.split(img)
    result = cv2.merge([b, g, r, alpha])
    
    # Save the result
    cv2.imwrite(output_path, result)
    print(f"Image saved to {output_path}")

def remove_background_with_rembg(image_path, output_path):
    """
    Alternative method using rembg library (more advanced).
    Install with: pip install rembg pillow
    """
    try:
        from rembg import remove
        from PIL import Image
        
        input_img = Image.open(image_path)
        output_img = remove(input_img)
        output_img.save(output_path)
        print(f"Image saved to {output_path} using rembg")
    except ImportError:
        print("rembg not installed. Install with: pip install rembg pillow")

if __name__ == "__main__":
    # Change these paths to your image file
    input_image = "input_image.jpeg"
    output_image = "output_image.jpeg"
    
    # Method 1: Using OpenCV threshold (simple, no extra dependencies)
    remove_background(input_image, output_image)
    
    # Method 2: Uncomment to use rembg (better results, requires installation)
    # remove_background_with_rembg(input_image, output_image)