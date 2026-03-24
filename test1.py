from PIL import Image, ImageEnhance
import os

def resize_to_a4(image_path, output_path, dpi=300, enhance=True):
    """
    Resize and enhance an image to A4 dimensions.
    
    Parameters:
    - image_path: Path to the input image
    - output_path: Path to save the resized image
    - dpi: Resolution in dots per inch (300 is standard for printing)
    - enhance: Whether to enhance contrast and sharpness
    """
    
    # A4 dimensions in inches at 300 DPI
    a4_width = 8.27  # inches
    a4_height = 11.69  # inches
    
    # Convert to pixels at specified DPI
    a4_width_px = int(a4_width * dpi)
    a4_height_px = int(a4_height * dpi)
    
    try:
        # Open the image
        img = Image.open(image_path)
        print(f"Original image size: {img.size}")
        
        # Convert to RGB if necessary (for JPEG compatibility)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize to A4 dimensions while maintaining aspect ratio
        # Use LANCZOS for high-quality downsampling
        img.thumbnail((a4_width_px, a4_height_px), Image.Resampling.LANCZOS)
        
        # Create a new A4-sized image with white background
        a4_img = Image.new('RGB', (a4_width_px, a4_height_px), color='white')
        
        # Calculate position to center the resized image
        x = (a4_width_px - img.width) // 2
        y = (a4_height_px - img.height) // 2
        
        # Paste the resized image onto the A4 canvas
        a4_img.paste(img, (x, y))
        
        # Enhance the image if requested
        if enhance:
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(a4_img)
            a4_img = enhancer.enhance(1.2)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(a4_img)
            a4_img = enhancer.enhance(1.1)
        
        # Save with high quality
        a4_img.save(output_path, quality=95, dpi=(dpi, dpi))
        print(f"✓ Image saved to: {output_path}")
        print(f"✓ A4 dimensions: {a4_width_px}x{a4_height_px} pixels ({dpi} DPI)")
        print(f"✓ File size: {os.path.getsize(output_path) / 1024:.2f} KB")
        
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
    except Exception as e:
        print(f"Error: {str(e)}")


# Example usage
if __name__ == "__main__":
    # Replace 'form.jpg' with your actual image filename
    input_image = "input.jpg"
    output_image = "form_a4.jpg"
    
    resize_to_a4(input_image, output_image, dpi=300, enhance=True)