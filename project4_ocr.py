import cv2
import pytesseract
from PIL import Image
import numpy as np

# ================== CONFIGURATION ==================
# If you are on Windows, uncomment and set the correct Tesseract path
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

print("🤖 DecodeLabs - Project 4: Optical Character Recognition (OCR)")
print("=" * 70)

# ================== IMAGE PREPROCESSING FUNCTION ==================
def preprocess_image(image_path):
    """
    Preprocesses the input image for better OCR accuracy.
    Steps: Grayscale conversion, Gaussian Blur, Adaptive Thresholding.
    """
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")
    
    # Step 1: Convert to Grayscale (Remove color, keep intensity)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Step 2: Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Step 3: Adaptive Thresholding to create binary image
    thresh = cv2.adaptiveThreshold(blurred, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    return img, thresh


# ================== MAIN OCR FUNCTION ==================
def perform_ocr(image_path):
    """
    Performs OCR on the given image with preprocessing and displays results.
    """
    try:
        # Preprocess the image
        original, processed = preprocess_image(image_path)
        
        # Perform OCR using Tesseract with different PSM modes
        custom_config = r'--oem 3 --psm 3'           # Fully automatic mode
        text = pytesseract.image_to_string(processed, config=custom_config)
        
        # Try PSM 6 for better results on uniform text blocks
        text_psm6 = pytesseract.image_to_string(processed, config=r'--oem 3 --psm 6')
        
        # Choose the better result (longer text)
        final_text = text if len(text.strip()) > len(text_psm6.strip()) else text_psm6
        
        # Display Results
        print("\n✅ OCR PROCESS COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print("📄 EXTRACTED TEXT:")
        print("=" * 70)
        print(final_text.strip())
        
        # Draw bounding boxes on detected text (for visual confirmation)
        boxes = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT)
        for i in range(len(boxes['text'])):
            if int(boxes['conf'][i]) > 60:  # Only show boxes with confidence > 60%
                (x, y, w, h) = (boxes['left'][i], boxes['top'][i], 
                               boxes['width'][i], boxes['height'][i])
                cv2.rectangle(original, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Save the output image with bounding boxes
        cv2.imwrite("ocr_result_with_boxes.jpg", original)
        print("\n📸 Output image with bounding boxes saved as: 'ocr_result_with_boxes.jpg'")
        
    except Exception as e:
        print(f"❌ Error occurred: {e}")


# ================== MAIN EXECUTION ==================
if __name__ == "__main__":
    print("Enter the path of the image you want to process (e.g., invoice.jpg)")
    image_path = input("Image Path: ").strip()
    
    if image_path:
        perform_ocr(image_path)
    else:
        print("❌ Please provide a valid image path!")