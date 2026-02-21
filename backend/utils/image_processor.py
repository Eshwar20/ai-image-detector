import cv2
import numpy as np
from PIL import Image
import io

# ============================================
# PURPOSE: Prepare images for analysis
# This is like a PREP KITCHEN - we take raw ingredients (image)
# and prepare them in standard ways for analysis
# ============================================

class ImageProcessor:
    """
    A helper class that prepares images for analysis.
    Think of it as a kitchen prep station.
    """
    
    # Standard size we'll analyze images at
    # (Smaller = faster, but less detail. 224x224 is standard for AI models)
    STANDARD_SIZE = (224, 224)
    
    # For texture analysis, we look at patches (small tiles)
    # Divides image into 16x16 pixel patches to analyze texture
    PATCH_SIZE = 16
    
    @staticmethod
    def load_image_from_bytes(image_bytes):
        """
        INPUT: Raw image data (bytes) from file upload
        OUTPUT: PIL Image object (ready to work with)
        
        WHY: When user uploads image, it comes as bytes.
        We need to convert it to PIL Image for processing.
        
        ANALOGY: Like unpacking a gift - converting shipping format
        to usable format.
        """
        try:
            # Open image from bytes stream
            # io.BytesIO = convert bytes to file-like object
            image = Image.open(io.BytesIO(image_bytes))
            
            # If image is RGBA (has transparency), convert to RGB
            # WHY: Some analyses need 3 channels, not 4
            if image.mode in ('RGBA', 'LA', 'P'):
                image = image.convert('RGB')
            
            return image
        
        except Exception as e:
            raise ValueError(f"Failed to load image: {str(e)}")
    
    @staticmethod
    def resize_image(image, size=None):
        """
        INPUT: PIL Image, optional size tuple (width, height)
        OUTPUT: Resized PIL Image
        
        WHY: AI models expect fixed-size input (like a standardized form).
        Different images have different sizes. We resize to 224x224.
        
        ANALOGY: Like fitting different size photos into a standard frame.
        """
        if size is None:
            size = ImageProcessor.STANDARD_SIZE
        
        # Resize image to exact size
        # Image.LANCZOS = high-quality resizing (smooth, not pixelated)
        resized = image.resize(size, Image.LANCZOS)
        
        return resized
    
    @staticmethod
    def image_to_numpy(image):
        """
        INPUT: PIL Image
        OUTPUT: NumPy array (mathematical format)
        
        WHY: Deep learning uses NumPy arrays (like matrices in math).
        We need to convert PIL → NumPy for model.
        
        ANALOGY: Like converting a photo to numbers a calculator can use.
        """
        # Convert PIL Image to NumPy array
        # This creates a 3D array: [height, width, 3 channels (RGB)]
        # Example: (224, 224, 3) = 224x224 image with R, G, B values
        numpy_array = np.array(image)
        
        return numpy_array
    
    @staticmethod
    def numpy_to_image(numpy_array):
        """
        INPUT: NumPy array
        OUTPUT: PIL Image
        
        WHY: After analysis, we might need to convert back to image
        for display or further processing.
        
        ANALOGY: Reverse of image_to_numpy. Converting numbers back to photo.
        """
        # Ensure values are in 0-255 range (standard for images)
        numpy_array = np.clip(numpy_array, 0, 255).astype(np.uint8)
        
        # Convert NumPy array to PIL Image
        image = Image.fromarray(numpy_array)
        
        return image
    
    @staticmethod
    def normalize_image(numpy_array):
        """
        INPUT: NumPy array with pixel values 0-255
        OUTPUT: Normalized array with values 0-1 (or mean-centered)
        
        WHY: Neural networks work better with normalized values.
        0-255 is raw; 0-1 is easier for math operations.
        
        ANALOGY: Like converting temperature from Celsius to a 0-1 scale
        so comparisons are fair.
        """
        # Convert to float first (so we can have decimals)
        normalized = numpy_array.astype(np.float32) / 255.0
        
        # Optional: Normalize using ImageNet mean/std
        # WHY: ViT/EfficientNet models were trained on ImageNet,
        # which uses these specific values
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        # Apply normalization: (pixel - mean) / std
        normalized = (normalized - mean) / std
        
        return normalized
    
    @staticmethod
    def convert_to_opencv(pil_image):
        """
        INPUT: PIL Image
        OUTPUT: OpenCV format (BGR instead of RGB)
        
        WHY: PIL uses RGB order; OpenCV uses BGR.
        Some analysis tools need OpenCV format.
        
        ANALOGY: Different software uses different color order.
        PIL: Red-Green-Blue
        OpenCV: Blue-Green-Red (reversed)
        """
        # Convert PIL to NumPy
        numpy_array = np.array(pil_image)
        
        # Convert RGB to BGR (OpenCV uses BGR)
        # [:, :, ::-1] = flip the color channels
        opencv_image = numpy_array[:, :, ::-1]
        
        return opencv_image
    
    @staticmethod
    def get_image_patches(numpy_array, patch_size=None):
        """
        INPUT: Full image as NumPy array
        OUTPUT: List of small patches (tiles)
        
        WHY: Instead of analyzing whole image at once,
        we divide into 16x16 patches for detailed texture analysis.
        
        ANALOGY: Like analyzing a painting by looking at 16x16 inch tiles
        instead of the whole painting.
        
        EXAMPLE OUTPUT:
        If image is 224x224, we get (224/16) * (224/16) = 196 patches
        Each patch is 16x16 pixels
        """
        if patch_size is None:
            patch_size = ImageProcessor.PATCH_SIZE
        
        patches = []
        height, width = numpy_array.shape[:2]
        
        # Loop through image in patch_size steps
        for i in range(0, height - patch_size + 1, patch_size):
            for j in range(0, width - patch_size + 1, patch_size):
                # Extract patch from position (i, j) to (i+patch_size, j+patch_size)
                patch = numpy_array[i:i+patch_size, j:j+patch_size]
                patches.append(patch)
        
        return patches
    
    @staticmethod
    def get_image_statistics(numpy_array):
        """
        INPUT: NumPy array (image as numbers)
        OUTPUT: Dictionary with basic stats
        
        WHY: Quick statistics tell us about image properties:
        - Mean brightness
        - Variance (how different pixels are)
        - Min/max values
        
        ANALOGY: Like getting quick stats about a dataset
        (average, min, max, etc.)
        """
        stats = {
            'mean': np.mean(numpy_array),
            'std': np.std(numpy_array),
            'min': np.min(numpy_array),
            'max': np.max(numpy_array),
            'variance': np.var(numpy_array)
        }
        
        return stats
    
    @staticmethod
    def apply_gaussian_blur(numpy_array, kernel_size=5):
        """
        INPUT: Image as NumPy array, kernel size (usually 5, 7, 9)
        OUTPUT: Blurred image
        
        WHY: Blurring removes high-frequency noise.
        We use this to compare original vs blurred
        (noise detection technique).
        
        ANALOGY: Like squinting at an image - details blur but main features stay.
        """
        # Ensure it's uint8 for OpenCV
        if numpy_array.dtype != np.uint8:
            numpy_array = np.clip(numpy_array, 0, 255).astype(np.uint8)
        
        # Apply Gaussian blur
        # kernel_size must be odd number (5, 7, 9, etc.)
        blurred = cv2.GaussianBlur(numpy_array, (kernel_size, kernel_size), 0)
        
        return blurred
    
    @staticmethod
    def apply_laplacian_filter(numpy_array):
        """
        INPUT: Image as NumPy array
        OUTPUT: Laplacian-filtered image
        
        WHY: Laplacian detects edges and sharp transitions.
        AI images often have different edge patterns than real photos.
        Variance of Laplacian = how "edgy" image is.
        
        ANALOGY: Like highlighting pencil sketches of outlines.
        Real photos have natural edge patterns;
        AI images have artificial patterns.
        """
        if numpy_array.dtype != np.uint8:
            numpy_array = np.clip(numpy_array, 0, 255).astype(np.uint8)
        
        # Convert to grayscale first (Laplacian works on single channel)
        if len(numpy_array.shape) == 3:
            gray = cv2.cvtColor(numpy_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_array
        
        # Apply Laplacian filter
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        return laplacian
    
    @staticmethod
    def get_channel_statistics(numpy_array):
        """
        INPUT: RGB image as NumPy array
        OUTPUT: Stats for each color channel (R, G, B separately)
        
        WHY: AI images sometimes have imbalanced color channels.
        Real cameras have consistent channel relationships.
        
        ANALOGY: Like analyzing red, green, blue colors separately
        instead of all together.
        """
        if len(numpy_array.shape) != 3 or numpy_array.shape[2] != 3:
            return None
        
        stats = {
            'red': {
                'mean': np.mean(numpy_array[:, :, 0]),
                'std': np.std(numpy_array[:, :, 0])
            },
            'green': {
                'mean': np.mean(numpy_array[:, :, 1]),
                'std': np.std(numpy_array[:, :, 1])
            },
            'blue': {
                'mean': np.mean(numpy_array[:, :, 2]),
                'std': np.std(numpy_array[:, :, 2])
            }
        }
        
        return stats


# ============================================
# HOW TO USE THIS IN YOUR CODE:
# ============================================
"""
from backend.utils.image_processor import ImageProcessor

# Load image from bytes (uploaded by user)
image_bytes = user_uploaded_file
pil_image = ImageProcessor.load_image_from_bytes(image_bytes)

# Resize to standard size
resized_image = ImageProcessor.resize_image(pil_image)

# Convert to NumPy for analysis
numpy_image = ImageProcessor.image_to_numpy(resized_image)

# Normalize for AI model
normalized = ImageProcessor.normalize_image(numpy_image)

# Get patches for texture analysis
patches = ImageProcessor.get_patches(numpy_image)

# Get statistics
stats = ImageProcessor.get_image_statistics(numpy_image)
"""