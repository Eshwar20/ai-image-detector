import piexif
from PIL import Image
from PIL.ExifTags import TAGS
import io
from datetime import datetime

# ============================================
# PURPOSE: Extract hidden metadata from images
# This is like a DETECTIVE - finds clues:
# - Camera model
# - Date taken
# - GPS location
# - Camera settings (ISO, aperture, etc.)
# ============================================

class MetadataExtractor:
    """
    Extracts EXIF data from images.
    
    EXIF = "Exchangeable Image File Format"
    Hidden data that cameras automatically add to photos.
    
    WHY IMPORTANT?
    - Real photos: ALWAYS have EXIF data (camera recorded it)
    - AI images: NEVER have EXIF data (no camera took them)
    """
    
    # EXIF tags we care about
    IMPORTANT_TAGS = {
        271: 'Manufacturer',      # Camera brand (Canon, Nikon, etc.)
        272: 'Model',              # Camera model (EOS 5D, D850, etc.)
        305: 'Software',           # Photo editing software
        306: 'DateTime',           # Date and time photo was taken
        36867: 'DateTimeOriginal', # More accurate timestamp
        37521: 'SubSecTime',       # Fractional seconds
        34665: 'ExifIFD',          # IFD (Image File Directory)
        34853: 'GPSInfo',          # GPS location
    }
    
    # These tags contain detailed camera settings
    CAMERA_SETTINGS = {
        271: 'Make',               # Camera manufacturer
        272: 'Model',              # Camera model
        273: 'BitsPerSample',      # Color depth (8 or 16 bits)
        282: 'XResolution',        # Horizontal resolution
        283: 'YResolution',        # Vertical resolution
        296: 'ResolutionUnit',     # Resolution units (DPI, etc.)
        305: 'Software',           # Editor used
        33432: 'Copyright',        # Copyright info
    }
    
    @staticmethod
    def load_image_from_bytes(image_bytes):
        """
        INPUT: Raw image bytes
        OUTPUT: PIL Image object
        
        WHY: Convert uploaded file to processable image.
        """
        try:
            image = Image.open(io.BytesIO(image_bytes))
            return image
        except Exception as e:
            raise ValueError(f"Failed to load image: {str(e)}")
    
    @staticmethod
    def extract_exif_data(image):
        """
        INPUT: PIL Image object
        OUTPUT: Dictionary with EXIF data
        
        WHY: Read the hidden metadata.
        Real photos have it; AI images don't.
        
        ANALOGY: Like reading the "Properties" of a file
        to see who created it and when.
        """
        exif_data = {}
        
        try:
            # PIL method: _getexif() reads EXIF data
            # This is the official Python way to read EXIF
            exif = image._getexif()
            
            # If exif is None, image has no EXIF data
            if exif is None:
                return {
                    'has_exif': False,
                    'exif_data': {},
                    'all_data': {}
                }
            
            # exif is a dictionary with numerical tags
            # We need to convert tag numbers to readable names
            # Example: 271 → "Manufacturer"
            
            for tag_id, value in exif.items():
                # Convert tag ID to tag name
                tag_name = TAGS.get(tag_id, tag_id)
                
                # Some values are bytes, convert to string
                try:
                    if isinstance(value, bytes):
                        value = value.decode('utf-8', errors='ignore')
                except:
                    pass
                
                exif_data[tag_name] = value
            
            return {
                'has_exif': True,
                'exif_data': exif_data,
                'all_data': exif_data
            }
        
        except AttributeError:
            # AttributeError = image doesn't have EXIF
            # (Many AI images hit this)
            return {
                'has_exif': False,
                'exif_data': {},
                'all_data': {}
            }
        except Exception as e:
            return {
                'has_exif': False,
                'exif_data': {},
                'error': str(e),
                'all_data': {}
            }
    
    @staticmethod
    def extract_basic_metadata(image):
        """
        INPUT: PIL Image object
        OUTPUT: Dictionary with basic image info
        
        WHY: Get file format, size, mode info.
        AI tools sometimes create inconsistent metadata.
        
        EXAMPLE OUTPUT:
        {
            'format': 'JPEG',
            'size': (3000, 2000),
            'mode': 'RGB',
            'has_transparency': False
        }
        """
        metadata = {
            'format': image.format or 'Unknown',
            'size': image.size,
            'width': image.width,
            'height': image.height,
            'mode': image.mode,  # RGB, RGBA, L (grayscale), etc.
            'has_transparency': image.mode in ['RGBA', 'LA', 'PA'],
            'info': image.info or {}
        }
        
        return metadata
    
    @staticmethod
    def extract_camera_info(image):
        """
        INPUT: PIL Image object
        OUTPUT: Extracted camera information
        
        WHY: Real photos have consistent camera info.
        AI images have generic or missing camera data.
        
        CLUE DETECTION:
        ✅ Real: "Make: Canon, Model: EOS 5D Mark IV"
        ❌ AI: Missing or generic software tag
        """
        exif_full = MetadataExtractor.extract_exif_data(image)
        
        # Return empty if no EXIF
        if not exif_full['has_exif']:
            return {
                'has_camera_info': False,
                'manufacturer': None,
                'model': None,
                'confidence': 0.0,
                'is_professional': None
            }
        
        exif_data = exif_full['exif_data']
        
        # Extract manufacturer and model
        manufacturer = exif_data.get('Make') or exif_data.get('Manufacturer')
        model = exif_data.get('Model')
        
        # If both exist, this is likely a real photo
        has_camera_info = bool(manufacturer and model)
        
        # List of professional camera manufacturers
        # WHY: Professional cameras are less likely to be used for fraud
        # (they're expensive)
        professional_makers = [
            'Canon', 'Nikon', 'Sony', 'Fujifilm', 'Leica',
            'Hasselblad', 'Phase One', 'Mamiya', 'Pentax'
        ]
        
        is_professional = None
        if manufacturer:
            is_professional = any(brand in manufacturer for brand in professional_makers)
        
        return {
            'has_camera_info': has_camera_info,
            'manufacturer': manufacturer,
            'model': model,
            'confidence': 1.0 if has_camera_info else 0.0,
            'is_professional': is_professional
        }
    
    @staticmethod
    def extract_datetime_info(image):
        """
        INPUT: PIL Image object
        OUTPUT: Extraction information
        
        WHY: Real photos have accurate timestamps.
        AI images have no date (or generic date).
        
        CLUES:
        ✅ Real: "2024-12-05 14:23:45" (specific)
        ❌ AI: No datetime or generic time
        """
        exif_full = MetadataExtractor.extract_exif_data(image)
        
        if not exif_full['has_exif']:
            return {
                'has_datetime': False,
                'datetime': None,
                'datetime_original': None,
                'is_suspicious': True
            }
        
        exif_data = exif_full['exif_data']
        
        # Try to get datetime in order of preference
        datetime_str = (
            exif_data.get('DateTimeOriginal') or
            exif_data.get('DateTime') or
            exif_data.get('0th') or
            exif_data.get('Exif')
        )
        
        return {
            'has_datetime': bool(datetime_str),
            'datetime': str(datetime_str) if datetime_str else None,
            'datetime_original': exif_data.get('DateTimeOriginal'),
            'is_suspicious': not bool(datetime_str)
        }
    
    @staticmethod
    def extract_gps_info(image):
        """
        INPUT: PIL Image object
        OUTPUT: GPS location info (if available)
        
        WHY: Some real photos include GPS location.
        AI images never have GPS.
        
        CLUES:
        ✅ Real: GPS coordinates present
        ❌ AI: No GPS data
        """
        exif_full = MetadataExtractor.extract_exif_data(image)
        
        if not exif_full['has_exif']:
            return {
                'has_gps': False,
                'latitude': None,
                'longitude': None,
                'altitude': None
            }
        
        exif_data = exif_full['exif_data']
        
        # Check if GPSInfo exists
        gps_info = exif_data.get('GPSInfo')
        
        if not gps_info:
            return {
                'has_gps': False,
                'latitude': None,
                'longitude': None,
                'altitude': None
            }
        
        try:
            # GPS data is in IFD format (complex)
            # For now, just detect presence
            return {
                'has_gps': True,
                'latitude': gps_info.get('2') if isinstance(gps_info, dict) else None,
                'longitude': gps_info.get('4') if isinstance(gps_info, dict) else None,
                'altitude': gps_info.get('6') if isinstance(gps_info, dict) else None
            }
        except:
            return {
                'has_gps': False,
                'latitude': None,
                'longitude': None,
                'altitude': None
            }
    
    @staticmethod
    def extract_software_info(image):
        """
        INPUT: PIL Image object
        OUTPUT: Software that created/edited image
        
        WHY: Software info reveals editing history.
        - Adobe Photoshop = edited
        - GIMP = edited
        - AI generator name = AI-generated
        - Missing = suspicious
        
        CLUES:
        ✅ Real: "Software: Camera software" or editor name
        ❌ AI: "Software: PIL/Pillow" or missing
        """
        exif_full = MetadataExtractor.extract_exif_data(image)
        
        if not exif_full['has_exif']:
            return {
                'has_software': False,
                'software': None,
                'edited': None
            }
        
        exif_data = exif_full['exif_data']
        software = exif_data.get('Software')
        
        # List of known editing software
        editing_software = [
            'Adobe Photoshop', 'Lightroom', 'GIMP',
            'Affinity Photo', 'Capture One', 'Darktable'
        ]
        
        # Check if image was edited
        edited = False
        if software:
            edited = any(app in software for app in editing_software)
        
        return {
            'has_software': bool(software),
            'software': software,
            'edited': edited
        }
    
    @staticmethod
    def check_resave_indicators(image):
        """
        INPUT: PIL Image object
        OUTPUT: Indicators that image was re-saved
        
        WHY: AI images are sometimes re-saved to hide generation.
        Multiple saves create artifacts.
        
        CLUES:
        - JPEG quality changes
        - Metadata loss
        - File size inconsistencies
        """
        basic_meta = MetadataExtractor.extract_basic_metadata(image)
        exif_full = MetadataExtractor.extract_exif_data(image)
        
        # Check if JPEG
        is_jpeg = basic_meta['format'] == 'JPEG'
        
        # Check JPEG quality (if available)
        jpeg_quality = image.info.get('quality') if image.info else None
        
        indicators = {
            'is_jpeg': is_jpeg,
            'jpeg_quality': jpeg_quality,
            'has_exif_loss': not exif_full['has_exif'] and is_jpeg,
            'suspicious_quality': jpeg_quality and jpeg_quality < 75,  # Very compressed
            'resave_suspected': (
                is_jpeg and 
                not exif_full['has_exif'] and
                jpeg_quality and jpeg_quality < 75
            )
        }
        
        return indicators
    
    @staticmethod
    def generate_metadata_report(image):
        """
        INPUT: PIL Image object
        OUTPUT: Comprehensive metadata report
        
        WHY: Combines ALL metadata clues into one report.
        This becomes input for fraud detection scoring.
        
        EXAMPLE OUTPUT:
        {
            'basic_info': {...},
            'camera_info': {...},
            'datetime_info': {...},
            'gps_info': {...},
            'software_info': {...},
            'resave_indicators': {...},
            'suspicion_score': 0.45
        }
        """
        basic = MetadataExtractor.extract_basic_metadata(image)
        camera = MetadataExtractor.extract_camera_info(image)
        datetime_info = MetadataExtractor.extract_datetime_info(image)
        gps = MetadataExtractor.extract_gps_info(image)
        software = MetadataExtractor.extract_software_info(image)
        resave = MetadataExtractor.check_resave_indicators(image)
        
        # Calculate suspicion score based on missing metadata
        suspicion_score = 0.0
        
        # No EXIF at all = 0.3 points (major red flag)
        if not camera['has_camera_info']:
            suspicion_score += 0.3
        
        # No datetime = 0.2 points
        if datetime_info['is_suspicious']:
            suspicion_score += 0.2
        
        # No GPS usually OK (not all cameras record GPS) = 0.1 points
        if not gps['has_gps']:
            suspicion_score += 0.05
        
        # JPEG without EXIF = 0.25 points (strong indicator)
        if resave['resave_suspected']:
            suspicion_score += 0.25
        
        # Cap at 1.0 (100%)
        suspicion_score = min(suspicion_score, 1.0)
        
        report = {
            'basic_info': basic,
            'camera_info': camera,
            'datetime_info': datetime_info,
            'gps_info': gps,
            'software_info': software,
            'resave_indicators': resave,
            'suspicion_score': suspicion_score,  # 0-1 scale
            'key_findings': {
                'has_complete_camera_data': camera['has_camera_info'],
                'has_timestamp': datetime_info['has_datetime'],
                'has_gps': gps['has_gps'],
                'resave_suspected': resave['resave_suspected'],
                'likely_real': camera['has_camera_info'] and datetime_info['has_datetime']
            }
        }
        
        return report


# ============================================
# HOW TO USE:
# ============================================
"""
from backend.utils.metadata_extractor import MetadataExtractor

# Load image
image_bytes = user_uploaded_file
image = MetadataExtractor.load_image_from_bytes(image_bytes)

# Get complete report
report = MetadataExtractor.generate_metadata_report(image)

# Use suspicion_score in fraud detection:
# - 0.0-0.3 = Likely real
# - 0.3-0.7 = Uncertain
# - 0.7-1.0 = Likely AI
"""