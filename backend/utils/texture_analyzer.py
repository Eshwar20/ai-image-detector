import cv2
import numpy as np
from PIL import Image
import io
from skimage.feature import local_binary_pattern
from scipy.ndimage import gaussian_filter

class TextureAnalyzer:
    """Analyzes texture patterns in images to detect AI generation."""
    
    @staticmethod
    def load_image_from_bytes(image_bytes):
        """Load image from bytes."""
        try:
            image = Image.open(io.BytesIO(image_bytes))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            return image
        except Exception as e:
            raise ValueError(f"Failed to load image: {str(e)}")
    
    @staticmethod
    def image_to_numpy(image):
        """Convert PIL Image to NumPy array."""
        return np.array(image)
    
    @staticmethod
    def extract_texture_patches(numpy_image, patch_size=16):
        """Extract texture patches from image."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_image
        
        patches = []
        height, width = gray.shape[:2]
        
        for i in range(0, height - patch_size + 1, patch_size):
            for j in range(0, width - patch_size + 1, patch_size):
                patch = gray[i:i+patch_size, j:j+patch_size]
                patches.append(patch)
        
        return patches
    
    @staticmethod
    def calculate_patch_entropy(patch):
        """Calculate entropy score for texture patch."""
        histogram, _ = np.histogram(patch.flatten(), bins=256, range=(0, 256))
        probability = histogram / np.sum(histogram)
        probability = probability[probability > 0]
        entropy = -np.sum(probability * np.log2(probability))
        return float(entropy)
    
    @staticmethod
    def analyze_patch_texture_complexity(patch):
        """Measure texture complexity of patch."""
        entropy = TextureAnalyzer.calculate_patch_entropy(patch)
        entropy_normalized = min(entropy / 8.0, 1.0)
        
        variance = np.var(patch)
        variance_normalized = min(variance / 16384.0, 1.0)
        
        laplacian = cv2.Laplacian(patch, cv2.CV_64F)
        edge_density = min(np.mean(np.abs(laplacian)) / 255.0, 1.0)
        
        complexity = (entropy_normalized + variance_normalized + edge_density) / 3.0
        return float(complexity)
    
    @staticmethod
    def detect_patch_anomalies(patches):
        """Detect anomalous patches in image."""
        complexities = []
        for patch in patches:
            complexity = TextureAnalyzer.analyze_patch_texture_complexity(patch)
            complexities.append(complexity)
        
        complexities = np.array(complexities)
        mean_complexity = np.mean(complexities)
        std_complexity = np.std(complexities)
        
        outliers = np.abs(complexities - mean_complexity) > 2 * std_complexity
        outlier_percentage = np.sum(outliers) / len(outliers) * 100
        
        return {
            'outlier_percentage': float(outlier_percentage),
            'mean_complexity': float(mean_complexity),
            'std_complexity': float(std_complexity),
            'is_suspicious': outlier_percentage > 10
        }
    
    @staticmethod
    def calculate_local_binary_patterns(patch):
        """Calculate LBP histogram for texture patch."""
        patch = np.uint8(np.clip(patch, 0, 255))
        lbp = local_binary_pattern(patch, P=8, R=1, method='uniform')
        histogram, _ = np.histogram(lbp.flatten(), bins=59, range=(0, 59))
        histogram = histogram / np.sum(histogram)
        return histogram
    
    @staticmethod
    def compare_texture_distributions(patches):
        """Compare texture distributions across patches."""
        sample_patches = patches[::max(1, len(patches) // 20)]
        lbp_histograms = []
        
        for patch in sample_patches:
            hist = TextureAnalyzer.calculate_local_binary_patterns(patch)
            lbp_histograms.append(hist)
        
        distances = []
        for i in range(len(lbp_histograms)):
            for j in range(i + 1, len(lbp_histograms)):
                hist1 = lbp_histograms[i]
                hist2 = lbp_histograms[j]
                chi_sq = np.sum(np.square(hist1 - hist2) / (hist1 + hist2 + 1e-10))
                distances.append(chi_sq)
        
        avg_distance = np.mean(distances) if distances else 0
        
        return {
            'average_texture_distance': float(avg_distance),
            'texture_variety_score': min(float(avg_distance) / 50, 1.0),
            'is_suspicious': float(avg_distance) < 5
        }
    
    @staticmethod
    def detect_blur_in_texture(patch):
        """Detect blur in texture patch."""
        laplacian = cv2.Laplacian(patch, cv2.CV_64F)
        variance = np.var(laplacian)
        blur_score = 1.0 - (variance / 100.0)
        blur_score = np.clip(blur_score, 0, 1)
        return float(blur_score)
    
    @staticmethod
    def analyze_texture_regularity(patches):
        """Analyze how regular/repeating textures are."""
        complexities = []
        blur_scores = []
        
        for patch in patches:
            complexity = TextureAnalyzer.analyze_patch_texture_complexity(patch)
            blur = TextureAnalyzer.detect_blur_in_texture(patch)
            complexities.append(complexity)
            blur_scores.append(blur)
        
        complexities = np.array(complexities)
        blur_scores = np.array(blur_scores)
        
        complexity_variance = np.var(complexities)
        avg_blur = np.mean(blur_scores)
        
        regularity_score = (1.0 - complexity_variance) * 0.5 + avg_blur * 0.5
        regularity_score = np.clip(regularity_score, 0, 1)
        
        return {
            'regularity_score': float(regularity_score),
            'average_blur': float(avg_blur),
            'complexity_variance': float(complexity_variance),
            'is_suspicious': regularity_score > 0.6
        }
    
    @staticmethod
    def generate_texture_analysis_report(image):
        """Generate comprehensive texture analysis report."""
        numpy_image = TextureAnalyzer.image_to_numpy(image)
        patches = TextureAnalyzer.extract_texture_patches(numpy_image)
        
        anomalies = TextureAnalyzer.detect_patch_anomalies(patches)
        distributions = TextureAnalyzer.compare_texture_distributions(patches)
        regularity = TextureAnalyzer.analyze_texture_regularity(patches)
        
        suspicion_score = 0.0
        
        if anomalies['is_suspicious']:
            suspicion_score += 0.33
        if distributions['is_suspicious']:
            suspicion_score += 0.33
        if regularity['is_suspicious']:
            suspicion_score += 0.34
        
        suspicion_score = min(suspicion_score, 1.0)
        
        report = {
            'patch_anomalies': anomalies,
            'texture_distributions': distributions,
            'texture_regularity': regularity,
            'combined_suspicion_score': suspicion_score,
            'key_findings': {
                'patches_are_consistent': not anomalies['is_suspicious'],
                'textures_are_varied': not distributions['is_suspicious'],
                'textures_are_natural': not regularity['is_suspicious'],
                'likely_real': (
                    not anomalies['is_suspicious'] and
                    not distributions['is_suspicious'] and
                    not regularity['is_suspicious']
                )
            }
        }
        return report