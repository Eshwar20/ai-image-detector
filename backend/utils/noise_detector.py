import cv2
import numpy as np
from scipy import signal
from PIL import Image
import io

class NoiseDetector:
    """Detects if noise pattern in image is natural or artificial."""
    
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
    def calculate_laplacian_variance(numpy_image):
        """Calculate Laplacian variance (edge detection)."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_image
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = np.var(laplacian)
        return float(variance)
    
    @staticmethod
    def extract_noise_from_image(numpy_image):
        """Extract noise component from image."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = numpy_image.astype(np.float32)
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 2.0)
        noise = gray - blurred
        return noise
    
    @staticmethod
    def analyze_noise_statistics(noise_component):
        """Analyze statistical properties of noise."""
        from scipy.stats import skew, kurtosis
        
        noise_flat = noise_component.flatten()
        
        stats = {
            'mean': float(np.mean(noise_flat)),
            'std': float(np.std(noise_flat)),
            'variance': float(np.var(noise_flat)),
            'skewness': float(skew(noise_flat)),
            'kurtosis': float(kurtosis(noise_flat)),
            'min': float(np.min(noise_flat)),
            'max': float(np.max(noise_flat))
        }
        return stats
    
    @staticmethod
    def check_gaussian_noise_consistency(numpy_image):
        """Check if noise follows Gaussian distribution."""
        noise = NoiseDetector.extract_noise_from_image(numpy_image)
        stats = NoiseDetector.analyze_noise_statistics(noise)
        
        skewness_error = abs(stats['skewness'])
        kurtosis_error = abs(stats['kurtosis'] - 3)
        
        skewness_score = max(0, 1 - skewness_error / 2)
        kurtosis_score = max(0, 1 - kurtosis_error / 3)
        
        gaussian_score = (skewness_score + kurtosis_score) / 2
        return float(gaussian_score)
    
    @staticmethod
    def detect_color_channel_noise_correlation(numpy_image):
        """Detect correlation between RGB noise channels."""
        if len(numpy_image.shape) != 3 or numpy_image.shape[2] != 3:
            return None
        
        noise_r = NoiseDetector.extract_noise_from_image(numpy_image[:, :, 0])
        noise_g = NoiseDetector.extract_noise_from_image(numpy_image[:, :, 1])
        noise_b = NoiseDetector.extract_noise_from_image(numpy_image[:, :, 2])
        
        noise_r_flat = noise_r.flatten()
        noise_g_flat = noise_g.flatten()
        noise_b_flat = noise_b.flatten()
        
        corr_rg = np.corrcoef(noise_r_flat, noise_g_flat)[0, 1]
        corr_rb = np.corrcoef(noise_r_flat, noise_b_flat)[0, 1]
        corr_gb = np.corrcoef(noise_g_flat, noise_b_flat)[0, 1]
        
        avg_correlation = np.mean([abs(corr_rg), abs(corr_rb), abs(corr_gb)])
        
        return {
            'rg_correlation': float(corr_rg),
            'rb_correlation': float(corr_rb),
            'gb_correlation': float(corr_gb),
            'average_correlation': float(avg_correlation),
            'is_suspicious': float(avg_correlation) > 0.4
        }
    
    @staticmethod
    def analyze_noise_frequency_spectrum(numpy_image):
        """Analyze noise distribution across frequencies."""
        noise = NoiseDetector.extract_noise_from_image(numpy_image)
        fft = np.fft.fft2(noise)
        magnitude = np.abs(fft)
        
        freq_stats = {
            'mean_magnitude': float(np.mean(magnitude)),
            'std_magnitude': float(np.std(magnitude)),
            'max_magnitude': float(np.max(magnitude)),
            'percentile_90': float(np.percentile(magnitude, 90)),
            'percentile_10': float(np.percentile(magnitude, 10))
        }
        return freq_stats
    
    @staticmethod
    def detect_periodic_noise_patterns(numpy_image):
        """Detect periodic patterns in noise."""
        noise = NoiseDetector.extract_noise_from_image(numpy_image)
        noise_flat = noise.flatten()
        
        max_shift = min(len(noise_flat) // 4, 100)
        autocorr_values = []
        
        for shift in range(1, max_shift, 10):
            corr = np.corrcoef(noise_flat[:-shift], noise_flat[shift:])[0, 1]
            autocorr_values.append(abs(corr))
        
        periodicity_score = np.mean(autocorr_values)
        
        return {
            'periodicity_score': float(periodicity_score),
            'has_periodic_patterns': periodicity_score > 0.3,
            'is_suspicious': periodicity_score > 0.3
        }
    
    @staticmethod
    def generate_noise_analysis_report(image):
        """Generate comprehensive noise analysis report."""
        numpy_image = NoiseDetector.image_to_numpy(image)
        
        laplacian_var = NoiseDetector.calculate_laplacian_variance(numpy_image)
        gaussian_score = NoiseDetector.check_gaussian_noise_consistency(numpy_image)
        channel_corr = NoiseDetector.detect_color_channel_noise_correlation(numpy_image)
        freq_spectrum = NoiseDetector.analyze_noise_frequency_spectrum(numpy_image)
        periodicity = NoiseDetector.detect_periodic_noise_patterns(numpy_image)
        
        suspicion_score = 0.0
        
        if laplacian_var < 20:
            suspicion_score += 0.25
        if gaussian_score < 0.5:
            suspicion_score += 0.25
        if channel_corr and channel_corr['is_suspicious']:
            suspicion_score += 0.25
        if periodicity['is_suspicious']:
            suspicion_score += 0.25
        
        suspicion_score = min(suspicion_score, 1.0)
        
        report = {
            'laplacian_variance': laplacian_var,
            'gaussian_noise_score': gaussian_score,
            'channel_noise_correlation': channel_corr,
            'frequency_spectrum_stats': freq_spectrum,
            'periodicity_analysis': periodicity,
            'combined_suspicion_score': suspicion_score,
            'key_findings': {
                'noise_is_gaussian': gaussian_score > 0.6,
                'channels_independent': channel_corr and not channel_corr['is_suspicious'],
                'no_periodic_patterns': not periodicity['is_suspicious'],
                'likely_real': gaussian_score > 0.6 and (channel_corr and not channel_corr['is_suspicious'])
            }
        }
        return report