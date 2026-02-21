import cv2
import numpy as np
from PIL import Image
import io
from scipy.fftpack import dct, fft2
from scipy import signal

class FrequencyAnalyzer:
    """Analyzes frequency domain patterns to detect AI generation."""
    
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
    def apply_fft_analysis(numpy_image):
        """Apply FFT analysis to image."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_image
        
        gray = gray.astype(np.float32)
        fft_result = np.fft.fft2(gray)
        magnitude = np.abs(fft_result)
        magnitude_centered = np.fft.fftshift(magnitude)
        magnitude_log = np.log1p(magnitude_centered)
        
        return {
            'magnitude': magnitude,
            'magnitude_centered': magnitude_centered,
            'magnitude_log': magnitude_log,
            'fft_result': fft_result
        }
    
    @staticmethod
    def analyze_dct_coefficients(numpy_image):
        """Analyze DCT coefficients for JPEG compression patterns."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_image
        
        height, width = gray.shape
        height = (height // 8) * 8
        width = (width // 8) * 8
        gray = gray[:height, :width].astype(np.float32)
        
        dct_coeffs = np.zeros_like(gray)
        block_size = 8
        
        for i in range(0, height, block_size):
            for j in range(0, width, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
                dct_coeffs[i:i+block_size, j:j+block_size] = dct_block
        
        low_freq_region = dct_coeffs[:block_size, :block_size]
        low_freq_energy = np.sum(np.abs(low_freq_region))
        
        high_freq_region = dct_coeffs[-block_size:, -block_size:]
        high_freq_energy = np.sum(np.abs(high_freq_region))
        
        energy_ratio = low_freq_energy / (high_freq_energy + 1e-10)
        
        return {
            'dct_coefficients': dct_coeffs,
            'low_freq_energy': float(low_freq_energy),
            'high_freq_energy': float(high_freq_energy),
            'energy_ratio': float(energy_ratio)
        }
    
    @staticmethod
    def detect_jpeg_artifacts(numpy_image):
        """Detect JPEG compression artifacts."""
        dct_data = FrequencyAnalyzer.analyze_dct_coefficients(numpy_image)
        dct_coeffs = dct_data['dct_coefficients']
        
        block_size = 8
        height, width = dct_coeffs.shape
        block_boundaries = []
        
        for i in range(block_size, height, block_size):
            diff = np.abs(dct_coeffs[i-1, :] - dct_coeffs[i, :])
            block_boundaries.append(np.mean(diff))
        
        for j in range(block_size, width, block_size):
            diff = np.abs(dct_coeffs[:, j-1] - dct_coeffs[:, j])
            block_boundaries.append(np.mean(diff))
        
        avg_blocking_artifact = np.mean(block_boundaries)
        artifact_score = min(float(avg_blocking_artifact) / 100, 1.0)
        
        return {
            'blocking_artifact_strength': float(avg_blocking_artifact),
            'artifact_score': artifact_score,
            'has_jpeg_artifacts': avg_blocking_artifact > 10
        }
    
    @staticmethod
    def analyze_frequency_distribution(numpy_image):
        """Analyze frequency energy distribution."""
        fft_data = FrequencyAnalyzer.apply_fft_analysis(numpy_image)
        magnitude = fft_data['magnitude']
        magnitude_flat = magnitude.flatten()
        magnitude_sorted = np.sort(magnitude_flat)
        
        p20 = np.percentile(magnitude_sorted, 20)
        p80 = np.percentile(magnitude_sorted, 80)
        
        low_freq = np.sum(magnitude_flat[magnitude_flat < p20])
        mid_freq = np.sum(magnitude_flat[(magnitude_flat >= p20) & (magnitude_flat < p80)])
        high_freq = np.sum(magnitude_flat[magnitude_flat >= p80])
        
        total_energy = low_freq + mid_freq + high_freq
        
        distribution = {
            'low_freq_percent': float((low_freq / total_energy) * 100),
            'mid_freq_percent': float((mid_freq / total_energy) * 100),
            'high_freq_percent': float((high_freq / total_energy) * 100)
        }
        
        expected = np.array([75, 15, 10])
        actual = np.array([
            distribution['low_freq_percent'],
            distribution['mid_freq_percent'],
            distribution['high_freq_percent']
        ])
        
        distribution_divergence = float(np.sqrt(np.sum((actual - expected) ** 2)))
        is_suspicious = distribution_divergence > 30
        
        return {
            'distribution': distribution,
            'divergence_from_natural': distribution_divergence,
            'is_suspicious': is_suspicious
        }
    
    @staticmethod
    def detect_unnatural_frequency_patterns(numpy_image):
        """Detect unnatural periodic patterns in frequency."""
        fft_data = FrequencyAnalyzer.apply_fft_analysis(numpy_image)
        magnitude_centered = fft_data['magnitude_centered']
        magnitude_smooth = cv2.blur(magnitude_centered, (3, 3))
        
        from scipy.ndimage import maximum_filter
        local_max = maximum_filter(magnitude_smooth, size=5)
        peaks = (magnitude_smooth == local_max)
        num_peaks = np.sum(peaks)
        
        image_size = magnitude_centered.shape[0] * magnitude_centered.shape[1]
        peak_density = (num_peaks / image_size) * 10000
        
        is_suspicious = peak_density > 50 or peak_density < 2
        
        return {
            'num_peaks': int(num_peaks),
            'peak_density': float(peak_density),
            'is_suspicious': is_suspicious
        }
    
    @staticmethod
    def analyze_phase_spectrum(numpy_image):
        """Analyze phase spectrum."""
        if len(numpy_image.shape) == 3:
            gray = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = numpy_image
        
        gray = gray.astype(np.float32)
        fft_result = np.fft.fft2(gray)
        phase = np.angle(fft_result)
        phase_flat = phase.flatten()
        
        phase_stats = {
            'phase_mean': float(np.mean(phase_flat)),
            'phase_std': float(np.std(phase_flat)),
            'phase_entropy': float(np.std(phase_flat))
        }
        return phase_stats
    
    @staticmethod
    def generate_frequency_analysis_report(image):
        """Generate comprehensive frequency analysis report."""
        numpy_image = FrequencyAnalyzer.image_to_numpy(image)
        
        dct_data = FrequencyAnalyzer.analyze_dct_coefficients(numpy_image)
        jpeg_artifacts = FrequencyAnalyzer.detect_jpeg_artifacts(numpy_image)
        freq_dist = FrequencyAnalyzer.analyze_frequency_distribution(numpy_image)
        freq_patterns = FrequencyAnalyzer.detect_unnatural_frequency_patterns(numpy_image)
        phase = FrequencyAnalyzer.analyze_phase_spectrum(numpy_image)
        
        suspicion_score = 0.0
        
        if dct_data['energy_ratio'] > 5 or dct_data['energy_ratio'] < 1:
            suspicion_score += 0.25
        if jpeg_artifacts['artifact_score'] < 0.3 or jpeg_artifacts['artifact_score'] > 0.7:
            suspicion_score += 0.25
        if freq_dist['is_suspicious']:
            suspicion_score += 0.25
        if freq_patterns['is_suspicious']:
            suspicion_score += 0.25
        
        suspicion_score = min(suspicion_score, 1.0)
        
        report = {
            'dct_energy': dct_data,
            'jpeg_artifacts': jpeg_artifacts,
            'frequency_distribution': freq_dist,
            'frequency_patterns': freq_patterns,
            'phase_spectrum': phase,
            'combined_suspicion_score': suspicion_score,
            'key_findings': {
                'normal_dct_ratio': 1 <= dct_data['energy_ratio'] <= 5,
                'normal_jpeg_artifacts': 0.3 <= jpeg_artifacts['artifact_score'] <= 0.7,
                'normal_frequency_dist': not freq_dist['is_suspicious'],
                'natural_frequency_patterns': not freq_patterns['is_suspicious'],
                'likely_real': (
                    1 <= dct_data['energy_ratio'] <= 5 and
                    not freq_dist['is_suspicious'] and
                    not freq_patterns['is_suspicious']
                )
            }
        }
        return report