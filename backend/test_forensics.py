"""
TEST SCRIPT: Run all 5 forensic tools on a test image
This file is ONLY for testing. Not used in production.
"""

import os
import sys
from PIL import Image

# Add parent directory to path so we can import utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.image_processor import ImageProcessor
from utils.metadata_extractor import MetadataExtractor
from utils.noise_detector import NoiseDetector
from utils.texture_analyzer import TextureAnalyzer
from utils.frequency_analyzer import FrequencyAnalyzer

def main():
    """Run all forensic tests on test image."""
    
    print("=" * 60)
    print("AI IMAGE DETECTION SYSTEM - FORENSIC ANALYSIS TEST")
    print("=" * 60)
    
    # Load test image
    test_image_path = 'test.png'
    
    if not os.path.exists(test_image_path):
        print(f"❌ ERROR: {test_image_path} not found!")
        print("Please save a test image as 'test_image.jpg' in backend/ folder")
        return
    
    print(f"\n📸 Loading image: {test_image_path}")
    try:
        image = Image.open(test_image_path)
        print(f"✅ Image loaded: {image.size} pixels, format: {image.format}")
    except Exception as e:
        print(f"❌ Failed to load image: {e}")
        return
    
    # Test 1: Metadata Analysis
    print("\n" + "=" * 60)
    print("TEST 1: METADATA ANALYSIS")
    print("=" * 60)
    
    try:
        print("Extracting metadata...")
        metadata_report = MetadataExtractor.generate_metadata_report(image)
        
        print(f"\nCamera Info: {metadata_report['camera_info']}")
        print(f"DateTime Info: {metadata_report['datetime_info']}")
        print(f"GPS Info: {metadata_report['gps_info']}")
        print(f"\nSuspicion Score: {metadata_report['suspicion_score']:.2%}")
        print(f"Key Findings: {metadata_report['key_findings']}")
        
    except Exception as e:
        print(f"❌ Metadata test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 2: Noise Analysis
    print("\n" + "=" * 60)
    print("TEST 2: NOISE ANALYSIS")
    print("=" * 60)
    
    try:
        print("Analyzing noise patterns...")
        noise_report = NoiseDetector.generate_noise_analysis_report(image)
        
        print(f"Laplacian Variance: {noise_report['laplacian_variance']:.2f}")
        print(f"Gaussian Noise Score: {noise_report['gaussian_noise_score']:.2%}")
        print(f"Channel Correlation: {noise_report['channel_noise_correlation']}")
        print(f"\nSuspicion Score: {noise_report['combined_suspicion_score']:.2%}")
        print(f"Key Findings: {noise_report['key_findings']}")
        
    except Exception as e:
        print(f"❌ Noise test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 3: Texture Analysis
    print("\n" + "=" * 60)
    print("TEST 3: TEXTURE ANALYSIS")
    print("=" * 60)
    
    try:
        print("Analyzing texture patterns...")
        texture_report = TextureAnalyzer.generate_texture_analysis_report(image)
        
        anomalies = texture_report['patch_anomalies']
        print(f"Patch Anomalies: {anomalies['outlier_percentage']:.1f}% are anomalous")
        
        distributions = texture_report['texture_distributions']
        print(f"Texture Distance: {distributions['average_texture_distance']:.2f}")
        print(f"Texture Variety: {distributions['texture_variety_score']:.2%}")
        
        regularity = texture_report['texture_regularity']
        print(f"Regularity Score: {regularity['regularity_score']:.2%}")
        print(f"Average Blur: {regularity['average_blur']:.2%}")
        
        print(f"\nSuspicion Score: {texture_report['combined_suspicion_score']:.2%}")
        print(f"Key Findings: {texture_report['key_findings']}")
        
    except Exception as e:
        print(f"❌ Texture test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 4: Frequency Analysis
    print("\n" + "=" * 60)
    print("TEST 4: FREQUENCY ANALYSIS")
    print("=" * 60)
    
    try:
        print("Analyzing frequency patterns...")
        freq_report = FrequencyAnalyzer.generate_frequency_analysis_report(image)
        
        dct = freq_report['dct_energy']
        print(f"Low-Freq Energy: {dct['low_freq_energy']:.0f}")
        print(f"High-Freq Energy: {dct['high_freq_energy']:.0f}")
        print(f"Energy Ratio: {dct['energy_ratio']:.2f}")
        
        artifacts = freq_report['jpeg_artifacts']
        print(f"JPEG Artifact Score: {artifacts['artifact_score']:.2%}")
        
        dist = freq_report['frequency_distribution']
        print(f"Frequency Distribution: {dist['distribution']}")
        
        patterns = freq_report['frequency_patterns']
        print(f"Frequency Peaks: {patterns['num_peaks']} (density: {patterns['peak_density']:.2f})")
        
        print(f"\nSuspicion Score: {freq_report['combined_suspicion_score']:.2%}")
        print(f"Key Findings: {freq_report['key_findings']}")
        
    except Exception as e:
        print(f"❌ Frequency test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Final Summary
    print("\n" + "=" * 60)
    print("SUMMARY: COMBINED FORENSIC ANALYSIS")
    print("=" * 60)
    
    try:
        # Get all scores
        meta_score = metadata_report['suspicion_score']
        noise_score = noise_report['combined_suspicion_score']
        texture_score = texture_report['combined_suspicion_score']
        freq_score = freq_report['combined_suspicion_score']
        
        # Combine with weights
        forensic_score = (
            meta_score * 0.20 +
            noise_score * 0.15 +
            texture_score * 0.15 +
            freq_score * 0.10
        ) / 0.60  # Normalize to 1.0
        
        # Normalize to 0-1
        forensic_score = min(forensic_score, 1.0)
        
        ai_probability = forensic_score
        real_probability = 1 - forensic_score
        
        print(f"\nForensic Scores:")
        print(f"  - Metadata:  {meta_score:.1%} suspicious")
        print(f"  - Noise:     {noise_score:.1%} suspicious")
        print(f"  - Texture:   {texture_score:.1%} suspicious")
        print(f"  - Frequency: {freq_score:.1%} suspicious")
        
        print(f"\n🔮 FINAL VERDICT:")
        print(f"  - Real Probability:       {real_probability:.1%}")
        print(f"  - AI-Generated Probability: {ai_probability:.1%}")
        
        if real_probability > 0.5:
            print(f"\n✅ LIKELY AUTHENTIC (confidence: {real_probability:.0%})")
        else:
            print(f"\n❌ LIKELY AI-GENERATED (confidence: {ai_probability:.0%})")
        
    except Exception as e:
        print(f"❌ Summary calculation failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()