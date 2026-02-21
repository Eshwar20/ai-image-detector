"""
QUICK DIAGNOSTIC SCRIPT
Run this to identify exactly what's wrong

Copy this code to: backend/diagnose.py
Then run: python diagnose.py
"""

import os
import sys

print("=" * 70)
print("AI IMAGE DETECTOR - DIAGNOSTIC SCRIPT")
print("=" * 70)

# Check 1: Files exist
print("\n1️⃣  CHECKING IF ALL FILES EXIST...")
print("-" * 70)

required_files = [
    'utils/__init__.py',
    'utils/image_processor.py',
    'utils/metadata_extractor.py',
    'utils/noise_detector.py',
    'utils/texture_analyzer.py',
    'utils/frequency_analyzer.py',
]

files_ok = True
for file_path in required_files:
    full_path = os.path.join(os.getcwd(), file_path)
    exists = os.path.exists(full_path)
    status = "✅" if exists else "❌"
    size = os.path.getsize(full_path) if exists else 0
    print(f"{status} {file_path:<40} ({size:>6} bytes)")
    if not exists:
        files_ok = False

if not files_ok:
    print("\n⚠️  MISSING FILES! Please copy all files from Artifacts.")
    sys.exit(1)

# Check 2: Files have content
print("\n2️⃣  CHECKING IF FILES HAVE CONTENT (>100 bytes)...")
print("-" * 70)

content_ok = True
for file_path in required_files:
    if file_path == 'utils/__init__.py':
        continue  # __init__.py can be empty
    
    full_path = os.path.join(os.getcwd(), file_path)
    size = os.path.getsize(full_path)
    is_ok = size > 100
    status = "✅" if is_ok else "❌"
    print(f"{status} {file_path:<40} ({size:>6} bytes)")
    if not is_ok:
        content_ok = False

if not content_ok:
    print("\n⚠️  SOME FILES ARE TOO SMALL! They might be empty.")
    print("Please re-copy the code from Artifacts and save.")
    sys.exit(1)

# Check 3: Check for class definitions
print("\n3️⃣  CHECKING IF CLASSES ARE DEFINED...")
print("-" * 70)

classes_to_find = {
    'utils/image_processor.py': 'ImageProcessor',
    'utils/metadata_extractor.py': 'MetadataExtractor',
    'utils/noise_detector.py': 'NoiseDetector',
    'utils/texture_analyzer.py': 'TextureAnalyzer',
    'utils/frequency_analyzer.py': 'FrequencyAnalyzer',
}

classes_ok = True
for file_path, class_name in classes_to_find.items():
    full_path = os.path.join(os.getcwd(), file_path)
    
    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()
            has_class = f'class {class_name}' in content
            status = "✅" if has_class else "❌"
            print(f"{status} {class_name:<30} in {file_path}")
            if not has_class:
                classes_ok = False
    except Exception as e:
        print(f"❌ Error reading {file_path}: {e}")
        classes_ok = False

if not classes_ok:
    print("\n⚠️  SOME CLASSES NOT FOUND!")
    print("Make sure you copied the correct code from Artifacts.")
    sys.exit(1)

# Check 4: Try importing
print("\n4️⃣  ATTEMPTING TO IMPORT ALL CLASSES...")
print("-" * 70)

imports_ok = True
classes = [
    ('ImageProcessor', 'from utils.image_processor import ImageProcessor'),
    ('MetadataExtractor', 'from utils.metadata_extractor import MetadataExtractor'),
    ('NoiseDetector', 'from utils.noise_detector import NoiseDetector'),
    ('TextureAnalyzer', 'from utils.texture_analyzer import TextureAnalyzer'),
    ('FrequencyAnalyzer', 'from utils.frequency_analyzer import FrequencyAnalyzer'),
]

for class_name, import_statement in classes:
    try:
        exec(import_statement)
        print(f"✅ {class_name:<30} imported successfully")
    except Exception as e:
        print(f"❌ {class_name:<30} import failed!")
        print(f"   Error: {str(e)[:70]}")
        imports_ok = False

if not imports_ok:
    print("\n⚠️  SOME IMPORTS FAILED!")
    print("Check the error messages above.")
    sys.exit(1)

# Check 5: Test image exists
print("\n5️⃣  CHECKING FOR TEST IMAGE...")
print("-" * 70)

test_image = 'test_image.jpg'
image_exists = os.path.exists(test_image)
if image_exists:
    size = os.path.getsize(test_image)
    print(f"✅ test_image.jpg found ({size:>6} bytes)")
else:
    print(f"⚠️  test_image.jpg not found")
    print("   Download a test image from https://unsplash.com/")
    print("   Save as: backend/test_image.jpg")

# Final summary
print("\n" + "=" * 70)
print("✅ ALL DIAGNOSTIC CHECKS PASSED!")
print("=" * 70)

print("\n🚀 Next steps:")
print("  1. Make sure you have test_image.jpg in backend/ folder")
print("  2. Run: python test_forensics.py")
print("\nIf you get errors, run this diagnostic again and report the output.")