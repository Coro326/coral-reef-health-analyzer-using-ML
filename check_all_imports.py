import sys
import importlib

dependencies = [
    ('streamlit', 'streamlit'),
    ('numpy', 'numpy'),
    ('tensorflow', 'tensorflow'),
    ('PIL', 'pillow'),
    ('matplotlib', 'matplotlib'),
    ('sklearn', 'scikit-learn'),
    ('plotly', 'plotly'),
    ('plotly.graph_objects', 'plotly'),
    ('cv2', 'opencv-python') 
]

print("="*50)
print("STARTING DEPENDENCY CHECK")
print("="*50)

all_passed = True

for module_name, package_name in dependencies:
    print(f"Checking {package_name} (import {module_name})... ", end='', flush=True)
    try:
        importlib.import_module(module_name)
        print("✅ OK")
    except ImportError as e:
        print(f"❌ FAILED")
        print(f"   Error: {e}")
        all_passed = False
    except Exception as e:
        print(f"❌ CRASHED")
        print(f"   Error: {e}")
        all_passed = False

print("="*50)
if all_passed:
    print("ALL DEPENDENCIES OK")
else:
    print("SOME DEPENDENCIES FAILED")
print("="*50)
