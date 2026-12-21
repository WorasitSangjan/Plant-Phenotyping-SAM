# GitHub Repository Structure Guide

This guide shows you how to organize your files for GitHub.

---

## 📁 Recommended Directory Structure

```
plant-phenotyping-sam/           # Main repository
│
├── README.md                    # Main README (README_GITHUB.md)
├── LICENSE                      # MIT or your choice
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
│
├── 1_annotate/                  # Step 1: Annotation
│   ├── README.md                # 1_ANNOTATE_README.md
│   ├── annotate_pots.py         # From your files
│   ├── copy_pot_centers_to_all.py
│   └── auto_detect_pots.py
│
├── 2_segment/                   # Step 2: Segmentation
│   ├── README.md                # 2_SEGMENT_README.md
│   └── segment_plants.py        # From your files
│
├── 3_extract/                   # Step 3: Extraction
│   ├── README.md                # 3_EXTRACT_README.md
│   └── extract_traits.py        # From your files
│
├── 4_visualize/                 # Step 4: Visualization
│   ├── README.md                # 4_VISUALIZE_README.md
│   └── visualize_results.py     # From your files
│
├── config.py                    # Global configuration
│
└── docs/                        # Additional documentation
    ├── QUICKSTART.md            # From your files
    ├── SCALABLE_WORKFLOW.md     # From your files
    ├── VISUAL_WORKFLOW.md       # From your files
    └── images/                  # Screenshots, diagrams
        ├── pipeline_overview.png
        ├── segmentation_example.jpg
        └── growth_curves.png
```

---

## 📝 File Mapping

Here's where each file should go:

### Main README
- **Source:** `README_GITHUB.md`
- **Destination:** `README.md` (root of repo)

### Subfolder READMEs
- **Source:** `1_ANNOTATE_README.md`
- **Destination:** `1_annotate/README.md`

- **Source:** `2_SEGMENT_README.md`
- **Destination:** `2_segment/README.md`

- **Source:** `3_EXTRACT_README.md`
- **Destination:** `3_extract/README.md`

- **Source:** `4_VISUALIZE_README.md`
- **Destination:** `4_visualize/README.md`

### Scripts
Move scripts from your current flat structure to subfolders:
- `01_annotate_pots.py` → `1_annotate/annotate_pots.py`
- `copy_pot_centers_to_all.py` → `1_annotate/copy_pot_centers_to_all.py`
- `auto_detect_pots.py` → `1_annotate/auto_detect_pots.py`
- `02_segment_plants.py` → `2_segment/segment_plants.py`
- `03_extract_traits.py` → `3_extract/extract_traits.py`
- `04_visualize_results.py` → `4_visualize/visualize_results.py`

### Documentation
- `QUICKSTART.md` → `docs/QUICKSTART.md`
- `SCALABLE_WORKFLOW.md` → `docs/SCALABLE_WORKFLOW.md`
- `VISUAL_WORKFLOW.md` → `docs/VISUAL_WORKFLOW.md`

### Configuration
- `config.py` → `config.py` (root)
- `requirements.txt` → `requirements.txt` (root)

---

## 🚀 Quick Setup Commands

```bash
# 1. Create repository structure
mkdir -p plant-phenotyping-sam/{1_annotate,2_segment,3_extract,4_visualize,docs/images}
cd plant-phenotyping-sam

# 2. Copy main files
cp /path/to/README_GITHUB.md README.md
cp /path/to/requirements.txt requirements.txt
cp /path/to/config.py config.py

# 3. Copy annotate scripts
cp /path/to/01_annotate_pots.py 1_annotate/annotate_pots.py
cp /path/to/copy_pot_centers_to_all.py 1_annotate/
cp /path/to/auto_detect_pots.py 1_annotate/
cp /path/to/1_ANNOTATE_README.md 1_annotate/README.md

# 4. Copy segment scripts
cp /path/to/02_segment_plants.py 2_segment/segment_plants.py
cp /path/to/2_SEGMENT_README.md 2_segment/README.md

# 5. Copy extract scripts
cp /path/to/03_extract_traits.py 3_extract/extract_traits.py
cp /path/to/3_EXTRACT_README.md 3_extract/README.md

# 6. Copy visualize scripts
cp /path/to/04_visualize_results.py 4_visualize/visualize_results.py
cp /path/to/4_VISUALIZE_README.md 4_visualize/README.md

# 7. Copy documentation
cp /path/to/QUICKSTART.md docs/
cp /path/to/SCALABLE_WORKFLOW.md docs/
cp /path/to/VISUAL_WORKFLOW.md docs/

# 8. Initialize git
git init
git add .
git commit -m "Initial commit: SAM-based plant phenotyping pipeline"
```

---

## 📄 Additional Files to Create

### .gitignore
```bash
# Create .gitignore file
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
dist/
*.egg-info/

# Data files (don't commit large datasets)
*.pkl
*.csv
*.jpg
*.png
data/
outputs/

# SAM checkpoint
*.pth

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/
EOF
```

### LICENSE
```bash
# Create MIT License (or choose your license)
cat > LICENSE << 'EOF'
MIT License

Copyright (c) 2025 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF
```

---

## 🔧 Update Import Paths

After reorganizing, update import paths in scripts:

### In subfolder scripts (e.g., 1_annotate/annotate_pots.py):
```python
# Before:
sys.path.append(str(Path(__file__).parent))
from config import Config

# After:
sys.path.append(str(Path(__file__).parent.parent))  # Go up one level
from config import Config
```

### In config.py:
```python
# Update default paths to work from any subfolder
DATA_DIR = Path(__file__).parent / "data" / "uploads"
OUTPUT_DIR = Path(__file__).parent / "outputs"
```

---

## 📸 Add Screenshots

Create example images in `docs/images/`:

1. **pipeline_overview.png** - Diagram showing 4 steps
2. **rgb_segmentation_example.jpg** - Example segmentation result
3. **growth_curves.png** - Example growth plot
4. **spatial_distribution.png** - Example spatial map

These make your README more attractive on GitHub!

---

## 🌐 Push to GitHub

```bash
# Create repository on GitHub first, then:
git remote add origin https://github.com/yourusername/plant-phenotyping-sam.git
git branch -M main
git push -u origin main
```

---

## 📌 GitHub Repository Settings

### Enable GitHub Pages (Optional)
1. Go to Settings → Pages
2. Source: Deploy from branch `main`
3. Folder: `/docs`
4. Your documentation will be at: `https://yourusername.github.io/plant-phenotyping-sam/`

### Add Topics (for discoverability)
Add these topics to your repo:
- `plant-phenotyping`
- `computer-vision`
- `segment-anything`
- `agriculture`
- `deep-learning`
- `image-analysis`
- `maize`
- `phenotyping`

### Enable Discussions (Optional)
Settings → Features → Check "Discussions"
Great for Q&A and community support

---

## ✅ Pre-Publication Checklist

Before making repository public:

- [ ] All READMEs are in place
- [ ] Scripts are organized in subfolders
- [ ] Import paths are updated and working
- [ ] requirements.txt is accurate
- [ ] .gitignore excludes large files
- [ ] LICENSE file is present
- [ ] Example images/screenshots added
- [ ] Contact information is correct
- [ ] Repository description is set
- [ ] Topics/tags are added
- [ ] Test installation on clean machine

---

## 🎯 Sample Repository Description

**For GitHub repository settings:**

```
Automated plant phenotyping pipeline using SAM for accurate per-plant trait 
extraction. Handles severe leaf overlap in high-density imaging setups. 
Zero-shot segmentation, works with small datasets, biologically correct measurements.
```

**Website:** `https://yourlab.edu/phenotyping`

**Topics:** `plant-phenotyping, computer-vision, segment-anything, agriculture, image-analysis`

---

## 📊 Analytics (Optional)

Add to README.md for tracking:

```markdown
![GitHub stars](https://img.shields.io/github/stars/yourusername/plant-phenotyping-sam?style=social)
![GitHub forks](https://img.shields.io/github/forks/yourusername/plant-phenotyping-sam?style=social)
![GitHub watchers](https://img.shields.io/github/watchers/yourusername/plant-phenotyping-sam?style=social)
```

---

**You're now ready to publish your pipeline on GitHub! 🎉**
