# Official code repository for _The Effects of Coordinate Quantization on Ordinal Depth Estimation: A Comparative Study of Geometric and Learning-Based Methods_

## Repository Structure

```text
parent folder/
├── main.py              # Main entry point for Voronoi analysis
├── download_data.sh     # Script to download MPI Sintel and sample video datasets
├── Sintel/              # MPI Sintel dataset (populated by download_data.sh)
│   └── training/
│       ├── albedo/
│       ├── camdata_left/
│       ├── clean/
│       ├── depth/
│       ├── depth_viz/
│       └── final/
├── videos/              # Sample video sequences (populated by download_data.sh)
└── results/             # Generated outputs and analysis results
```

## Setup

### 1. Clone the Repository
```bash
git clone https://github.com/western-warrior/coordinate-quantization-project.git
cd coordinate-quantization-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Update or remove this step if you use a different environment manager such as Conda or Poetry.)*

### 3. Download Datasets
Run the included setup script to automatically download and organize the **MPI Sintel** training passes and **Intel IoT DevKit** sample videos into the expected directory structure:

```bash
chmod +x setup.sh
./setup.sh
```

> **Note:** The script downloads roughly **2 GB** of compressed archives and extracts them into `Sintel/` and `videos/`. Ensure you have at least **5 GB** of free disk space before running.

## Usage

Run the main analysis pipeline:
```bash
python main.py
```

Outputs are saved to `results/`.
