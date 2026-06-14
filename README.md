# energy-pinn
Energy‑constrained PINN for a driven damped oscillator – high‑accuracy version.

# Energy‑Constrained PINN for a Driven Damped Oscillator

This repository contains the Python implementation described in the paper:

**“Global Energy‑Conserving Physics‑Informed Neural Networks for Driven Damped Oscillators: An AI‑Augmented Study with Reproducible Code”**

The code reproduces all figures and numerical experiments. Random seeds are fixed for exact reproducibility.

## Files
- `pinn_oscillator_energy.py` – Main script (forward, ablation, resonance, inverse problems).
- `requirements.txt` – Python dependencies.
- Figures will be saved as `Fig1_forward.pdf`, `Fig2_resonance.pdf`, `Fig3_ablation.pdf`, `Fig4_inverse.pdf`.

## Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/NoorMath/energy-pinn.git
   cd energy-pinn

2. (Optional) Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux/Mac
   venv\Scripts\activate         # Windows

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   
5. Run the script:
   ```bash
   python pinn_oscillator_energy.py

All figures will be generated and saved as PDF files.

## Reproducibility
The script uses fixed random seeds (torch.manual_seed(42), np.random.seed(42)) throughout.
Running it on the same machine/PyTorch version should give bit‑identical results.
