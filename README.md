# FashionMNIST Neural Network Experiments

This project contains a series of experiments and code examples for training and evaluating neural networks on the [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) dataset using PyTorch and torchvision. The code is organized in Jupyter notebooks and demonstrates data loading, preprocessing, model training, evaluation, and visualization.

## Features

- Loading and normalizing FashionMNIST dataset
- Building and training neural networks with PyTorch
- Data augmentation and noise injection
- Model evaluation and confusion matrix visualization
- Example code for plotting and data analysis

## Requirements

- Python 3.7+
- PyTorch
- torchvision
- numpy
- matplotlib
- Jupyter Notebook

Install dependencies with:

```bash
pip install torch torchvision numpy matplotlib notebook
```

## Usage

1. Clone the repository or copy the project files.
2. Start Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

3. Open `Untitled.ipynb` and run the cells to execute the experiments.

## Project Structure

- `Untitled.ipynb` — Main notebook with code for data loading, model training, and evaluation.
- `plot-data.csv` — Example data for plotting.
- `.ipynb_checkpoints/` — Jupyter notebook checkpoints (auto-generated).
- `README.md` — Project documentation.

## Example Code Snippets

**Loading FashionMNIST:**

```python
import torchvision.transforms as transforms
import torchvision
import torch

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
```

**Adding Random Noise:**

```python
def add_noise(imgs):
    noise = torch.randn_like(imgs) * 0.2
    noisy_imgs = imgs + noise
    return noisy_imgs
```

## References

- [FashionMNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [torchvision Documentation](https://pytorch.org/vision/stable/index.html)

---

_This project is for educational and experimental purposes._
