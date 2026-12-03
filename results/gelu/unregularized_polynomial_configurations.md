# Polynomial configurations without L1 regularization

These results cover the 4×256 MNIST and width-4 CIFAR-10 ReLU and GeLU checkpoints. MNIST was evaluated on the same 60,000 training images as the earlier ablation; CIFAR-10 was evaluated on 10,000 test images.

| Model | Degree | Verified ranges, one polynomial per layer: accuracy | Verified max deviation | Sampled ranges, one polynomial per neuron: accuracy | Sampled max deviation |
|---|---:|---:|---:|---:|---:|
| MNIST ReLU | 119 | 96.79% | 27,205 | 98.88% | 0.321 |
| MNIST GeLU | 119 | 76.75% | 3,250 | 99.85% | 0.101 |
| CIFAR ReLU | 119 | 63.50% | 22,518 | 64.96% | 0.646 |
| CIFAR ReLU | 247 | 64.75% | 22,403 | 65.02% | 0.203 |
| CIFAR GeLU | 119 | 61.13% | 184.16 | 67.90% | 0.00201 |
| CIFAR GeLU | 247 | 67.48% | 9.11 | 67.90% | 9.84e−10 |

Deviations compare polynomial and original network outputs. Verified values are upper bounds on the maximum absolute output-coordinate difference over the input box. Sampled values are empirical maxima on the same images used to fit the ranges; those fits were not verified.

The [MNIST](mnist/) and [CIFAR](cifar/) directories contain the JSON exports (`_verified_single.json` and `_sampled_per_neuron.json`) and the timestamped JLD2 results.
