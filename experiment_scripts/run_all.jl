
using VeryDiffPolyExperiments, VeryDiff

VeryDiff.ALMOST_ZERO_LEADING_COEFF_WARNING[] = false

VeryDiffPolyExperiments.warmup()

# VeryDiffPolyExperiments.run_mnist_experiment(degrees=20:20:100, n_threads=Threads.nthreads())

# VeryDiffPolyExperiments.run_collins_experiment(degrees=20:20:160, n_threads=Threads.nthreads())

# VeryDiffPolyExperiments.generate_cifar_large_scale()
# VeryDiffPolyExperiments.generate_collins_large_scale(degree=119)
# VeryDiffPolyExperiments.generate_heloc_large_scale(degree=27)
# VeryDiffPolyExperiments.generate_nn4sys_large_scale(degree=59)
# VeryDiffPolyExperiments.generate_cer_large_scale(degree=27)
# VeryDiffPolyExperiments.generate_mnist_large_scale(degree=119)

# VeryDiffPolyExperiments.run_mnist_l1_ablation(degrees=(20:20:100) ∪  [119])
# VeryDiffPolyExperiments.run_cifar_l1_ablation(degrees=(20:20:100) ∪ [119, 247])
# Julia-compatible Collins copies can be prepared with training/prepare_collins_onnx.py.
# VeryDiffPolyExperiments.run_collins_l1_ablation(degrees=(20:20:100) ∪ [119, 247])

# One polynomial per layer, verified ranges
VeryDiffPolyExperiments.generate_mnist(joinpath(@__DIR__, "../networks/mnist/mnist_relu_256x4.onnx"), [119]; max_polys_per_layer=1)
VeryDiffPolyExperiments.generate_mnist(joinpath(@__DIR__, "../networks/mnist/mnist_gelu_256x4.onnx"), [119]; max_polys_per_layer=1)
VeryDiffPolyExperiments.generate_cifar(joinpath(@__DIR__, "../networks/cifar/models_relu/best_model_relu_bn_4.onnx"), [119, 247]; max_polys_per_layer=1)
VeryDiffPolyExperiments.generate_cifar(joinpath(@__DIR__, "../networks/cifar/best_model_bn_4.onnx"), [119, 247]; max_polys_per_layer=1)

# One polynomial per neuron, sampled ranges
VeryDiffPolyExperiments.generate_mnist_sampling(joinpath(@__DIR__, "../networks/mnist/mnist_relu_256x4.onnx"), [119]; max_polys_per_layer=Inf)
VeryDiffPolyExperiments.generate_mnist_sampling(joinpath(@__DIR__, "../networks/mnist/mnist_gelu_256x4.onnx"), [119]; max_polys_per_layer=Inf)
VeryDiffPolyExperiments.generate_cifar_sampling(joinpath(@__DIR__, "../networks/cifar/models_relu/best_model_relu_bn_4.onnx"), [119, 247]; max_polys_per_layer=Inf)
VeryDiffPolyExperiments.generate_cifar_sampling(joinpath(@__DIR__, "../networks/cifar/best_model_bn_4.onnx"), [119, 247]; max_polys_per_layer=Inf)
