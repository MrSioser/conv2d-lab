## Експеримент 3: найкраща власна реалізація проти бібліотечної (PyTorch / cuDNN)

| Мережа    | Пристрій   | Шар                 | Найкраща власна             |   Її час, мс |   Бібліотека, мс |   Відставання, разів |
|:----------|:-----------|:--------------------|:----------------------------|-------------:|-----------------:|---------------------:|
| ResNet-18 | CPU        | conv1               | im2col + GEMM               |        10.53 |             2.73 |                 3.86 |
| ResNet-18 | CPU        | layer1.conv         | im2col + GEMM               |        11.09 |             3.76 |                 2.95 |
| ResNet-18 | CPU        | layer2.0.conv1      | im2col + GEMM               |         3.85 |             1.53 |                 2.52 |
| ResNet-18 | CPU        | layer2.0.downsample | im2col + GEMM               |         0.60 |             0.44 |                 1.36 |
| ResNet-18 | CPU        | layer2.conv         | Winograd F(2×2, 3×3)        |         9.30 |             3.44 |                 2.70 |
| ResNet-18 | CPU        | layer3.0.conv1      | im2col + GEMM               |         3.01 |             1.60 |                 1.88 |
| ResNet-18 | CPU        | layer3.0.downsample | im2col + GEMM               |         0.42 |             0.53 |                 0.78 |
| ResNet-18 | CPU        | layer3.conv         | Winograd F(2×2, 3×3)        |         4.80 |             3.56 |                 1.35 |
| ResNet-18 | CPU        | layer4.0.conv1      | im2col + GEMM               |         3.30 |             3.22 |                 1.02 |
| ResNet-18 | CPU        | layer4.0.downsample | im2col + GEMM               |         0.46 |             0.41 |                 1.14 |
| ResNet-18 | CPU        | layer4.conv         | im2col + GEMM               |         6.20 |             4.00 |                 1.55 |
| ResNet-18 | GPU        | conv1               | im2col + GEMM (CUDA)        |         0.53 |             0.22 |                 2.46 |
| ResNet-18 | GPU        | layer1.conv         | im2col + GEMM (CUDA)        |         0.61 |             0.15 |                 4.03 |
| ResNet-18 | GPU        | layer2.0.conv1      | im2col + GEMM (CUDA)        |         0.38 |             0.12 |                 3.19 |
| ResNet-18 | GPU        | layer2.0.downsample | Пряма згортка (CUDA)        |         0.15 |             0.08 |                 1.83 |
| ResNet-18 | GPU        | layer2.conv         | im2col + GEMM (CUDA)        |         0.49 |             0.15 |                 3.27 |
| ResNet-18 | GPU        | layer3.0.conv1      | im2col + GEMM (CUDA)        |         0.43 |             0.14 |                 3.11 |
| ResNet-18 | GPU        | layer3.0.downsample | Пряма згортка (CUDA)        |         0.17 |             0.06 |                 2.84 |
| ResNet-18 | GPU        | layer3.conv         | im2col + GEMM (CUDA)        |         0.34 |             0.15 |                 2.25 |
| ResNet-18 | GPU        | layer4.0.conv1      | im2col + GEMM (CUDA)        |         0.33 |             0.20 |                 1.65 |
| ResNet-18 | GPU        | layer4.0.downsample | Пряма згортка (CUDA)        |         0.13 |             0.06 |                 2.14 |
| ResNet-18 | GPU        | layer4.conv         | im2col + GEMM (CUDA)        |         0.35 |             0.28 |                 1.25 |
| VGG-16    | CPU        | conv1_1             | im2col + GEMM               |        26.01 |             4.44 |                 5.86 |
| VGG-16    | CPU        | conv1_2             | Winograd F(2×2, 3×3)        |       146.84 |            38.10 |                 3.85 |
| VGG-16    | CPU        | conv2_1             | Winograd F(2×2, 3×3)        |        43.91 |            18.90 |                 2.32 |
| VGG-16    | CPU        | conv2_2             | Winograd F(2×2, 3×3)        |        81.55 |            35.95 |                 2.27 |
| VGG-16    | CPU        | conv3_1             | Winograd F(2×2, 3×3)        |        24.48 |            17.82 |                 1.37 |
| VGG-16    | CPU        | conv3_2             | Winograd F(2×2, 3×3)        |       119.29 |            52.64 |                 2.27 |
| VGG-16    | CPU        | conv4_1             | Winograd F(2×2, 3×3)        |        20.31 |            17.34 |                 1.17 |
| VGG-16    | CPU        | conv4_2             | Winograd F(2×2, 3×3)        |        39.17 |            35.35 |                 1.11 |
| VGG-16    | CPU        | conv5               | Winograd F(2×2, 3×3)        |        15.27 |             9.57 |                 1.59 |
| VGG-16    | GPU        | conv1_1             | Пряма згортка (CUDA)        |         0.63 |             0.23 |                 2.68 |
| VGG-16    | GPU        | conv1_2             | Winograd F(2×2, 3×3) (CUDA) |         2.63 |             0.61 |                 4.32 |
| VGG-16    | GPU        | conv2_1             | im2col + GEMM (CUDA)        |         1.04 |             0.32 |                 3.22 |
| VGG-16    | GPU        | conv2_2             | Winograd F(2×2, 3×3) (CUDA) |         1.64 |             0.52 |                 3.18 |
| VGG-16    | GPU        | conv3_1             | im2col + GEMM (CUDA)        |         0.74 |             0.29 |                 2.55 |
| VGG-16    | GPU        | conv3_2             | Winograd F(2×2, 3×3) (CUDA) |         1.13 |             0.55 |                 2.06 |
| VGG-16    | GPU        | conv4_1             | im2col + GEMM (CUDA)        |         0.64 |             0.40 |                 1.61 |
| VGG-16    | GPU        | conv4_2             | im2col + GEMM (CUDA)        |         1.06 |             0.72 |                 1.46 |
| VGG-16    | GPU        | conv5               | im2col + GEMM (CUDA)        |         0.55 |             0.34 |                 1.62 |
