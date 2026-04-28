# 去噪得分匹配教学（FashionMNIST）

Denoising Score Matching (Vincent 2011, Song & Ermon 2019) 的 PyTorch 实现。U-Net 估计 ∇ log p(x)，Langevin / 退火朗之万采样。

## 运行

```bash
python3 score_matching_tutorial.py
```

依赖：`torch`, `torchvision`, `matplotlib`, `numpy`
