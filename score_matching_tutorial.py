"""
=============================================================================
  Score Matching 教学程序 (去噪得分匹配)
  ──────────────────────────────────────
  学习数据的得分函数 s(x) = ∇_x log p(x), 通过退火 Langevin 动力学采样.

  数据集: FashionMNIST 服饰 (28×28 灰度图)

  算法 (Denoising Score Matching, Vincent 2011 + Song & Ermon 2019):
    得分函数: s(x) = ∇_x log p(x)  — 指向概率密度增大的方向
    加噪:     x̃ = x + σ·ε,  ε ~ N(0,I)
    目标得分: ∇_x̃ log p_σ(x̃|x) = -ε/σ
    训练:     σ ~ LogUniform[σ_min, σ_max]
              L = E[ σ² · ‖s_θ(x̃, σ) + ε/σ‖² ]   (σ²加权 DSM 损失)
    采样:     退火 Langevin 动力学 —
              从 σ_max 到 σ_min 逐级降低噪声水平,
              每级执行 Langevin 更新: x ← x + (α/2)·s_θ(x,σ) + √α·z

  与 DDPM 的关键区别:
    - 预测目标: 得分 ∇log p_σ(x) 而非噪声 ε
    - 噪声水平: 连续 σ (几何序列) 而非离散时间步 t
    - 采样方法: 退火 Langevin 动力学 而非祖先采样/DDIM
    - 加噪公式: x̃ = x + σ·ε 而非 x_t = √ᾱ_t·x + √(1-ᾱ_t)·ε
    - 损失权重: σ² 加权 (使各尺度贡献均衡)

  架构: U-Net 风格 CNN + 正弦 σ 嵌入 + 跳跃连接

  可视化面板 (训练过程中实时更新):
    ① 损失曲线      — σ²加权 DSM 损失
    ② 生成样本      — 退火 Langevin 动力学生成的图像
    ③ 加噪与得分去噪  — 展示多尺度加噪 + Tweedie 公式去噪 (得分匹配核心)
    ④ Langevin 轨迹  — 退火 Langevin 采样的逐步去噪过程
    ⑤ 噪声水平调度   — σ_i 几何序列 + 步长/权重曲线

  训练结束后进入交互模式: 在噪声平面上点击, Langevin 采样生成图像
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import platform
import math
import copy

# ─── 中文字体配置 ─────────────────────────────────────────────────────────────
if platform.system() == 'Darwin':
    plt.rcParams['font.sans-serif'] = ['STHeiti', 'Songti SC', 'Arial Unicode MS']
elif platform.system() == 'Windows':
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
else:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# ─── 超参数 ──────────────────────────────────────────────────────────────────
SIGMA_MIN = 0.01            # 最小噪声水平
SIGMA_MAX = 25.0            # 最大噪声水平 (远大于数据范围 [0,1], 确保完全淹没信号)
N_LEVELS = 100              # 采样时噪声离散级数 (几何序列 σ_max → σ_min)
N_LANGEVIN = 3              # 每级 Langevin 更新步数
EPS_LANGEVIN = 2e-5         # Langevin 基础步长 ε
BATCH_SIZE = 128            # 批次大小
EPOCHS = 30                 # 训练轮数
LR = 2e-4                   # 学习率
TIME_DIM = 128              # 正弦 σ 嵌入维度
EMA_DECAY = 0.999           # EMA 指数衰减率
DENOISE_VIZ_EVERY = 5       # 面板③④ (得分去噪/Langevin 轨迹) 更新频率


def _get_device():
    """自动选择最佳计算设备: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = _get_device()


# =============================================================================
# 1. 噪声水平 (Noise Levels)
# =============================================================================

def geometric_sigmas(n_levels=N_LEVELS, sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN):
    """
    几何噪声序列 (Geometric Noise Schedule)
    ─────────────────────────────────────────
    从 σ_max 到 σ_min 的等比序列:
      σ_i = σ_max · (σ_min/σ_max)^(i/(L-1)),  i = 0, 1, ..., L-1

    与 DDPM 的余弦调度不同, Score Matching 使用几何序列,
    在对数空间中均匀分布, 确保每个尺度获得同等关注.

    参数:
        n_levels  — 噪声级数 L
        sigma_max — 最大噪声 σ_max
        sigma_min — 最小噪声 σ_min
    返回:
        sigmas — (L,) tensor, 从大到小排列
    """
    return torch.logspace(
        math.log10(sigma_max), math.log10(sigma_min), n_levels
    )


# ── 预计算噪声序列 (用于可视化和采样) ──
_sigmas = geometric_sigmas()  # (N_LEVELS,), 从 σ_max 到 σ_min


# =============================================================================
# 2. 模型定义: 得分网络 (Score Network)
# =============================================================================

def sinusoidal_embedding(t, dim):
    """
    正弦嵌入 (Sinusoidal Positional Embedding)
    ────────────────────────────────────────────
    将标量值映射为 dim 维向量.
    在 Score Matching 中用于编码 log(σ), 使网络能感知当前噪声水平.

    与 DDPM 的时间嵌入相同, 但输入从时间步 t 变为 log(σ).

    参数:
        t   — (B,) 标量值 (这里传入 log(σ))
        dim — 嵌入维度
    返回:
        (B, dim) 嵌入向量
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t[:, None] * freqs[None, :]     # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)


class ScoreNetwork(nn.Module):
    """
    得分网络 s_θ(x̃, σ): U-Net 风格 CNN + 噪声水平条件
    ──────────────────────────────────────────────────────
    输入: x̃ (B,1,28,28) 加噪图像 + σ (B,) 噪声水平
    输出: s  (B,1,28,28) 预测得分 ∇_x̃ log p_σ(x̃) (无激活, 可为任意实数)

    结构: 与 DDPM 的 NoisePredictor 完全相同
      编码器: 逐步下采样 28→14→7, 提取多尺度特征
      中间层: 7×7 瓶颈处理, 注入噪声水平信息
      解码器: 逐步上采样 7→14→28, 用跳跃连接恢复细节

    噪声水平注入方式:
      σ → log(σ) → sinusoidal(128) → MLP → Linear(128→channels) → 加到特征图

    关键差异: 条件变量从离散时间步 t 变为连续噪声水平 log(σ)
    """

    def __init__(self, time_dim=TIME_DIM):
        super().__init__()

        # ── σ 嵌入 MLP ──
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # ── 编码器 ──
        # Block 1: (1, 28, 28) → (64, 28, 28)  无下采样
        self.enc1_conv = nn.Conv2d(1, 64, 3, padding=1)
        self.enc1_norm = nn.GroupNorm(8, 64)

        # Block 2: (64, 28, 28) → (128, 14, 14)  下采样 ×2
        self.enc2_conv = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.enc2_norm = nn.GroupNorm(8, 128)
        self.enc2_time = nn.Linear(time_dim, 128)   # σ 注入

        # Block 3: (128, 14, 14) → (256, 7, 7)  下采样 ×2
        self.enc3_conv = nn.Conv2d(128, 256, 4, stride=2, padding=1)
        self.enc3_norm = nn.GroupNorm(8, 256)
        self.enc3_time = nn.Linear(time_dim, 256)   # σ 注入

        # ── 中间层 ──  (256, 7, 7) → (256, 7, 7)
        self.mid_conv = nn.Conv2d(256, 256, 3, padding=1)
        self.mid_norm = nn.GroupNorm(8, 256)
        self.mid_time = nn.Linear(time_dim, 256)    # σ 注入

        # ── 解码器 (含跳跃连接) ──
        # dec1: (256, 7, 7) → 上采样 (128, 14, 14), cat(enc2) → (256, 14, 14)
        self.dec1_conv = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)
        self.dec1_norm = nn.GroupNorm(8, 128)

        # dec2: (256, 14, 14) → 上采样 (64, 28, 28), cat(enc1) → (128, 28, 28)
        self.dec2_conv = nn.ConvTranspose2d(256, 64, 4, stride=2, padding=1)
        self.dec2_norm = nn.GroupNorm(8, 64)

        # 最终输出: (128, 28, 28) → (1, 28, 28)  无激活 (得分可为任意实数)
        self.final_conv = nn.Conv2d(128, 1, 3, padding=1)

    def forward(self, x, sigma):
        """
        前向传播
        ────────
        参数:
            x     — (B, 1, 28, 28) 加噪图像 x̃
            sigma — (B,) 噪声水平 σ (正数)
        返回:
            s — (B, 1, 28, 28) 预测得分 ∇_x̃ log p_σ(x̃)
        """
        # σ 嵌入: log(σ) → sinusoidal → MLP → (B, TIME_DIM)
        log_sigma = torch.log(sigma.clamp(min=1e-8))
        s_emb = sinusoidal_embedding(log_sigma, TIME_DIM)
        s_emb = self.time_mlp(s_emb)

        # ── 编码器 ──
        h1 = F.silu(self.enc1_norm(self.enc1_conv(x)))          # (B, 64, 28, 28)

        h2 = F.silu(self.enc2_norm(self.enc2_conv(h1)))          # (B, 128, 14, 14)
        h2 = h2 + self.enc2_time(s_emb)[:, :, None, None]       # + σ 信息

        h3 = F.silu(self.enc3_norm(self.enc3_conv(h2)))          # (B, 256, 7, 7)
        h3 = h3 + self.enc3_time(s_emb)[:, :, None, None]       # + σ 信息

        # ── 中间层 ──
        h = F.silu(self.mid_norm(self.mid_conv(h3)))             # (B, 256, 7, 7)
        h = h + self.mid_time(s_emb)[:, :, None, None]          # + σ 信息

        # ── 解码器 ──
        h = F.silu(self.dec1_norm(self.dec1_conv(h)))            # (B, 128, 14, 14)
        h = torch.cat([h, h2], dim=1)                            # skip → (B, 256, 14, 14)

        h = F.silu(self.dec2_norm(self.dec2_conv(h)))            # (B, 64, 28, 28)
        h = torch.cat([h, h1], dim=1)                            # skip → (B, 128, 28, 28)

        score = self.final_conv(h)                                # (B, 1, 28, 28)
        return score


# =============================================================================
# 3. 数据加载
# =============================================================================

def load_data():
    """
    加载 FashionMNIST 服饰数据集 (28×28 灰度图)
    ──────────────────────────────────────────────
    比 MNIST 手写数字更具挑战性, 纹理和形状更丰富.
    """
    transform = transforms.ToTensor()   # 输出 [0, 1]
    try:
        train_set = datasets.FashionMNIST('./data', train=True, download=False, transform=transform)
        test_set = datasets.FashionMNIST('./data', train=False, download=False, transform=transform)
    except RuntimeError:
        train_set = datasets.FashionMNIST('./data', train=True, download=True, transform=transform)
        test_set = datasets.FashionMNIST('./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# =============================================================================
# 4. 采样函数 (退火 Langevin 动力学)
# =============================================================================

@torch.no_grad()
def annealed_langevin_sample(model, n_samples, device,
                              n_levels=N_LEVELS, n_langevin=N_LANGEVIN,
                              eps=EPS_LANGEVIN):
    """
    退火 Langevin 动力学采样 (Annealed Langevin Dynamics)
    ──────────────────────────────────────────────────────
    Song & Ermon 2019 的核心采样算法:
    从高噪声到低噪声, 逐级使用 Langevin 动力学, 沿得分方向移动.

    算法:
      x ~ N(0, σ_max²·I)                          # 从大尺度噪声初始化
      For σ_i from σ_max to σ_min:
        α_i = ε · (σ_i / σ_min)²                  # 自适应步长
        For k = 1, ..., n_langevin:
          z ~ N(0, I)
          x ← x + (α_i/2) · s_θ(x, σ_i) + √α_i · z

    自适应步长 α_i ∝ σ_i²: 高噪声时大步移动, 低噪声时精细调整.
    直觉: 步长应与当前噪声尺度匹配, 否则会 undershoot 或 overshoot.

    参数:
        model     — ScoreNetwork (或其 EMA 副本)
        n_samples — 生成样本数量
        device    — 计算设备
        n_levels  — 噪声级数 L
        n_langevin — 每级 Langevin 步数
        eps       — 基础步长 ε
    返回:
        samples — (n_samples, 1, 28, 28) 生成图像, clamp 到 [0, 1]
    """
    model.eval()
    sigmas = geometric_sigmas(n_levels).to(device)

    # 从大尺度噪声初始化: x ~ N(0, σ_max²·I)
    x = SIGMA_MAX * torch.randn(n_samples, 1, 28, 28, device=device)

    for sigma in sigmas:
        # 自适应步长: α = ε · (σ/σ_min)²
        step_size = eps * (sigma / SIGMA_MIN) ** 2
        sigma_batch = torch.full((n_samples,), sigma.item(), device=device)

        for _ in range(n_langevin):
            # 预测得分
            score = model(x, sigma_batch)
            # Langevin 更新: x ← x + (α/2)·s + √α·z
            z = torch.randn_like(x)
            x = x + (step_size / 2) * score + math.sqrt(step_size) * z

    return x.clamp(0, 1)


@torch.no_grad()
def annealed_langevin_trajectory(model, xT, device, trajectory_steps=7,
                                  n_levels=N_LEVELS, n_langevin=N_LANGEVIN,
                                  eps=EPS_LANGEVIN):
    """
    带轨迹记录的退火 Langevin 采样 — 用于面板④
    ──────────────────────────────────────────────
    在采样过程中均匀保存快照, 展示从纯噪声到清晰图像的渐变过程.

    参数:
        model            — ScoreNetwork
        xT               — (n, 1, 28, 28) 初始噪声 (已按 σ_max 缩放)
        device           — 计算设备
        trajectory_steps — 保存的快照数
        n_levels         — 噪声级数
        n_langevin       — 每级 Langevin 步数
        eps              — 基础步长
    返回:
        samples    — (n, 1, 28, 28) 最终生成图像
        trajectory — list of (n, 1, 28, 28) CPU tensors + 对应 σ 值 list
    """
    model.eval()
    sigmas = geometric_sigmas(n_levels).to(device)
    n = xT.size(0)
    x = xT.clone().to(device)

    trajectory = []
    sigma_at_snapshot = []
    total_steps = n_levels * n_langevin
    save_indices = set(np.linspace(0, total_steps - 1, trajectory_steps).astype(int).tolist())
    step_count = 0

    for sigma in sigmas:
        step_size = eps * (sigma / SIGMA_MIN) ** 2
        sigma_batch = torch.full((n,), sigma.item(), device=device)

        for _ in range(n_langevin):
            if step_count in save_indices:
                trajectory.append(x.clamp(0, 1).cpu())
                sigma_at_snapshot.append(sigma.item())

            score = model(x, sigma_batch)
            z = torch.randn_like(x)
            x = x + (step_size / 2) * score + math.sqrt(step_size) * z
            step_count += 1

    # 确保最终状态被保存
    if len(trajectory) < trajectory_steps:
        trajectory.append(x.clamp(0, 1).cpu())
        sigma_at_snapshot.append(sigmas[-1].item())

    return x.clamp(0, 1), trajectory, sigma_at_snapshot


# =============================================================================
# 5. 可视化函数
# =============================================================================

def setup_figure():
    """创建 5 面板可视化窗口 (3行 × 2列, 底行全宽)"""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Score Matching 教学可视化 (去噪得分匹配) — FashionMNIST',
                 fontsize=16, fontweight='bold')
    gs = gridspec.GridSpec(3, 2, height_ratios=[25, 50, 25],
                           hspace=0.40, wspace=0.25,
                           left=0.07, right=0.97, top=0.93, bottom=0.06)

    ax_loss     = fig.add_subplot(gs[0, 0])   # ① 损失曲线
    ax_samples  = fig.add_subplot(gs[0, 1])   # ② 生成样本
    ax_score    = fig.add_subplot(gs[1, 0])   # ③ 加噪与得分去噪
    ax_langevin = fig.add_subplot(gs[1, 1])   # ④ Langevin 轨迹
    ax_schedule = fig.add_subplot(gs[2, :])   # ⑤ 噪声水平调度

    plt.ion()
    fig.show()
    return fig, ax_loss, ax_samples, ax_score, ax_langevin, ax_schedule


def plot_losses(ax, epoch_list, dsm_losses):
    """面板①: DSM 加权损失曲线"""
    ax.clear()
    ax.plot(epoch_list, dsm_losses, 'b-o', markersize=3,
            label='DSM 得分匹配损失', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (per sample)')
    ax.set_title('① 训练损失曲线 (DSM)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_samples(ax, ema_model, device, n=8):
    """
    面板②: 退火 Langevin 动力学生成的图像 (8列 × 2行)
    ────────────────────────────────────────────────────
    使用退火 Langevin 动力学 (100 级 × 3 步) 采样.
    """
    ax.clear()
    samples = annealed_langevin_sample(ema_model, n * 2, device).cpu()[:, 0]

    gap = 2
    img = np.zeros((2 * 28 + gap, n * 28 + (n - 1) * gap))
    for i in range(2):
        for j in range(n):
            idx = i * n + j
            r = i * (28 + gap)
            c = j * (28 + gap)
            img[r: r + 28, c: c + 28] = samples[idx].numpy()
    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    ax.set_title('② 生成样本 (退火 Langevin)')
    ax.axis('off')


def plot_forward_and_score(ax, model, sample_images, device):
    """
    面板③: 多尺度加噪 + 得分去噪可视化 (Score Matching 核心教学面板)
    ───────────────────────────────────────────────────────────────────
    展示去噪得分匹配的核心思想:
      上半 (4行): 加噪图像 x̃ = x + σ·ε, σ 从小到大
      下半 (4行): Tweedie 去噪 x̂ = x̃ + σ²·s_θ(x̃, σ)

    Tweedie 公式 (MMSE 估计):
      E[x | x̃] = x̃ + σ² · ∇_x̃ log p_σ(x̃)
    即: 用学到的得分做一步去噪, 可视化得分的"去噪能力".

    教学价值:
      - 低 σ: 加噪轻微, 去噪几乎完美 → 得分在低噪声下很准确
      - 高 σ: 加噪严重, 去噪恢复大致轮廓 → 得分捕捉全局结构
      - 对比上下行: 直观理解"得分 = 去噪方向"
    """
    ax.clear()
    model.eval()
    n_images = min(4, sample_images.size(0))
    n_sigmas = 7

    # 选择 7 个 σ 值 (对数等间距)
    sigma_values = np.logspace(
        np.log10(SIGMA_MIN), np.log10(SIGMA_MAX), n_sigmas
    )

    gap = 2
    separator = 4  # 上下半区之间的分隔
    n_rows = n_images * 2  # 上半 + 下半
    img_h = n_images * 28 + (n_images - 1) * gap + separator + n_images * 28 + (n_images - 1) * gap
    img_w = n_sigmas * 28 + (n_sigmas - 1) * gap
    canvas = np.ones((img_h, img_w)) * 0.5  # 灰色背景作为分隔

    for img_idx in range(n_images):
        x0 = sample_images[img_idx:img_idx + 1].to(device)  # (1, 1, 28, 28)
        noise = torch.randn_like(x0)

        for col_idx, sigma_val in enumerate(sigma_values):
            sigma_val = float(sigma_val)
            # 加噪: x̃ = x + σ·ε
            x_noisy = x0 + sigma_val * noise

            # Tweedie 去噪: x̂ = x̃ + σ²·s_θ(x̃, σ)
            sigma_batch = torch.full((1,), sigma_val, device=device)
            with torch.no_grad():
                score = model(x_noisy, sigma_batch)
            x_denoised = x_noisy + sigma_val ** 2 * score

            c = col_idx * (28 + gap)

            # 上半: 加噪图像
            r_top = img_idx * (28 + gap)
            canvas[r_top: r_top + 28, c: c + 28] = x_noisy[0, 0].clamp(0, 1).cpu().numpy()

            # 下半: 得分去噪
            r_bottom = n_images * (28 + gap) + separator + img_idx * (28 + gap) - gap
            canvas[r_bottom: r_bottom + 28, c: c + 28] = x_denoised[0, 0].clamp(0, 1).cpu().numpy()

    ax.imshow(canvas, cmap='gray', vmin=0, vmax=1)
    ax.set_title('③ 加噪(上) vs 得分去噪(下) — x̂ = x̃ + σ²·s_θ')
    ax.axis('off')

    # 顶部 σ 标注
    for col_idx, sigma_val in enumerate(sigma_values):
        x_pos = col_idx * (28 + gap) + 14
        ax.text(x_pos, -3, f'σ={sigma_val:.2g}', ha='center', va='bottom',
                fontsize=5, color='0.3')

    # 中间分区标注
    mid_y = n_images * (28 + gap) + separator / 2 - gap
    ax.text(img_w / 2, mid_y, '—— 上: 加噪 x̃   下: 得分去噪 x̂ ——',
            ha='center', va='center', fontsize=7, color='0.4',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))


def plot_langevin_trajectory(ax, ema_model, device, fixed_xT):
    """
    面板④: 退火 Langevin 采样轨迹可视化
    ──────────────────────────────────────
    展示退火 Langevin 动力学如何将纯噪声逐步去噪为清晰图像:
      8 个固定噪声起点 × 7 个快照 = 8行 × 7列
      从左到右: σ_max (纯噪声) → σ_min (生成图像)
    """
    ax.clear()
    n_rows = fixed_xT.size(0)   # 8
    n_cols = 7                   # 快照数

    _, trajectory, sigma_snapshots = annealed_langevin_trajectory(
        ema_model, fixed_xT, device, trajectory_steps=n_cols
    )

    gap = 2
    img_h = n_rows * 28 + (n_rows - 1) * gap
    img_w = n_cols * 28 + (n_cols - 1) * gap
    img = np.zeros((img_h, img_w))

    for col_idx, snap in enumerate(trajectory):
        for row_idx in range(min(n_rows, snap.size(0))):
            r = row_idx * (28 + gap)
            c = col_idx * (28 + gap)
            img[r: r + 28, c: c + 28] = snap[row_idx, 0].numpy()

    ax.imshow(img, cmap='gray', vmin=0, vmax=1)
    ax.set_title('④ 退火 Langevin 采样: 噪声 → 图像 (σ_max → σ_min)')
    ax.axis('off')

    # 顶部 σ 标注
    for col_idx, sigma_val in enumerate(sigma_snapshots[:n_cols]):
        x_pos = col_idx * (28 + gap) + 14
        ax.text(x_pos, -3, f'σ={sigma_val:.2g}', ha='center', va='bottom',
                fontsize=6, color='0.3')


def plot_sigma_schedule(ax):
    """
    面板⑤: 噪声水平调度
    ──────────────────
    展示几何噪声序列 σ_i, Langevin 步长 α_i, 和损失权重 λ_i = σ_i².

    与 DDPM 的余弦调度不同, Score Matching 使用几何序列 (对数线性).
    """
    ax.clear()
    sigmas = _sigmas.numpy()
    levels = np.arange(N_LEVELS)

    # 主 y 轴: σ 值 (对数刻度)
    color_sigma = 'tab:blue'
    ax.set_xlabel('噪声级别 i')
    ax.set_ylabel('σ_i (噪声水平)', color=color_sigma)
    ax.semilogy(levels, sigmas, 'b-', linewidth=2, label='σ_i (噪声水平)')
    ax.tick_params(axis='y', labelcolor=color_sigma)

    # 次 y 轴: 步长 α_i
    ax2 = ax.twinx()
    color_alpha = 'tab:red'
    step_sizes = EPS_LANGEVIN * (sigmas / SIGMA_MIN) ** 2
    ax2.semilogy(levels, step_sizes, 'r--', alpha=0.7, linewidth=1.5,
                 label='α_i = ε·(σ_i/σ_min)² (步长)')
    ax2.set_ylabel('α_i (Langevin 步长)', color=color_alpha)
    ax2.tick_params(axis='y', labelcolor=color_alpha)

    # 合并图例
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='center right')

    ax.set_title('⑤ 噪声水平调度 (几何序列)')
    ax.grid(True, alpha=0.3)


# =============================================================================
# 6. 交互模式: 在噪声平面上点击生成图像
# =============================================================================

def interactive_mode(ema_model, device):
    """
    训练结束后进入交互模式:
    ──────────────────────
    1. 对随机噪声做 PCA, 得到 2 个主方向作为坐标轴
    2. 左面板: 在 PCA 平面上显示网格生成结果
    3. 点击 → 重构初始噪声 → 退火 Langevin 采样 → 右面板显示生成图像

    使用退火 Langevin 动力学采样.

    注意: 高维高斯 (784维) 的 PCA 方向近似随机正交方向,
    但它提供了一个一致的坐标系来探索噪声空间.
    """
    from sklearn.decomposition import PCA

    print("\n" + "=" * 60)
    print("  进入交互模式: 在噪声平面上点击以生成图像")
    print("  (使用退火 Langevin 动力学采样)")
    print("  关闭窗口退出")
    print("=" * 60)

    ema_model.eval()
    n_grid = 10
    z_range = 2.5

    # PCA: 对 500 个随机噪声做降维, 确定坐标系
    z_samples = torch.randn(500, 1, 28, 28)
    z_flat = z_samples.view(500, -1).numpy().astype(np.float64)
    z_mean_flat = z_flat.mean(axis=0)
    pca = PCA(n_components=2)
    pca.fit(z_flat)
    pc1 = pca.components_[0]   # (784,)
    pc2 = pca.components_[1]   # (784,)

    fig, (ax_grid, ax_gen) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('交互模式: 点击噪声平面生成图像 (Score Matching + Langevin)',
                 fontsize=14, fontweight='bold')

    # 生成网格背景 (使用较少步数加速: 50级 × 2步)
    print("  ⏳ 正在生成交互网格 (退火 Langevin 采样) ...")
    alphas_grid = np.linspace(-z_range, z_range, n_grid)
    betas_grid = np.linspace(-z_range, z_range, n_grid)
    canvas = np.zeros((n_grid * 28, n_grid * 28))
    sigmas_grid_sample = geometric_sigmas(50).to(device)

    with torch.no_grad():
        for i, beta_val in enumerate(reversed(betas_grid)):
            for j, alpha_val in enumerate(alphas_grid):
                z_np = z_mean_flat + alpha_val * pc1 + beta_val * pc2
                x = torch.tensor(z_np, dtype=torch.float32).view(1, 1, 28, 28).to(device)
                x = x * SIGMA_MAX  # 按 σ_max 缩放

                for sigma in sigmas_grid_sample:
                    step_size = EPS_LANGEVIN * (sigma / SIGMA_MIN) ** 2
                    sigma_batch = torch.full((1,), sigma.item(), device=device)
                    for _ in range(2):
                        score = ema_model(x, sigma_batch)
                        z = torch.randn_like(x)
                        x = x + (step_size / 2) * score + math.sqrt(step_size) * z

                canvas[i * 28: (i + 1) * 28, j * 28: (j + 1) * 28] = x.clamp(0, 1).cpu()[0, 0].numpy()
    print("  ✓ 网格生成完成")

    ax_grid.imshow(canvas, cmap='gray', vmin=0, vmax=1,
                   extent=[-z_range, z_range, -z_range, z_range])
    ax_grid.set_title('点击此处 (噪声 PCA 平面)')
    ax_grid.set_xlabel('PC1')
    ax_grid.set_ylabel('PC2')

    ax_gen.set_title('生成结果')
    ax_gen.axis('off')
    gen_img = ax_gen.imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    marker, = ax_grid.plot([], [], 'r+', markersize=20, markeredgewidth=3)

    def on_click(event):
        if event.inaxes != ax_grid:
            return
        a, b = event.xdata, event.ydata
        marker.set_data([a], [b])

        with torch.no_grad():
            z_np = z_mean_flat + a * pc1 + b * pc2
            x = torch.tensor(z_np, dtype=torch.float32).view(1, 1, 28, 28).to(device)
            x = x * SIGMA_MAX

            for sigma in sigmas_grid_sample:
                step_size = EPS_LANGEVIN * (sigma / SIGMA_MIN) ** 2
                sigma_batch = torch.full((1,), sigma.item(), device=device)
                for _ in range(2):
                    score = ema_model(x, sigma_batch)
                    z = torch.randn_like(x)
                    x = x + (step_size / 2) * score + math.sqrt(step_size) * z

            generated = x.clamp(0, 1).cpu()[0, 0].numpy()

        gen_img.set_data(generated)
        ax_gen.set_title(f'生成结果  PC1={a:.2f}, PC2={b:.2f}')
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.ioff()
    plt.show()


# =============================================================================
# 7. 训练主循环
# =============================================================================

def train():
    print(f"设备: {DEVICE}")
    print(f"噪声范围: σ ∈ [{SIGMA_MIN}, {SIGMA_MAX}]")
    print(f"采样级数: {N_LEVELS} 级 × {N_LANGEVIN} 步 = {N_LEVELS * N_LANGEVIN} 次得分评估")
    print(f"Langevin 基础步长: {EPS_LANGEVIN}")
    print(f"EMA 衰减率: {EMA_DECAY}")
    print(f"训练轮数: {EPOCHS}")
    print()

    # ── 加载数据 ──
    train_loader, test_loader = load_data()
    print(f"训练集: {len(train_loader.dataset)} 张图像")

    # ── 创建模型 ──
    model = ScoreNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ── EMA 模型 (用于采样, 生成更平滑的结果) ──
    ema_model = copy.deepcopy(model)
    ema_model.eval()

    # ── 初始化可视化 ──
    fig, ax_loss, ax_samples, ax_score, ax_langevin, ax_schedule = setup_figure()

    epoch_list = []
    dsm_losses_hist = []

    # ── 固定噪声用于 Langevin 轨迹面板 (每次更新复用, 观察训练进展) ──
    fixed_xT = SIGMA_MAX * torch.randn(8, 1, 28, 28, device=DEVICE)

    # ── 取一批测试图用于面板③加噪+得分去噪演示 ──
    test_sample = next(iter(test_loader))[0][:4].cpu()  # (4, 1, 28, 28)

    # ── 面板⑤ 仅绘制一次 (噪声调度不依赖模型) ──
    schedule_plotted = False

    # ── 缓存 Langevin 轨迹面板 ──
    langevin_cache = None

    # ── 训练循环 ──
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        n_samples = 0

        for batch_x, _ in train_loader:
            batch_x = batch_x.to(DEVICE)       # (B, 1, 28, 28), [0, 1]
            bs = batch_x.size(0)

            # ── Score Matching 训练步骤 ──
            # 1. 采样噪声水平 σ ~ LogUniform[σ_min, σ_max]
            log_sigma = (torch.rand(bs, device=DEVICE)
                         * (math.log(SIGMA_MAX) - math.log(SIGMA_MIN))
                         + math.log(SIGMA_MIN))
            sigma = log_sigma.exp()                          # (B,)

            # 2. 采样噪声 ε ~ N(0, I)
            noise = torch.randn_like(batch_x)

            # 3. 加噪: x̃ = x + σ·ε
            x_noisy = batch_x + sigma[:, None, None, None] * noise

            # 4. 模型预测得分 s_θ(x̃, σ)
            score_pred = model(x_noisy, sigma)

            # 5. 目标得分: -ε/σ (来自 ∇_x̃ log p_σ(x̃|x))
            target = -noise / sigma[:, None, None, None]

            # 6. σ²加权 DSM 损失: E[σ² · ‖s_θ + ε/σ‖²]
            #    等价于 E[‖σ·s_θ + ε‖²] — 使各尺度贡献均衡
            loss = (sigma[:, None, None, None] ** 2
                    * (score_pred - target) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # 7. EMA 更新
            with torch.no_grad():
                for ema_p, model_p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(EMA_DECAY).add_(model_p.data, alpha=1 - EMA_DECAY)

            total_loss += loss.item() * bs
            n_samples += bs

        # ── 记录损失 ──
        avg_loss = total_loss / n_samples
        epoch_list.append(epoch)
        dsm_losses_hist.append(avg_loss)

        print(f"Epoch {epoch:3d}/{EPOCHS}  |  DSM 得分匹配损失: {avg_loss:.6f}")

        # ── 更新可视化 ──
        ema_model.eval()

        # 面板① 损失曲线 (每轮)
        plot_losses(ax_loss, epoch_list, dsm_losses_hist)

        # 面板② 生成样本 (每轮, 退火 Langevin)
        plot_samples(ax_samples, ema_model, DEVICE)

        # 面板③ 加噪与得分去噪 (每 DENOISE_VIZ_EVERY 个 epoch)
        if epoch % DENOISE_VIZ_EVERY == 1 or epoch == EPOCHS:
            print(f"    ⏳ 正在更新得分去噪面板 ...")
            plot_forward_and_score(ax_score, ema_model, test_sample, DEVICE)
            print(f"    ✓ 得分去噪面板更新完成")

        # 面板④ Langevin 轨迹 (每 DENOISE_VIZ_EVERY 个 epoch)
        if epoch % DENOISE_VIZ_EVERY == 1 or epoch == EPOCHS:
            print(f"    ⏳ 正在生成 Langevin 采样轨迹 ({N_LEVELS}级 × {N_LANGEVIN}步) ...")
            plot_langevin_trajectory(ax_langevin, ema_model, DEVICE, fixed_xT)
            langevin_cache = True
            print(f"    ✓ Langevin 轨迹更新完成")
        elif langevin_cache is None:
            # 第一轮一定要画
            print(f"    ⏳ 正在生成 Langevin 采样轨迹 ({N_LEVELS}级 × {N_LANGEVIN}步) ...")
            plot_langevin_trajectory(ax_langevin, ema_model, DEVICE, fixed_xT)
            langevin_cache = True
            print(f"    ✓ Langevin 轨迹更新完成")

        # 面板⑤ 噪声水平调度 (仅首次)
        if not schedule_plotted:
            plot_sigma_schedule(ax_schedule)
            schedule_plotted = True

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    print("\n训练完成!")
    plt.ioff()

    # ── 进入交互模式 ──
    interactive_mode(ema_model, DEVICE)


if __name__ == '__main__':
    train()
