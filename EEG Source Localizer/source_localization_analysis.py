"""
EEG 源定位分析脚本
==================
本脚本用于读取 BioSemi .bdf 格式的 EEG 数据，并使用 MNE-Python 进行源空间分析。
由于没有受试者个人的 MRI 数据，我们使用 MNE 提供的标准平均脑模板 fsaverage。

作者: EEG Analysis Script
日期: 2026-01-11
"""

import os
import numpy as np
import mne
from mne.datasets import fetch_fsaverage
from mne.minimum_norm import make_inverse_operator, apply_inverse

# ============================================================================
# 配置参数
# ============================================================================

# BDF 数据文件路径 - 请根据实际情况修改
BDF_FILE_PATH = r"XXXXX.bdf"

# 滤波参数
LOW_FREQ = 1.0   # 高通滤波截止频率 (Hz)
HIGH_FREQ = 40.0  # 低通滤波截止频率 (Hz)

# 源定位方法: 'dSPM' 或 'sLORETA' 或 'MNE'
SOURCE_METHOD = 'dSPM'

# 信噪比参数（用于正则化）
SNR = 3.0
LAMBDA2 = 1.0 / SNR ** 2  # 正则化参数

# ============================================================================
# 第一步：加载 BDF 数据
# ============================================================================
print("=" * 60)
print("第一步：加载 BDF 数据")
print("=" * 60)

# 使用 mne.io.read_raw_bdf 读取 BioSemi BDF 格式数据
# preload=True 表示将数据直接加载到内存中，方便后续处理
raw = mne.io.read_raw_bdf(BDF_FILE_PATH, preload=True, verbose=True)

# 打印原始数据信息
print(f"\n原始数据信息:")
print(f"  - 采样率: {raw.info['sfreq']} Hz")
print(f"  - 通道数: {len(raw.ch_names)}")
print(f"  - 数据时长: {raw.times[-1]:.2f} 秒")
print(f"  - 通道名称: {raw.ch_names[:10]}...")  # 只显示前10个通道

# ============================================================================
# 第二步：预处理 - 带通滤波
# ============================================================================
print("\n" + "=" * 60)
print("第二步：预处理 - 带通滤波")
print("=" * 60)

# 应用带通滤波器 (1-40 Hz)
# 这可以去除直流漂移（低于1Hz）和高频噪声/工频干扰（高于40Hz）
raw.filter(l_freq=LOW_FREQ, h_freq=HIGH_FREQ, fir_design='firwin', verbose=True)
print(f"已应用 {LOW_FREQ}-{HIGH_FREQ} Hz 带通滤波")

# ============================================================================
# 第三步：设置电极位置 (Montage)
# ============================================================================
print("\n" + "=" * 60)
print("第三步：设置电极位置 (Montage)")
print("=" * 60)

# BioSemi 系统通常使用 A1-A32, B1-B32 等命名方式
# 我们需要将其映射到标准的 10-20 系统名称

# BioSemi 64通道到标准10-20系统的映射表
# 这是一个常见的映射关系，实际映射可能需要根据具体的电极帽配置调整
BIOSEMI_64_TO_10_20 = {
    'A1': 'Fp1', 'A2': 'AF7', 'A3': 'AF3', 'A4': 'F1',
    'A5': 'F3', 'A6': 'F5', 'A7': 'F7', 'A8': 'FT7',
    'A9': 'FC5', 'A10': 'FC3', 'A11': 'FC1', 'A12': 'C1',
    'A13': 'C3', 'A14': 'C5', 'A15': 'T7', 'A16': 'TP7',
    'A17': 'CP5', 'A18': 'CP3', 'A19': 'CP1', 'A20': 'P1',
    'A21': 'P3', 'A22': 'P5', 'A23': 'P7', 'A24': 'P9',
    'A25': 'PO7', 'A26': 'PO3', 'A27': 'O1', 'A28': 'Iz',
    'A29': 'Oz', 'A30': 'POz', 'A31': 'Pz', 'A32': 'CPz',
    'B1': 'Fp2', 'B2': 'AF8', 'B3': 'AF4', 'B4': 'AFz',
    'B5': 'Fz', 'B6': 'F2', 'B7': 'F4', 'B8': 'F6',
    'B9': 'F8', 'B10': 'FT8', 'B11': 'FC6', 'B12': 'FC4',
    'B13': 'FC2', 'B14': 'FCz', 'B15': 'Cz', 'B16': 'C2',
    'B17': 'C4', 'B18': 'C6', 'B19': 'T8', 'B20': 'TP8',
    'B21': 'CP6', 'B22': 'CP4', 'B23': 'CP2', 'B24': 'P2',
    'B25': 'P4', 'B26': 'P6', 'B27': 'P8', 'B28': 'P10',
    'B29': 'PO8', 'B30': 'PO4', 'B31': 'O2', 'B32': 'I2',
}

def setup_montage(raw_data, mapping=None):
    """
    设置电极位置（Montage）
    
    该函数会尝试以下步骤：
    1. 如果提供了映射表，将 BioSemi 通道名映射到标准 10-20 名称
    2. 加载标准 10-20 电极位置
    3. 仅保留与标准 montage 匹配的通道
    
    参数:
        raw_data: MNE Raw 对象
        mapping: 通道名称映射字典 (BioSemi -> 10-20)
    
    返回:
        处理后的 Raw 对象
    """
    
    # 获取当前通道名称
    original_ch_names = raw_data.ch_names.copy()
    print(f"原始通道名称 (前20个): {original_ch_names[:20]}")
    
    # 加载标准 10-20 montage
    montage = mne.channels.make_standard_montage('standard_1020')
    standard_ch_names = montage.ch_names
    print(f"标准 10-20 系统包含 {len(standard_ch_names)} 个电极位置")
    
    # 检查是否需要重命名通道
    # 判断是否存在 BioSemi 格式的通道名 (如 A1, B1 等)
    biosemi_pattern = any(ch.startswith(('A', 'B')) and ch[1:].isdigit() for ch in original_ch_names)
    
    if biosemi_pattern and mapping:
        print("\n检测到 BioSemi 通道命名格式，正在进行通道映射...")
        
        # 创建重命名字典（仅包含存在于原始数据中的通道）
        rename_dict = {}
        for old_name, new_name in mapping.items():
            if old_name in original_ch_names:
                rename_dict[old_name] = new_name
        
        if rename_dict:
            print(f"将重命名 {len(rename_dict)} 个通道")
            raw_data.rename_channels(rename_dict)
            print("通道重命名完成")
    
    # 获取更新后的通道名称
    current_ch_names = raw_data.ch_names
    
    # 找出与标准 montage 匹配的 EEG 通道
    # 首先标记所有可能的 EEG 通道
    matched_channels = []
    unmatched_channels = []
    
    for ch in current_ch_names:
        ch_upper = ch.upper()
        # 检查是否在标准 montage 中（不区分大小写）
        if any(ch_upper == std_ch.upper() for std_ch in standard_ch_names):
            matched_channels.append(ch)
        else:
            unmatched_channels.append(ch)
    
    print(f"\n匹配到标准 10-20 系统的通道数: {len(matched_channels)}")
    print(f"未匹配的通道数: {len(unmatched_channels)}")
    
    if matched_channels:
        print(f"匹配的通道: {matched_channels}")
    
    if len(matched_channels) < 10:
        print("\n警告: 匹配的通道数较少，尝试使用 BioSemi montage...")
        # 尝试使用 BioSemi 专用的 montage
        try:
            biosemi_montage = mne.channels.make_standard_montage('biosemi64')
            raw_data.set_montage(biosemi_montage, on_missing='warn')
            print("已设置 BioSemi 64 通道 montage")
            return raw_data
        except Exception as e:
            print(f"设置 BioSemi montage 失败: {e}")
    
    # 仅保留匹配的通道
    if matched_channels:
        # 选择匹配的通道
        raw_data.pick_channels(matched_channels, ordered=False)
        
        # 确保通道类型设置为 EEG
        raw_data.set_channel_types({ch: 'eeg' for ch in raw_data.ch_names})
        
        # 设置 montage
        raw_data.set_montage(montage, on_missing='warn')
        print(f"\n已设置标准 10-20 montage，当前通道数: {len(raw_data.ch_names)}")
    
    return raw_data

# 应用 montage 设置
raw = setup_montage(raw, BIOSEMI_64_TO_10_20)

# 如果通道数太少，给出警告
if len(raw.ch_names) < 10:
    print("\n" + "!" * 60)
    print("警告: 可用的 EEG 通道数量较少，源定位结果可能不准确！")
    print("!" * 60)

# 设置平均参考
print("\n设置平均参考...")
raw.set_eeg_reference('average', projection=True)

# ============================================================================
# 第四步：获取 fsaverage 模板数据
# ============================================================================
print("\n" + "=" * 60)
print("第四步：获取 fsaverage 模板数据")
print("=" * 60)

# 下载/获取 fsaverage 数据目录
# fsaverage 是 FreeSurfer 提供的标准平均脑模板
# 包含了皮层表面、源空间、BEM 模型等
fs_dir = fetch_fsaverage(verbose=True)
subjects_dir = os.path.dirname(fs_dir)

print(f"fsaverage 数据目录: {fs_dir}")
print(f"subjects 目录: {subjects_dir}")

# 定义 fsaverage 相关文件路径
subject = 'fsaverage'

# 源空间文件 (source space)
# 源空间定义了大脑皮层上的源点分布
src_file = os.path.join(fs_dir, 'bem', 'fsaverage-ico-5-src.fif')

# BEM 模型文件 (boundary element model)
# BEM 用于计算从源到头皮的电场传播
bem_file = os.path.join(fs_dir, 'bem', 'fsaverage-5120-5120-5120-bem-sol.fif')

print(f"源空间文件: {src_file}")
print(f"BEM 文件: {bem_file}")

# 加载源空间
print("\n加载源空间 (Source Space)...")
src = mne.read_source_spaces(src_file, verbose=True)
print(f"源空间包含 {src[0]['nuse']} (左半球) + {src[1]['nuse']} (右半球) 个源点")

# 加载 BEM 解
print("\n加载 BEM 解...")
bem = mne.read_bem_solution(bem_file, verbose=True)

# ============================================================================
# 第五步：构建正向解 (Forward Solution)
# ============================================================================
print("\n" + "=" * 60)
print("第五步：构建正向解 (Forward Solution)")
print("=" * 60)

# 关于变换矩阵 (trans) 的说明：
# trans 定义了从头皮电极坐标系到 MRI 坐标系的变换
# 由于我们使用的是标准 fsaverage 模板和标准 10-20 电极位置，
# MNE 提供了一个预计算的标准变换矩阵 'fsaverage'
# 这个变换假设标准电极位置已经与 fsaverage 头模型对齐

# 对于真实数据，通常需要：
# 1. 使用数字化仪获取受试者的头部形状和电极位置
# 2. 使用 mne.gui.coregistration 进行手动配准
# 但使用标准模板时，可以使用预定义的变换

# 获取标准的 fsaverage 变换矩阵
trans = 'fsaverage'  # MNE 会自动使用内置的 fsaverage 变换

print("使用 'fsaverage' 标准变换矩阵进行头模型对齐")
print("注意: 这假设电极位置遵循标准 10-20 系统布局")

# 计算正向解
# 正向解描述了每个源点的活动如何在头皮电极上产生电位
print("\n计算正向解...")
fwd = mne.make_forward_solution(
    raw.info,           # 包含通道信息的 Info 对象
    trans=trans,        # 变换矩阵
    src=src,            # 源空间
    bem=bem,            # BEM 模型
    meg=False,          # 不使用 MEG（我们只有 EEG）
    eeg=True,           # 使用 EEG
    mindist=5.0,        # 源点到内颅表面的最小距离 (mm)
    n_jobs=-1,          # 使用所有可用 CPU 核心
    verbose=True
)

print(f"\n正向解信息:")
print(f"  - 源空间类型: {fwd['src'][0]['type']}")
print(f"  - 源点总数: {fwd['nsource']}")
print(f"  - EEG 通道数: {len(mne.pick_types(fwd['info'], eeg=True))}")

# 将正向解转换为表面定向（保持自由方向）
# surf_ori=True: 使用表面法向量作为主方向
# force_fixed=False: 保持自由方向，这对于使用深度加权是必需的
# 注意：当使用 depth 加权 + loose=0 时，正向解必须是自由方向的
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=False, verbose=True)
print("已将正向解转换为表面定向（自由方向）")

# ============================================================================
# 第六步：创建 Epochs 或选择时间段
# ============================================================================
print("\n" + "=" * 60)
print("第六步：创建数据片段 (Epochs)")
print("=" * 60)

# 对于源定位，我们需要创建 epochs 或选择感兴趣的时间段
# 这里我们检查是否有事件标记，如果没有则创建固定长度的 epochs

# 尝试查找事件
try:
    events = mne.find_events(raw, stim_channel='Status', verbose=True)
    print(f"找到 {len(events)} 个事件")
    
    # 如果有事件，创建基于事件的 epochs
    if len(events) > 0:
        # 使用第一种事件类型
        event_id = {f'event_{events[0, 2]}': events[0, 2]}
        epochs = mne.Epochs(
            raw, events, event_id,
            tmin=-0.2, tmax=0.5,  # 事件前200ms到事件后500ms
            baseline=(None, 0),   # 基线校正：使用事件前的数据
            preload=True,
            verbose=True
        )
    else:
        raise ValueError("没有找到有效事件")
        
except Exception as e:
    print(f"无法使用事件创建 epochs: {e}")
    print("将使用固定长度的 epochs...")
    
    # 创建固定长度的 epochs（每个 2 秒）
    epochs = mne.make_fixed_length_epochs(
        raw,
        duration=2.0,      # 每个 epoch 2秒
        overlap=0.5,       # 重叠 0.5秒
        preload=True,
        verbose=True
    )

print(f"\n创建了 {len(epochs)} 个 epochs")
print(f"每个 epoch 时长: {epochs.times[-1] - epochs.times[0]:.3f} 秒")

# ============================================================================
# 第七步：计算噪声协方差矩阵 (Noise Covariance)
# ============================================================================
print("\n" + "=" * 60)
print("第七步：计算噪声协方差矩阵")
print("=" * 60)

# 噪声协方差矩阵描述了各通道噪声之间的相关性
# 理想情况下，应该使用空房间记录或基线期数据计算
# 这里我们使用两种方法：

# 方法1：使用 epochs 的基线期（如果有的话）
# 方法2：使用整个 epochs 数据估计（适用于连续数据）

try:
    # 尝试使用基线期计算协方差
    noise_cov = mne.compute_covariance(
        epochs,
        tmax=0,  # 只使用时间 < 0 的数据（基线期）
        method='empirical',
        verbose=True
    )
    print("使用基线期计算噪声协方差")
except Exception as e:
    print(f"基线期协方差计算失败: {e}")
    # 使用整个数据计算
    noise_cov = mne.compute_covariance(
        epochs,
        method='empirical',
        verbose=True
    )
    print("使用整个 epochs 数据计算噪声协方差")

# 可选：正则化协方差矩阵以提高稳定性
noise_cov = mne.cov.regularize(noise_cov, raw.info, eeg=0.1, verbose=True)
print("已对噪声协方差矩阵进行正则化")

# ============================================================================
# 第八步：构建逆向算子 (Inverse Operator)
# ============================================================================
print("\n" + "=" * 60)
print("第八步：构建逆向算子 (Inverse Operator)")
print("=" * 60)

# 逆向算子结合了正向解和噪声协方差
# 它定义了如何从头皮电位反推源活动

inverse_operator = make_inverse_operator(
    epochs.info,      # 数据信息
    fwd,              # 正向解
    noise_cov,        # 噪声协方差
    loose=0.2,        # 0.2 = 主要沿表面法向，但允许少量偏离（推荐值）
                      # 0 = 完全固定方向，1 = 完全自由方向
    depth=0.8,        # 深度加权因子（0.8是推荐值，减少深部源的偏差）
    verbose=True
)

print("\n逆向算子已创建")

# ============================================================================
# 第九步：源定位 - 应用逆向算子
# ============================================================================
print("\n" + "=" * 60)
print("第九步：源定位 - 应用逆向算子")
print("=" * 60)

# 计算 epochs 的平均诱发响应
evoked = epochs.average()
print(f"计算了 {len(epochs)} 个 epochs 的平均响应")

# 应用逆向算子进行源定位
# method 可选: 'MNE', 'dSPM', 'sLORETA', 'eLORETA'
# - MNE: 最小范数估计，单位为 Am（安培·米）
# - dSPM: 动态统计参数映射，标准化后无单位（统计值）
# - sLORETA: 标准化低分辨率脑电磁断层成像
# - eLORETA: 精确低分辨率脑电磁断层成像

print(f"\n使用 {SOURCE_METHOD} 方法进行源定位...")
stc = apply_inverse(
    evoked,
    inverse_operator,
    lambda2=LAMBDA2,      # 正则化参数
    method=SOURCE_METHOD,  # 源定位方法
    pick_ori=None,        # 使用固定方向
    verbose=True
)

print(f"\n源估计 (Source Estimate) 信息:")
print(f"  - 源点数: {stc.data.shape[0]}")
print(f"  - 时间点数: {stc.data.shape[1]}")
print(f"  - 时间范围: {stc.times[0]:.3f} - {stc.times[-1]:.3f} 秒")
print(f"  - 数据范围: {stc.data.min():.3e} - {stc.data.max():.3e}")

# ============================================================================
# 第十步：可视化源空间活动
# ============================================================================
print("\n" + "=" * 60)
print("第十步：可视化源空间活动")
print("=" * 60)

# 设置可视化参数
# 找到最大活动的时间点
peak_time = stc.times[np.argmax(np.max(stc.data, axis=0))]
print(f"最大活动时间点: {peak_time:.3f} 秒")

# 绘制 3D 大脑源活动图
print("\n正在生成 3D 大脑可视化...")
print("提示: 可视化窗口将在新窗口中打开")
print("      可以用鼠标旋转、缩放查看")

try:
    # 使用 PyVista 后端绘制 3D 图
    brain = stc.plot(
        subject='fsaverage',           # 使用 fsaverage 模板
        subjects_dir=subjects_dir,      # subjects 目录
        hemi='both',                    # 显示两个半球
        views='lateral',                # 侧视图
        initial_time=peak_time,         # 初始显示的时间点
        time_unit='s',                  # 时间单位：秒
        size=(800, 600),               # 窗口大小
        smoothing_steps=10,             # 平滑步数
        colormap='hot',                 # 颜色映射
        colorbar=True,                  # 显示颜色条
        title=f'{SOURCE_METHOD} Source Localization',
        verbose=True
    )
    
    print("\n可视化完成！")
    print("您可以在 3D 窗口中：")
    print("  - 拖动鼠标旋转视角")
    print("  - 滚轮缩放")
    print("  - 使用时间滑块查看不同时间点的活动")
    
    # 保存截图
    screenshot_path = os.path.join(os.path.dirname(BDF_FILE_PATH), 'source_localization_result.png')
    try:
        brain.save_image(screenshot_path)
        print(f"\n截图已保存到: {screenshot_path}")
    except Exception as e:
        print(f"保存截图失败: {e}")
    
except Exception as e:
    print(f"\n3D 可视化失败: {e}")
    print("\n尝试使用 2D 可视化替代...")
    
    # 如果 3D 可视化失败，尝试 2D 替代方案
    try:
        import matplotlib.pyplot as plt
        
        # 绘制源活动的时间过程
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # 左半球
        lh_data = stc.data[:len(stc.vertices[0]), :]
        axes[0].plot(stc.times, lh_data.T, alpha=0.1, color='blue')
        axes[0].plot(stc.times, lh_data.mean(axis=0), color='blue', linewidth=2, label='Mean')
        axes[0].set_title('Left Hemisphere Source Activity')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel(f'{SOURCE_METHOD} Value')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 右半球
        rh_data = stc.data[len(stc.vertices[0]):, :]
        axes[1].plot(stc.times, rh_data.T, alpha=0.1, color='red')
        axes[1].plot(stc.times, rh_data.mean(axis=0), color='red', linewidth=2, label='Mean')
        axes[1].set_title('Right Hemisphere Source Activity')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel(f'{SOURCE_METHOD} Value')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图像
        fig_path = os.path.join(os.path.dirname(BDF_FILE_PATH), 'source_timecourse.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"\n时间过程图已保存到: {fig_path}")
        
        plt.show()
        
    except Exception as e2:
        print(f"2D 可视化也失败: {e2}")

# ============================================================================
# 第十一步：保存结果
# ============================================================================
print("\n" + "=" * 60)
print("第十一步：保存结果")
print("=" * 60)

# 保存源估计结果
output_dir = os.path.dirname(BDF_FILE_PATH)
stc_path = os.path.join(output_dir, f'source_estimate_{SOURCE_METHOD}')
stc.save(stc_path, overwrite=True)
print(f"源估计已保存到: {stc_path}-lh.stc 和 {stc_path}-rh.stc")

# 保存逆向算子（可选，方便后续重复使用）
inv_path = os.path.join(output_dir, 'inverse_operator-inv.fif')
mne.minimum_norm.write_inverse_operator(inv_path, inverse_operator, overwrite=True)
print(f"逆向算子已保存到: {inv_path}")

# ============================================================================
# 完成
# ============================================================================
print("\n" + "=" * 60)
print("源定位分析完成！")
print("=" * 60)
print(f"""
分析摘要:
---------
输入文件: {BDF_FILE_PATH}
使用模板: fsaverage
源定位方法: {SOURCE_METHOD}
源点数量: {stc.data.shape[0]}
时间点数: {stc.data.shape[1]}
峰值时间: {peak_time:.3f} 秒

输出文件:
- 源估计: {stc_path}-lh.stc, {stc_path}-rh.stc
- 逆向算子: {inv_path}
""")
