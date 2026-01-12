"""
Brain 3D Visualizer - 意识状态变化脑电可视化
==========================================
分析7个时间点的脑电信号，展示失去意识和恢复意识的脑电变化

时间点：
- Baseline: 基线状态
- LOC Light: 浅度意识丧失
- LOC Deep: 深度意识丧失
- Unconscious: 无意识状态
- ROC Deep: 深度意识恢复
- ROC Light: 浅度意识恢复
- Recovery: 完全恢复

输出两组图：
- 第一组 (LOC): Baseline → LOC Light → LOC Deep → Unconscious
- 第二组 (ROC): Unconscious → ROC Deep → ROC Light → Recovery

使用方法:
    python brain_3d_visualizer.py
"""

import os
import numpy as np
import mne
from mne.datasets import fetch_fsaverage
from mne.minimum_norm import make_inverse_operator, apply_inverse_raw
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 配置参数
# ============================================================================

# BDF 数据文件路径
BDF_FILE_PATH = r"XXXXX.bdf"

# ============================================================================
# 频段配置 - 意识变化研究的关键频段
# ============================================================================
# 可选频段: 'alpha', 'delta', 'beta', 'theta', 'gamma', 'all'
# 
# 推荐:
#   - 'alpha': 追踪意识丧失时alpha波前移现象
#   - 'delta': 追踪深度麻醉时的慢波活动
#   - 'beta':  追踪清醒状态的高频活动抑制
#   - 'all':   分析全频段（1-40Hz）
#
ANALYSIS_BAND = 'alpha'  # 首选alpha波

# 频段定义
FREQUENCY_BANDS = {
    'delta':  (0.5, 4),    # 深度无意识状态
    'theta':  (4, 8),      # 过渡状态
    'alpha':  (8, 13),     # 意识变化的关键指标
    'beta':   (13, 30),    # 清醒警觉状态
    'gamma':  (30, 45),    # 意识整合（需要更高采样率）
    'all':    (1, 40),     # 全频段
}

# ============================================================================
# 7个时间点的起始时间配置（秒）
# 请根据实际实验设置修改这些时间点
# ============================================================================
TIME_POINTS = {
    'Baseline':     13*60,          # 基线状态起始时间
    'LOC_Light':    19*60,       # 浅度意识丧失起始时间
    'LOC_Deep':     23*60,      # 深度意识丧失起始时间
    'Unconscious':  25*60,   # 无意识状态起始时间
    'ROC_Deep':     29*60,      # 深度意识恢复起始时间
    'ROC_Light':    33*60,      # 浅度意识恢复起始时间
    'Recovery':     36*60,      # 完全恢复起始时间
}

# 每个时间点采集的时长（秒）
SEGMENT_DURATION = 30

# 输出目录
OUTPUT_DIR = os.path.dirname(BDF_FILE_PATH)

# 滤波参数
LOW_FREQ = 1.0
HIGH_FREQ = 40.0

# 源定位参数
SNR = 3.0
LAMBDA2 = 1.0 / SNR ** 2

# ============================================================================
# 两组分析的配置
# ============================================================================
# 第一组：失去意识过程 (Loss of Consciousness)
LOC_GROUP = ['Baseline', 'LOC_Light', 'LOC_Deep', 'Unconscious']

# 第二组：恢复意识过程 (Return of Consciousness)
ROC_GROUP = ['Unconscious', 'ROC_Deep', 'ROC_Light', 'Recovery']

# BioSemi 通道映射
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

# ============================================================================
# 辅助函数
# ============================================================================

def format_time(seconds):
    """将秒数转换为 XXminXXsec 格式"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}min{secs:02d}sec"

def get_time_range_str(start_sec, end_sec):
    """获取时间范围字符串"""
    return f"{format_time(start_sec)}_to_{format_time(end_sec)}"

def setup_montage(raw_data, mapping):
    """设置电极位置"""
    original_ch_names = raw_data.ch_names.copy()
    # 使用 standard_1005 以支持更多电极位置（包括P9, P10, Iz等）
    montage = mne.channels.make_standard_montage('standard_1005')
    standard_ch_names = montage.ch_names
    
    # 检测 BioSemi 格式并重命名
    biosemi_pattern = any(ch.startswith(('A', 'B')) and ch[1:].isdigit() for ch in original_ch_names)
    if biosemi_pattern and mapping:
        rename_dict = {old: new for old, new in mapping.items() if old in original_ch_names}
        if rename_dict:
            raw_data.rename_channels(rename_dict)
    
    # 找出匹配的通道
    matched = [ch for ch in raw_data.ch_names 
               if any(ch.upper() == std.upper() for std in standard_ch_names)]
    
    if len(matched) >= 10:
        raw_data.pick_channels(matched, ordered=False)
        raw_data.set_channel_types({ch: 'eeg' for ch in raw_data.ch_names})
        raw_data.set_montage(montage, on_missing='warn')
    
    return raw_data


def load_and_preprocess_segment(bdf_path, start_time, duration, band, mapping):
    """加载并预处理指定时间段的数据，并进行频段滤波"""
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
    
    # 检查时间范围
    max_time = raw.times[-1]
    end_time = min(start_time + duration, max_time)
    
    if start_time >= max_time:
        print(f"    Warning: Start time {start_time}s exceeds file duration {max_time}s")
        return None
    
    # 裁剪到指定时间段
    raw.crop(tmin=start_time, tmax=end_time)
    
    # 获取频段范围
    if band in FREQUENCY_BANDS:
        l_freq, h_freq = FREQUENCY_BANDS[band]
        print(f"    Filtering: {band} band ({l_freq}-{h_freq} Hz)")
    else:
        l_freq, h_freq = 1.0, 40.0
        print(f"    Filtering: default (1-40 Hz)")
    
    # 滤波
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    
    # 设置电极位置
    raw = setup_montage(raw, mapping)
    
    # 设置参考
    raw.set_eeg_reference('average', projection=True, verbose=False)
    
    return raw


def compute_source_estimate(raw, src, bem, subjects_dir, lambda2):
    """计算源定位结果"""
    # 计算正向解
    fwd = mne.make_forward_solution(
        raw.info, trans='fsaverage', src=src, bem=bem,
        meg=False, eeg=True, mindist=5.0, n_jobs=-1, verbose=False
    )
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=False, verbose=False)
    
    # 计算噪声协方差
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, overlap=1.0, 
                                           preload=True, verbose=False)
    noise_cov = mne.compute_covariance(epochs, method='empirical', verbose=False)
    noise_cov = mne.cov.regularize(noise_cov, raw.info, eeg=0.1, verbose=False)
    
    # 计算逆向算子
    inverse_operator = make_inverse_operator(
        raw.info, fwd, noise_cov,
        loose=0.2, depth=0.8, verbose=False
    )
    
    # 源定位
    stc = apply_inverse_raw(
        raw, inverse_operator,
        lambda2=lambda2, method='dSPM',
        pick_ori=None, verbose=False
    )
    
    # 计算时间平均
    mean_data = np.mean(np.abs(stc.data), axis=1, keepdims=True)
    stc_mean = mne.SourceEstimate(
        data=mean_data,
        vertices=stc.vertices,
        tmin=0,
        tstep=1,
        subject='fsaverage'
    )
    
    return stc_mean


def generate_combined_brain_image(stc_list, labels, colors, subjects_dir, output_path, 
                                   hemi, view, title, group_name):
    """
    生成组合脑图，显示不同时间点的颜色叠加
    
    参数:
        stc_list: 源估计列表
        labels: 每个时间点的标签
        colors: 每个时间点对应的颜色 (蓝->红渐变)
        subjects_dir: fsaverage目录
        output_path: 输出路径
        hemi: 'lh' 或 'rh'
        view: 'lateral' 或 'medial'
        title: 图片标题
        group_name: 组名 (LOC 或 ROC)
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.patches as mpatches
    
    # 为每个时间点创建单独的脑图，然后合成
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(f'{group_name}: Consciousness State Transition\n{title}', 
                 fontsize=16, fontweight='bold')
    
    view_configs = [
        ('lh', 'lateral', 'Left Lateral'),
        ('lh', 'medial', 'Left Medial'),
        ('rh', 'lateral', 'Right Lateral'),
        ('rh', 'medial', 'Right Medial'),
    ]
    
    # 定义颜色 - 从蓝色到红色的渐变
    color_map = {
        0: '#0000FF',   # 蓝色 (第1个时间点)
        1: '#6666FF',   # 浅蓝色 (第2个时间点)
        2: '#FF6666',   # 浅红色 (第3个时间点)
        3: '#FF0000',   # 红色 (第4个时间点)
    }
    
    for idx, (hemi_cfg, view_cfg, view_name) in enumerate(view_configs):
        ax = axes[idx // 2, idx % 2]
        
        # 合成4个时间点的数据
        # 创建峰值时间图：找出每个顶点在哪个时间点活动最强
        stc_data_list = [stc.data[:, 0] for stc in stc_list]
        stc_array = np.array(stc_data_list)  # shape: (4, n_vertices)
        
        # 找出每个顶点的峰值时间点索引
        peak_stage_idx = np.argmax(stc_array, axis=0)
        
        # 创建归一化的时间点数据用于颜色映射
        # 0, 1, 2, 3 对应 蓝、浅蓝、浅红、红
        peak_stage_normalized = peak_stage_idx / 3.0  # 归一化到 0-1
        
        # 创建新的源估计用于绘图
        stc_combined = mne.SourceEstimate(
            data=peak_stage_normalized.reshape(-1, 1),
            vertices=stc_list[0].vertices,
            tmin=0,
            tstep=1,
            subject='fsaverage'
        )
        
        try:
            brain = stc_combined.plot(
                subject='fsaverage',
                subjects_dir=subjects_dir,
                hemi=hemi_cfg,
                views=view_cfg,
                initial_time=0,
                time_unit='s',
                size=(800, 600),
                smoothing_steps=10,
                colormap='coolwarm',      # 蓝色->红色
                colorbar=False,
                background='white',
                clim=dict(kind='value', lims=[0, 0.5, 1]),
                verbose=False
            )
            
            # 保存临时图片
            temp_path = output_path.replace('.png', f'_temp_{idx}.png')
            brain.save_image(temp_path)
            brain.close()
            
            # 读取并显示在subplot中
            img = plt.imread(temp_path)
            ax.imshow(img)
            ax.set_title(view_name, fontsize=14, fontweight='bold')
            ax.axis('off')
            
            # 删除临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)[:50]}', 
                   ha='center', va='center', fontsize=10)
            ax.axis('off')
    
    # 添加图例
    legend_patches = [
        mpatches.Patch(color=color_map[i], label=labels[i]) 
        for i in range(len(labels))
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=4, 
              fontsize=12, frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path

# ============================================================================
# 主程序
# ============================================================================

def main():
    print("=" * 70)
    print("Brain 3D Visualizer - Consciousness State Analysis")
    print("意识状态变化脑电可视化分析")
    print("=" * 70)
    
    # 显示当前分析的频段
    band_info = FREQUENCY_BANDS.get(ANALYSIS_BAND, (1, 40))
    print(f"\nAnalysis Band: {ANALYSIS_BAND.upper()} ({band_info[0]}-{band_info[1]} Hz)")
    print("\nWhy this band matters for consciousness:")
    if ANALYSIS_BAND == 'alpha':
        print("  - Alpha waves shift from occipital to frontal during LOC")
        print("  - Key marker of consciousness state transitions")
    elif ANALYSIS_BAND == 'delta':
        print("  - Delta waves increase during deep unconsciousness")
        print("  - Indicates cortical down-states")
    elif ANALYSIS_BAND == 'beta':
        print("  - Beta suppression occurs during LOC")
        print("  - Reflects loss of cortical activation")

    print("\n7 Time Points Configuration:")
    for name, time_sec in TIME_POINTS.items():
        print(f"  {name}: {format_time(time_sec)} ({time_sec}s)")
    print(f"\nSegment duration: {SEGMENT_DURATION} seconds each")
    
    # ========================================================================
    # Step 1: 设置源空间（只需做一次）
    # ========================================================================
    print("\n" + "-" * 50)
    print("Step 1: Setting up source space...")
    print("-" * 50)
    
    fs_dir = fetch_fsaverage(verbose=False)
    subjects_dir = os.path.dirname(fs_dir)
    
    src_file = os.path.join(fs_dir, 'bem', 'fsaverage-ico-5-src.fif')
    bem_file = os.path.join(fs_dir, 'bem', 'fsaverage-5120-5120-5120-bem-sol.fif')
    
    src = mne.read_source_spaces(src_file, verbose=False)
    bem = mne.read_bem_solution(bem_file, verbose=False)
    print(f"  Source space: {src[0]['nuse']} + {src[1]['nuse']} vertices")
    
    # ========================================================================
    # Step 2: 加载每个时间点的数据并计算源定位
    # ========================================================================
    print("\n" + "-" * 50)
    print("Step 2: Processing each time point...")
    print("-" * 50)
    
    stc_dict = {}  # 存储每个时间点的源估计结果
    
    for point_name, start_time in TIME_POINTS.items():
        print(f"\n  Processing {point_name} ({format_time(start_time)})...")
        
        # 加载和预处理数据 - 使用指定频段
        raw = load_and_preprocess_segment(
            BDF_FILE_PATH, start_time, SEGMENT_DURATION,
            ANALYSIS_BAND, BIOSEMI_64_TO_10_20  # 使用配置的频段
        )
        
        if raw is None:
            print(f"    Skipped: data not available")
            continue
        
        print(f"    Loaded: {len(raw.ch_names)} channels, {raw.n_times} samples")
        
        # 计算源定位
        try:
            stc_mean = compute_source_estimate(raw, src, bem, subjects_dir, LAMBDA2)
            stc_dict[point_name] = stc_mean
            print(f"    Source localization completed: {stc_mean.data.shape[0]} vertices")
        except Exception as e:
            print(f"    Error: {e}")
            continue
    
    print(f"\n  Successfully processed {len(stc_dict)} time points")
    
    # ========================================================================
    # Step 3: 生成4x4组合图
    # ========================================================================
    print("\n" + "-" * 50)
    print("Step 3: Generating 4x4 combined images...")
    print("-" * 50)
    
    generated_files = []
    
    # 视角配置（纵轴）
    view_configs = [
        ('lh', 'lateral', 'Left Lateral'),
        ('lh', 'medial', 'Left Medial'),
        ('rh', 'lateral', 'Right Lateral'),
        ('rh', 'medial', 'Right Medial'),
    ]
    
    # -------------------------------------------------------------------------
    # 生成 LOC 组 4x4 图
    # -------------------------------------------------------------------------
    print("\n  Generating LOC 4x4 grid image...")
    loc_stc_list = [stc_dict.get(name) for name in LOC_GROUP]
    
    if all(stc is not None for stc in loc_stc_list):
        loc_output = os.path.join(OUTPUT_DIR, f"LOC_4x4_grid_{ANALYSIS_BAND}.png")
        generate_4x4_grid_image(
            stc_list=loc_stc_list,
            time_labels=LOC_GROUP,
            view_configs=view_configs,
            subjects_dir=subjects_dir,
            output_path=loc_output,
            group_name="LOC (Loss of Consciousness)",
            band_name=ANALYSIS_BAND,
            band_range=band_info
        )
        generated_files.append(loc_output)
        print(f"    Saved: {os.path.basename(loc_output)}")
    else:
        print("    Warning: Not enough data for LOC group")
    
    # -------------------------------------------------------------------------
    # 生成 ROC 组 4x4 图
    # -------------------------------------------------------------------------
    print("\n  Generating ROC 4x4 grid image...")
    roc_stc_list = [stc_dict.get(name) for name in ROC_GROUP]
    
    if all(stc is not None for stc in roc_stc_list):
        roc_output = os.path.join(OUTPUT_DIR, f"ROC_4x4_grid_{ANALYSIS_BAND}.png")
        generate_4x4_grid_image(
            stc_list=roc_stc_list,
            time_labels=ROC_GROUP,
            view_configs=view_configs,
            subjects_dir=subjects_dir,
            output_path=roc_output,
            group_name="ROC (Return of Consciousness)",
            band_name=ANALYSIS_BAND,
            band_range=band_info
        )
        generated_files.append(roc_output)
        print(f"    Saved: {os.path.basename(roc_output)}")
    else:
        print("    Warning: Not enough data for ROC group")
    
    # ========================================================================
    # 完成
    # ========================================================================
    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)
    print(f"\nGenerated {len(generated_files)} images:")
    for f in generated_files:
        print(f"  - {os.path.basename(f)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"\nAnalysis Band: {ANALYSIS_BAND.upper()} ({band_info[0]}-{band_info[1]} Hz)")
    print("\nColor Legend:")
    print("  Red = High power (active)")
    print("  Blue = Low power (weak/absent)")


def combine_images_horizontal(image_paths, output_path):
    """将多张图片横向拼接"""
    from PIL import Image
    
    images = [Image.open(p) for p in image_paths if os.path.exists(p)]
    
    if not images:
        return None
    
    # 统一高度
    max_height = max(img.height for img in images)
    
    resized = []
    for img in images:
        if img.height != max_height:
            ratio = max_height / img.height
            new_width = int(img.width * ratio)
            img = img.resize((new_width, max_height), Image.Resampling.LANCZOS)
        resized.append(img)
    
    # 拼接
    total_width = sum(img.width for img in resized)
    combined = Image.new('RGB', (total_width, max_height), color='white')
    
    x = 0
    for img in resized:
        combined.paste(img, (x, 0))
        x += img.width
    
    combined.save(output_path, quality=95)
    return output_path


def generate_4x4_grid_image(stc_list, time_labels, view_configs, subjects_dir, 
                            output_path, group_name, band_name, band_range):
    """
    生成4x4网格图像
    
    参数:
        stc_list: 4个时间点的源估计列表
        time_labels: 4个时间点的标签 (横轴)
        view_configs: 4个视角配置 (纵轴)
        subjects_dir: fsaverage目录
        output_path: 输出路径
        group_name: 组名 (LOC 或 ROC)
        band_name: 频段名称 (如 'alpha')
        band_range: 频段范围 (如 (8, 13))
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import cm
    import tempfile
    
    try:
        mne.viz.set_3d_backend('pyvistaqt')
    except:
        pass
    
    # 计算所有时间点的全局最小/最大值，用于统一颜色标度
    all_data = np.concatenate([stc.data[:, 0] for stc in stc_list])
    vmin, vmax = np.percentile(all_data, [5, 95])
    
    # 打印每个时间点的功率值范围（调试信息）
    print(f"\n  Color scale: vmin={vmin:.4f}, vmax={vmax:.4f}")
    for i, (label, stc) in enumerate(zip(time_labels, stc_list)):
        d = stc.data[:, 0]
        print(f"    {label}: min={d.min():.4f}, max={d.max():.4f}, mean={d.mean():.4f}")
    
    # 创建4x4图像网格
    fig, axes = plt.subplots(4, 4, figsize=(22, 20))
    
    # 添加总标题
    fig.suptitle(f'{group_name}\n{band_name.upper()} Band ({band_range[0]}-{band_range[1]} Hz)\n'
                 f'Red = High Power (Active) | Blue = Low Power (Weak)', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # 添加横轴标签（时间点）- 在顶部
    for col_idx, time_label in enumerate(time_labels):
        # 美化标签显示
        display_label = time_label.replace('_', ' ')
        axes[0, col_idx].set_title(display_label, fontsize=14, fontweight='bold', pad=10)
    
    # 生成每个单元格的脑图
    temp_files = []
    
    for row_idx, (hemi, view, view_name) in enumerate(view_configs):
        # 添加纵轴标签（视角）- 使用 fig.text 在左侧添加
        # 计算该行的中心y位置
        row_y = 1 - 0.05 - (row_idx + 0.5) * (0.88 / 4)  # 调整位置
        fig.text(0.02, row_y, view_name, fontsize=13, fontweight='bold', 
                 rotation=90, va='center', ha='center')
        
        for col_idx, stc in enumerate(stc_list):
            ax = axes[row_idx, col_idx]
            
            try:
                # 生成3D脑图
                brain = stc.plot(
                    subject='fsaverage',
                    subjects_dir=subjects_dir,
                    hemi=hemi,
                    views=view,
                    initial_time=0,
                    time_unit='s',
                    size=(600, 500),
                    smoothing_steps=10,
                    colormap='coolwarm',      # 蓝色(弱)->红色(强)
                    colorbar=False,
                    background='white',
                    clim=dict(kind='value', lims=[vmin, (vmin+vmax)/2, vmax]),
                    verbose=False
                )
                
                # 保存临时图片
                temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                temp_path = temp_file.name
                temp_file.close()
                brain.save_image(temp_path)
                brain.close()
                temp_files.append(temp_path)
                
                # 读取并显示在subplot中
                img = plt.imread(temp_path)
                ax.imshow(img)
                ax.axis('off')
                
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:30]}', 
                       ha='center', va='center', fontsize=8, color='red')
                ax.axis('off')
    
    # 添加颜色条
    # 创建一个单独的axes用于颜色条
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(cmap='coolwarm', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(f'{band_name.upper()} Power (dSPM)', fontsize=12, fontweight='bold')
    
    # 调整布局，为左侧纵轴标签留出空间
    plt.tight_layout(rect=[0.05, 0, 0.9, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 清理临时文件
    for temp_path in temp_files:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
    
    return output_path


if __name__ == '__main__':
    main()
