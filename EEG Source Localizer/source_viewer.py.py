"""
交互式源估计查看器
==================
用于交互式查看已保存的源定位结果
支持：拖动旋转、滚轮缩放、时间滑块
"""

import os
import mne
from mne.datasets import fetch_fsaverage

# ============================================================================
# 配置 - 请根据实际情况修改路径
# ============================================================================

# 源估计文件路径（不需要包含 -lh.stc 或 -rh.stc 后缀）
STC_PATH = r"source_estimate_dSPM"

# 源定位方法名称（用于标题显示）
SOURCE_METHOD = 'dSPM'

# ============================================================================
# 加载数据
# ============================================================================
print("Loading source estimate...")
stc = mne.read_source_estimate(STC_PATH)

print(f"Source estimate info:")
print(f"  - Number of vertices: {stc.data.shape[0]}")
print(f"  - Number of time points: {stc.data.shape[1]}")
print(f"  - Time range: {stc.times[0]:.3f} - {stc.times[-1]:.3f} s")

# 获取 fsaverage 目录
fs_dir = fetch_fsaverage(verbose=False)
subjects_dir = os.path.dirname(fs_dir)

# ============================================================================
# 交互式 3D 可视化
# ============================================================================
print("\nLaunching interactive 3D viewer...")
print("Controls:")
print("  - Left mouse drag: Rotate")
print("  - Scroll wheel: Zoom")
print("  - Time slider: Navigate through time")
print("  - Press 'q' to quit")

try:
    # 启动交互式查看器
    brain = stc.plot(
        subject='fsaverage',
        subjects_dir=subjects_dir,
        hemi='both',              # 显示双侧半球
        views=['lateral', 'medial'],  # 多个视角
        initial_time=stc.times[len(stc.times)//2],  # 从中间时间点开始
        time_unit='s',
        size=(1000, 700),         # 调小窗口尺寸以适应显示器
        smoothing_steps=10,
        colormap='hot',
        colorbar=True,
        title=f'{SOURCE_METHOD} Source Estimate - Interactive Viewer',
        time_viewer=True,         # 启用时间滑块
        show_traces=True,         # 显示时间曲线
        verbose=True
    )
    
    # 保持窗口打开 - 关键！
    print("\nViewer is open. Close the window to exit.")
    print("Press Enter in terminal to close if window doesn't respond...")
    
    # 启动 Qt 事件循环，保持窗口运行
    from pyvistaqt import BackgroundPlotter
    import pyvista as pv
    
    # 方法1: 使用 MNE 内置的方法保持窗口
    if hasattr(brain, '_renderer') and hasattr(brain._renderer, 'plotter'):
        brain._renderer.plotter.app.exec_()
    else:
        # 方法2: 手动启动 Qt 事件循环
        try:
            from PyQt5.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                app.exec_()
        except:
            # 方法3: 简单等待用户输入
            input("\nPress Enter to close the viewer...")
    
except Exception as e:
    print(f"\n3D visualization failed: {e}")
    print("\nPossible solutions:")
    print("1. Install required packages:")
    print("   pip install pyvistaqt PyQt5 qtpy")
    print("")
    print("2. If using remote/headless environment, try:")
    print("   pip install ipywidgets ipyevents")
    print("   Then run in Jupyter Notebook")
    print("")
    print("3. Alternative: Use matplotlib 2D visualization (see below)")
    
    # 提供 2D 替代方案
    print("\n" + "="*60)
    print("Falling back to 2D visualization...")
    print("="*60)
    
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 创建交互式 matplotlib 图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 左半球数据
    n_lh = len(stc.vertices[0])
    lh_data = stc.data[:n_lh, :]
    rh_data = stc.data[n_lh:, :]
    
    # 左半球时间曲线
    axes[0, 0].plot(stc.times, lh_data.T, alpha=0.05, color='blue')
    axes[0, 0].plot(stc.times, lh_data.mean(axis=0), 'b-', lw=2, label='Mean')
    axes[0, 0].plot(stc.times, lh_data.max(axis=0), 'b--', lw=1, label='Max')
    axes[0, 0].set_title('Left Hemisphere Activity')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel(f'{SOURCE_METHOD} Value')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 右半球时间曲线
    axes[0, 1].plot(stc.times, rh_data.T, alpha=0.05, color='red')
    axes[0, 1].plot(stc.times, rh_data.mean(axis=0), 'r-', lw=2, label='Mean')
    axes[0, 1].plot(stc.times, rh_data.max(axis=0), 'r--', lw=1, label='Max')
    axes[0, 1].set_title('Right Hemisphere Activity')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel(f'{SOURCE_METHOD} Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 活动热图 - 左半球
    im1 = axes[1, 0].imshow(
        lh_data, aspect='auto', cmap='hot',
        extent=[stc.times[0], stc.times[-1], 0, n_lh]
    )
    axes[1, 0].set_title('Left Hemisphere - Activity Heatmap')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Source Index')
    plt.colorbar(im1, ax=axes[1, 0], label=f'{SOURCE_METHOD} Value')
    
    # 活动热图 - 右半球
    im2 = axes[1, 1].imshow(
        rh_data, aspect='auto', cmap='hot',
        extent=[stc.times[0], stc.times[-1], 0, len(stc.vertices[1])]
    )
    axes[1, 1].set_title('Right Hemisphere - Activity Heatmap')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Source Index')
    plt.colorbar(im2, ax=axes[1, 1], label=f'{SOURCE_METHOD} Value')
    
    plt.suptitle(f'{SOURCE_METHOD} Source Localization Results', fontsize=14)
    plt.tight_layout()
    
    # 保存图像
    output_path = STC_PATH.rsplit('-', 1)[0] if '-' in os.path.basename(STC_PATH) else STC_PATH
    output_path = os.path.dirname(STC_PATH)
    fig_path = os.path.join(output_path, 'source_analysis_2d.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\n2D figure saved to: {fig_path}")
    
    plt.show()