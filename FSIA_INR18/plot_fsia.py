"""
FSIA-INR 独立绘图脚本

可在训练进行中随时运行，从最佳检查点加载模型并生成可视化图像。
无需等待训练结束。

运行方式：
    cd FSIA_INR
    python plot_fsia.py

可在下方 CONFIG 区块自定义检查点路径、输出目录、绘图时刻和高度层。
"""

import os
import sys
import datetime as _dt
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
    'font.size':          8,
    'axes.labelsize':     9,
    'axes.titlesize':     9,
    'xtick.labelsize':    7,
    'ytick.labelsize':    7,
    'legend.fontsize':    7,
    'figure.titlesize':  10,
    'axes.unicode_minus': False,
    'pdf.fonttype':       42,
    'ps.fonttype':        42,
})

# ─────────────────────────────────────────────
# 路径设置
# ─────────────────────────────────────────────
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
_INR_MODULES = os.path.join(_SCRIPT_DIR, 'inr_modules')
for _p in [_SCRIPT_DIR, _INR_MODULES]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ─────────────────────────────────────────────
# ==================== 配置 ====================
# ─────────────────────────────────────────────
CONFIG = {
    # ---- 检查点路径（None = 自动推断 checkpoints_fsia/run6/best_fsia_model.pth）----
    'checkpoint_path': r"D:\code11\IRI01\IRI03\INR1-1\FSIA_INR18\checkpoints_fsia\run65\best_fsia_model0.pth",

    # ---- 输出目录（None = 检查点所在目录下的 plots/ 子目录）----
    'save_dir': None,

    # ---- 绘图目标时刻：天数列表 × 小时列表（笛卡尔积）----
    # 天数：相对于 start_date 的偏移天数（0 = 第 1 天）
    'vis_days':  [14],
    'vis_hours': [0, 6, 12, 18],

    # ---- 全球切片高度层 (km) ----
    'alt_levels': [330],

    # ---- EDP 廓线位置（Jicamarca，Sep 5）----
    'edp_lat':  -11.95,   # °N
    'edp_lon':  -76.87,   # °E
    'edp_day':    4,     # 天数（0 = Sep 1，4 = Sep 5）
    'edp_hours': [12, 13, 14, 15, 16],

    # ---- Jicamarca ISR 真值数据目录（None = 跳过 ISR 叠绘）----
    'jic_data_dir': r'D:\ISR\DATA\10jicamarca_is_radar(~12°S,低纬磁赤道)',

    # ---- 推理批大小（显存不足时减小）----
    'vis_batch': 2048,

    # ---- 绘图开关 ----
    'plot_global_slice':   True,    # 全球纬经度切片
    'plot_hmf2_nmf2_map':  False,   # F2 峰高 + 峰值密度分布图（按日分画布）
    'plot_edp_profile':    True,     # 垂直 EDP 廓线
    'plot_parity':         False,    # Parity 密度图（FY 验证集 + COSMIC 验证集，若可用）
}
# ─────────────────────────────────────────────


def _resolve_paths(config, mdia_cfg):
    """解析检查点路径和输出目录，填充 None 值。"""
    if config['checkpoint_path'] is None:
        config['checkpoint_path'] = os.path.join(
            _SCRIPT_DIR, 'checkpoints_fsia', 'run6', 'best_fsia_model.pth'
        )
    if config['save_dir'] is None:
        config['save_dir'] = os.path.join(
            os.path.dirname(config['checkpoint_path']), 'plots'
        )


def _build_iri_proxy(mdia_cfg, device):
    from inr_modules.data_managers.irinc_neural_proxy import IRINeuralProxy
    iri_proxy = IRINeuralProxy(layers=[4, 128, 128, 128, 128, 1]).to(device)
    proxy_state = torch.load(mdia_cfg['iri_proxy_path'], map_location=device)
    iri_proxy.load_state_dict(proxy_state)
    iri_proxy.eval()
    return iri_proxy


def _load_model(config, mdia_cfg, device):
    ckpt = config['checkpoint_path']
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f'检查点文件不存在: {ckpt}\n'
            f'请先运行 main_fsia.py 完成训练（至少一个 epoch 保存 best_fsia_model.pth）。'
        )
    iri_proxy = _build_iri_proxy(mdia_cfg, device)
    from inr_modules.mdia.fsia_model import FSIA_INR_Model
    model = FSIA_INR_Model(iri_proxy=iri_proxy, config=mdia_cfg).to(device)
    incompatible = model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
    if incompatible.unexpected_keys:
        print(f'[plot] 警告: 检查点含当前模型不存在的键（已忽略）: '
              f'{incompatible.unexpected_keys}')
    if incompatible.missing_keys:
        print(f'[plot] 警告: 检查点缺少当前模型所需的键: '
              f'{incompatible.missing_keys}')
    model.eval()
    print(f'[plot] FNDA 模型已加载: {ckpt}')
    print(f'       τ_kp = {model.sw_encoder.tau_kp.item():.2f} h   '
          f'τ_solar = {model.sw_encoder.tau_solar.item():.2f} h')
    return model


def _load_sw_manager(mdia_cfg, device):
    from inr_modules.data_managers.space_weather_manager import SpaceWeatherManager
    return SpaceWeatherManager(
        txt_path=mdia_cfg['sw_path'],
        start_date_str=mdia_cfg['start_date_str'],
        total_hours=mdia_cfg['total_hours'],
        seq_len=mdia_cfg['seq_len'],
        device=device,
    )


def _build_iri_peak_manager(mdia_cfg, device):
    """加载 IRIPeakManager（FSIA v2.2）；文件不存在时返回 None（使用中性后备值）。"""
    try:
        from inr_modules.data_managers.iri_peak_manager import IRIPeakManager
        hmf2_path = mdia_cfg.get('iri_hmf2_path', '')
        nmf2_path = mdia_cfg.get('iri_nmf2_path', '')
        if hmf2_path and nmf2_path and os.path.exists(hmf2_path) and os.path.exists(nmf2_path):
            mgr = IRIPeakManager(
                hmf2_path=hmf2_path,
                nmf2_path=nmf2_path,
                total_hours=mdia_cfg.get('total_hours', 720.0),
                device=device,
            )
            print(f'[plot] IRIPeakManager 加载完成')
            return mgr
        print(f'[plot] IRIPeakManager: IRI 峰参数文件未找到，使用中性后备值')
    except Exception as e:
        print(f'[plot] IRIPeakManager 初始化失败（{e}），使用中性后备值')
    return None


def _build_fy_val_loader(mdia_cfg, sw_manager, device):
    """
    按与训练相同的 seed 复现 FY 验证分割，返回 (val_loader, batch_processor)。

    使用 val_ratio 和 seed 与 train_fsia.py 保持一致，确保评估集不重叠。
    """
    from torch.utils.data import DataLoader, random_split
    from inr_modules.data_managers.FY_dataloader import FY3D_Dataset, TimeBinSampler
    from inr_modules.mdia.sliding_dataset import SlidingWindowBatchProcessor
    from inr_modules.mdia.train_fsia import SubsetTimeBinSampler

    fy_path = mdia_cfg.get('fy_path', '')
    if not fy_path or not os.path.exists(fy_path):
        print(f'[plot] FY 数据不存在: {fy_path}，跳过 Parity 图')
        return None, None

    full_dataset = FY3D_Dataset(
        npy_path=fy_path,
        mode='train',
        val_days=[],
        bin_size_hours=mdia_cfg.get('bin_size_hours', 1.0),
        use_memmap=mdia_cfg.get('use_memmap', True),
    )
    total_n = len(full_dataset)
    val_n   = int(total_n * mdia_cfg.get('val_ratio', 0.1))
    train_n = total_n - val_n

    gen = torch.Generator().manual_seed(mdia_cfg.get('seed', 42))
    _, val_ds = random_split(full_dataset, [train_n, val_n], generator=gen)

    val_sampler = SubsetTimeBinSampler(val_ds, mdia_cfg.get('batch_size', 2048),
                                       shuffle=False, drop_last=False)
    dl_kwargs = {'num_workers': 0, 'pin_memory': False}
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **dl_kwargs)
    print(f'[plot] FY 验证集: {val_n:,} 样本  {len(val_loader)} 批次')

    # FY 邻域索引（可选）
    fy_nb_index = None
    try:
        from inr_modules.data_managers.FY_dataloader import FYNeighborhoodIndex
        fy_nb_index = FYNeighborhoodIndex(fy_path, mdia_cfg)
    except Exception as _e:
        print(f'[plot] FYNeighborhoodIndex 不可用（{_e}），退化为无邻域模式')

    # COSMIC 邻域索引（可选）
    cosmic_nb_index = None
    cosmic_path_cfg = mdia_cfg.get('cosmic_path', '')
    if cosmic_path_cfg and os.path.exists(cosmic_path_cfg):
        try:
            from inr_modules.data_managers.FY_dataloader import COSMICNeighborhoodIndex
            cosmic_nb_index = COSMICNeighborhoodIndex(cosmic_path_cfg, mdia_cfg)
        except Exception as _e:
            print(f'[plot] COSMICNeighborhoodIndex 不可用（{_e}）')

    batch_processor = SlidingWindowBatchProcessor(
        sw_manager, device=device,
        fy_nb_index=fy_nb_index,
        cosmic_nb_index=cosmic_nb_index,
    )
    return val_loader, batch_processor


def _build_cosmic_val_loader(mdia_cfg):
    """
    构建 COSMIC 验证集 DataLoader；cosmic_path 未配置或 w_cosmic=0 时返回 None。
    """
    cosmic_path = mdia_cfg.get('cosmic_path', '')
    if not cosmic_path or not os.path.exists(cosmic_path):
        return None
    if mdia_cfg.get('w_cosmic', 0.0) <= 0:
        print('[plot] w_cosmic=0，跳过 COSMIC Parity 图')
        return None
    try:
        from inr_modules.data_managers.FY_dataloader import get_cosmic_dataloader
        val_days = mdia_cfg.get('cosmic_val_days', [4, 14, 24])
        _, cosmic_val_loader = get_cosmic_dataloader(
            cosmic_path=cosmic_path,
            val_days=val_days,
            batch_size=mdia_cfg.get('batch_size', 2048),
            bin_size_hours=mdia_cfg.get('bin_size_hours', 1.0),
            num_workers=0,
            use_memmap=mdia_cfg.get('use_memmap', True),
        )
        print(f'[plot] COSMIC 验证集: {len(cosmic_val_loader)} 批次  val_days={val_days}')
        return cosmic_val_loader
    except Exception as e:
        print(f'[plot] COSMIC 数据加载失败（{e}），跳过 COSMIC Parity 图')
        return None


def _load_jicamarca_record(data_dir, date_str='20240905'):
    """
    加载 Jicamarca ISR 数据并返回指定日期的 DayRecord。

    Args:
        data_dir:  Jicamarca HDF5 文件目录
        date_str:  目标日期字符串，如 '20240905'

    Returns:
        DayRecord dict，或 None（文件不存在 / 日期未找到）
    """
    import datetime as _dt
    if not data_dir or not os.path.isdir(data_dir):
        print(f'[plot] Jicamarca 数据目录不存在: {data_dir}，ISR 叠绘跳过')
        return None
    try:
        _isr_eval_dir = os.path.join(_SCRIPT_DIR, 'isr_evaluation')
        if _isr_eval_dir not in sys.path:
            sys.path.insert(0, _isr_eval_dir)
        from isr_loader import load_jicamarca
        start_unix = _dt.datetime(2024,  9, 1, tzinfo=_dt.timezone.utc).timestamp()
        end_unix   = _dt.datetime(2024, 10, 1, tzinfo=_dt.timezone.utc).timestamp()
        records    = load_jicamarca(data_dir, start_unix, end_unix)
        rec = next((r for r in records if r['date_str'] == date_str), None)
        if rec is None:
            print(f'[plot] 未找到 Jicamarca {date_str} 记录，ISR 叠绘跳过')
        return rec
    except Exception as e:
        print(f'[plot] Jicamarca 数据加载失败: {e}')
        return None


def _plot_edp_multitime(model, sw_manager, device, config, save_dir,
                        lat, lon, day, hours, model_name='FNDA',
                        iri_peak_manager=None, isr_record=None):
    """
    Single-canvas EDP: 1×N subplots, one per UT hour.
    Each panel: x = log10(Ne) [m-3], y = altitude (km).
    """
    import warnings
    from inr_modules.mdia.visualization_mdia import _infer_grid, _get_sw_seq

    n_panels = len(hours)
    alt_grid = np.linspace(120, 500, 77, dtype=np.float32)   # 5 km steps

    fig, axes = plt.subplots(1, n_panels, figsize=(6.85, 3.0),
                              sharey=True, constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    lat_tag = f'{abs(lat):.1f}°{"S" if lat < 0 else "N"}'
    lon_tag = f'{abs(lon):.1f}°{"W" if lon < 0 else "E"}'
    date_str = f'2024-09-{1 + day:02d}'
    start_unix = _dt.datetime(2024, 9, 1, tzinfo=_dt.timezone.utc).timestamp()

    for i, h in enumerate(hours):
        ax = axes[i]
        global_time = float(day * 24 + h)

        sw_seq = _get_sw_seq(sw_manager, global_time, device)

        coords_np = np.column_stack([
            np.full(len(alt_grid), lat,         dtype=np.float32),
            np.full(len(alt_grid), lon,         dtype=np.float32),
            alt_grid,
            np.full(len(alt_grid), global_time, dtype=np.float32),
        ]).astype(np.float32)

        result = _infer_grid(model, coords_np, sw_seq, device,
                             iri_peak_manager=iri_peak_manager)

        ne_fnda = result['ne_fused']   # [77] log10
        ne_iri  = result['ne_bkg']     # [77] log10

        ax.plot(ne_iri,  alt_grid, color='#888888', ls='--', lw=1.2, label='IRI')
        ax.plot(ne_fnda, alt_grid, color='#1f77b4', ls='-',  lw=1.5, label=model_name)

        # optional ISR overlay (nearest time slot, within 30 min)
        if isr_record is not None:
            try:
                target_unix = start_unix + global_time * 3600.0
                ts_arr = isr_record['ts_1d']
                tidx = int(np.argmin(np.abs(ts_arr - target_unix)))
                if np.abs(ts_arr[tidx] - target_unix) < 1800.0:
                    ne_col  = isr_record['ne_2d'][:, tidx]
                    alt_isr = isr_record['alt_1d']
                    valid   = (ne_col > 0) & np.isfinite(ne_col)
                    if valid.sum() >= 3:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            log_isr = np.log10(ne_col[valid].astype(np.float64))
                        ax.plot(log_isr, alt_isr[valid],
                                color='#FF7F0E', ls='-', lw=1.2, alpha=0.8, label='ISR')
            except Exception:
                pass

        lt_h = (h + lon / 15.0) % 24.0
        ax.set_title(f'UT {h:02d}:00\nLT {lt_h:.0f} h', pad=2)
        ax.set_xlabel(r'$\log_{10}$ $N_e$ (m$^{-3}$)')
        ax.set_xlim(9.5, 12.5)
        ax.set_ylim(120, 500)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(True, alpha=0.3, lw=0.5)

        if i == 0:
            ax.set_ylabel('Altitude (km)')
            ax.legend(loc='upper left', framealpha=0.6)

    # fig.suptitle(
    #     f'{model_name}  EDP  {lat_tag}, {lon_tag}  {date_str}'
    #     f'  UT {hours[0]:02d}–{hours[-1]:02d} h',
    #     fontweight='bold',
    # )

    h0h1 = f'ut{hours[0]:02d}-{hours[-1]:02d}'
    save_path = os.path.join(
        save_dir, f'edp_multitime_{date_str.replace("-", "")}_{h0h1}.pdf')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f'[plot] EDP 多时刻图已保存: {save_path}')
    return save_path


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[plot] 使用设备: {device}')

    from inr_modules.config_mdia import get_config_mdia
    mdia_cfg = get_config_mdia()

    _resolve_paths(CONFIG, mdia_cfg)
    os.makedirs(CONFIG['save_dir'], exist_ok=True)

    print(f'[plot] 检查点:   {CONFIG["checkpoint_path"]}')
    print(f'[plot] 输出目录: {CONFIG["save_dir"]}')

    model            = _load_model(CONFIG, mdia_cfg, device)
    sw_manager       = _load_sw_manager(mdia_cfg, device)
    iri_peak_manager = _build_iri_peak_manager(mdia_cfg, device)

    from inr_modules.mdia.visualization_mdia import (
        plot_global_slice,
        plot_altitude_profile,
        plot_hmf2_nmf2_map,
    )

    model_name  = 'FNDA'
    save_dir    = CONFIG['save_dir']
    vis_days    = CONFIG['vis_days']
    vis_hours   = CONFIG['vis_hours']
    alt_levels  = CONFIG['alt_levels']

    n_slice_tasks  = len(vis_days) * len(vis_hours) * int(CONFIG['plot_global_slice'])
    n_hmf2_tasks   = len(vis_days) * int(CONFIG['plot_hmf2_nmf2_map'])
    n_edp_tasks    = int(CONFIG['plot_edp_profile'])
    n_parity_tasks = int(CONFIG.get('plot_parity', False))
    total_tasks    = n_slice_tasks + n_hmf2_tasks + n_edp_tasks + n_parity_tasks
    done = 0

    # ---- 全球切片 + hmF2/NmF2 图 ----
    for vis_day in vis_days:
        for vis_hour in vis_hours:
            if CONFIG['plot_global_slice']:
                print(f'\n[{done+1}/{total_tasks}] 全球切片 Day={vis_day} Hour={vis_hour:02d}')
                plot_global_slice(
                    model, sw_manager, device,
                    target_day=vis_day, target_hour=vis_hour,
                    save_dir=save_dir, config=mdia_cfg,
                    alt_levels=alt_levels, model_name=model_name,
                    iri_peak_manager=iri_peak_manager,
                )
                done += 1

        if CONFIG['plot_hmf2_nmf2_map']:
            print(f'\n[{done+1}/{total_tasks}] hmF2/NmF2 分布图 Day={vis_day} Hours={vis_hours}')
            plot_hmf2_nmf2_map(
                model, sw_manager, device,
                time_steps=[(vis_day, h) for h in vis_hours],
                save_dir=save_dir, config=mdia_cfg,
                label=f'day{vis_day:02d}', model_name=model_name,
                iri_peak_manager=iri_peak_manager,
            )
            done += 1

    # ---- EDP 廓线（单画布，多时刻）----
    if CONFIG['plot_edp_profile']:
        jic_record = _load_jicamarca_record(CONFIG.get('jic_data_dir'))
        print(f'\n[{done+1}/{total_tasks}] EDP 多时刻廓线  '
              f'Lat={CONFIG["edp_lat"]}°  Lon={CONFIG["edp_lon"]}°  '
              f'Day={CONFIG["edp_day"]}  '
              f'UT {CONFIG["edp_hours"][0]:02d}–{CONFIG["edp_hours"][-1]:02d}h')
        _plot_edp_multitime(
            model, sw_manager, device, mdia_cfg, save_dir,
            lat=CONFIG['edp_lat'], lon=CONFIG['edp_lon'],
            day=CONFIG['edp_day'], hours=CONFIG['edp_hours'],
            model_name=model_name,
            iri_peak_manager=iri_peak_manager,
            isr_record=jic_record,
        )
        done += 1

    # ---- Parity 密度图 ----
    if CONFIG.get('plot_parity', False):
        print(f'\n[{done+1}/{total_tasks}] Parity 密度图（FY + COSMIC）')
        from inr_modules.mdia.evaluation_mdia import evaluate_parity
        val_loader, batch_processor = _build_fy_val_loader(mdia_cfg, sw_manager, device)
        if val_loader is not None:
            cosmic_val_loader = _build_cosmic_val_loader(mdia_cfg)
            evaluate_parity(
                model, val_loader, batch_processor, device, save_dir,
                cosmic_loader=cosmic_val_loader, sw_manager=sw_manager,
            )
        done += 1

    print(f'\n[plot] 全部完成，共生成 {done} 项任务。输出目录: {save_dir}')


if __name__ == '__main__':
    main()
