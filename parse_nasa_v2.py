"""Parse NASA lithium-ion battery .mat files — v2 with all temperature ranges."""
import scipy.io as sio
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path("/home/user/workspace/battery_sr/data/5. Battery Data Set")

# (folder/file, battery_id, ambient_T_C, nominal_discharge_I_A, notes)
DATASETS = [
    # 24C, 2A
    ("arc_fy08q4/B0005.mat", "B0005", 24, 2.0, "baseline"),
    ("arc_fy08q4/B0006.mat", "B0006", 24, 2.0, "baseline"),
    ("arc_fy08q4/B0007.mat", "B0007", 24, 2.0, "baseline"),
    ("arc_fy08q4/B0018.mat", "B0018", 24, 2.0, "baseline"),
    # 43C, 4A  (HOT)
    ("arc_3/B0029.mat", "B0029", 43, 4.0, "hot"),
    ("arc_3/B0030.mat", "B0030", 43, 4.0, "hot"),
    ("arc_3/B0031.mat", "B0031", 43, 4.0, "hot"),
    ("arc_3/B0032.mat", "B0032", 43, 4.0, "hot"),
    # 24C, 4A or 2A
    ("arc_3/B0033.mat", "B0033", 24, 4.0, "warm_4A"),
    ("arc_3/B0034.mat", "B0034", 24, 4.0, "warm_4A"),
    ("arc_3/B0036.mat", "B0036", 24, 2.0, "warm_2A"),
    # 4C, 4A or 1A (COLD)
    ("arc_3/B0041.mat", "B0041", 4, 4.0, "cold_4A"),
    ("arc_3/B0042.mat", "B0042", 4, 4.0, "cold_4A"),
    ("arc_3/B0043.mat", "B0043", 4, 1.0, "cold_1A"),
    ("arc_3/B0044.mat", "B0044", 4, 1.0, "cold_1A"),
    # 4C, 1A
    ("arc_4C/B0045.mat", "B0045", 4, 1.0, "cold_1A"),
    ("arc_4C/B0046.mat", "B0046", 4, 1.0, "cold_1A"),
    ("arc_4C/B0047.mat", "B0047", 4, 1.0, "cold_1A"),
    ("arc_4C/B0048.mat", "B0048", 4, 1.0, "cold_1A"),
    # 4C, 2A (mislabeled archive as 43C — actually 4C per README content)
    ("arc_43C/B0049.mat", "B0049", 4, 2.0, "cold_2A"),
    ("arc_43C/B0051.mat", "B0051", 4, 2.0, "cold_2A"),
    # 4C, 2A
    ("arc_6/B0053.mat", "B0053", 4, 2.0, "cold_2A"),
    ("arc_6/B0054.mat", "B0054", 4, 2.0, "cold_2A"),
    ("arc_6/B0055.mat", "B0055", 4, 2.0, "cold_2A"),
    ("arc_6/B0056.mat", "B0056", 4, 2.0, "cold_2A"),
]

def safe_float(x, default=np.nan):
    try:
        if isinstance(x, np.ndarray):
            if x.size == 0:
                return default
            return float(x.flatten()[0])
        return float(x)
    except Exception:
        return default

def parse_battery(mat_path, battery_id, ambient_T, nominal_I, notes):
    data = sio.loadmat(str(mat_path), simplify_cells=True)
    key = [k for k in data.keys() if not k.startswith('__')][0]
    cycles = data[key]['cycle']
    
    rows = []
    cycle_num = 0
    for cyc in cycles:
        try:
            if cyc['type'] != 'discharge':
                continue
            cycle_num += 1
            d = cyc['data']
            if 'Capacity' not in d:
                continue
            capacity = safe_float(d['Capacity'])
            if not np.isfinite(capacity) or capacity <= 0:
                continue
            
            T_arr = np.asarray(d.get('Temperature_measured', [ambient_T]))
            I_arr = np.asarray(d.get('Current_measured', [nominal_I]))
            V_arr = np.asarray(d.get('Voltage_measured', []))
            time_arr = np.asarray(d.get('Time', []))
            
            # Measured discharge current (absolute value — sign convention varies)
            I_measured = float(np.median(np.abs(I_arr))) if I_arr.size > 0 else nominal_I
            cell_T_mean = float(np.mean(T_arr)) if T_arr.size > 0 else ambient_T
            cell_T_max  = float(np.max(T_arr))  if T_arr.size > 0 else ambient_T
            V_min = float(np.min(V_arr)) if V_arr.size > 0 else np.nan
            V_max = float(np.max(V_arr)) if V_arr.size > 0 else np.nan
            duration_s = float(time_arr[-1] - time_arr[0]) if time_arr.size > 1 else np.nan
            
            rows.append({
                'battery_id': battery_id,
                'cycle': cycle_num,
                'group': notes,
                'ambient_T_C': ambient_T,
                'cell_T_mean_C': cell_T_mean,
                'cell_T_max_C': cell_T_max,
                'nominal_I_A': nominal_I,
                'measured_I_A': I_measured,
                'capacity_Ah': capacity,
                'V_min': V_min,
                'V_max': V_max,
                'duration_s': duration_s,
            })
        except Exception:
            continue
    return rows

all_rows = []
for rel_path, bid, aT, dI, notes in DATASETS:
    full = BASE / rel_path
    if not full.exists():
        print(f"Missing: {full}")
        continue
    try:
        rows = parse_battery(full, bid, aT, dI, notes)
        all_rows.extend(rows)
        print(f"  {bid}  ({aT:>2}C, {dI}A, {notes:>10}): {len(rows):3d} discharge cycles")
    except Exception as e:
        print(f"  {bid}: ERROR {e}")

df = pd.DataFrame(all_rows)
df.to_csv("/home/user/workspace/battery_sr/data/nasa_discharges_v2.csv", index=False)

# Sanity check: cell temperatures should reflect ambient
print(f"\nTotal rows: {len(df)}")
print(f"\nCell temperature by group:")
print(df.groupby(['ambient_T_C', 'nominal_I_A']).agg(
    n=('cycle','count'),
    cell_T_mean_avg=('cell_T_mean_C','mean'),
    cell_T_max_avg=('cell_T_max_C','mean'),
    cap_initial=('capacity_Ah', 'max'),
    cap_final=('capacity_Ah', 'min'),
).round(2))
