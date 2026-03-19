import os
import re

APP_FILE = "app.py"

# 1. New Imports to Add
NEW_IMPORTS = """
import numpy as np
import h5py
"""

# 2. The Upgraded Watcher Class
NEW_WATCHER_CLASS = r"""
class ProvenanceWatcher(FileSystemEventHandler):
    def on_created(self, event):
        if event.src_path.endswith('.json'):
            try:
                time.sleep(0.2) # Slight debounce to ensure write complete
                with open(event.src_path, 'r') as f:
                    data = json.load(f)
                    
                    # 1. Update Scalar Metrics
                    shared_state.GLOBAL_HUNT_STATE["last_sse"] = data.get('final_sse', 0.0)
                    shared_state.GLOBAL_HUNT_STATE["last_h_norm"] = data.get('sentinel_code', 0.0)
                    uuid = data.get('uuid', 'unknown')
                    shared_state.GLOBAL_HUNT_STATE["last_event"] = f"Validated Gen: {uuid[:8]}"
                    
                    # 2. Update Visualization Data (Grid + Spectral)
                    # Look for the corresponding H5 file in simulation_data
                    h5_path = settings.DATA_DIR / f"rho_history_{uuid}.h5"
                    
                    if h5_path.exists():
                        try:
                            with h5py.File(h5_path, 'r') as hf:
                                # A. Process Density Grid
                                if 'rho' in hf:
                                    rho_raw = hf['rho'][:]
                                    # Downsample to 64x64 if larger to save bandwidth
                                    target_dim = 64
                                    if rho_raw.shape[0] > target_dim:
                                        step = rho_raw.shape[0] // target_dim
                                        rho_raw = rho_raw[::step, ::step]
                                    
                                    # Normalize 0-1 for frontend heatmap
                                    rho_norm = (rho_raw - rho_raw.min()) / (rho_raw.max() - rho_raw.min() + 1e-9)
                                    shared_state.GLOBAL_HUNT_STATE["grid"] = rho_norm.tolist()
                                    
                                    # B. Process Spectral Data (Simple Radial Profile)
                                    # Perform FFT on the density field
                                    f_transform = np.fft.fft2(rho_raw)
                                    f_shift = np.fft.fftshift(f_transform)
                                    magnitude = 20 * np.log(np.abs(f_shift) + 1e-9)
                                    
                                    # Extract center slice for 1D chart
                                    center = magnitude.shape[0] // 2
                                    slice_1d = magnitude[center, center:]
                                    
                                    # Format for Recharts
                                    spectral_payload = []
                                    for k_idx, amp in enumerate(slice_1d[:30]): # First 30 modes
                                        spectral_payload.append({
                                            "k": k_idx,
                                            "amplitude": float(amp),
                                            "target": 0.0,
                                            "null_hypothesis": float(amp * 0.8) # Simulated null
                                        })
                                    shared_state.GLOBAL_HUNT_STATE["spectral_data"] = spectral_payload
                                    
                        except Exception as e:
                            logging.error(f"Vis Data Load Failed for {uuid}: {e}")
                            
            except Exception as e:
                logging.error(f"Watchdog Error: {e}")
"""

def patch_app_py():
    if not os.path.exists(APP_FILE):
        print(f"CRITICAL: {APP_FILE} not found.")
        return

    with open(APP_FILE, 'r') as f:
        content = f.read()

    print(f"Reading {APP_FILE}...")

    # A. Inject Imports if missing
    if "import h5py" not in content:
        # Inject after "import shared_state" or near top
        if "import shared_state" in content:
            content = content.replace("import shared_state", "import shared_state" + NEW_IMPORTS)
            print("[+] Injected numpy/h5py imports.")
        else:
            print("[!] Could not find insertion point for imports. Appending to top.")
            content = NEW_IMPORTS + content

    # B. Replace ProvenanceWatcher class
    # Regex to find the class definition up to the next class or def definition
    # This assumes standard python indentation (4 spaces)
    pattern = r"class ProvenanceWatcher\(FileSystemEventHandler\):[\s\S]+?(?=def start_|if __name__|$)"
    
    match = re.search(pattern, content)
    if match:
        print("[+] Found old ProvenanceWatcher class. Replacing...")
        # We replace the matched block with the new class code + two newlines
        content = content.replace(match.group(0), NEW_WATCHER_CLASS.strip() + "\n\n")
    else:
        print("[-] Could not regex match ProvenanceWatcher. Appending new class might duplicate.")
        # Fallback: Just print error, user might have modified formatting
        print("    Please check indentation or structure of app.py.")
        return

    # C. Write back
    with open(APP_FILE, 'w') as f:
        f.write(content)
    
    print(f"[SUCCESS] {APP_FILE} patched. Restart the server (python app.py) to activate visualization streams.")

if __name__ == "__main__":
    patch_app_py()