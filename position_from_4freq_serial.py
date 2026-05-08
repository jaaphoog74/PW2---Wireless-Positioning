import sys
import re
from collections import deque
#Author: Yll201

# Import checks
try:
    import numpy as np
except Exception as e:
    print("FAILED: numpy import", e)
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
except Exception as e:
    print("FAILED: matplotlib import", e)
    sys.exit(1)

try:
    import serial
except Exception as e:
    print("FAILED: pyserial import", e)
    print("Fix: python -m pip install pyserial")
    sys.exit(1)


# 1) USER SETTINGS

COM_PORT = "COM7"
BAUD = 115200

FREQS = [865.5, 868.0, 870.5, 872.5]

WINDOW = 80  # smoother but not too slow
UPDATE_EVERY = 2  # update plot every N parsed samples

# IMPORTANT: Put your REAL transmitter coordinates here, in the SAME ORDER as FREQS
beacon_matrix = np.array([
    [0.0, 7.57],  # 865.5
    [3.47, 7.57], # 868.0
    [0.0, 0.0],   # 870.5
    [3.47, 0.0],  # 872.5
], dtype=float)

A_RSSI_AT_1M = -45.0
PATHLOSS_N = 2.2

if not (-100 <= A_RSSI_AT_1M <= 0):
    raise ValueError("A_RSSI_AT_1M should be between -100 and 0 dBm")
if not (1.0 <= PATHLOSS_N <= 6.0):
    raise ValueError("PATHLOSS_N should be between 1.0 and 6.0")

# Matches: "F 868.0 MHz RSSI -62" OR "Freq 868.0 MHz RSSI: -62"
FREQ_RSSI_REGEX = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*MHz.*?(-?\d+)")

# Debug controls
PRINT_RAW_LINES = True
RAW_PRINT_LIMIT = 50  # print first N raw lines then stop spamming


def rssi_to_distance(rssi_dbm: float, A: float, n: float) -> float:
    if n <= 0:
        raise ValueError("PATHLOSS_N must be > 0")
    return 10 ** ((A - rssi_dbm) / (10 * n))


def least_squares_position(beacons: np.ndarray, distances: np.ndarray) -> np.ndarray:
    # Linearised multilateration + least squares
    if beacons.shape[0] < 3:
        raise ValueError("Need at least 3 transmitters for 2D positioning.")

    x = beacons[:, 0]
    y = beacons[:, 1]
    k = x**2 + y**2
    d = distances.astype(float)

    A = np.zeros((len(d) - 1, 2))
    b = np.zeros(len(d) - 1)
    for i in range(1, len(d)):
        A[i - 1, :] = 2 * (beacons[i, :] - beacons[0, :])
        b[i - 1] = d[0]**2 - d[i]**2 + k[i] - k[0]

    # pinv is robust (won't crash if near-singular)
    return np.linalg.pinv(A.T @ A) @ (A.T @ b)


def main():
    print("=== STARTUP CHECKS ===")
    print("Python:", sys.version.split()[0])
    print("COM_PORT:", COM_PORT, "BAUD:", BAUD)
    print("FREQS:", FREQS)
    print("Beacon matrix:\n", beacon_matrix)

    if beacon_matrix.shape[0] != len(FREQS):
        raise ValueError("beacon_matrix rows must match number of FREQS (same order).")

    # Rolling buffers for RSSI per frequency
    buffers = {f: deque(maxlen=WINDOW) for f in FREQS}
    freqs_set = set(FREQS)

    # Position smoothing (EMA)
    POS_SMOOTH_ALPHA = 0.85
    pos_smooth = None

    # Plot setup
    print("Creating plot window...")
    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))

    bx = beacon_matrix[:, 0]
    by = beacon_matrix[:, 1]
    ax.plot(bx, by, "s", markersize=10, label="Transmitters")
    for i, f in enumerate(FREQS):
        ax.text(bx[i] + 0.15, by[i] + 0.15, f"{f:.1f} MHz", fontsize=9)

    est_point, = ax.plot([], [], "X", markersize=12, label="Estimated position (smoothed)")
    ax.grid(True)
    ax.axis("square")
    ax.legend(loc="best")
    ax.set_xlabel("X-position [m]")
    ax.set_ylabel("Y-position [m]")
    ax.set_title("Real-time RSSI Positioning (4 transmitters)")

    ax.set_xlim(min(bx) - 2, max(bx) + 2)
    ax.set_ylim(min(by) - 2, max(by) + 2)

    status_text = ax.text(0.02, 0.98, "Waiting for serial...", transform=ax.transAxes, va="top", fontsize=9)

    plt.show(block=False)
    fig.canvas.draw()
    fig.canvas.flush_events()

    # Open serial port
    print("Opening serial...")
    try:
        ser = serial.Serial(COM_PORT, BAUD, timeout=1.0)
    except Exception as e:
        print("\nFAILED to open serial port.")
        print("Common fixes:")
        print("- Make sure Arduino Serial Monitor is CLOSED (it locks the port)")
        print("- Check Device Manager for the correct COM number")
        print("- Unplug/replug the board")
        print("\nError details:", repr(e))
        return

    print("Serial opened OK. Reading data... (Ctrl+C to stop)\n")

    raw_printed = 0
    parsed = 0
    sample_counter = 0

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            if PRINT_RAW_LINES and raw_printed < RAW_PRINT_LIMIT:
                print("RAW:", line)
                raw_printed += 1
                if raw_printed == RAW_PRINT_LIMIT:
                    print("...stopping RAW prints (limit reached)\n")

            m = FREQ_RSSI_REGEX.search(line)
            if not m:
                continue

            f = float(m.group(1))
            rssi = int(m.group(2))

            if f not in freqs_set:
                continue

            buffers[f].append(rssi)
            parsed += 1
            sample_counter += 1

            # Show sample counts on plot while warming up
            min_needed = max(8, WINDOW // 5)
            if not all(len(buffers[ff]) >= min_needed for ff in FREQS):
                counts = " ".join([f"{ff:.1f}:{len(buffers[ff])}" for ff in FREQS])
                status_text.set_text(f"Warming up...\n{counts}\nParsed lines: {parsed}")
                fig.canvas.draw()
                fig.canvas.flush_events()
                plt.pause(0.001)
                continue

            if sample_counter % UPDATE_EVERY != 0:
                continue

            avg_rssi = {ff: float(np.mean(buffers[ff])) for ff in FREQS}
            distances = np.array([rssi_to_distance(avg_rssi[ff], A_RSSI_AT_1M, PATHLOSS_N) for ff in FREQS])

            r_est = least_squares_position(beacon_matrix, distances)

            if pos_smooth is None:
                pos_smooth = r_est
            else:
                pos_smooth = POS_SMOOTH_ALPHA * pos_smooth + (1 - POS_SMOOTH_ALPHA) * r_est

            est_point.set_data([pos_smooth[0]], [pos_smooth[1]])

            status_text.set_text(
                f"Parsed lines: {parsed}\n"
                f"Avg RSSI (dBm):\n"
                f"865.5: {avg_rssi[865.5]:6.1f}\n"
                f"868.0: {avg_rssi[868.0]:6.1f}\n"
                f"870.5: {avg_rssi[870.5]:6.1f}\n"
                f"872.5: {avg_rssi[872.5]:6.1f}\n\n"
                f"Pos (m): x={pos_smooth[0]:.2f}, y={pos_smooth[1]:.2f}"
            )

            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.001)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print("\nCRASHED with error:", repr(e))
    finally:
        try:
            ser.close()
        except Exception:
            pass
        print("Serial closed.")


if __name__ == "__main__":
    main()
