#!/usr/bin/env python3
"""
Wi-Fi CSI Motion Detector — nexmon_csi + Raspberry Pi 4
Listens for CSI UDP packets on port 5500, plots live amplitude variance.
A spike in the graph = motion detected.

Requirements:
    pip3 install matplotlib numpy

Run AFTER starting CSI collection:
    sudo python3 csi_motion_detector.py
"""

import socket
import struct
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import time

# ── Config ─────────────────────────────────────────────────────────────────
UDP_PORT      = 5500          # nexmon_csi sends packets here
BUF_SIZE      = 4096          # bytes per UDP packet
HISTORY_LEN   = 200           # how many samples to show on graph
MOTION_THRESH = 0.15          # variance threshold → motion alert (tune this)
NUM_SUBCARRIERS = 256         # max subcarriers (Pi 4 / 80 MHz)
# ───────────────────────────────────────────────────────────────────────────

# Ring buffer for variance history
variance_history = deque([0.0] * HISTORY_LEN, maxlen=HISTORY_LEN)
last_csi = None
motion_flag = False

# ── CSI Parser ─────────────────────────────────────────────────────────────
def parse_csi_packet(data):
    """
    Extract CSI amplitude from a nexmon_csi UDP packet.
    Nexmon packet structure (first 18 bytes = metadata header):
      [0:2]  magic / kilo_hertz
      [2:4]  rssi
      [4:6]  frame control
      [6:12] source MAC
      [12:14] sequence number
      [14:16] core + spatial stream
      [16:18] channel info
      Remaining bytes = IQ samples (int16 pairs: I, Q, I, Q ...)
    """
    if len(data) < 20:
        return None
    try:
        payload = data[18:]                          # skip 18-byte header
        n_samples = len(payload) // 4               # each IQ = 4 bytes (2+2)
        if n_samples == 0:
            return None
        iq = struct.unpack(f"<{n_samples * 2}h", payload[:n_samples * 4])
        i_vals = np.array(iq[0::2], dtype=np.float32)
        q_vals = np.array(iq[1::2], dtype=np.float32)
        amplitude = np.sqrt(i_vals**2 + q_vals**2)
        return amplitude
    except Exception:
        return None

# ── UDP Socket ─────────────────────────────────────────────────────────────
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
sock.bind(("0.0.0.0", UDP_PORT))
sock.setblocking(False)
print(f"[*] Listening for CSI packets on UDP port {UDP_PORT} ...")

# ── Matplotlib Setup ────────────────────────────────────────────────────────
fig, (ax_signal, ax_bar) = plt.subplots(
    2, 1, figsize=(10, 6),
    gridspec_kw={"height_ratios": [3, 1]}
)
fig.patch.set_facecolor("#0d1117")
for ax in (ax_signal, ax_bar):
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

# Top plot: variance over time
x_data = list(range(HISTORY_LEN))
line, = ax_signal.plot(x_data, list(variance_history), color="#58a6ff", lw=1.5)
thresh_line = ax_signal.axhline(
    y=MOTION_THRESH, color="#f85149", lw=1, linestyle="--", label=f"Threshold ({MOTION_THRESH})"
)
ax_signal.set_xlim(0, HISTORY_LEN)
ax_signal.set_ylim(0, 1.0)
ax_signal.set_ylabel("CSI Variance", color="#8b949e")
ax_signal.set_title("Wi-Fi CSI Motion Sensor — Live", color="#e6edf3", fontsize=13)
ax_signal.legend(loc="upper right", facecolor="#161b22", labelcolor="#8b949e")

# Motion label
motion_text = ax_signal.text(
    0.02, 0.92, "● CLEAR", transform=ax_signal.transAxes,
    fontsize=12, color="#3fb950", fontweight="bold"
)

# Bottom: live bar showing current variance
bar_container = ax_bar.bar([0], [0], color="#58a6ff", width=0.5)
ax_bar.set_xlim(-0.5, 0.5)
ax_bar.set_ylim(0, 1.0)
ax_bar.set_xticks([])
ax_bar.set_ylabel("Now", color="#8b949e")
ax_bar.set_title("Current Variance", color="#8b949e", fontsize=9)

plt.tight_layout(pad=2.0)

# ── Animation Update ────────────────────────────────────────────────────────
def update(frame):
    global last_csi, motion_flag

    packets_read = 0
    current_variance = 0.0

    # Drain all pending UDP packets
    while packets_read < 20:
        try:
            data, _ = sock.recvfrom(BUF_SIZE)
            csi = parse_csi_packet(data)
            if csi is not None and last_csi is not None:
                # Compute normalised variance between consecutive frames
                min_len = min(len(csi), len(last_csi))
                diff = csi[:min_len] - last_csi[:min_len]
                current_variance = float(np.var(diff) / (np.mean(csi[:min_len]) + 1e-6))
                current_variance = min(current_variance, 1.0)
            if csi is not None:
                last_csi = csi
            packets_read += 1
        except BlockingIOError:
            break

    variance_history.append(current_variance)
    y_data = list(variance_history)

    # Update line
    line.set_ydata(y_data)

    # Update bar
    bar_container[0].set_height(current_variance)
    bar_color = "#f85149" if current_variance > MOTION_THRESH else "#58a6ff"
    bar_container[0].set_color(bar_color)

    # Motion alert text
    motion_flag = current_variance > MOTION_THRESH
    if motion_flag:
        motion_text.set_text("⚠ MOTION DETECTED")
        motion_text.set_color("#f85149")
    else:
        motion_text.set_text("● CLEAR")
        motion_text.set_color("#3fb950")

    # Auto-scale Y if variance ever exceeds 1.0
    y_max = max(max(y_data) * 1.3, 0.5)
    ax_signal.set_ylim(0, y_max)
    thresh_line.set_ydata([MOTION_THRESH, MOTION_THRESH])
    ax_bar.set_ylim(0, y_max)

    return line, bar_container[0], motion_text, thresh_line

ani = animation.FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)

plt.show()
sock.close()
