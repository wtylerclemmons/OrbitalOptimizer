import spiceypy as spice
import numpy as np
import os

# Check if kernel files exist before loading
if not os.path.exists('kernels/naif0012.tls') or not os.path.exists('kernels/de432s.bsp'):
    print("❌ Error: One or both kernel files are missing from the 'kernels' folder.")
    exit()

# 1. Load the Kernels
try:
    spice.furnsh('kernels/naif0012.tls')
    spice.furnsh('kernels/de430.bsp')
    print("✅ Kernels loaded successfully.")
except Exception as e:
    print(f"❌ Error loading kernels: {e}")
    exit()

# 2. Define a Date and Target
date_utc = "2026-06-01T12:00:00"
target = "MARS BARYCENTER"
observer = "EARTH BARYCENTER"
frame = "ECLIPJ2000"

# 3. Convert UTC to Ephemeris Time
et = spice.str2et(date_utc)

# 4. Get Position
position, light_time = spice.spkpos(target, et, frame, "NONE", observer)
pos_au = position / 149597870.7

print(f"\n🚀 Success! On {date_utc}, Mars is at:")
print(f"X: {pos_au[0]:.2f} AU")
print(f"Y: {pos_au[1]:.2f} AU")
print(f"Z: {pos_au[2]:.2f} AU")

# Unload
spice.kclear()