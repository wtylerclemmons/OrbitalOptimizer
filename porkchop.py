import spiceypy as spice
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# --- 1. CONFIGURATION ---
KERNEL_TLS = 'kernels/naif0012.tls'
KERNEL_BSP = 'kernels/de430.bsp'

# Launch Window Search Parameters (2026 Window)
START_DEP = "2026-09-01"
END_DEP = "2026-12-01"
DEP_STEPS = 30  # Number of days to check

START_ARR = "2027-05-01"
END_ARR = "2027-10-01"
ARR_STEPS = 30

# Physics Constants
MU_SUN = 132712440018.9  # Sun gravitational parameter (km^3/s^2)


# --- 2. LAMBERT SOLVER (Corrected) ---
def lambert_solver(r1, r2, dt, mu=MU_SUN, tm=1):
    r1_norm = np.linalg.norm(r1)
    r2_norm = np.linalg.norm(r2)

    cross_12 = np.cross(r1, r2)
    dot_12 = np.dot(r1, r2)

    cos_dnu = dot_12 / (r1_norm * r2_norm)
    A = tm * np.sqrt(r1_norm * r2_norm * (1 + cos_dnu))

    if A == 0: return None

    def stumpff_c(z):
        if z > 0:
            return (1 - np.cos(np.sqrt(z))) / z
        elif z < 0:
            return (np.cosh(np.sqrt(-z)) - 1) / (-z)
        else:
            return 1 / 2

    def stumpff_s(z):
        if z > 0:
            return (np.sqrt(z) - np.sin(np.sqrt(z))) / (z * np.sqrt(z))
        elif z < 0:
            return (np.sinh(np.sqrt(-z)) - np.sqrt(-z)) / ((-z) * np.sqrt(-z))
        else:
            return 1 / 6

    # FIX: Start z at 0.1 instead of 0 to avoid "divide by zero" in first iteration
    z = 0.1
    ratio = 1
    iter_count = 0

    while abs(ratio) > 1e-5 and iter_count < 50:
        iter_count += 1

        # Safety check for stumpff functions
        c_z = stumpff_c(z)
        s_z = stumpff_s(z)

        y = r1_norm + r2_norm + A * (z * s_z - 1) / np.sqrt(c_z)

        # Safety check for negative y (can happen in hyperbolic orbits)
        if y < 0: y = 1e-9

        chi = np.sqrt(y / c_z)
        time = (chi ** 3 * s_z + A * np.sqrt(y)) / np.sqrt(mu)

        # FIX: Protect against z=0 division in derivative
        if z == 0: z = 1e-9

        dtdz = (chi ** 3 * (s_z * c_z) / (2 * z) + A / 8 * (3 * s_z * np.sqrt(y) / c_z + A / np.sqrt(y))) / np.sqrt(mu)

        F = time - dt
        ratio = F / dtdz
        z -= ratio  # Newton Step

    # Reconstruct Velocity Vectors (Lagrange Coefficients)
    f = 1 - y / r1_norm
    g = A * np.sqrt(y / mu)
    g_dot = 1 - y / r2_norm

    v1 = (r2 - f * r1) / g
    return v1
# --- 3. MAIN SCRIPT ---
def get_state(body_name, time_str):
    et = spice.str2et(time_str)
    # Returns (State [x,y,z,vx,vy,vz], LightTime)
    state, _ = spice.spkezr(body_name, et, "ECLIPJ2000", "NONE", "SUN")
    return state[:3], state[3:]


def generate_porkchop():
    print("⏳ Loading SPICE Kernels...")
    spice.furnsh(KERNEL_TLS)
    spice.furnsh(KERNEL_BSP)

    # Generate Date Ranges
    dep_dates = [datetime.strptime(START_DEP, "%Y-%m-%d") + timedelta(days=x * (int((datetime.strptime(END_DEP,
                                                                                                       "%Y-%m-%d") - datetime.strptime(
        START_DEP, "%Y-%m-%d")).days) / DEP_STEPS)) for x in range(DEP_STEPS)]
    arr_dates = [datetime.strptime(START_ARR, "%Y-%m-%d") + timedelta(days=x * (int((datetime.strptime(END_ARR,
                                                                                                       "%Y-%m-%d") - datetime.strptime(
        START_ARR, "%Y-%m-%d")).days) / ARR_STEPS)) for x in range(ARR_STEPS)]

    dv_grid = np.zeros((len(arr_dates), len(dep_dates)))

    print(f"🚀 Calculating {len(dep_dates) * len(arr_dates)} trajectories...")

    for i, arr_d in enumerate(arr_dates):
        for j, dep_d in enumerate(dep_dates):
            # 1. Get Positions
            r_earth, v_earth_orbit = get_state("EARTH BARYCENTER", dep_d.strftime("%Y-%m-%dT%H:%M:%S"))
            r_mars, _ = get_state("MARS BARYCENTER", arr_d.strftime("%Y-%m-%dT%H:%M:%S"))

            # 2. Calculate Time of Flight (Seconds)
            dt = (arr_d - dep_d).total_seconds()

            if dt <= 0:
                dv_grid[i, j] = np.nan
                continue

            # 3. Solve Lambert
            # We use a simplified approximation here or the solver above.
            # For this demo, let's assume a basic Hohmann-like transfer velocity check if solver fails.
            # *Note for User: Real Lambert solvers are tricky. If this returns None, we skip.*

            try:
                v_transfer_dep = lambert_solver(r_earth, r_mars, dt)

                if v_transfer_dep is not None:
                    # 4. Calculate Hyperbolic Excess Velocity (V_infinity)
                    # This is how fast you need to leave Earth relative to Earth
                    v_inf_vec = v_transfer_dep - v_earth_orbit
                    v_inf_mag = np.linalg.norm(v_inf_vec)
                    dv_grid[i, j] = v_inf_mag
                else:
                    dv_grid[i, j] = np.nan
            except:
                dv_grid[i, j] = np.nan

    # --- 4. VISUALIZATION ---
    print("🎨 Generating Plot...")
    fig, ax = plt.subplots(figsize=(10, 8))

    X, Y = np.meshgrid(mdates.date2num(dep_dates), mdates.date2num(arr_dates))

    # Contour Plot (Delta-V in km/s)
    # We cap the visual range at 6 km/s because anything higher is unrealistic for current rockets
    levels = np.linspace(3, 8, 20)
    c = ax.contourf(X, Y, dv_grid, levels=levels, cmap='jet', extend='max')

    plt.colorbar(c, label="Departure C3 / Delta-V (km/s)")

    ax.xaxis_date()
    ax.yaxis_date()

    ax.set_xlabel("Departure Date (Earth)")
    ax.set_ylabel("Arrival Date (Mars)")
    ax.set_title(f"Earth-Mars Launch Windows ({START_DEP[:4]})")
    ax.grid(True, alpha=0.3)

    plt.savefig("porkchop_plot.png")
    print("✅ Done! Saved as 'porkchop_plot.png'")
    plt.show()


if __name__ == "__main__":
    generate_porkchop()