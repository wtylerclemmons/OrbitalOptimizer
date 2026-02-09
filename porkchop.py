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
DEP_STEPS = 100  # Number of days to check

START_ARR = "2027-05-01"
END_ARR = "2027-10-01"
ARR_STEPS = 100

# Physics Constants
MU_SUN = 132712440018.9  # Sun gravitational parameter (km^3/s^2)

# --- CONFIGURATION ---
# Mapping user input to SPICE Barycenters for robustness
BODY_MAP = {
    "mercury": "MERCURY BARYCENTER",
    "venus": "VENUS BARYCENTER",
    "earth": "EARTH BARYCENTER",
    "mars": "MARS BARYCENTER",
    "jupiter": "JUPITER BARYCENTER",
    "saturn": "SATURN BARYCENTER",
    "uranus": "URANUS BARYCENTER",
    "neptune": "NEPTUNE BARYCENTER",
    "pluto": "PLUTO BARYCENTER"
}


# --- 2. LAMBERT SOLVER (Robust) ---
def lambert_solver(r1, r2, dt, mu=MU_SUN, tm=1):
    try:
        r1_norm = np.linalg.norm(r1)
        r2_norm = np.linalg.norm(r2)

        cross_12 = np.cross(r1, r2)
        dot_12 = np.dot(r1, r2)

        cos_dnu = dot_12 / (r1_norm * r2_norm)

        # Clip cosine to valid range [-1, 1] to prevent domain errors
        cos_dnu = np.clip(cos_dnu, -1.0, 1.0)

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

        z = 0.1
        ratio = 1
        iter_count = 0

        while abs(ratio) > 1e-5 and iter_count < 300:
            iter_count += 1

            c_z = stumpff_c(z)
            s_z = stumpff_s(z)

            y = r1_norm + r2_norm + A * (z * s_z - 1) / np.sqrt(c_z)

            if y < 0: y = 1e-9

            chi = np.sqrt(y / c_z)
            time = (chi ** 3 * s_z + A * np.sqrt(y)) / np.sqrt(mu)

            if z == 0: z = 1e-9

            # --- OVERFLOW PROTECTION ---
            # Breaking complex terms into steps to catch large numbers
            term1 = (chi ** 3 * (s_z * c_z)) / (2 * z)
            term2 = A / 8 * (3 * s_z * np.sqrt(y) / c_z + A / np.sqrt(y))
            dtdz = (term1 + term2) / np.sqrt(mu)

            F = time - dt

            if dtdz == 0:  # Prevent divide by zero
                ratio = 1e9
            else:
                ratio = F / dtdz

            z -= ratio

            # If z explodes, stop
            if abs(z) > 10000: return None

        if iter_count >= 50: return None  # Did not converge

        f = 1 - y / r1_norm
        g = A * np.sqrt(y / mu)
        # g_dot = 1 - y / r2_norm # Not needed for v1 calculation

        v1 = (r2 - f * r1) / g
        return v1

    except (RuntimeWarning, OverflowError, ValueError):
        # If any math error occurs, just say "No valid orbit found"
        return None
# --- 3. MAIN SCRIPT ---
def get_state(body_name, time_str):
    et = spice.str2et(time_str)
    # Returns (State [x,y,z,vx,vy,vz], LightTime)
    state, _ = spice.spkezr(body_name, et, "ECLIPJ2000", "NONE", "SUN")
    return state[:3], state[3:]


def estimate_arrival_date(dep_date_str, target_name):
    """
    Estimates the optimal Arrival Window based on Hohmann Transfer physics.
    """
    # Approximate Transfer Times (in Days)
    # Source: ESA/NASA standard Hohmann transfer values
    transfer_times = {
        "MERCURY": 105,
        "VENUS": 146,
        "MARS": 259,  # ~8.5 months
        "JUPITER": 997,  # ~2.7 years
        "SATURN": 2200,  # ~6 years
        "URANUS": 5800,  # ~16 years
        "NEPTUNE": 11200,  # ~30.6 years
        "PLUTO": 11200  # Pluto is weird, but similar to Neptune for rough estimation
    }

    # Clean the name to match keys (e.g., "NEPTUNE BARYCENTER" -> "NEPTUNE")
    clean_key = target_name.split(' ')[0].upper()
    days = transfer_times.get(clean_key, 259)  # Default to Mars if unknown

    start_date = datetime.strptime(dep_date_str, "%Y-%m-%d")

    # Arrival Center Point = Departure + Travel Time
    arr_center = start_date + timedelta(days=days)

    # Create a wide window (+/- 20% of the travel time)
    # For Neptune, this creates a window of ~6 years, which is necessary to catch the minimum
    win_start = arr_center - timedelta(days=days * 0.2)
    win_end = arr_center + timedelta(days=days * 0.2)

    return win_start.strftime("%Y-%m-%d"), win_end.strftime("%Y-%m-%d")


def generate_porkchop(target_name, start_dep, end_dep, start_arr, end_arr):
    print("⏳ Loading SPICE Kernels...")
    spice.furnsh(KERNEL_TLS)
    spice.furnsh(KERNEL_BSP)

    # Generate Date Ranges
    d_start = datetime.strptime(start_dep, "%Y-%m-%d")
    d_end = datetime.strptime(end_dep, "%Y-%m-%d")
    a_start = datetime.strptime(start_arr, "%Y-%m-%d")
    a_end = datetime.strptime(end_arr, "%Y-%m-%d")

    dep_span = (d_end - d_start).days
    arr_span = (a_end - a_start).days

    dep_dates = [d_start + timedelta(days=x * (dep_span / DEP_STEPS)) for x in range(DEP_STEPS)]
    arr_dates = [a_start + timedelta(days=x * (arr_span / ARR_STEPS)) for x in range(ARR_STEPS)]

    dv_grid = np.zeros((len(arr_dates), len(dep_dates)))

    print(f"🚀 Calculating trajectories to {target_name}...")
    for i, arr_d in enumerate(arr_dates):
        for j, dep_d in enumerate(dep_dates):
            r_earth, v_earth_orbit = get_state("EARTH BARYCENTER", dep_d.strftime("%Y-%m-%dT%H:%M:%S"))
            r_mars, _ = get_state(target_name, arr_d.strftime("%Y-%m-%dT%H:%M:%S"))
            dt = (arr_d - dep_d).total_seconds()

            if dt <= 0:
                dv_grid[i, j] = np.nan
                continue

            try:
                v_transfer_dep = lambert_solver(r_earth, r_mars, dt)
                if v_transfer_dep is not None:
                    v_inf_vec = v_transfer_dep - v_earth_orbit
                    v_inf_mag = np.linalg.norm(v_inf_vec)
                    dv_grid[i, j] = v_inf_mag
                else:
                    dv_grid[i, j] = np.nan
            except:
                dv_grid[i, j] = np.nan

    # --- 4. VISUALIZATION ---
    print("🎨 Generating Plot...")

    # Despeckle (Remove single-pixel noise)
    rows, cols = dv_grid.shape
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if np.isnan(dv_grid[r, c]):
                neighbors = dv_grid[r - 1:r + 2, c - 1:c + 2]
                valid = neighbors[~np.isnan(neighbors)]
                if len(valid) > 0:
                    dv_grid[r, c] = np.mean(valid)

    fig, ax = plt.subplots(figsize=(10, 8))
    X, Y = np.meshgrid(mdates.date2num(dep_dates), mdates.date2num(arr_dates))

    min_dv = np.nanmin(dv_grid)

    # If the plot is empty (all NaNs), handle gracefully
    if np.isnan(min_dv):
        print("⚠️ Plot is empty! Check date ranges.")
        return

    # 1. Define the scale first
    levels = np.linspace(min_dv, min_dv + 6.0, 40)

    # 2. Define the "Bad Data" color as exactly the top of the scale
    max_val = levels[-1]

    # 3. Create the plot grid
    plot_grid = dv_grid.copy()

    # 4. Set NaNs to the max value
    plot_grid[np.isnan(plot_grid)] = max_val

    # 5. Clamp high values
    plot_grid[plot_grid > max_val] = max_val

    print(f"📉 Minimum Energy Found: {min_dv:.2f} km/s")

    # Plot
    c = ax.contourf(X, Y, plot_grid, levels=levels, cmap='jet', extend='max')

    # Set background color
    ax.set_facecolor(plt.cm.jet(1.0))

    # Colorbar
    plt.colorbar(c, label="Departure C3 / Delta-V (km/s)")

    ax.xaxis_date()
    ax.yaxis_date()

    ax.set_xlabel("Departure Date (Earth)")
    clean_name = target_name.split(' ')[0].title()
    ax.set_ylabel(f"Arrival Date ({clean_name})")
    ax.set_title(f"Earth-{clean_name} Launch Windows ({start_dep[:4]})")
    ax.grid(True, alpha=0.3)

    filename = f"porkchop_{clean_name.lower()}_{start_dep[:4]}.png"
    plt.savefig(filename)
    print(f"✅ Done! Saved as '{filename}'")
    plt.show()


if __name__ == "__main__":
    print("--- 🪐 OrbitalOptimizer Mission Planner ---")

    # 1. Get Target Planet
    raw_target = input("Enter destination planet (e.g. Mars, Jupiter): ").strip().upper()

    # Handle the map lookup
    spice_target = None
    for key in BODY_MAP:
        if raw_target in key:  # Allow "MARS" to match "MARS BARYCENTER"
            spice_target = BODY_MAP[key]
            break

    if not spice_target:
        # Fallback for exact matches or manual entry
        spice_target = BODY_MAP.get(raw_target.lower(), raw_target)

    print(f"✅ Targeted: {spice_target}")

    # 2. Set Departure Defaults (2026 Window)
    default_dep = "2026-09-01"

    # 3. Auto-Calculate Arrival Defaults
    est_arr_start, est_arr_end = estimate_arrival_date(default_dep, spice_target)

    print("\n--- Date Selection (YYYY-MM-DD) ---")
    print(f"💡 Calculated optimal arrival window for {raw_target}: {est_arr_start} to {est_arr_end}")

    u_start_dep = input(f"Departure Start [{default_dep}]: ") or default_dep
    # Set default departure window width to 4 months
    def_end_dep = (datetime.strptime(default_dep, "%Y-%m-%d") + timedelta(days=120)).strftime("%Y-%m-%d")
    u_end_dep = input(f"Departure End   [{def_end_dep}]: ") or def_end_dep

    u_start_arr = input(f"Arrival Start   [{est_arr_start}]: ") or est_arr_start
    u_end_arr = input(f"Arrival End     [{est_arr_end}]: ") or est_arr_end

    # 4. Run the Generator
    generate_porkchop(spice_target, u_start_dep, u_end_dep, u_start_arr, u_end_arr)