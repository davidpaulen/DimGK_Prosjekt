import numpy as np
import matplotlib.pyplot as plt

nx = np.array([5, 9, 15, 29, 57])
ny = np.array([3, 5, 9, 17, 33])

antall_noder = nx * ny
antall_frihetsgrader = 2 * antall_noder

antall_Q4 = (nx - 1) * (ny - 1)
antall_T3 = 2 * antall_Q4
antall_Q9 = antall_Q4 // 4
antall_T6 = antall_T3 // 4


# Endeforskyvning [mm]

T3 = np.array([22.62, 46.14, 61.84, 70.01, 72.46])
T6 = np.array([68.84, 72.38, 73.02, 73.25, 73.32])
Q4 = np.array([44.70, 63.01, 69.58, 72.34, 73.09])
Q9 = np.array([70.83, 72.82, 73.16, 73.30, 73.34])


# Timoshenko-bjelketeori

L = 10
H = 2
t = 0.1
E = 210e9
nu = 0.3
P = 3e6
kappa = 5 / 6

A = H * t
I = t * H**3 / 12
G = E / (2 * (1 + nu))

delta_ref = (P * L**3 / (3 * E * I) + P * L / (kappa * G * A)) * 1000

avvik_T3 = abs(T3 - delta_ref) / delta_ref * 100
avvik_T6 = abs(T6 - delta_ref) / delta_ref * 100
avvik_Q4 = abs(Q4 - delta_ref) / delta_ref * 100
avvik_Q9 = abs(Q9 - delta_ref) / delta_ref * 100


# Figur 1 – Endeforskyvning mot antall elementer

plt.figure(figsize=(8, 5))

plt.plot(antall_T3, T3, "^-", label="T3")
plt.plot(antall_T6, T6, "v--", label="T6")
plt.plot(antall_Q4, Q4, "s-", label="Q4")
plt.plot(antall_Q9, Q9, "s--", label="Q9")

plt.axhline(delta_ref, color="black", linestyle="--",
            label="Timoshenko")

plt.xscale("log")
plt.xlabel("Antall elementer")
plt.ylabel("Vertikal endeforskyvning [mm]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()


# Figur 2 – Relativt avvik mot antall elementer

plt.figure(figsize=(8, 5))

plt.plot(antall_T3, avvik_T3, "^-", label="T3")
plt.plot(antall_T6, avvik_T6, "v--", label="T6")
plt.plot(antall_Q4, avvik_Q4, "s-", label="Q4")
plt.plot(antall_Q9, avvik_Q9, "s--", label="Q9")

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Antall elementer")
plt.ylabel("Relativt avvik [%]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()


# Figur 3 – Relativt avvik mot antall frihetsgrader

plt.figure(figsize=(8, 5))

plt.plot(antall_frihetsgrader, avvik_T3, "^-", label="T3")
plt.plot(antall_frihetsgrader, avvik_T6, "v--", label="T6")
plt.plot(antall_frihetsgrader, avvik_Q4, "s-", label="Q4")
plt.plot(antall_frihetsgrader, avvik_Q9, "s--", label="Q9")

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Antall globale frihetsgrader")
plt.ylabel("Relativt avvik [%]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()