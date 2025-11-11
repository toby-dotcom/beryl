import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# === ПАРАМЕТРЫ МОДЕЛИ ===
sigma_be  = 7.6e-28      # см^2
sigma_li6 = 2.0e-24
sigma_h3  = 2.0e-24
sigma_he3 = 2.0e-24
Y_li6 = 0.01
Y_h3  = 0.002
Y_he3 = 0.0005
lambda_h3 = 1.7814e-09
phi_at_10MW = 1.2e14     # н/(см2·с)
start_year, end_year = 1959, 2025
seconds_per_year = 365.25 * 24 * 3600.0

# === НАЧАЛЬНЫЕ ДАННЫЕ ===
N_be0 = 1.236e23
N_li0 = 0.0
N_h30 = 0.0
N_he0 = 0.0

# === ФУНКЦИИ ===
def flux_for_year(year):
    if year < 1971:
        power = 2.0
    elif 1971 <= year < 1978:
        frac = (year - 1971 + 1) / (1978 - 1971 + 1)
        power = 2.0 + frac * (10.0 - 2.0)
    else:
        power = 10.0
    return phi_at_10MW * (power / 10.0), power

def rk4_step(y, dt, phi):
    def dydt(y):
        N_be, N_li, N_h3, N_he3 = y
        dN_be = - sigma_be * phi * N_be
        dN_li =   Y_li6 * sigma_be * phi * N_be - sigma_li6 * phi * N_li
        dN_h3 =   Y_h3  * sigma_be * phi * N_be - sigma_h3  * phi * N_h3 - lambda_h3 * N_h3
        dN_he3=   Y_he3 * sigma_be * phi * N_be - sigma_he3 * phi * N_he3
        return np.array([dN_be, dN_li, dN_h3, dN_he3])
    k1 = dydt(y)
    k2 = dydt(y + 0.5*dt*k1)
    k3 = dydt(y + 0.5*dt*k2)
    k4 = dydt(y + dt*k3)
    return y + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0

# === ОСНОВНОЙ ЦИКЛ ===
Sigma0_be = N_be0*sigma_be
Sigma0_li = N_li0*sigma_li6
Sigma0_h3 = N_h30*sigma_h3
Sigma0_he = N_he0*sigma_he3
Sigma0_total = max(Sigma0_be+Sigma0_li+Sigma0_h3+Sigma0_he, 1.0)

y = np.array([N_be0, N_li0, N_h30, N_he0])
years = list(range(start_year, end_year+1))
results = []

for year in years:
    phi, power = flux_for_year(year)
    y = rk4_step(y, seconds_per_year, phi)
    N_be, N_li, N_h3, N_he3 = y
    Sigma_be, Sigma_li, Sigma_h3, Sigma_he3 = (
        N_be*sigma_be, N_li*sigma_li6, N_h3*sigma_h3, N_he3*sigma_he3)
    Sigma_total = Sigma_be + Sigma_li + Sigma_h3 + Sigma_he3
    pct_li  = (Sigma_li  - Sigma0_li)/Sigma0_total*100
    pct_h3  = (Sigma_h3  - Sigma0_h3)/Sigma0_total*100
    pct_he3 = (Sigma_he3 - Sigma0_he)/Sigma0_total*100
    pct_total = (Sigma_total - Sigma0_total)/Sigma0_total*100
    results.append([year, power, phi, N_be, N_li, N_h3, N_he3,
                    Sigma_be, Sigma_li, Sigma_h3, Sigma_he3, Sigma_total,
                    pct_li, pct_h3, pct_he3, pct_total])

cols = ["year","power_MW","phi_n_cm2_s","N_be9","N_li6","N_h3","N_he3",
        "Sigma_be9","Sigma_li6","Sigma_h3","Sigma_he3","Sigma_total",
        "pct_li6","pct_h3","pct_he3","pct_total"]
df = pd.DataFrame(results, columns=cols)

# === ВЫВОД В ФАЙЛ ===
df.to_csv("beryl_results.csv", index=False)
print("Файл результатов: beryl_results.csv")

# === ГРАФИКИ ===
plt.figure(figsize=(10,6))
plt.plot(df["year"], df["N_be9"], label="Be-9")
plt.plot(df["year"], df["N_li6"], label="Li-6")
plt.plot(df["year"], df["N_h3"], label="H-3")
plt.plot(df["year"], df["N_he3"], label="He-3")
plt.xlabel("Год")
plt.ylabel("Концентрация (ат/см³)")
plt.title("Изменение концентраций в бериллиевом отражателе ВВР-СМ (1959–2025)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10,5))
plt.plot(df["year"], df["pct_total"], color="red", linewidth=2)
plt.xlabel("Год")
plt.ylabel("Изменение Σ_total, %")
plt.title("Отравление бериллиевого отражателя ВВР-СМ (1959–2025)")
plt.grid(True)
plt.show()
