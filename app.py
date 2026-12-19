from urllib.parse import quote
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="My journey to work", layout="wide")
st.title("My journey to work")

BASE_URL = "https://raw.githubusercontent.com/Lehitt/soveltavaMat/main/"
ACC_URL = BASE_URL + quote("Linear Accelerometer.csv")
GPS_URL = BASE_URL + quote("Location.csv")

@st.cache_data
def load_data():
    acc = pd.read_csv(ACC_URL)
    gps = pd.read_csv(GPS_URL)
    return acc, gps

def butter_lowpass_filter(data, cutoff, fs, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype="low", analog=False)
    return filtfilt(b, a, data)

def add_distance_velocity(df_gps):
    df_gps = df_gps.copy().sort_values("Time (s)")
    R = 6371000
    lat = np.radians(df_gps["Latitude (°)"])
    lon = np.radians(df_gps["Longitude (°)"])
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)
    dlat = lat - lat_prev
    dlon = lon - lon_prev
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2) ** 2
    distance_m = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    df_gps["distance_m"] = distance_m
    df_gps["total_distance_km"] = distance_m.fillna(0).cumsum() / 1000
    dt = df_gps["Time (s)"].diff()
    df_gps["velocity_mps"] = df_gps["distance_m"] / dt.replace(0, np.nan)
    threshold = 5 * df_gps["velocity_mps"].std()
    df_gps.loc[df_gps["velocity_mps"] > threshold, "velocity_mps"] = np.nan
    return df_gps

def step_count_fft(df_acc, acc_col="Y (m/s^2)", time_col="Time (s)"):
    signal = df_acc[acc_col].to_numpy()
    t = df_acc[time_col].to_numpy()
    N = len(signal)
    duration = t[-1] - t[0]
    dt = duration / N
    fourier = np.fft.fft(signal, N)
    psd = np.real(fourier * np.conj(fourier)) / N
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, int(N / 2))
    f_max = freq[L][np.argmax(psd[L])]
    steps = f_max * duration
    return steps, f_max, freq[L], psd[L]

acc, gps = load_data()

acc = acc.dropna(subset=["Time (s)", "X (m/s^2)", "Y (m/s^2)", "Z (m/s^2)"]).reset_index(drop=True)
T_acc = acc["Time (s)"].iloc[-1] - acc["Time (s)"].iloc[0]
fs = len(acc) / T_acc

acc["filter_a_y"] = butter_lowpass_filter(acc["Y (m/s^2)"], cutoff=5, fs=fs, order=3)

# Askelmäärä suodatetusta datasta
sig_centered = acc["filter_a_y"] - acc["filter_a_y"].mean()
peaks, _ = find_peaks(sig_centered, distance=int(0.3 * fs), prominence=0.8)
steps_filtered = len(peaks)

# Askelmäärä Fourier-analyysillä + PSD
steps_fft, f_max, psd_freq, psd_val = step_count_fft(acc, acc_col="Y (m/s^2)", time_col="Time (s)")

# GPS-matka ja keskinopeus
gps = add_distance_velocity(gps)
distance_m = float(gps["distance_m"].sum())
time_diff = gps["Time (s)"].diff()
valid = gps["velocity_mps"].notna()
avg_speed = float(gps.loc[valid, "distance_m"].sum() / time_diff[valid].sum())

step_length_filtered = distance_m / steps_filtered if steps_filtered else 0.0
step_length_fft = distance_m / steps_fft if steps_fft else 0.0

# Tunnusluvut
st.subheader("Analyysin tulokset")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Askeleet (suodatettu)", f"{steps_filtered}")
c2.metric("Askeleet (FFT)", f"{round(steps_fft)}")
c3.metric("Matka", f"{distance_m / 1000:.2f} km")
c4.metric("Keskinopeus", f"{avg_speed:.2f} m/s")
c5.metric("Askelpituus (suod.)", f"{step_length_filtered:.2f} m")
st.caption(f"Askelpituus (FFT): {step_length_fft:.2f} m | Hallitseva taajuus: {f_max:.2f} Hz")

# 1) Suodatettu kiihtyvyysdata
st.subheader("Suodatettu kiihtyvyysdata (a_y)")
fig1, ax1 = plt.subplots(figsize=(12, 4))
ax1.plot(acc["Time (s)"], acc["filter_a_y"], label="Filtered a_y")
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("m/s^2")
ax1.grid()
ax1.legend()
st.pyplot(fig1)

# 2) Tehospektritiheys (PSD)
st.subheader("Tehospektritiheys (PSD)")
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(psd_freq, psd_val)
ax2.axvline(f_max, linestyle="--", label=f"f_max = {f_max:.2f} Hz")
ax2.set_xlim(0, 10)
ax2.set_xlabel("Frequency (Hz)")
ax2.set_ylabel("PSD")
ax2.grid()
ax2.legend()
st.pyplot(fig2)

# 3) Matka-aikakuvaaja + Reitti kartalla
st.line_chart(gps, x="Time (s)", y="total_distance_km", y_label="Distance (km)", x_label="Time (s)")

st.subheader("Reitti kartalla")
coords = gps[["Latitude (°)", "Longitude (°)"]].dropna()
m = folium.Map(location=[coords["Latitude (°)"].mean(), coords["Longitude (°)"].mean()], zoom_start=14)
folium.PolyLine(coords.values.tolist(), color="blue", weight=3.5, opacity=1).add_to(m)
st_folium(m, width=900, height=650)