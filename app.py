from urllib.parse import quote
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks
import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Matikan soveltava tehtävä", layout="wide")
st.title("Matikka soveltava tehtävä")


URL = "https://raw.githubusercontent.com/Lehitt/soveltavaMat/main/"
ACC_URL = URL + quote("Linear Accelerometer.csv")
GPS_URL = URL + quote("Location.csv")

df = pd.read_csv(ACC_URL)
gps = pd.read_csv(GPS_URL)



def butter_lowpass_filter(data, cutoff, fs, nyq, order):
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    y = filtfilt(b, a, data)
    return y

T = df["Time (s)"].iloc[-1] - df["Time (s)"].iloc[0]
n = len(df["Time (s)"])
fs = n / T
nyq = fs / 2
order = 3
cutoff = 5

df["filter_a_x"] = butter_lowpass_filter(df["X (m/s^2)"], cutoff, fs, nyq, order)
df["filter_a_y"] = butter_lowpass_filter(df["Y (m/s^2)"], cutoff, fs, nyq, order)
df["filter_a_z"] = butter_lowpass_filter(df["Z (m/s^2)"], cutoff, fs, nyq, order)

# Kuvaaja 1: Suodatettu kiihtyvyysdata (a_y)
st.subheader("Suodatettu kiihtyvyysdata (a_y)")
fig_acc, ax_acc = plt.subplots(figsize=(12, 4))
ax_acc.plot(df["Time (s)"], df["Y (m/s^2)"], alpha=0.45, label="Observed a_y")
ax_acc.plot(df["Time (s)"], df["filter_a_y"], label="Filtered a_y")
ax_acc.set_xlabel("Time (s)")
ax_acc.set_ylabel("m/s^2")
ax_acc.grid()
ax_acc.legend()
st.pyplot(fig_acc)

def add_distance_velocity(df_gps, lat_col="Latitude (°)", lon_col="Longitude (°)", time_col="Time (s)"):
    df_gps = df_gps.copy()
    df_gps = df_gps.sort_values(time_col)
    R = 6371000
    lat = np.radians(df_gps[lat_col])
    lon = np.radians(df_gps[lon_col])
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)
    dlat = lat - lat_prev
    dlon = lon - lon_prev
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = R * c
    df_gps["distance_m"] = distance
    df_gps["total_distance"] = np.cumsum(distance.fillna(0))
    time_diff = df_gps[time_col].diff()
    df_gps["velocity_mps"] = df_gps["distance_m"] / time_diff
    threshold = 5 * df_gps["velocity_mps"].std()
    df_gps.loc[df_gps["velocity_mps"] > threshold, "velocity_mps"] = np.nan
    return df_gps

gps = add_distance_velocity(gps)
distance_m = gps["distance_m"].sum()

# Askelmäärä suodatetusta datasta
signal = df["filter_a_y"] - df["filter_a_y"].mean()
peaks, properties = find_peaks(
    signal,
    distance=int(0.3 * fs),
    prominence=0.8
)
steps_filtered = len(peaks)

# Fourier-analyysin alkuperäisestä suodattamattomasta kiihtyvyysdatasta
def step_count(df_acc, acc_col="Y (m/s^2)", time_col="Time (s)"):
    signal_fft = df_acc[acc_col].to_numpy()
    t = df_acc[time_col].to_numpy()
    N = len(signal_fft)
    dt = np.max(t) / N
    fourier = np.fft.fft(signal_fft, N)
    psd = np.real(fourier * np.conj(fourier)) / N
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, int(N / 2))
    f_max = freq[L][np.argmax(psd[L])]
    steps = f_max * np.max(t)
    return steps, f_max, freq[L], psd[L]

steps_fft, f_max, psd_freq, psd_val = step_count(df)

# Keskinopeus GPS-datasta
time_diff = gps["Time (s)"].diff()
valid = gps["velocity_mps"].notna()
average_speed = gps.loc[valid, "distance_m"].sum() / time_diff[valid].sum()

# Askelpituus
step_length_filtered = distance_m / steps_filtered if steps_filtered else 0.0
step_length_fft = distance_m / steps_fft if steps_fft else 0.0

# Tunnusluvut
st.subheader("Tunnusluvut")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Askeleet (suodatettu)", f"{steps_filtered}")
c2.metric("Askeleet (FFT)", f"{round(steps_fft)}")
c3.metric("Keskinopeus", f"{round(average_speed, 2)} m/s")
c4.metric("Kuljettu matka", f"{round(distance_m / 1000, 1)} km")
c5.metric("Askelpituus (suod.)", f"{round(step_length_filtered, 2)} m")
st.caption(f"Matka tarkemmin: {round(distance_m, 0)} m | Askelpituus (FFT): {round(step_length_fft, 2)} m | Vertailu: iPhone ~5000 askelta, ~4 km")

# Kuvaaja 2: Tehospektritiheys (PSD)
st.subheader("Tehospektritiheys (PSD)")
fig_psd, ax_psd = plt.subplots(figsize=(12, 4))
ax_psd.plot(psd_freq, psd_val)
ax_psd.axvline(f_max, linestyle="--", label=f"f_max = {f_max:.2f} Hz")
ax_psd.set_xlim(0, 10)
ax_psd.set_xlabel("Frequency (Hz)")
ax_psd.set_ylabel("PSD")
ax_psd.grid()
ax_psd.legend()
st.pyplot(fig_psd)

# Kuvaaja 3: Reitti kartalla
st.subheader("Reitti kartalla")
coords = gps[["Latitude (°)", "Longitude (°)"]].dropna()
if not coords.empty:
    m = folium.Map(location=[coords["Latitude (°)"].mean(), coords["Longitude (°)"].mean()], zoom_start=14)
    folium.PolyLine(coords.values.tolist(), color="blue", weight=3.5, opacity=1).add_to(m)
    st_folium(m, width=900, height=600)
else:
    st.warning("GPS-koordinaatteja ei löytynyt.")