import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import streamlit as st
import folium
from streamlit_folium import st_folium

## yritin saada näitä laskuja ja kaavioitten näyttämisen kahteen eri tiedostoon mutta en saanut sitä toimimaan niin siksi laskut ovat näkyvissä kahdesti. 
## matkalla oli myös puhelin mukana joka mittasi noin 5 000 askelta ja suunilleen 4km. Mittaus kuitenkin katkesi välillä joten jouduin aloittamaan uuden mittausken kesken matkan, jota sitten käytin.
## mittauksesta puuttuu suunilleen 1.2km pätkä joten suoranaisesti ei voi verrata mittausta iphonen oman terveys appin mittaukseen, 
## mutta mittaukset todennäköisesti olisivat olleet aika samanlaisia ainakin matkan puolesta.  
## valitaan a_y sillä siinä liike ja tauot näkyvät parhaiten.
## streamlit run https://raw.githubusercontent.com/Lehitt/soveltavaMat/main/app.py

st.set_page_config(page_title="Matikan soveltava tehtävä", layout="wide")
st.title("Matikan soveltava tehtävä")


URL = "https://raw.githubusercontent.com/Lehitt/soveltavaMat/main/"
ACC_URL = URL + "Linear%20Accelerometer.csv"
GPS_URL = URL + "Location.csv"

df = pd.read_csv(ACC_URL)
gps = pd.read_csv(GPS_URL)



#filtteri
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
step_plot = max(1, len(df) // 3000)  #vähennetään kuvaajan pisteitä jotta se sivu toimis paremmin
acc_plot = df.iloc[::step_plot][["Time (s)", "filter_a_y"]].set_index("Time (s)")
st.line_chart(acc_plot)




def add_distance_velocity(df_gps, lat_col="Latitude (°)", lon_col="Longitude (°)", time_col="Time (s)"):
    df_gps = df_gps.copy()
    df_gps = df_gps.sort_values(time_col)
    # Earth radius in meters
    R = 6371000
    # Convert degrees to radians
    lat = np.radians(df_gps[lat_col])
    lon = np.radians(df_gps[lon_col])
    # Shift coordinates
    lat_prev = lat.shift(1)
    lon_prev = lon.shift(1)
    # Haversine formula
    dlat = lat - lat_prev
    dlon = lon - lon_prev
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_prev) * np.cos(lat) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distance = R * c # meters
    df_gps["distance_m"] = distance
    df_gps["total_distance"] = np.cumsum(distance)
    # Time difference in seconds
    time_diff = df_gps[time_col].diff()#.dt.total_seconds()
    # Velocity in m/s
    df_gps["velocity_mps"] = df_gps["distance_m"] / time_diff
    #Ignore outliers
    threshold = 5 * df_gps["velocity_mps"].std()
    df_gps.loc[df_gps["velocity_mps"] > threshold, "velocity_mps"] = np.nan
    return df_gps

## matkan pituus gps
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

    #Fourier-analysis
    fourier = np.fft.fft(signal_fft, N) #Fourier
    psd = np.real(fourier * np.conj(fourier))/N #PSD
    freq = np.fft.fftfreq(N,dt)#Freq
    L = np.arange(1, int(N/2))#Remove negative
    f_max = freq[L][np.argmax(psd[L])]
    steps = f_max * np.max(t)# Askelmäärä. 
    return steps, f_max, freq[L], psd[L]

steps_fft, f_max, psd_freq, psd_val = step_count(df)



# Keskinopeus GPS-datasta
time = gps["Time (s)"].diff()
valid = gps["velocity_mps"].notna()
average_speed = gps.loc[valid, "distance_m"].sum() / time[valid].sum()


# Askelpituus
step_length_filtered = distance_m / steps_filtered
step_length_fft = distance_m / steps_fft


# mitatut tulokset
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Askeleet (suodatettu)", f"{steps_filtered}")
c2.metric("Askeleet (FFT)", f"{round(steps_fft)}")
c3.metric("Keskinopeus", f"{round(average_speed, 2)} m/s")
c4.metric("Kuljettu matka", f"{round(distance_m / 1000, 1)} km")
c5.metric("Askelpituus", f"{round(step_length_filtered, 2)} m")



# tehospektrin kuvaaja
st.subheader("Tehospektri")
mask = (psd_freq > 0) & (psd_freq <= 10) ##rajataan tuota kuvaajata kun lagitti sen verran pahasti.
psd_plot = pd.DataFrame({"Taajuus (Hz)": psd_freq[mask], "Teho": psd_val[mask]}).set_index("Taajuus (Hz)")
st.line_chart(psd_plot)


# kävelty matka
st.subheader("Reitti kartalla")
coords = gps[["Latitude (°)", "Longitude (°)"]]
m = folium.Map(location=[coords["Latitude (°)"].mean(), coords["Longitude (°)"].mean()], zoom_start=14)
folium.PolyLine(coords.values.tolist(), color="blue", weight=3.5, opacity=1).add_to(m)
st_folium(m, width=900, height=600)