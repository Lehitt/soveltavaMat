import streamlit as st
import pandas as pd
import folium 

from streamlit_folium import st_folium

url = "https://raw.githubusercontent.com/Lehitt/soveltavaMat/refs/heads/main/Location.csv"
df = pd.read_csv(url)

info = "https://raw.githubusercontent.com/Lehitt/soveltavaMat/main/"

acc = pd.read_csv(info + "filtered_acceleration.csv")
psd = pd.read_csv(info + "psd_data.csv")
gps = pd.read_csv(info + "gps_processed.csv")



st.title('My journey to work')

# Print results from the analysis in soveltava.ipynb
st.subheader("Analyysin tulokset")
st.write("Kuljettu matka: 2846.0 m")
st.write("Kuljettu matka: 2.8 km")
st.write("Askelmäärä suodatetusta datasta: 3259")
st.write("Askelmäärä Fourier-analyysillä: 3273")
st.write("Keskinopeus: 1.55 m/s")
st.write("Askelpituus suodatetulla datalla: 0.87 m")
st.write("Askelpituus Fourier-analyysillä: 0.87 m")

#draw line plot
st.line_chart(df, x = 'Time (s)', y = 'Distance (km)', y_label = 'Distance',x_label = 'Time')

#Create a map where the center is at start_lat start_long and zoom level is defined
start_lat = df['Latitude (°)'].mean()
start_long = df['Longitude (°)'].mean()
map = folium.Map(location = [start_lat,start_long], zoom_start = 14)

#Draw the map
folium.PolyLine(df[['Latitude (°)','Longitude (°)']], color = 'blue', weight = 3.5, opacity = 1).add_to(map)



#Define map dimensions and show the map
st_map = st_folium(map, width=900, height=650)