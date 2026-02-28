import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import json

df = pd.read_csv("housing.csv", sep='\s+', header=None)
df.columns = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE',
              'DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']

with open("results.json") as f:
    results = json.load(f)

model = tf.keras.models.load_model("boston_model.keras")
scaler = StandardScaler()
X = df.drop('MEDV', axis=1).values
Y = df['MEDV'].values
scaler.fit(X)

st.title("boston house price predictor-created by yaxita")
st.sidebar.header("input house features")
crim    = st.sidebar.slider("crime rate",0.0,  90.0, float(df["CRIM"].mean()))
zn      = st.sidebar.slider("residential land zoned (%)",0.0, 100.0, float(df["ZN"].mean()))
indus   = st.sidebar.slider("non-retail business acres",0.0,  30.0, float(df["INDUS"].mean()))
chas    = st.sidebar.slider("charles river (0/1)",0,      1,  int(df["CHAS"].mean()))
nox     = st.sidebar.slider("nitric oxide concentration",0.0,   1.0, float(df["NOX"].mean()))
rm      = st.sidebar.slider("average number of rooms",0.0,  10.0, float(df["RM"].mean()))
age     = st.sidebar.slider("proportion of old units (%)",0.0, 100.0, float(df["AGE"].mean()))
dis     = st.sidebar.slider("distance to employment centers",0.0,  15.0, float(df["DIS"].mean()))
rad     = st.sidebar.slider("highway accessibility index",1,24,  int(df["RAD"].mean()))
tax     = st.sidebar.slider("property tax rate",0.0, 800.0, float(df["TAX"].mean()))
ptratio = st.sidebar.slider("pupil-teacher ratio", 10.0, 25.0, float(df["PTRATIO"].mean()))
b       = st.sidebar.slider("proportion of black population",0.0, 400.0, float(df["B"].mean()))
lstat   = st.sidebar.slider("lower status population (%)",   0.0,  40.0, float(df["LSTAT"].mean()))

tab1, tab2, tab3 = st.tabs(["prediction", "hidden units", "depth"])

with tab1:
    input_data = np.array([[crim, zn, indus, chas, nox, rm, age,
                            dis, rad, tax, ptratio, b, lstat]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    st.metric("predicted house price", f"${prediction[0][0]:.2f}k")

with tab2:
    selected_units = st.selectbox("choose hidden units", [32, 64, 128])
    mse = results["units"][str(selected_units)]
    st.metric("mse", f"{mse:.2f}")
    fig, ax = plt.subplots()
    units = [32, 64, 128]
    mse_values = [results["units"][str(u)] for u in units]
    ax.bar(units, mse_values, color=['red' if u == selected_units else 'steelblue' for u in units], width=20)
    ax.set_xlabel("hidden units")
    ax.set_ylabel("mse")
    ax.set_title("mse vs hidden units")
    st.pyplot(fig)

with tab3:
    selected_depth = st.selectbox("choose depth", [1, 2, 3, 4])
    mse = results["depths"][str(selected_depth)]
    st.metric("mse", f"{mse:.2f}")
    fig2, ax2 = plt.subplots()
    depths = [1, 2, 3, 4]
    mse_depths = [results["depths"][str(d)] for d in depths]
    ax2.plot(depths, mse_depths, marker='o', color='steelblue')
    ax2.scatter([selected_depth], [mse], color='red', zorder=5)
    ax2.set_xlabel("depth")
    ax2.set_ylabel("mse")
    ax2.set_title("effect of depth on mse")
    st.pyplot(fig2)
