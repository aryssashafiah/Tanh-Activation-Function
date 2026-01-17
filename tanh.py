import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Tanh Activation", layout="wide")
st.title("Tanh Activation Function")

st.write("**tanh(x)** maps input to range (-1, 1). Often used in hidden layers due to zero-centered output.")

st.sidebar.header("Controls")
x_min = st.sidebar.slider("x minimum", -20, -1, -10)
x_max = st.sidebar.slider("x maximum", 1, 20, 10)
n_points = st.sidebar.slider("Number of points", 50, 2000, 400, step=50)

x = np.linspace(x_min, x_max, n_points)
y = np.tanh(x)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Values (sample)")
    st.dataframe({"x": x[:10], "tanh(x)": y[:10]})

with col2:
    st.subheader("Plot")
    fig, ax = plt.subplots()
    ax.plot(x, y)
    ax.set_xlabel("x")
    ax.set_ylabel("tanh(x)")
    ax.grid(True)
    st.pyplot(fig)
