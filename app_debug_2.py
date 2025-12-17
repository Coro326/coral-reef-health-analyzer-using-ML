import streamlit as st
import numpy as np
from PIL import Image
import os

st.set_page_config(page_title="Debug 2")
st.write("DEBUG 2: Started")

st.write("Importing TensorFlow...")
import tensorflow as tf
st.write(f"TensorFlow imported: {tf.__version__}")

st.write("DEBUG 2: Finished")
