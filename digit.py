import streamlit as st
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits

x,y=load_digits(return_X_y=True)
model=MLPClassifier(max_iter=500).fit(x[:1500],y[:1500])
st.metric("Accuracy",f"{model.score(x[1500:],y[1500:]):.0%}")
i=st.slider("pick test image",1500,1796)
st.image(x[i].reshape(8,8)/16,width=150)
st.success(f"AI says:{model.predict([x[i]])[0]} | Real:{y[i]}")
