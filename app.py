import joblib
import streamlit as st
import pandas as pd

st.title("Titanic Survival Predictor")

@st.cache_resource
def load_model():
    return joblib.load("titanic_model.joblib")

model=load_model()

st.subheader("Passenger details")
pclass=st.selectbox("Passenger tickect class",options=[1,2,3],index=2)
sex_text=st.radio("sex",options=["Male","Female"])
age=st.slider("Age",min_value=0,max_value=100,value=30)
sibsp=st.slider("Number of siblings/spouse",min_value=0,max_value=8,value=0)
fare=st.slider("Ticket Fare($)",min_value=0.0,max_value=0.0,value=32.0,step=0.5)

sex_num=1 if sex_text=="Female" else 0

input_df=pd.DataFrame([{
            "pclass":pclass,
            "age":age,
            "sex":sex_num,
            "sibsp":sibsp,
            "fare":fare,
}])

st.subheader("Model Prediction")

prediction=model.predict(input_df)[0]

if prediction==1:
    st.success("Pssenger may survive")
else:
    st.success("Less chances of passenger survival")
st.success(f"Models prediction is:{prediction}")
