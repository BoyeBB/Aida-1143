import streamlit as st
from concrete_serving import predict_concrete, load_bundle

st.set_page_config(page_title='Concrete Strength Predictor', page_icon='🧱', layout='centered')
st.title('Concrete Strength Predictor')
st.caption('Random Forest regression | Concrete mixture decision support')
try:
    load_bundle()
except Exception as exc:
    st.error(f'Model could not load: {exc}')
    st.info('Install the dependencies from requirements.txt using the same Python environment.')
    st.stop()
st.success('Trained model loaded and integrity verified.')
st.write('Enter the mixture quantities in kg/m³ and the curing age in days. The defaults are the first mixture from your deployment sample.')
fields = [('Cement',540.0),('Blast Furnace Slag',0.0),('Fly Ash',0.0),('Water',173.0),('Superplasticizer',0.0),('Coarse Aggregate',1125.0),('Fine Aggregate',613.0),('Age',28.0)]
with st.form('mixture'):
    cols = st.columns(2)
    row = {}
    for i,(name,default) in enumerate(fields):
        with cols[i%2]:
            row[name] = st.number_input(f'{name} ({"days" if name == "Age" else "kg/m³"})', min_value=1.0 if name=='Age' else (0.1 if name=='Water' else 0.0), value=default, step=1.0)
    submitted = st.form_submit_button('Predict Strength', type='primary', use_container_width=True)
if submitted:
    try:
        result = predict_concrete(row)[0]
        st.subheader('Live prediction')
        st.metric('Predicted compressive strength', f"{result['predicted_strength_mpa']:.2f} MPa")
        a,b = st.columns(2)
        a.metric('Lower estimate', f"{result['range_lower_mpa']:.2f} MPa")
        b.metric('Upper estimate', f"{result['range_upper_mpa']:.2f} MPa")
        st.caption('Validation-based estimated range, not a guaranteed safety interval.')
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
