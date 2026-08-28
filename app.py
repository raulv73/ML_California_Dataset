
import streamlit as st
import pandas as pd
import joblib

# Cargar el modelo y el escalador serializados
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('linear_regression_model.joblib')
    scaler = joblib.load('minmax_scaler.joblib')
    return model, scaler

linear_model, scaler = load_model_and_scaler()

st.title('Predicción del Valor Promedio de la Casa')
st.write('Introduce las características para predecir el valor promedio de la casa:')

# Obtener los nombres originales de las columnas para los inputs
# Es importante porque el scaler y el modelo esperan el orden original de las columnas
# Asumiendo que 'X' es el DataFrame de características antes del escalado, 
# deberíamos tener sus columnas disponibles. Si 'X' no está en el scope, 
# se necesitaría una forma de recuperar los nombres de las características originales.
# Por simplicidad, usaremos una lista codificada si X no está disponible o para asegurar el orden.

# En este caso, X está disponible en el estado del kernel y contiene las columnas que usamos para entrenar.
# Si no tuviéramos X disponible, podríamos guardarlos en un archivo o inferirlos del scaler.
original_features = ['latitude', 'total_rooms', 'total_bedrooms', 'households', 'median_income']

# Crear campos de entrada para cada característica
input_data = {}
for feature in original_features:
    # Usar un valor por defecto o un rango apropiado para cada característica
    if feature == 'latitude':
        input_data[feature] = st.number_input(f'Introduce {feature}', value=34.00, format="%.4f")
    elif feature == 'total_rooms':
        input_data[feature] = st.number_input(f'Introduce {feature}', value=2000.0, format="%.1f")
    elif feature == 'total_bedrooms':
        input_data[feature] = st.number_input(f'Introduce {feature}', value=400.0, format="%.1f")
    elif feature == 'households':
        input_data[feature] = st.number_input(f'Introduce {feature}', value=350.0, format="%.1f")
    elif feature == 'median_income':
        input_data[feature] = st.number_input(f'Introduce {feature}', value=3.00, format="%.4f")
    else:
        input_data[feature] = st.number_input(f'Introduce {feature}', value=0.0, format="%.4f")

if st.button('Predecir'):
    # Crear un DataFrame con los datos de entrada en el orden correcto
    input_df = pd.DataFrame([input_data])

    # Escalar los datos de entrada usando el scaler entrenado
    scaled_input = scaler.transform(input_df)

    # Realizar la predicción
    prediction = linear_model.predict(scaled_input)[0]

    st.subheader(f'El valor promedio de la casa predicho es: ${prediction:,.2f}')
