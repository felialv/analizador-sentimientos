import streamlit as st
import joblib
import re

# Configuración de la página
st.set_page_config(page_title="Analizador de Sentimientos NLP", page_icon="💬")

st.title("💬 Analizador de Sentimientos de Reseñas")
st.write("Escribe o pega una reseña en inglés (ej. de un producto) para predecir su sentimiento.")

# Cargar el modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_sentimientos.joblib')

modelo = cargar_modelo()

# Función de limpieza (idéntica a la usada en entrenamiento)
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'<.*?>', '', texto)
    texto = re.sub(r'[^a-z\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Interfaz de usuario
resena = st.text_area("Ingresa tu reseña aquí:", height=150, placeholder="Ejemplo: This product is fantastic, I really loved it!")

if st.button("Analizar Sentimiento"):
    if resena.strip() == "":
        st.warning("Por favor, escribe una reseña antes de analizar.")
    else:
        texto_limpio = limpiar_texto(resena)
        prediccion = modelo.predict([texto_limpio])[0]
        probabilidades = modelo.predict_proba([texto_limpio])[0]
        confianza = max(probabilidades) * 100

        st.subheader("Resultado del Análisis:")
        if prediccion == "Positivo":
            st.success(f"**Sentimiento:** {prediccion} 😊 | **Confianza:** {confianza:.2f}%")
        elif prediccion == "Negativo":
            st.error(f"**Sentimiento:** {prediccion} 😠 | **Confianza:** {confianza:.2f}%")
        else:
            st.info(f"**Sentimiento:** {prediccion} 😐 | **Confianza:** {confianza:.2f}%")
