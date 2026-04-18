import streamlit as st
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Configuration de l'API
openai.api_key = st.secrets.openai_api_key

st.title("Humaniseur de Texte Académique Indétectable")
texte_entree = st.text_area("Collez votre texte ici (sans limite de taille) :", height=300)

if st.button("Transformer le texte"):
    if texte_entree:
        # 1. Découpage du texte pour gérer un maximum de caractères
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=3000, 
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.create_documents([texte_entree])
        
        st.write(f"Texte découpé en {len(chunks)} parties pour contourner les limites de l'IA.")
        texte_final = ""
        
        # 2. Traitement de chaque partie
        for chunk in chunks:
            # Injection de la matrice du prompt parfait (Perplexité + Burstiness)
            prompt_systeme = """Incarne un chercheur francophone. Alterne radicalement la topologie de tes phrases (burstiness). Bannis les termes : "Il est important de noter", "En outre", "De plus". Ne fais pas de paragraphes en sandwich."""
            
            prompt_utilisateur = f"Réécris ce texte en appliquant ces règles : {chunk.page_content}"
            
            chat_completion = openai.ChatCompletion.create(
                model="gpt-4", 
                messages=[
                    {"role": "system", "content": prompt_systeme},
                    {"role": "user", "content": prompt_utilisateur}
                ]
            )
            texte_final += chat_completion.choices.message.content + "\n\n"
            
        # 3. Affichage du résultat
        st.subheader("Texte Humanisé :")
        st.write(texte_final)