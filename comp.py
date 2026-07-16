
from PIL import Image
import os

input_path = "mosaique.png"
output_path = "mosaique_light.jpg"

try:
    img = Image.open(input_path)
    
    # 1. Convertir en RGB (enlève la transparence qui fait bugger le JPG)
    img = img.convert('RGB')
    
    # 2. Redimensionner : On limite la largeur à 1500 pixels (largement suffisant pour un A4)
    # Ça garde les proportions (ratio)
    img.thumbnail((1500, 1500)) 
    
    # 3. Sauvegarder en JPG qualité moyenne
    img.save(output_path, "JPEG", quality=65, optimize=True)
    
    print(f"✅ Fait ! Nouvelle image : {output_path}")
    print(f"Taille : {os.path.getsize(output_path)/1024:.2f} Ko")

except Exception as e:
    print(f"Erreur : {e}")