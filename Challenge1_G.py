import matplotlib.pyplot as plt
import numpy as np
import fonction_projet as fn


def calculate_area_shoelace(points):
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

# Chargement de l'image
path = 'challenge1.png' 
img = plt.imread(path)

plt.figure(figsize=(10, 7))
plt.imshow(img)
plt.axis('off')

print("--- PHASE 1 : CALIBRATION ---")
print("Cliquez sur les 4 coins du CARRÉ DE RÉFÉRENCE.")
print("Ordre IMPÉRATIF : Haut-Gauche -> Haut-Droite -> Bas-Droite -> Bas-Gauche")

# Saisie manuelle
ref_clicks = plt.ginput(n=4, timeout=-1, show_clicks=True)
if len(ref_clicks) < 4: 
    print("Annulation : Pas assez de points pour la calibration.")
    exit()

src_pts = np.array(ref_clicks)
x_src, y_src = src_pts[:, 0], src_pts[:, 1]

# Définition de la cible idéale (Carré 100x100)
dst_pts = np.array([[0, 0], [100, 0], [100, 100], [0, 100]])
x_dst, y_dst = dst_pts[:, 0], dst_pts[:, 1]

# CALCUL DE H
H = fn.homography_estimate(x_src, y_src, x_dst, y_dst)
print("\nMatrice H estimée :\n", np.round(H, 3))

print("\n--- PHASE 2 : MESURES ---")
plt.title("Cliquez sur les carrés à mesurer (4 points par carré). ENTRÉE pour finir.")
print("Cliquez sur les 4 coins de CHAQUE carré. Appuyez sur ENTRÉE quand fini.")

measure_clicks = plt.ginput(n=-1, timeout=-1, show_clicks=True)
plt.close()

# Traitement
points_all = np.array(measure_clicks)
squares_data = []

# On vérifie qu'on a au moins un carré complet (4 points)
if len(points_all) >= 4:
    num_squares = len(points_all) // 4
    
    for i in range(num_squares):
        # Récupérer les 4 points bruts
        poly_brut = points_all[i*4 : (i+1)*4]
        
        x_in = poly_brut[:, 0]
        y_in = poly_brut[:, 1]
        
        # APPLIQUER H (Projection vers le plan rectifié)
        res = fn.homography_apply(H, x_in, y_in)
        
        # Transposition (.T) pour avoir la forme (4, 2) nécessaire au calcul d'aire
        poly_rectifie = res.T 
        
        # Calcul de l'aire
        real_area = calculate_area_shoelace(poly_rectifie)
        
        squares_data.append({'id': i+1, 'area': real_area})

    # Classement
    squares_data.sort(key=lambda x: x['area'], reverse=True)
    
    if squares_data:
        max_area = squares_data[0]['area']
        print("\n" + "="*50)
        print("CLASSEMENT (Surface Réelle Relative)")
        print("="*50)
        for sq in squares_data:
            rel = (sq['area'] / max_area) * 100
            print(f"Carré #{sq['id']} : {rel:.2f} %")
        print("="*50)
    else:
        print("Erreur : Impossible de calculer les aires.")

else:
    print("Pas assez de points sélectionnés (Il faut 4 points par carré).")