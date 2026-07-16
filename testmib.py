import matplotlib.pyplot as plt
import matplotlib.image as mpimg 
import numpy as np


def homography_apply(H, x1, y1):
    denom = H[2][0]*x1 + H[2][1]*y1 + H[2][2]
    denom[denom==0] = 1e-10 
    x2 = (H[0][0]*x1 + H[0][1]*y1 + H[0][2]) / denom
    y2 = (H[1][0]*x1 + H[1][1]*y1 + H[1][2]) / denom
    return np.array([x2, y2])

def homography_estimate(x1, y1, x2, y2):
    A = []
    B = []
    H = []
    for i in range(len(x1)):
        A.append([x1[i], y1[i], 1, 0, 0, 0, -x1[i]*x2[i], -y1[i]*x2[i]])
        A.append([0, 0, 0, x1[i], y1[i], 1, -x1[i]*y2[i], -y1[i]*y2[i]])
        B.append(x2[i])
        B.append(y2[i])
    X = np.linalg.solve(A,B)
    H = [[X[0], X[1], X[2]], [X[3], X[4], X[5]], [X[6], X[7], 1]]
    return np.array(H)

def I_to_MIB(I): 
    return {'image': I, 'offset_x': 0, 'offset_y': 0}

def MIB_transform(mib_input, H):

    I_src = mib_input['image']
    h_src, w_src = I_src.shape[:2]
    
    corners_src_x = np.array([0, w_src, w_src, 0])
    corners_src_y = np.array([0, 0, h_src, h_src])
    
    res = homography_apply(H, corners_src_x, corners_src_y)
    x_out, y_out = res[0], res[1]
    
    min_x, max_x = np.min(x_out), np.max(x_out)
    min_y, max_y = np.min(y_out), np.max(y_out)

    w_dst = int(np.ceil(max_x - min_x))
    h_dst = int(np.ceil(max_y - min_y))

    T = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1]
    ])

    H_final = T @ H
    H_inv = np.linalg.inv(H_final)

    grid_y, grid_x = np.meshgrid(np.arange(h_dst), np.arange(w_dst), indexing='ij')

    denom = H_inv[2,0]*grid_x + H_inv[2,1]*grid_y + H_inv[2,2]
    denom[denom == 0] = 1e-10
    
    src_x = (H_inv[0,0]*grid_x + H_inv[0,1]*grid_y + H_inv[0,2]) / denom
    src_y = (H_inv[1,0]*grid_x + H_inv[1,1]*grid_y + H_inv[1,2]) / denom

    src_x = np.round(src_x).astype(int)
    src_y = np.round(src_y).astype(int)

    mask = (src_x >= 0) & (src_x < w_src) & (src_y >= 0) & (src_y < h_src)

    if len(I_src.shape) == 3:
        new_img = np.zeros((h_dst, w_dst, 3), dtype=I_src.dtype)
        new_img[mask] = I_src[src_y[mask], src_x[mask]]
    else:
        new_img = np.zeros((h_dst, w_dst), dtype=I_src.dtype)
        new_img[mask] = I_src[src_y[mask], src_x[mask]]
        
    return {
        'image': new_img,
        'offset_x': min_x, 
        'offset_y': min_y
    }


def MIB_fusion(mib_list):

    if not mib_list: return None

    min_x_glob, max_x_glob = float('inf'), float('-inf')
    min_y_glob, max_y_glob = float('inf'), float('-inf')
    
    for m in mib_list:
        h, w = m['image'].shape[:2]
        x1, y1 = m['offset_x'], m['offset_y']
        
        if x1 < min_x_glob: min_x_glob = x1
        if y1 < min_y_glob: min_y_glob = y1
        if (x1 + w) > max_x_glob: max_x_glob = x1 + w
        if (y1 + h) > max_y_glob: max_y_glob = y1 + h
            
    total_w = int(np.ceil(max_x_glob - min_x_glob))
    total_h = int(np.ceil(max_y_glob - min_y_glob))

    canvas_sum = np.zeros((total_h, total_w, 3), dtype=np.float32)
    canvas_count = np.zeros((total_h, total_w, 1), dtype=np.float32)
    
    for m in mib_list:
        img = m['image']
        h, w = img.shape[:2]

        start_x = int(m['offset_x'] - min_x_glob)
        start_y = int(m['offset_y'] - min_y_glob)

        if len(img.shape) == 2: 
            img = np.stack((img,)*3, axis=-1)
        img_float = img.astype(np.float32)

        mask = np.any(img > 0, axis=2, keepdims=True)

        roi_sum = canvas_sum[start_y:start_y+h, start_x:start_x+w]
        roi_count = canvas_count[start_y:start_y+h, start_x:start_x+w]
        
        np.add(roi_sum, img_float * mask, out=roi_sum)
        np.add(roi_count, mask, out=roi_count)

    canvas_count[canvas_count == 0] = 1
    final_image = canvas_sum / canvas_count
    
    return final_image.astype(np.uint8)


def select_points(image, title):
    plt.figure(figsize=(10, 8))
    plt.imshow(image)
    plt.title(f"{title}\nCliquez 4 points correspondants")
    plt.axis('off')
    points = plt.ginput(n=4, timeout=-1, show_clicks=True)
    plt.close()
    if len(points) < 4: exit()
    return np.array(points)

def main_multi_mosaic():
    files = ['photo_gauche.jpg', 'photo_milieu.jpg', 'photo_droite.jpg']
    
    loaded_images = []
    for f in files:
        try:
            img = mpimg.imread(f)
            if img.dtype == np.float32: img = (img * 255).astype(np.uint8)
            loaded_images.append(img)
        except:
            print(f"Erreur chargement {f}")
            return

    mibs_list = []
    
    print(f"--- Image 1/{len(files)} (Référence) ---")
    img_ref = loaded_images[0]
    mibs_list.append(I_to_MIB(img_ref))
    
    H_cumule = np.eye(3) 
    
    img_prev = img_ref

    for i in range(1, len(loaded_images)):
        print(f"\n--- Image {i+1}/{len(files)} ---")
        img_current = loaded_images[i]
        
        print("Cliquez sur l'image PRÉCÉDENTE (Destination)")
        pts_dst = select_points(img_prev, f"Image {i} (Destination)")
        
        print("Cliquez sur l'image ACTUELLE (Source)")
        pts_src = select_points(img_current, f"Image {i+1} (Source)")
        
        H_local = homography_estimate(pts_src[:,0], pts_src[:,1], pts_dst[:,0], pts_dst[:,1])
        

        H_cumule = H_cumule @ H_local
        
        mib = MIB_transform(I_to_MIB(img_current), H_cumule)
        mibs_list.append(mib)
        
        img_prev = img_current

    print("\nFusion de toutes les images...")
    panorama = MIB_fusion(mibs_list)
    
    plt.figure(figsize=(15, 6))
    plt.imshow(panorama)
    plt.title(f"Panorama de {len(files)} images")
    plt.axis('off')
    plt.show()
    plt.imsave("mosaique.png", panorama)

if __name__ == "__main__":
    main_multi_mosaic()