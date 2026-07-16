import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg 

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

def homography_apply(H, x1, y1):
    x2 = (H[0][0]*x1 + H[0][1]*y1 + H[0][2]) / (H[2][0]*x1 + H[2][1]*y1 + H[2][2])
    y2 = (H[1][0]*x1 + H[1][1]*y1 + H[1][2]) / (H[2][0]*x1 + H[2][1]*y1 + H[2][2])
    
    return np.array([x2, y2])

def homography_extraction(I1, x, y, w, h):
    x2=np.array([0, w-1, w-1, 0])
    y2=np.array([0, 0, h-1, h-1])
    H = homography_estimate(x2, y2, x, y)
    I2 = np.zeros((h, w, 3), dtype=I1.dtype)
    for i in range(w):
        for j in range(h):
            A = homography_apply(H, i, j)
            x1 = int(np.round(A[0]))
            y1 = int(np.round(A[1]))
            I2[j, i, :] = I1[y1, x1, :]
    return I2


def homography_projection(I1, I2, x2, y2):

    h_src, w_src = I1.shape[:2]
    h_dst, w_dst = I2.shape[:2]

    x1 = np.array([0, w_src-1, w_src-1, 0])
    y1 = np.array([0, 0, h_src-1, h_src-1])

    H_inv = homography_estimate(x2, y2, x1, y1)

    min_x = max(0, int(np.min(x2)))
    max_x = min(w_dst, int(np.max(x2)) + 1)
    min_y = max(0, int(np.min(y2)))
    max_y = min(h_dst, int(np.max(y2)) + 1)

    for i in range(min_x, max_x):      
        for j in range(min_y, max_y): 

            src_coord = homography_apply(H_inv, i, j)
            u = int(np.round(src_coord[0])) 
            v = int(np.round(src_coord[1])) 

            if 0 <= u < w_src and 0 <= v < h_src:
                I2[j, i] = I1[v, u]
    return I2

def homography_cross_projection(I, x1, y1, x2, y2):
    h = np.size(I, 0)
    w = np.size(I, 1)
    xc = np.array([-1, 1, 1, -1])
    yc = np.array([-1, -1, 1, 1])
    H1C = homography_estimate(x1, y1, xc, yc)
    H2C = homography_estimate(x2, y2, xc, yc)
    H12 = homography_estimate(x1, y1, x2, y2)
    H21 = homography_estimate(x2, y2, x1, y1)
    
    Ic = I.copy()
    
    for i in range(w):
        for j in range(h):
            A1 = homography_apply(H1C, i, j)
            x3 = A1[0]
            y3 = A1[1]
            A2 = homography_apply(H2C, i, j)
            x4 = A2[0]
            y4 = A2[1]

            if min(xc) <= x3 <= max(xc) and min(yc) <= y3 <= max(yc):
                A12 = homography_apply(H12, i, j)
                x5 = int(np.round(A12[0]))
                y5 = int(np.round(A12[1]))

                if 0 <= x5 < w and 0 <= y5 < h:
                    Ic[j, i] = I[y5, x5] 

            if min(xc) <= x4 <= max(xc) and min(yc) <= y4 <= max(yc):
                A21 = homography_apply(H21, i, j)
                x6 = int(np.round(A21[0]))
                y6 = int(np.round(A21[1]))

                if 0 <= x6 < w and 0 <= y6 < h:
                    Ic[j, i] = I[y6, x6]
               
    return Ic

def I_to_MIB(I):
    return {
        'image': I,
        'offset_x': 0,
        'offset_y': 0
    }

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

I = mpimg.imread('extraction_source.png')

plt.imshow(I)
plt.title("Cliquez 4 points pour la ZONE 1")
pts1 = plt.ginput(4)
plt.title("Cliquez 4 points pour la ZONE 2")
plt.draw() # Force le rafraichissement du titre
pts2 = plt.ginput(4)
plt.close()

p1 = np.array(pts1)
p2 = np.array(pts2)

# Échange les zones
resultat = homography_cross_projection(I, p1[:,0], p1[:,1], p2[:,0], p2[:,1])

plt.imsave("echange.png", resultat)
print("Échange terminé !")