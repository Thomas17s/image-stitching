#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 14:40:48 2025

@author: tferreira002
"""
import numpy as np

def homography_estimate(x1, y1, x2, y2):
    A = []
    B = []
    nombre_points = len(x1)
    
    for i in range(nombre_points):
        src_x, src_y = x1[i], y1[i]
        dst_x, dst_y = x2[i], y2[i]
    
        lignes_x = [src_x, src_y, 1, 0, 0, 0, -dst_x*src_x, -dst_x*src_y]
        A.append(lignes_x)
        B.append(dst_x)
    
        lignes_y = [0, 0, 0, src_x, src_y, 1, -dst_y*src_x, -dst_y*src_y]
        A.append(lignes_y)
        B.append(dst_y)
    
    A = np.array(A)
    B = np.array(B)
    X = np.linalg.solve(A, B)
    
    H = [[X[0], X[1], X[2]], [X[3], X[4], X[5]], [X[6], X[7], 1]]
    
    return H
    

def homography_apply(H, x1, y1):
    x2 = (H[0][0]*x1 + H[0][1]*y1 + H[0][2]) / (H[2][0]*x1 + H[2][1]*y1 + H[2][2])
    y2 = (H[1][0]*x1 + H[1][1]*y1 + H[1][2]) / (H[2][0]*x1 + H[2][1]*y1 + H[2][2])
    
    return (x2, y2)

x1 = np.array([0, 1, 1, 0]) 
y1 = np.array([0, 0, 1, 1])

x2 = np.array([0.25, 0.8, 0.9, 0.3])
y2 = np.array([0.1, 0.3, 1.4, 0.8])

H = homography_estimate(x1, y1, x2, y2)

print("Matrice H obtenue :")
print(H)
(X3, y3) = homography_apply(H, x1, y1)
print(x3)
print(y3)
    
def homography_extraction(I1, x, y, w, h):
    dst_x = np.array([0, w, w, 0])
    dst_y = np.array([0, 0, h, h])

    H = homography_estimate(dst_x, dst_y, x, y)
    I2 = np.array([])
    for i in range(w):
        for j in range(h):
            
    
    

