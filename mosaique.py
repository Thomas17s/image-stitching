#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 15:03:56 2025

@author: tmalaurie
"""
import numpy as np
import matplotlib.pyplot as plt
import skimage
import fonction_projet as fn
    

x1 = np.array([0, 1, 1, 0])
y1 = np.array([0, 0, 1, 1])
x2 = np.array([0.25, 0.8, 0.9, 0.3])
y2 = np.array([0.1, 0.3, 1.4, 0.8])

H = fn.homography_estimate(x1, y1, x2, y2)
[x3, y3] = fn.homography_apply(H, x1, y1)
print(x3)
print(y3)
            
I = plt.imread('./img/poster-ville-paris.jpg')
plt.figure(1)
plt.imshow(I, cmap='gray')
plt.show()

pts = np.round(np.asarray(plt.ginput(8, timeout=0)))
x = pts[:, 0]
x1 = x[:4]
x2 = x[4:]
y = pts[:, 1]
y1 = y[:4]
y2 = y[4:]
w, h = 220, 220
I1 = fn.homography_extraction(I, x1, y1, w, h)
I2 = fn.homography_extraction(I, x2, y2, w, h)
plt.figure(2)
plt.subplot(121); plt.imshow(I1)
plt.subplot(122); plt.imshow(I2)
plt.show()

pts = np.round(np.asarray(plt.ginput(8, timeout=0)))
x = pts[:, 0]
x1 = x[:4]
x2 = x[4:]
y = pts[:, 1]
y1 = y[:4]
y2 = y[4:]
H12 = fn.homography_estimate(x1, y1, x2, y2)
H21 = fn.homography_estimate(x2, y2, x1, y1)

M, I, B = ItoMIB(I1)
            
#I1 = plt.imread('./img/cat.jpg')
#plt.figure(3)
#plt.imshow(I, cmap='gray')
#plt.show()

#pts = np.round(np.asarray(plt.ginput(4, timeout=0)))
#x = pts[:, 0]
#y = pts[:, 1]
#I2 = homography_projection(I1, I, x, y)
#plt.figure(4)
# plt.imshow(I2, cmap='gray')
# plt.show()

# plt.figure(5)
# plt.imshow(I)
# plt.show()
# pts = np.round(np.asarray(plt.ginput(8, timeout=0)))
# x = pts[:, 0]
# x1 = x[:4]
# x2 = x[4:]
# y = pts[:, 1]
# y1 = y[:4]
# y2 = y[4:]
# I2 = fn.homography_cross_projection(I, x1, y1, x2, y2)
# plt.figure(6)
# plt.imshow(I2)
# plt.show()
