#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np


def mask_sphere_3d(img, center, radius):
    """create a mask in sphere form with center and radius"""
    z, y, x = img.shape
    X, Y, Z = np.ogrid[:x, :y, :z]
    dist2 = (X - center[0])**2 + (Y-center[1])**2 + (Z-center[2])**2
    return (dist2 <= radius**2).T

img = np.zeros((20, 20, 20), dtype=np.uint8)  # start with all solid
bubble = mask_sphere_3d(img, center=(10, 10, 10), radius=5)
img[:] = 1          # everything is fluid
img[bubble] = 0     # bubble region is solid (no fluid grid there)

img.flatten().tofile("sphere.raw")
