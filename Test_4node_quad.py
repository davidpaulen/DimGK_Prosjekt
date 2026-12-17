# -*- coding: utf-8 -*-
"""
Created on Sun Oct 21 16:38:14 2018

@author: bjohau
"""

import numpy as np
import quads_with_TODO as quad

# ----- Topology -------------------------------------------------
# A quadrilateral element with 4 nodes (4-node quad), slightly distorted
ex = np.array([0.05,1.0,1.2,0.1])
ey = np.array([0.05,0.2,1.0,0.1])

th = 0.1
ep = [1,th]

E  = 2.1e11
nu = 0.3

D = np.array([
        [ 1.0,  nu,  0.],
        [  nu, 1.0,  0.],
        [  0.,  0., (1.0-nu)/2.0]]) * E/(1.0-nu**2)

eq = [1.0, 3.0]

Ke = np.zeros((8,8))
fe = np.zeros((8,1))

rigX = np.zeros((8,1))
rigY = np.zeros((8,1))
rigR = np.zeros((8,1))


for i in range(4):
    rigX[i*2  ,0] = 1.0
    rigY[i*2+1,0] = 1.0
    rigR[i*2  ,0] = ey[i]
    rigR[i*2+1,0] = -ex[i]

Ke, fe = quad.quad4_Kmatrix(ex,ey,D,th,eq)

print('Stiffness matrix:\n', Ke)
print('Consistent forces:\n', fe)

fx = Ke @ rigX
fy = Ke @ rigY
fr = Ke @ rigR

print('Force from rigX translation:\n',fx)
print('Force from rigY translation:\n',fy)
print('Force from rigR rotation:\n',fr)


constEx = np.zeros((8,1))
constEy = np.zeros((8,1))
constGamma1 = np.zeros((8,1))
constGamma2 = np.zeros((8,1))


for i in range(4):
    constEx[i*2  ,0] = ex[i]
    constEy[i*2+1,0] = ey[i]
    constGamma1[i*2  ,0] = ey[i]
    constGamma2[i*2+1,0] = ex[i]
    
zetaInt = np.array([[0.5,0.5,0.0],
                    [0.0,0.5,0.5],
                    [0.5,0.0,0.5]]) 
    
numGaussPoints = 2  # Number of integration points
gp, gw = quad.gauss_points(numGaussPoints)  # Get integration points and -weight

for i in range(numGaussPoints):
    for j in range(numGaussPoints):
        xsi = gp[i]
        eta = gp[j]

        print('xsi', xsi)
        print('eta', eta)

        Be  = np.zeros((3,8))

        #TODO: Implement the B-matrix for a 4-node quadrilateral element
        #TODO: See the quad4_Kmatrix function in quads_with_TODO.py for
        #TODO: reference on how to compute the B-matrix

        # Derivatives of the shape functions wrt. xsi and eta
        G = np.array([quad.quad4_shapefuncs_grad_xsi(xsi, eta),
                      quad.quad4_shapefuncs_grad_eta(xsi, eta)])   # 2 x 4
        H = np.transpose([ex, ey])                                  # 4 x 2, node coordinates
        J = G @ H                                                   # Jacobian, 2 x 2
        dN = np.linalg.inv(J) @ G                                   # row 0: dN/dx, row 1: dN/dy

        # Strain-displacement matrix, two columns per node (u_i, v_i)
        for k in range(4):
            Be[0, 2*k]   = dN[0][k]   # eps_x  = du/dx
            Be[1, 2*k+1] = dN[1][k]   # eps_y  = dv/dy
            Be[2, 2*k]   = dN[1][k]   # gamma  = du/dy + dv/dx
            Be[2, 2*k+1] = dN[0][k]

        # Alternative: the same B-matrix from a function in quads_with_TODO.py
        #Be = quad.quad4_Bmatrix(xsi, eta,ex,ey)

        # Rigid body motion must give zero strain
        print('B*rigX:', (Be @ rigX).ravel())
        print('B*rigY:', (Be @ rigY).ravel())
        print('B*rigR:', (Be @ rigR).ravel())
        
        print('Be\n', Be)
        
        Ex = Be @ constEx
        Ey = Be @ constEy
        G1  = Be @ constGamma1
        G2  = Be @ constGamma2
        print('Ex:\n',Ex)  # Should be [1.0, 0.0, 0.0]
        print('Ey:\n',Ey)  # Should be [0.0, 1.0, 0.0]
        print('G1:\n',G1)  # Should be [0.0, 0.0, 1.0]
        print('G2:\n',G2)  # Should be [0.0, 0.0, 1.0]

    


# ----- Extra checks -------------------------------------------------------
# 2a) Eigenvalues of Ke: exactly 3 should be (numerically) zero = the 3 rigid body modes
ev = np.linalg.eigvalsh(Ke)
print('Eigenvalues of Ke:\n', ev)
print('Number of zero eigenvalues (|ev|/max < 1e-10):', int(np.sum(np.abs(ev)/np.abs(ev).max() < 1e-10)), ' (should be 3)')
print('Ke symmetric:', np.allclose(Ke, Ke.T))
print('Sum of fe (x, y):', fe[0::2].sum(), fe[1::2].sum(), ' (should be eq * area * th)')

# 3) Corner stresses: constant strain eps_x = 1e-3 should give the same stress in all 4 corners
cs = quad.quad4_cornerstresses(ex, ey, D, th, 1.0e-3 * constEx)
print('Corner stresses for eps_x = 1e-3:\n', np.array(cs))
print('Expected in every corner:', D @ np.array([1.0e-3, 0.0, 0.0]))