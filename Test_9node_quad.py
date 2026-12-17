import numpy as np
import quads_with_TODO as quad

# ----- Topology -------------------------------------------------
# Distorted quadrilateral with straight edges. Corner nodes 1-4 (counter-clockwise from lower left),
# then mid-sides 5-8 (bottom, right, top, left) and centre node 9.
cx = np.array([0.05,1.0,1.2,0.1])
cy = np.array([0.05,0.2,1.0,0.1])

ex = np.zeros(9)
ey = np.zeros(9)
ex[0:4] = cx
ey[0:4] = cy
for k in range(4):                       # mid-side nodes: midpoint of the two neighbouring corners
    ex[4+k] = 0.5 * (cx[k] + cx[(k+1) % 4])
    ey[4+k] = 0.5 * (cy[k] + cy[(k+1) % 4])
ex[8] = cx.mean()                        # centre node
ey[8] = cy.mean()

th = 0.1

E  = 2.1e11
nu = 0.3

D = np.array([
        [ 1.0,  nu,  0.],
        [  nu, 1.0,  0.],
        [  0.,  0., (1.0-nu)/2.0]]) * E/(1.0-nu**2)

eq = [1.0, 3.0]

rigX = np.zeros((18,1))
rigY = np.zeros((18,1))
rigR = np.zeros((18,1))

for i in range(9):
    rigX[i*2  ,0] = 1.0
    rigY[i*2+1,0] = 1.0
    rigR[i*2  ,0] = ey[i]
    rigR[i*2+1,0] = -ex[i]

Ke, fe = quad.quad9_Kmatrix(ex,ey,D,th,eq)

print('Stiffness matrix:\n', Ke)
print('Consistent forces:\n', fe)

fx = Ke @ rigX
fy = Ke @ rigY
fr = Ke @ rigR

print('Max force from rigX translation:', np.abs(fx).max())
print('Max force from rigY translation:', np.abs(fy).max())
print('Max force from rigR rotation:   ', np.abs(fr).max())

constEx = np.zeros((18,1))
constEy = np.zeros((18,1))
constGamma1 = np.zeros((18,1))
constGamma2 = np.zeros((18,1))

for i in range(9):
    constEx[i*2  ,0] = ex[i]
    constEy[i*2+1,0] = ey[i]
    constGamma1[i*2  ,0] = ey[i]
    constGamma2[i*2+1,0] = ex[i]

# Test B in the 3x3 Gauss points
numGaussPoints = 3
gp, gw = quad.gauss_points(numGaussPoints)

for i in range(numGaussPoints):
    for j in range(numGaussPoints):
        xsi = gp[i]
        eta = gp[j]

        print('xsi', xsi, 'eta', eta)

        Be = quad.quad9_Bmatrix(xsi, eta, ex, ey)

        print('B*rigX:', (Be @ rigX).ravel())
        print('B*rigY:', (Be @ rigY).ravel())
        print('B*rigR:', (Be @ rigR).ravel())

        print('Ex:', (Be @ constEx).ravel())    # Should be [1.0, 0.0, 0.0]
        print('Ey:', (Be @ constEy).ravel())    # Should be [0.0, 1.0, 0.0]
        print('G1:', (Be @ constGamma1).ravel())  # Should be [0.0, 0.0, 1.0]
        print('G2:', (Be @ constGamma2).ravel())  # Should be [0.0, 0.0, 1.0]

# ----- Extra checks -------------------------------------------------------
# Shape functions: sum = 1 and each N_i = 1 in its own node
print('Sum of N at (0.3,-0.7):', quad.quad9_shapefuncs(0.3,-0.7).sum(), ' (should be 1)')
for k in range(9):
    N = quad.quad9_shapefuncs(quad.xi_nod9[k], quad.eta_nod9[k])
    assert np.allclose(N, np.eye(9)[k]), 'Shape function error in node %d' % (k+1)
print('N_i = 1 in node i and 0 in the others: OK')

# 2a) Eigenvalues of Ke: exactly 3 should be (numerically) zero = the 3 rigid body modes
ev = np.linalg.eigvalsh(Ke)
print('Eigenvalues of Ke:\n', ev)
print('Number of zero eigenvalues (|ev|/max < 1e-10):', int(np.sum(np.abs(ev)/np.abs(ev).max() < 1e-10)), ' (should be 3)')
print('Ke symmetric:', np.allclose(Ke, Ke.T))
print('Sum of fe (x, y):', fe[0::2].sum(), fe[1::2].sum(), ' (should be eq * area * th)')

# 3) Corner stresses: constant strain eps_x = 1e-3 should give the same stress in all 4 corners
cs = quad.quad9_cornerstresses(ex, ey, D, th, 1.0e-3 * constEx)
print('Corner stresses for eps_x = 1e-3:\n', np.array(cs))
print('Expected in every corner:', D @ np.array([1.0e-3, 0.0, 0.0]))