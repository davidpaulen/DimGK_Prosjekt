# -*- coding: utf-8 -*-
"""
Created on Sun Oct 21 08:15:51 2018

@author: bjohau
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import numpy.typing as npt
import sys

Array2D = npt.NDArray[np.float64]
Array1D = npt.NDArray[np.float64]

def gauss_points(iRule: int) -> tuple[list[float], list[float]]:
    """
    Returns gauss coordinates and weight given integration number

    Parameters:

        iRule = number of integration points

    Returns:

        gp : row-vector containing gauss coordinates
        gw : row-vector containing gauss weight for integration point

    """
    gauss_position = [[ 0.000000000],
                      [-0.577350269,  0.577350269],
                      [-0.774596669,  0.000000000,  0.774596669],
                      [-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116],
                      [-0.9061798459, -0.5384693101, 0.0000000000, 0.5384693101, 0.9061798459]]
    gauss_weight   = [[2.000000000],
                      [1.000000000,   1.000000000],
                      [0.555555556,   0.888888889,  0.555555556],
                      [0.3478548451,  0.6521451549, 0.6521451549, 0.3478548451],
                      [0.2369268850,  0.4786286705, 0.5688888889, 0.4786286705, 0.2369268850]]


    if iRule < 1 or iRule > 5:   # was "and", which is never true
        sys.exit("Invalid number of integration points.")

    idx = iRule - 1
    return gauss_position[idx], gauss_weight[idx]

####################################################################################################################
def quad4_shapefuncs(xsi: float, eta: float) -> Array1D:
    """
    Calculates shape functions evaluated at xi, eta
    """
    # ----- Shape functions -----
    # TODO: fill inn values of the  shape functions
    N = np.zeros(4)
    N[0] = 0.25 * (1 - xsi) * (1 - eta)
    N[1] = 0.25 * (1 + xsi) * (1 - eta)
    N[2] = 0.25 * (1 + xsi) * (1 + eta)
    N[3] = 0.25 * (1 - xsi) * (1 + eta)
    return N

def quad4_shapefuncs_grad_xsi(xsi: float, eta: float) -> Array1D:
    """
    Calculates derivatives of shape functions wrt. xsi
    """
    # ----- Derivatives of shape functions with respect to xsi -----
    # TODO: fill inn values of the  shape functions gradients with respect to xsi

    Ndxi = np.zeros(4)
    Ndxi[0] = -0.25 * (1 - eta)
    Ndxi[1] =  0.25 * (1 - eta)
    Ndxi[2] =  0.25 * (1 + eta)
    Ndxi[3] = -0.25 * (1 + eta)
    return Ndxi


def quad4_shapefuncs_grad_eta(xsi: float, eta: float) -> Array1D:
    """
    Calculates derivatives of shape functions wrt. eta
    """
    # ----- Derivatives of shape functions with respect to eta -----
    # TODO: fill inn values of the  shape functions gradients with respect to xsi
    Ndeta = np.zeros(4)
    Ndeta[0] = -0.25 * (1 - xsi)
    Ndeta[1] = -0.25 * (1 + xsi)
    Ndeta[2] =  0.25 * (1 + xsi)
    Ndeta[3] =  0.25 * (1 - xsi)
    return Ndeta

################################################################################################################## 1a)
def quad4_Bmatrix(xsi, eta, ex, ey):
    Ndxsi = quad4_shapefuncs_grad_xsi(xsi, eta)
    Ndeta = quad4_shapefuncs_grad_eta(xsi, eta)
    H = np.transpose([ex, ey])
    G = np.array([Ndxsi, Ndeta])
    J = G @ H
    dN = np.linalg.inv(J) @ G
    B = np.zeros((3, 8))
    for i in range(4):
        B[0, 2*i]   = dN[0][i]
        B[1, 2*i+1] = dN[1][i]
        B[2, 2*i]   = dN[1][i]
        B[2, 2*i+1] = dN[0][i]
    return B

def quad4_Kmatrix(
        ex: list[float],
        ey: list[float], 
        D: Array2D, 
        thickness: float,
       eq: Optional[Sequence[float]] = None,
) -> tuple[Array2D, Array2D]:
    """
    Compute the stiffness matrix for a four node membrane element.

    Parameters:

        ex  = [x1 ... x4]           Element coordinates. Row matrix
        ey  = [y1 ... y4]
        D   =           Constitutive matrix
        thickness:      Element thickness
        eq = [bx; by]       bx:     body force in x direction
                            by:     body force in y direction

    Returns:

        Ke : element stiffness matrix (8 x 8)
        fe : equivalent nodal forces (4 x 1)

    """
    t = thickness

    if eq is None:
        f = np.zeros((2,1))  # Create zero matrix for load if load is zero
    else:
        f = np.array([eq]).T  # Convert load to 2x1 matrix

    Ke = np.zeros((8,8))        # Create zero matrix for stiffness matrix
    fe = np.zeros((8,1))        # Create zero matrix for distributed load

    numGaussPoints = 2  # Number of integration points
    gp, gw = gauss_points(numGaussPoints)  # Get integration points and -weight

    for iGauss in range(numGaussPoints):  # Solves for K and fe at all integration points
        for jGauss in range(numGaussPoints):

            xsi = gp[iGauss]
            eta = gp[jGauss]

            Ndxsi = quad4_shapefuncs_grad_xsi(xsi, eta)
            Ndeta = quad4_shapefuncs_grad_eta(xsi, eta)
            N1    = quad4_shapefuncs(xsi, eta)  # Collect shape functions evaluated at xi and eta

            # Matrix H and G defined according to page 52 of WalÃ¸ens notes
            H = np.transpose([ex, ey])    # Collect global x- and y coordinates in one matrix
            G = np.array([Ndxsi, Ndeta])  # Collect gradients of shape function evaluated at xi and eta

            #TODO: Calculate Jacobian, inverse Jacobian and determinant of the Jacobian
            J = G @ H
            invJ = np.linalg.inv(J)  # Inverse of Jacobian
            detJ = np.linalg.det(J)  # Determinant of Jacobian

            dN = invJ @ G  # Derivatives of shape functions with respect to x and y
            dNdx = dN[0]
            dNdy = dN[1]

            # Strain displacement matrix calculated at position xsi, eta

            #TODO: Fill out correct values for strain displacement matrix at current xsi and eta
            B  = np.zeros((3,8))
            for i in range(4):
                B[0, 2*i]   = dNdx[i]
                B[1, 2*i+1] = dNdy[i]
                B[2, 2*i]   = dNdy[i]
                B[2, 2*i+1] = dNdx[i]

            #TODO: Fill out correct values for displacement interpolation xsi and eta
            N2 = np.zeros((2,8))
            for i in range(4):
                N2[0, 2*i]   = N1[i]
                N2[1, 2*i+1] = N1[i]

            # Evaluates integrand at current integration points and adds to final solution
            Ke += (B.T) @ D @ B * detJ * t * gw[iGauss] * gw[jGauss]
            fe += (N2.T) @ f    * detJ * t * gw[iGauss] * gw[jGauss]

    # TODO: remove this
    #Ke = np.eye(8) * 1.0e6#

    return Ke, fe  # Returns stiffness matrix and nodal force vector


def quad4_cornerstresses( 
    ex: list[float],
    ey: list[float],
    D: Array2D,
    th: float,
    elDispVec: Array2D,
) -> list[list[float]]:
    """
    Compute the corner stresses for all 4 corner nodes

    :param list ex: element x coordinates [x1, x2, x3, x4]
    :param list ey: element y coordinates [y1, y2, y3, y4]
    :param list D : 2D constitutive matrix
    :param list th: element thickness
    :return list of list of corner stresses
    """

    # Corner natural coordinates, in the SAME order as the element nodes 1-4
    # (counter-clockwise from the lower left corner)
    xi_eta_corner = np.array([[-1.0, -1.0],
                              [ 1.0, -1.0],
                              [ 1.0,  1.0],
                              [-1.0,  1.0]])

    cornerStresses = []
    d = np.asarray(elDispVec, dtype=float).reshape(-1)   # flat vector [u1, v1, ..., u4, v4]

    for i in range(4):
        # TODO: Compute the corerect corner stresses here
        xsi, eta = xi_eta_corner[i]
        B = quad4_Bmatrix(xsi, eta, ex, ey)
        sigma = D @ B @ d                                 # [sigma_x, sigma_y, tau_xy]
        cornerStresses.append([sigma[0], sigma[1], sigma[2]])

    return cornerStresses


####################################################################################################################
# 9 node element
# Node numbering (same as the mesh in fem_models.py): corners 1-4 counter-clockwise from lower left,
# then mid-sides 5-8 (bottom, right, top, left), and the centre node 9.
####################################################################################################################
xi_nod9  = [-1.0,  1.0, 1.0, -1.0,  0.0, 1.0, 0.0, -1.0, 0.0]
eta_nod9 = [-1.0, -1.0, 1.0,  1.0, -1.0, 0.0, 1.0,  0.0, 0.0]

def lagrange_1d(t: float, ti: float) -> float:
    """1D quadratic Lagrange polynomial through the points -1, 0, 1. Equal to 1 at t = ti, 0 at the others."""
    if ti == -1.0:
        return 0.5 * t * (t - 1.0)
    elif ti == 0.0:
        return 1.0 - t**2
    else:
        return 0.5 * t * (t + 1.0)

def lagrange_1d_deriv(t: float, ti: float) -> float:
    """Derivative of lagrange_1d wrt. t"""
    if ti == -1.0:
        return t - 0.5
    elif ti == 0.0:
        return -2.0 * t
    else:
        return t + 0.5

def quad9_shapefuncs(xsi: float, eta: float) -> Array1D:
    """Shape functions N1..N9 evaluated at xsi, eta"""
    N = np.zeros(9)
    for i in range(9):
        N[i] = lagrange_1d(xsi, xi_nod9[i]) * lagrange_1d(eta, eta_nod9[i])
    return N

def quad9_shapefuncs_grad_xsi(xsi: float, eta: float) -> Array1D:
    """Derivatives of the shape functions wrt. xsi"""
    Ndxi = np.zeros(9)
    for i in range(9):
        Ndxi[i] = lagrange_1d_deriv(xsi, xi_nod9[i]) * lagrange_1d(eta, eta_nod9[i])
    return Ndxi

def quad9_shapefuncs_grad_eta(xsi: float, eta: float) -> Array1D:
    """Derivatives of the shape functions wrt. eta"""
    Ndeta = np.zeros(9)
    for i in range(9):
        Ndeta[i] = lagrange_1d(xsi, xi_nod9[i]) * lagrange_1d_deriv(eta, eta_nod9[i])
    return Ndeta

def quad9_Bmatrix(xsi, eta, ex, ey):
    """Strain-displacement matrix (3 x 18) of the 9 node element at xsi, eta"""
    Ndxsi = quad9_shapefuncs_grad_xsi(xsi, eta)
    Ndeta = quad9_shapefuncs_grad_eta(xsi, eta)
    H = np.transpose([ex, ey])
    G = np.array([Ndxsi, Ndeta])
    J = G @ H
    dN = np.linalg.inv(J) @ G
    B = np.zeros((3, 18))
    for i in range(9):
        B[0, 2*i]   = dN[0][i]
        B[1, 2*i+1] = dN[1][i]
        B[2, 2*i]   = dN[1][i]
        B[2, 2*i+1] = dN[0][i]
    return B


def quad9_Kmatrix(
        ex: list[float],
        ey: list[float], 
        D: Array2D, 
        thickness: float,
       eq: Optional[Sequence[float]] = None,
) -> tuple[Array2D, Array2D]:
    """
    Calculates the stiffness matrix for a 9 node isoparametric element in plane stress

    :param list ex: element x coordinates [x1, ..., x9]
    :param list ey: element y coordinates [y1, ..., y9]
    :param list D : 2D constitutive matrix
    :param list th: element thickness
    :param list eq: distributed loads, local directions [bx, by]
    :return mat Ke: element stiffness matrix [18 x 18]
    :return mat fe: consistent load vector [18 x 1] (if eq!=None)
    """
    t = thickness

    if eq is None:
        f = np.zeros((2,1))
    else:
        f = np.array([eq]).T

    Ke = np.zeros((18,18))
    fe = np.zeros((18,1))

    # TODO: fill out missing parts (or reformulate completely)
    numGaussPoints = 3  # 3x3 Gauss points for the 9 node element
    gp, gw = gauss_points(numGaussPoints)

    H = np.transpose([ex, ey])    # 9 x 2, global node coordinates

    for iGauss in range(numGaussPoints):
        for jGauss in range(numGaussPoints):

            xsi = gp[iGauss]
            eta = gp[jGauss]

            N1    = quad9_shapefuncs(xsi, eta)
            Ndxsi = quad9_shapefuncs_grad_xsi(xsi, eta)
            Ndeta = quad9_shapefuncs_grad_eta(xsi, eta)
            G = np.array([Ndxsi, Ndeta])   # 2 x 9

            J = G @ H
            invJ = np.linalg.inv(J)
            detJ = np.linalg.det(J)

            dN = invJ @ G
            dNdx = dN[0]
            dNdy = dN[1]

            B  = np.zeros((3,18))
            N2 = np.zeros((2,18))
            for i in range(9):
                B[0, 2*i]   = dNdx[i]
                B[1, 2*i+1] = dNdy[i]
                B[2, 2*i]   = dNdy[i]
                B[2, 2*i+1] = dNdx[i]
                N2[0, 2*i]   = N1[i]
                N2[1, 2*i+1] = N1[i]

            Ke += (B.T) @ D @ B * detJ * t * gw[iGauss] * gw[jGauss]
            fe += (N2.T) @ f    * detJ * t * gw[iGauss] * gw[jGauss]

    return Ke, fe



def quad9_cornerstresses(   
    ex: list[float],
    ey: list[float],
    D: Array2D,
    th: float,
    elDispVec: Array2D,
) -> list[list[float]]:
    """
    Compute the corner stresses for the 4 corner nodes (nodes 1-4)

    :param list ex: element x coordinates [x1, x2, x3, x4, x5, x6, x7, x8, x9]
    :param list ey: element y coordinates [y1, y2, y3, y4, y5, y6, y7, y8, y9]
    :param list D : 2D constitutive matrix
    :param list th: element thickness
    :return list of list of corner stresses
    """

    # Corner natural coordinates, in the same order as the element nodes 1-4
    xi_eta_corner = np.array([[-1.0, -1.0],
                              [ 1.0, -1.0],
                              [ 1.0,  1.0],
                              [-1.0,  1.0]])

    cornerStresses = []
    d = np.asarray(elDispVec, dtype=float).reshape(-1)   # flat vector, 18 values

    for i in range(4):
        # TODO: Compute the correct corner stresses here
        xsi, eta = xi_eta_corner[i]
        B = quad9_Bmatrix(xsi, eta, ex, ey)
        sigma = D @ B @ d
        cornerStresses.append([sigma[0], sigma[1], sigma[2]])

    return cornerStresses