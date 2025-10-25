import numpy as np
from Formulations.Greens2D.greens_function import GNN
import sys
np.set_printoptions(threshold=sys.maxsize)
from QuadratureRules.QuadratureRules import QuadratureRules
import os

RESULTS_PATH = 'GreenFunc_UnitSquare_H2'
if not os.path.exists(RESULTS_PATH):
    os.makedirs(RESULTS_PATH)

"""
This script solves the Poisson equation in 2D for a smooth sinusoidal solution.
To run, execute

        python -m Examples/poisson2D_UnitSquare_lsq 

from the top-level directory, i.e. galerkinNNs.
"""
def source(x, s):
    f1 = np.zeros_like(x)
    f1[x == s] = 1
    return f1

def exact(x, s):
    u1e = (s<=x).astype(int)
    return u1e

def exact_grad(x, s):
    return source(x,s), -source(x,s)

def main():
    MAX_EPOCH = 200             # max epochs per basis function
    MAX_REFS = 7               # number of basis functions
    INIT_NEURONS = 40           # width of first network
    INIT_SCALE = 1.0            # scaling for first activation function (no longer used)
    SCALE_INCREMENT = 0.35      # growth rate for scaling; INIT_SCALE + k * SCALE_INCREMENT (no longer used)
    BASE_LEARNING_RATE = 1.e-3  # learning rate for first basis
    ITER_DECAY_RATE = 1.1       # decay rate for ith basis; BASE_LEARNING_RATE / ITER_DECAY_RATE^k
    EXP_DECAY_RATE = 0.9        # exponential decay rate for learning rate
    IS_EXTENDED = False         # toggles extended NN architecture
    beta = 0.3                # weight for Sobolev norms; r^beta

    ng = 95               # number of quadrature nodes in 1D (ng x ng total)
    tol = 1.e-9           # stop generating basis functions when estimate is < tol (currently unused)
    gradTol = 0.00000001  # stop training when relative change in loss is < gradTol
    boundarPen1 = 1.e2    # penalty parameter for L^2 norm on boundary
    boundarPen2 = 1.e1    # penalty parameter for H^1 seminorm on boundary

    # domain
    QuadTrain = QuadratureRules()
    QuadTrain.GaussLegendreRectangle(ng, -1, 1, -1, 1)
    QuadVal = QuadratureRules()
    QuadVal.GaussLegendreRectangle(150, -1, 1, -1, 1)

    nstream = 151
    x = np.linspace(-1.0, 1.0, nstream)
    s = np.linspace(-1.0, 1.0, nstream)
    S, X = np.meshgrid(x, s)
    xStream = np.zeros([nstream**2, 2])
    xStream[:,0] = np.reshape(X, [nstream**2, ])
    xStream[:,1] = np.reshape(S, [nstream**2, ])

    # length of bounding rectangle of domain (for initializing wave numbers 
    # for Fourier feature map)
    Lx = 2.0 
    Ls = 2.0

    model = GNN(INIT_NEURONS, INIT_SCALE, Lx, Ls, IS_EXTENDED, QuadTrain, QuadVal, xStream, lambda x, s: source(x, s), 
                lambda x, s: exact(x, s), lambda x, s: exact_grad(x, s), tol, gradTol, boundarPen1, boundarPen2, SCALE_INCREMENT, 
                BASE_LEARNING_RATE, ITER_DECAY_RATE, EXP_DECAY_RATE, MAX_EPOCH, MAX_REFS, RESULTS_PATH, beta)
    model.generateBasis()

if __name__ == '__main__':
    main()