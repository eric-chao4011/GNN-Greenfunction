import numpy as np
from Formulations.Greens1D.greenfunction import GNN
import sys
np.set_printoptions(threshold=sys.maxsize)
sys.path.insert(0, '../QuadratureRules')
from QuadratureRules.QuadratureRules import QuadratureRules
import os, pickle
from scipy.special import erf


if not os.path.exists('Results'):
    os.makedirs('Results')

# N_folders = len([f for f in os.listdir('Results') if os.path.isdir(os.path.join('Results', f))])
# RESULTS_PATH = f'Results/GreenFunc1D_{N_folders}'

# if not os.path.exists(RESULTS_PATH):
#     os.makedirs(RESULTS_PATH)

    
myeps = 1.e-5
sigma = 1.e-3
def source(s):
    f1 = (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(-0.5 * (s / sigma)**2)
    # f1 = np.zeros_like(s)
    # f1[s == 0] = 1
    return f1

def exact(s):
    u1e = (s<=0).astype(int)
    return u1e

def exact_grad(s):
    return source(s), -source(s)

def save_settings(settings, path):
    with open(os.path.join(path, 'settings.txt'), 'w') as f:
        for k, v in settings.items():
            f.write(f"{k}: {v}\n")

def main(init_neurons=40, bdPen1=1.e8):

    MAX_EPOCH = 2000                # max epochs per basis function (reduce as needed!)
    MAX_REFS = 7                    # number of basis functions
    INIT_NEURONS = init_neurons               # width of hidden layers for first basis function
    INIT_SCALE = 1.0                # initial scaling parameter for activation (currently unused)
    SCALE_INCREMENT = 0.35          # linear incremenet for scaling, i.e. INIT_SCALE + SCALE_INCREMENT * k (currently unused)
    BASE_LEARNING_RATE = 1.e-2      # learning rate for first basis function
    ITER_DECAY_RATE = 1.1          # decay rate for lr, i.e. BASE_LEARNING_RATE / ITER_DECAY_RATE^k
    EXP_DECAY_RATE = 0.75           # decay rate for exponential decay rule
    IS_EXTENDED = False             # toggle extended NN architecture
    beta = 0.0                     # weight for Sobolev spaces, i.e. r^beta

    tol = 1.e-9             # tolerance for number of basis functions; when estimator < tol, stop (currently unused)
    gradTol = 1.e-10         # tolerance for training; when relative change in loss < tol, stop
    boundarPen1 = bdPen1      # penalization for L2 norm on boundary
    boundarPen2 = 1.e0      # penalization for H1 seminorm on boundary

    # quadrature rules
    ng = 1025
    QuadTrain = QuadratureRules()
    QuadTrain.GaussLegendreInterval(ng, -1, 1)
    QuadVal = QuadratureRules()
    QuadVal.GaussLegendreInterval(1001, -1, 1)

    # length of domain (for Fourier feature mapping)
    Ls = 2.0 

    # uniformly spaced points for plotting routines
    nstream = 251
    s = np.linspace(-1.0, 1.0, nstream)
    sStream = np.zeros([nstream, 2])
    sStream[:,0] = np.reshape(s, [nstream,])

    settings = {
        "MAX_EPOCH": MAX_EPOCH,
        "MAX_REFS": MAX_REFS,
        "INIT_NEURONS": INIT_NEURONS,
        "INIT_SCALE": INIT_SCALE,
        "SCALE_INCREMENT": SCALE_INCREMENT,
        "BASE_LEARNING_RATE": BASE_LEARNING_RATE,
        "ITER_DECAY_RATE": ITER_DECAY_RATE,
        "EXP_DECAY_RATE": EXP_DECAY_RATE,
        "IS_EXTENDED": IS_EXTENDED,
        "beta": beta,
        "tol": tol,
        "gradTol": gradTol,
        "boundarPen1": boundarPen1,
        "boundarPen2": boundarPen2,
        "ng": ng,
        "sigma": sigma
    }

    save_settings(settings, RESULTS_PATH)
    model = GNN(INIT_NEURONS, INIT_SCALE, Ls, IS_EXTENDED, QuadTrain, QuadVal, sStream, lambda x: source(x), 
                lambda x: exact(x), lambda x: exact_grad(x), tol, gradTol, boundarPen1, boundarPen2, SCALE_INCREMENT, 
                BASE_LEARNING_RATE, ITER_DECAY_RATE, EXP_DECAY_RATE, MAX_EPOCH, MAX_REFS, RESULTS_PATH, beta, myeps)
    model.generateBasis()

parameters = [(40, 1e12), (50, 1e12), (50, 1e16)]

if __name__ == '__main__':
    for i in range(len(parameters)):
      N_folders = len([f for f in os.listdir('Results') if os.path.isdir(os.path.join('Results', f))])
      RESULTS_PATH = f'Results/GreenFunc1D_{N_folders}'

      if not os.path.exists(RESULTS_PATH):
          os.makedirs(RESULTS_PATH)
      main(parameters[i][0], parameters[i][1])