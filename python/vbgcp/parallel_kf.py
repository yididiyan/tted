"""BayesNewton's parallel Kalman filter without inverting the filtering covariance C1 (singular when dt = 0, e.g. trials
sharing time points): (C1^-1 + J2)^-1 C1^-1 = (I + C1 J2)^-1, the form of Sarkka & Garcia-Fernandez (2021)."""
import jax.numpy as jnp
from jax import vmap
from jax.lax import associative_scan
from bayesnewton.ops import make_associative_filtering_elements, vmap_mvn_logpdf
from bayesnewton.utils import transpose


@vmap
def parallel_filtering_operator(elem1, elem2):
    A1, b1, C1, J1, eta1 = elem1
    A2, b2, C2, J2, eta2 = elem2
    temp = jnp.linalg.solve(jnp.eye(C1.shape[0]) + C1 @ J2, jnp.eye(C1.shape[0]))
    A2temp = A2 @ temp
    AA = A2temp @ A1
    b = A2temp @ (b1 + C1 @ eta2) + b2
    C = A2temp @ C1 @ A2.T + C2
    A1temp = A1.T @ temp.T
    eta = A1temp @ (eta2 - J2 @ b1) + eta1
    J = A1temp @ J2 @ A1 + J1
    return AA, b, C, J, eta


def parallel_kf(As, Qs, H, ys, noise_covs, m0, P0, masks, return_predict=False):
    elements = make_associative_filtering_elements(As, Qs, H, ys, noise_covs, m0, P0)
    _, fms, fPs, _, _ = associative_scan(parallel_filtering_operator, elements)
    mpredict = As @ jnp.concatenate([m0[None], fms[:-1]])
    Ppredict = As @ jnp.concatenate([P0[None], fPs[:-1]]) @ transpose(As) + Qs
    loglik = jnp.sum(vmap_mvn_logpdf(ys, H @ mpredict, H @ Ppredict @ H.T + noise_covs, masks))
    if return_predict:
        return loglik, mpredict, Ppredict
    return loglik, fms, fPs
