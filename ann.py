from typing import Dict, List, Tuple

import numpy as np
from collections import defaultdict
from numpy import sqrt, log, exp, dot
from itertools import product, chain, combinations
from selection import *
from scipy import optimize
from scipy.stats import norm

def m_from_n(n, tau, factor=0.8):
    return int(np.ceil(n**(factor/tau)))

def compute_innerproducts(domain, data):
    return (domain @ data.T).transpose(2, 0, 1)

class QueryResult:
    def __init__(self):
        self.contents = []
    def add(self, points):
        self.contents.append(points)
    def __iter__(self):
        return chain.from_iterable(self.contents)
    def __len__(self):
        return sum(len(x) for x in self.contents)

class ANNDataStructure:
    data : np.ndarray
    search_domain : np.ndarray
    h : dict[tuple[int], list[int]]
    selection_mechanism : SelectionMechanism

    @property
    def tau(self):
        return len(self.search_domain)

    @property
    def m(self):
        return len(self.search_domain[0])
    
    def update(self, data, innerproducts=None):
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if innerproducts is not None:
            if innerproducts.shape != (len(data), self.tau, self.m):
                raise ValueError(
                    f"Expected innerproducts shape {(len(data), self.tau, self.m)}, "
                    f"got {innerproducts.shape}"
                )
            all_inners = np.asarray(innerproducts)
        else:
            all_inners = compute_innerproducts(self.search_domain, data)
        
        addresses = self.selection_mechanism.select(all_inners)
        for i, addr in enumerate(addresses):
            self.H[tuple(addr.tolist())].append(i)
    
    def query(self, q, threshold):
        result = QueryResult()

        for adr in self.H:
            if all(dot(layer[idx], q) >= threshold for idx,layer in zip(adr, self.search_domain)):
                result.add(self.H[adr])
        return result

class ArgMaxTop1(ANNDataStructure):
    """Non-private version of LocalTop-1."""
    def __init__(self, data, search_domain):
        self.H = defaultdict(list)
        self.data = data
        self.search_domain = search_domain
        self.selection_mechanism = Argmax
        self.update(data)

class ExpMechTop1(ANNDataStructure):
    """Base class for LocalTop-1 using the exponential mechanism."""
    def __init__(
            self, data, search_domain, eps,
            utility_function=None, sensitivity=2, precomputed_innerproducts=None
        ):
        self.H = defaultdict(list)
        self.data = data
        self.search_domain = search_domain
        if utility_function is None:
            utility_function = lambda x: x
        self.selection_mechanism = ExpMech(eps, utility_function, sensitivity)
        self.update(data, precomputed_innerproducts)

class M_IP(ExpMechTop1):
    def __init__(
            self,
            data,
            search_domain,
            total_eps,
            total_delta,
            precomputed_innerproducts=None
        ):
        self.search_domain = search_domain
        self.delta = total_delta / self.tau
        local_eps = total_eps / self.tau
        self.eps = local_eps
        self.max_ip = sqrt(2 * log(self.m / self.delta))

        super().__init__(
            data, search_domain, self.eps, self.utility, 2, precomputed_innerproducts
        )

    def utility(self, x):
        return x / self.max_ip

    def compute_eta(self, alpha, target_P):
        P = target_P ** (1 / self.tau)
        mu = self.utility(self.eps / 2)
        # mu = self.eps / (2 * sqrt(2 * log(self.m / self.delta)))
        eta = norm.isf(P, loc=mu * alpha, scale=1) - 1/sqrt(self.m)
        return eta

class Gaussian(ANNDataStructure):
    def __init__(self, data, total_eps, total_delta):
        self.data = data
        self.delta = total_delta
        local_eps = total_eps
        self.eps = local_eps
        self.sigma = self.get_sigma(self.eps, self.delta)
        self.H = defaultdict(list)
        self.search_domain = [[]]
        self.update(data)
    
    def compute_local_eps(self, total_eps, ref_dist, delta):
        def f(eps):
            sigma = self.get_sigma(eps, delta)
            eta = (ref_dist**2) / (2*sigma**2)
            x = eta + 2*sqrt(eta * log(1/delta))
            return (total_eps - x) ** 2
        result = optimize.minimize_scalar(f, bounds=[0, total_eps])
        return result.x

    def get_sigma(self, eps, delta):
        sensitivity = 2
        eps = 2 * eps

        def f(sigma):
            term1 = norm.cdf(sensitivity / (2 * sigma) - eps * sigma / sensitivity)
            term2 = exp(eps) * norm.cdf(
                -sensitivity / (2 * sigma) - eps * sigma / sensitivity
            )
            return term1 - term2 - delta

        # Bracket the root
        lo = 1e-12
        hi = 1.0
        
        while f(hi) > 0:
            hi *= 2

        sigma = optimize.brentq(f, lo, hi)
        return sigma    

    def update(self, data):
        H = self.H
        S = self.search_domain[0]
        n,d = data.shape
        noise = np.random.normal(0, self.sigma, size=data.shape)
        x = data + noise
        for i,v in enumerate(x):
            H[(i,)].append(i)
            S.append(v)