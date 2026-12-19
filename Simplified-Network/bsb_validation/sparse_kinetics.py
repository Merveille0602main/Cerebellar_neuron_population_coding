"""Optional algebraic acceleration of the pinned BrainCell backward Euler steps.

A column-source kinetic generator has non-negative off-diagonals and zero
column sums. I - dt*Q*D (D is the diagonal derivative of clipping) is strictly
column diagonally dominant. Work directly with the sparsity pattern, without
approximating exponentials, changing dt or renormalizing release variables.
Only for the explicitly listed GrC channel classes and paper_synapses.py.
"""
from __future__ import annotations
import brainstate
import brainunit as u
import jax
import jax.numpy as jnp


def eliminate(rows, rhs):
    """Minimum-degree unpivoted elimination on the small, fixed static graph."""
    remaining = set(rows)
    history = []
    while remaining:
        k = min(remaining, key=lambda k: (len(rows[k]), k))
        remaining.remove(k)
        piv = rows[k].pop(k)
        history.append((k, piv))
        for i in sorted(remaining):
            if k not in rows[i]:
                continue
            a = rows[i].pop(k) / piv
            rhs[i] = rhs[i] - a * rhs[k]
            for j, b in rows[k].items():
                rows[i][j] = rows[i].get(j, 0.) - a * b
    for k, piv in reversed(history):
        x = rhs[k]
        for j, b in rows[k].items():
            x = x - b * rhs[j]
        rhs[k] = x / piv
    return rhs


def solve_channel(ch, V, *ions):
    """Solve for increments, keeping the algebraically dependent row.

    Sum(delta)=0 follows by summing rows. Eliminating the extra row gives
    exactly the reduced Jacobian used in BrainCell's native backward Euler,
    including the derivative of reconstructed state with respect to raw values.
    """
    dt = brainstate.environ.get_dt().to_decimal(u.ms)
    z = ch._kinetic_state_values()
    dep = ch._dependent_state_name()
    mult = {k: 1. for k in z}
    if type(ch).clip_states:
        for name, raw in ch._independent_state_values().items():
            mult[name] = jax.jvp(lambda x: u.math.clip(x, 0., 1.), (raw,), (jnp.ones_like(raw),))[1]
    rows = {k: {k: 1.} for k in z}
    rhs = dict.fromkeys(z, 0.)

    def transfer(i, j, rate):
        k = ch._transition_rate(rate, V, *ions)
        f = k * z[i]
        rhs[i] = rhs[i] - f
        rhs[j] = rhs[j] + f
        a = dt * k * mult[i]
        rows[i][i] = rows[i][i] + a
        rows[j][i] = rows[j].get(i, 0.) - a

    for pair in ch._iter_pairs():
        transfer(pair.src, pair.dst, pair.forward)
        if pair.backward is not None:
            transfer(pair.dst, pair.src, pair.backward)
    delta = eliminate(rows, {k: dt * x for k,x in rhs.items()})
    return {k: getattr(ch,k).value + x for k,x in delta.items() if k != dep}


def integrate_channel(self, V, *ions):
    if self.substeps != 1 or self.solver.__name__ != "backward_euler_step":
        raise RuntimeError("Incompatible BrainCell integration scheme")
    for k, val in solve_channel(self, V, *ions).items():
        getattr(self, k).value = val


EDGES = {
    3: [(0, 1), (0, 2)],
    5: [(0, 1), (1, 2), (2, 3), (2, 4)],
    8: [(0, 1), (1, 2), (2, 5), (3, 4), (6, 1), (7, 2), (3, 1), (4, 2)],
}


def solve_receptor(values, matrix, dt):
    """Same coupled backward Euler solve, with the receptor's fixed graph."""
    n = len(values)
    rows = {i: {i: 1. - dt * matrix[..., i, i]} for i in range(n)}
    for i, j in EDGES[n]:
        rows[i][j] = -dt * matrix[..., i, j]
        rows[j][i] = -dt * matrix[..., j, i]
    return eliminate(rows, dict(enumerate(values)))


def integrate_receptor(states, matrix_per_ms):
    dt = brainstate.environ.get_dt().to_decimal(u.ms)
    solution = solve_receptor([s.value for s in states], matrix_per_ms, dt)
    for i, state in enumerate(states):
        state.value = solution[i]


def calcium_update(ion, V):
    """Linearized backward Euler with the same reaction graph as CdpCR.

    Only the pump is constrained (pumpca = TotalPump - pump), current
    is frozen during the solve, and each mass-action factor has exponent
    one. The Jacobian below is in the native units of each species.
    """
    from braincell.ion._base import _Species, _Specs
    if not hasattr(ion, '_cached_total_current'):
        raise RuntimeError("Calcium Jacobian requires the cached membrane current")
    dt = brainstate.environ.get_dt()
    spec = _Specs.for_type(type(ion))
    species = _Species(ion, spec)
    if tuple(spec.algebraic_names) != ('pumpca',):
        raise ValueError("Expected just one conserved pump")
    vals = ion.species_values()
    ion._ion_compute_derivative_hook(V)
    rows = {i: {i: 1.} for i in spec.diffeq_names}
    rhs = {i: (getattr(ion,i).derivative * dt).to_decimal(vals[i].unit) for i in rows}
    for rx in spec.reactions:
        for sign, side, rate in ((1, rx.lhs, rx.forward), (-1, rx.rhs, rx.backward)):
            if rate is None:
                continue
            if not all(v == 1 for v in side.values()):
                raise ValueError("Non-unit stoichiometry")
            k = rate(ion, V, vals)
            for reactant in side:
                dflux = sign * k
                for other in side:
                    if reactant != other:
                        dflux = dflux * vals[other]
                j = reactant
                if j == 'pumpca':
                    j = 'pump'
                    dflux = -dflux
                for sg, side2 in ((-1, rx.lhs), (1, rx.rhs)):
                    for i in side2:
                        if i in rows:
                            # Express perturbation of 1 native unit of j in
                            # native units of i. Includes shell volume and area.
                            coef = (dt * dflux * vals[j].unit / species.factor_value(i)).to_decimal(vals[i].unit)
                            rows[i][j] = rows[i].get(j, 0.) - sg * coef
    delta = eliminate(rows, rhs)
    return {i: vals[i] + delta[i]*vals[i].unit for i in rows}


def integrate_calcium(self, V, recursive_child=True):
    if recursive_child or self.substeps != 1 or self.solver.__name__ != 'backward_euler_step':
        raise RuntimeError("Unexpected calcium integration")
    self.pre_integral(V, False)
    for i, val in calcium_update(self, V).items():
        getattr(self,i).value = val
    self.post_integral(V, False)


def install(extended=False):
    """Opt in for the life of one validation process. No vendor edits."""
    from braincell.channel import Nav_MA2020_GrC, NaFHF_MA2020_GrC
    from braincell.ion import CdpCR_MA2020_GrC
    from cerebellar_reproduction import paper_synapses
    for cls in (Nav_MA2020_GrC, NaFHF_MA2020_GrC):
        cls.make_integration = integrate_channel
    paper_synapses._backward_euler_markov = integrate_receptor
    CdpCR_MA2020_GrC.make_integration = integrate_calcium
    if extended:
        from braincell.channel import (Kca1p1_MA2020_GrC,Kca1p1_MA2020_GoC,
                                       Kca2p2_MA2020_GoC,Nav1p6_MA2020_GoC)
        for cls in (Kca1p1_MA2020_GrC,Kca1p1_MA2020_GoC,Kca2p2_MA2020_GoC,Nav1p6_MA2020_GoC):
            cls.make_integration=integrate_channel
