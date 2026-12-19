"""Explicit, build-local changes supported by the archived quiet interval.

Use in a separate process around both network construction and integration.
A section-centred position preserves a contact's branch, multiplicity and
independent history. It does not turn on section-level synapse aggregation.
"""
from contextlib import contextmanager
import numpy as np
import network
from network import layer
import junction
from dbbs_candidate import variant,reference_nav_reset


@contextmanager
def locations(*,chem_center=True,gap_center=True):
    old=layer._locations
    original=junction.mapped_contacts
    def chemical(mapping,ids):
        branches,x=old(mapping,ids)
        return branches,np.full_like(x,.5)
    def electrical(*args,**kwargs):
        endpoints,members,branches,x=original(*args,**kwargs)
        return endpoints,members,branches,np.full_like(x,.5)
    try:
        if chem_center:layer._locations=chemical
        if gap_center:junction.mapped_contacts=electrical
        yield
    finally:
        layer._locations=old
        junction.mapped_contacts=original


@contextmanager
def goc_profile(*,chem_center=True,gap_center=True,goc_gaba='mod_default',
                tonic=False,mf_grc=False,nmda=False):
    """Use the two intrinsic corrections and a specified GABA.0 variant.

    GrC and excitatory changes remain independent switches. Only putative
    locations and binding values are being tested. Avoid changing a process
    that has compiled the same cell class under a different profile.
    """
    with reference_nav_reset(),variant(tonic=tonic,mf_grc=mf_grc,nmda=nmda,
                                    goc_gaba=goc_gaba,ais_kv3=True),locations(
                                    chem_center=chem_center,gap_center=gap_center):
        yield
