import graph_ltpl.testing_tools.src.vdc_dummy
try:
    import graph_ltpl.testing_tools.src.objectlist_dummy
except ImportError:  # pyzmq not installed -> dummy object list unavailable
    pass
