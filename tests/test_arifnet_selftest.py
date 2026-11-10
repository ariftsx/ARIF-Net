from importlib import import_module

st = import_module("04_arif_net.selftest")


def test_mixture_median():
    st.test_mixture_median()


def test_monotone_quantiles():
    st.test_monotone()


def test_drift_features_do_not_leak():
    st.test_drift_no_leak()
