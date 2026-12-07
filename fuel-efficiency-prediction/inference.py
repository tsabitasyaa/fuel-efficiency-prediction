import numpy as np

FEATURES = ['displacement', 'horsepower', 'weight', 'model_year']

def infer(model, raw):
    if list(model['features']) != FEATURES:
        raise ValueError('Urutan fitur model tidak sesuai notebook.')
    x = np.asarray(raw, dtype=float).copy()
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError('Empat input numerik diperlukan.')
    x[3] -= float(model['model_year_offset'])
    z = x * model['scaler_scale'] + model['scaler_min']
    centers, sigmas = model['centers'], model['sigmas']
    if np.any(sigmas <= 0):
        raise ValueError('Lebar Gaussian tidak valid.')
    log_mu = -0.5 * ((z - centers) / sigmas)**2
    log_w = log_mu.sum(axis=1)
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    f = model['coefficients'] @ np.r_[1., z]
    return dict(z=z, mu=np.exp(log_mu), firing=np.exp(log_w), weights=w,
                outputs=f, contributions=w*f, mpg=float(w@f),
                outside=bool(np.any((z < -1e-10) | (z > 1+1e-10))))
