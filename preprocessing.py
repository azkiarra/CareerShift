import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class IQRCapper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        Q1 = np.quantile(X, 0.25, axis=0)
        Q3 = np.quantile(X, 0.75, axis=0)

        IQR = Q3 - Q1

        self.lower_ = np.where(
            IQR > 0, Q1 - 1.5 * IQR, -np.inf
        )

        self.upper_ = np.where(
            IQR > 0, Q3 + 1.5 * IQR, np.inf
        )

        return self

    def transform(self, X):
        return np.clip(X, self.lower_, self.upper_)


# Menyamakan data input aplikasi dengan proses cleaning saat training
def clean_inputs(data, numeric_cols, categorical_cols):
    data = data.copy()

    for col in categorical_cols:
        values = data[col].astype('string').str.strip().str.lower()
        data[col] = values.astype(object).where(values.notna(), np.nan)

    data = data.replace(
        ['?', '-', 'tidak diisi', ''],
        np.nan
    )

    data['ukuran_perusahaan'] = (
        data['ukuran_perusahaan'].replace({'oct-49': '10-49'})
    )

    data['lama_pengalaman_thn'] = (
        data['lama_pengalaman_thn']
        .str.replace(r'\s*tahun$', '', regex=True)
    )

    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data.loc[
        ~data['indeks_pembangunan_kota'].between(0, 1),
        'indeks_pembangunan_kota'
    ] = np.nan

    data.loc[
        data['jam_pelatihan'] < 0,
        'jam_pelatihan'
    ] = np.nan

    data.loc[
        data['skor_tes_awal'] == 999,
        'skor_tes_awal'
    ] = np.nan

    return data
