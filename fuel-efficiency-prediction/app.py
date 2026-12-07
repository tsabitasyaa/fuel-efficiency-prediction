from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from inference import infer, FEATURES

st.set_page_config(page_title='Prediksi Efisiensi BBM', page_icon='🚗', layout='wide')
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'fuel_efficiency_results'
st.title('Prediksi Efisiensi Konsumsi Bahan Bakar Kendaraan')
st.caption('Fuzzy Sugeno orde satu • Fuzzy C-Means • Least Squares Estimation | Komputasi Lunak – Informatika UNDIP')
if not (DATA/'model.npz').exists():
    st.error('Model belum tersedia. Ekstrak fuel_efficiency_results.zip dari Kaggle ke folder fuel_efficiency_results di sebelah app.py.')
    st.stop()

@st.cache_data
def load_model(path, modified):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k] for k in saved.files}

p = DATA/'model.npz'
model = load_model(str(p), p.stat().st_mtime_ns)
meta = json.loads((DATA/'metadata.json').read_text(encoding='utf-8')) if (DATA/'metadata.json').exists() else {}
rules = list(model['rule_names'])
labels = ['Kapasitas mesin (in³)', 'Tenaga mesin (HP)', 'Berat kendaraan (lb)', 'Tahun model']
lo, hi = model['data_min'].copy(), model['data_max'].copy()
lo[3] += int(model['model_year_offset']); hi[3] += int(model['model_year_offset'])

def table(file, n=None):
    path = DATA/file
    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df if n is None else df.head(n), use_container_width=True, hide_index=True)
    else:
        st.info(f'File {file} belum tersedia.')

def picture(file):
    path=DATA/file
    if path.exists(): st.image(str(path), use_container_width=True)
    else: st.info(f'File {file} belum tersedia.')

page = st.sidebar.radio('Menu', ['Beranda','Prediksi','Clustering','Fungsi Keanggotaan','Evaluasi'])
if page == 'Beranda':
    st.write('Model dilatih pada dataset Auto MPG UCI. Aplikasi hanya menjalankan inferensi dari parameter ekspor Kaggle, tanpa pelatihan ulang.')
    st.metric('Jumlah aturan fuzzy terpilih', len(rules))
    st.json(meta)
    st.markdown('[Sumber dataset UCI](https://archive.ics.uci.edu/dataset/9/auto+mpg)')
    st.warning('Data historis 1970–1982. Model bukan estimasi konsumsi aktual kendaraan modern atau kondisi perjalanan tertentu.')
elif page == 'Prediksi':
    st.subheader('Masukkan karakteristik kendaraan')
    st.caption('Rentang pelatihan: '+ ' | '.join(f'{s}: {a:g}–{b:g}' for s,a,b in zip(labels,lo,hi)))
    with st.form('prediction'):
        cols = st.columns(2)
        raw=[]
        defaults=[150.,100.,2800.,1980.]
        for j,label in enumerate(labels):
            default=float(np.clip(defaults[j],lo[j],hi[j]))
            with cols[j%2]:
                if j==3:
                    raw.append(st.number_input(label,min_value=1970,max_value=1982,value=int(default),step=1))
                else:
                    raw.append(st.number_input(label,min_value=1.0,value=default,step=1.0))
        submitted=st.form_submit_button('Prediksi')
    if submitted:
        try: result=infer(model,raw)
        except ValueError as e: st.error(str(e)); st.stop()
        if result['outside']: st.warning('Input di luar rentang marginal data train; hasil adalah ekstrapolasi dan kurang andal.')
        mpg=result['mpg']
        a,b=st.columns(2)
        a.metric('Prediksi MPG',f'{mpg:.2f}'); b.metric('Prediksi km/L',f"{mpg*float(model['mpg_to_km_l']):.2f}")
        if mpg<=0: st.warning('Prediksi tidak fisik; jangan gunakan sebagai estimasi operasional.')
        st.subheader('Normalisasi input')
        st.dataframe(pd.DataFrame({'Fitur':labels,'Input':raw,'Normalisasi':result['z']}),hide_index=True)
        st.subheader('Inferensi tiap aturan')
        detail=pd.DataFrame(result['mu'],columns=['mu_'+f for f in FEATURES]); detail.insert(0,'rule',rules)
        for key in ['firing','weights','outputs','contributions']: detail[key]=result[key]
        st.dataframe(detail,hide_index=True,use_container_width=True)
        st.bar_chart(pd.DataFrame({'rule':rules,'Bobot normalisasi':result['weights']}).set_index('rule'))
        st.write('Jumlah kontribusi aturan = prediksi akhir dalam MPG.')
elif page == 'Clustering':
    st.subheader('Hasil Fuzzy C-Means (data train)')
    picture('clustering_fcm.png'); picture('fcm_convergence.png')
    st.write('Pusat cluster dalam satuan asli'); table('clustering.csv')
    st.write('Contoh matriks membership FCM'); table('membership.csv',10)
    st.write('Eksperimen kandidat'); table('validation_candidates.csv')
elif page == 'Fungsi Keanggotaan':
    st.subheader('Fungsi Gaussian hasil FCM')
    j=labels.index(st.selectbox('Variabel input',labels))
    x=np.linspace(lo[j],hi[j],300); raw=x-(int(model['model_year_offset']) if j==3 else 0)
    z=raw*model['scaler_scale'][j]+model['scaler_min'][j]
    fig,ax=plt.subplots(figsize=(8,4))
    for k,rule in enumerate(rules): ax.plot(x,np.exp(-0.5*((z-model['centers'][k,j])/model['sigmas'][k,j])**2),label=rule)
    ax.set(xlabel=labels[j],ylabel='Derajat keanggotaan',ylim=(0,1.05)); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.write('Lebar Gaussian (skala normalisasi)'); table('gaussian_widths.csv')
    st.write('Rule base'); table('rule_base.csv')
    st.write('Koefisien LSE'); table('coefficients.csv')
else:
    st.subheader('Evaluasi model pada data test')
    table('evaluation.csv'); picture('model_comparison.png'); picture('actual_vs_predicted.png'); picture('residuals.png')
    st.write('Contoh hasil pengujian'); table('test_predictions.csv',10)
    st.write('Diagnostik LSE'); table('lse_diagnostics.csv')
