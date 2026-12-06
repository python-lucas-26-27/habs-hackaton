"""The only file you need to change.

This one is the notebook's example feature, run over many recordings instead
of one: load a resting-state recording with the dataset's own loader, take the
Welch power spectrum of every electrode, and integrate 8-12 Hz to get absolute
alpha power in uV^2. Explore in starting_notebooks/bdf_exploration.ipynb, then
change this file -- it is the same computation, so the numbers agree.

It is a starting point, not a suggestion about what to study.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk2
import matplotlib.pyplot as plt
import xarray as xr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

#: The loader that comes with the notebook travels with your job, because
#: `habs submit` uploads this repository. It reads the .record_map beside a
#: recording, so it knows which of the 84 channels are electrodes and which
#: are ECG, respiration, skin conductance or gaze -- and it puts the 166 Hz
#: gaze samples on the same timeline as the 1 kHz signals.
sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
from starting_notebooks.bdf_loader import load_bdf  # noqa: E402
from starting_notebooks.data_show import recursive_process
#: BDF headers do not agree on a unit. MNE wants volts.
TO_VOLTS = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "µV": 1e-6, "μV": 1e-6, "nV": 1e-9}

BAND = (8.0, 12.0)          # alpha
RECORDINGS = 3              # raise it once you know how long yours take


def alpha_power(bdf: Path) -> pd.DataFrame:
    """Absolute alpha power per electrode, in uV^2. Notebook section 6."""
    import mne
    from scipy.integrate import trapezoid

    raw, signals, channels = load_bdf(bdf)
    electrodes = channels.loc[channels.mne_type == "eeg", "bdf_label"].tolist()
    units = channels.set_index("bdf_label")["header_unit"].to_dict()
    rate = float(raw.info["sfreq"])

    volts = np.vstack([signals[ch].to_numpy() * TO_VOLTS[units[ch]] for ch in electrodes])
    eeg = mne.io.RawArray(volts, mne.create_info(electrodes, rate, "eeg"), verbose="ERROR")

    # A two-second window: long enough to resolve the alpha peak, short enough
    # that Welch averages over many of them.
    window = min(round(2 * rate), eeg.n_times)
    spectrum = eeg.compute_psd(method="welch", fmin=0.5, fmax=min(48.0, rate / 2),
                               n_fft=window, n_per_seg=window, n_overlap=window // 2,
                               verbose=False)
    psd, freqs = spectrum.get_data(return_freqs=True)
    psd = psd * 1e12                                   # V^2/Hz -> uV^2/Hz
    band = (freqs >= BAND[0]) & (freqs <= BAND[1])

    return pd.DataFrame({
        "channel": electrodes,
        "alpha_uV2": trapezoid(psd[:, band], x=freqs[band], axis=1),
        "seconds": eeg.n_times / rate,
    })

def process_ecg(ecg_signal):
    #ecg features extraction
    ecg_signal, was_inverted = nk2.ecg_invert(ecg_signal)
    clean = nk2.ecg_clean(ecg_signal)
    R_peaks,_ = nk2.ecg_peaks(clean)
    plt.plot(clean) if len(R_peaks[R_peaks["ECG_R_Peaks"]==1])==0 else None
    BPM = nk2.signal_rate(R_peaks)
    if len(R_peaks[R_peaks["ECG_R_Peaks"]==1]) > 2 :
        HRV = nk2.hrv_time(R_peaks)
        if "HRV_MeanNN" in HRV:
            res_hrv = HRV["HRV_MeanNN"][0] if len(HRV["HRV_MeanNN"])>0 else HRV["HRV_MeanNN"]
    else :
        HRV = None
        res_hrv = 1.
    return {"BPM":np.mean(BPM),"HRV":res_hrv}

def process_eda(eda_signal):
    #eda signal extraction
    sfreq_eda = 1000
    if np.max(eda_signal-np.mean(eda_signal)) > 0:
        eda_comp = nk2.eda_phasic(eda_signal)
        eda_phasic = eda_comp["EDA_Phasic"]
        scl = eda_comp["EDA_Tonic"].to_numpy()
        ampl_scl = np.max(scl) - np.min(scl)
        scr,info = nk2.eda_peaks(eda_phasic)
        n_peaks = scr["SCR_Peaks"].sum()
        duration_min = len(eda_phasic)/sfreq_eda/60
        peaks_per_min = n_peaks/duration_min
    else :
        ampl_scl = 1.
        peaks_per_min = 1.
    return {"SCL":ampl_scl,"SCR":peaks_per_min}

def process_eeg(eeg_signal):
    #eeg features extraction
    power = nk2.eeg_power(eeg_signal,1000,["Gamma","Beta","Alpha"])
    alpha_f3 = power.loc[power["Channel"] == "F3", "Alpha"].iloc[0]
    alpha_f4 = power.loc[power["Channel"] == "F4", "Alpha"].iloc[0]

    asym = np.abs(np.log(alpha_f3) - np.log(alpha_f4))
    return {"Power":power,"Asymetry":asym}

handlers = {process_ecg : ["ECG"], process_eda : ["GSR"], process_eeg : ["Fp1","Fp2","F3","F4","Fz","T7","T8","P3","P4"]}

def flatten_dict(d):
    flat = []
    for k, v in d.items():
        if isinstance(v, pd.DataFrame):
            v =v.select_dtypes("number")
            for r in v.index:
                for c in v.columns:
                    flat.append(float(v.loc[r, c]))
        else:
            flat.append(float(v))
    return flat

def process(data_dir: Path, out_dir: Path) -> None:
    """Read recordings from data_dir, write your results into out_dir.

    data_dir is the dataset root, read-only and identical for every team:
    data_dir/CURATED/P001/..., and on the platform also labels_train.csv,
    markers.csv and participants_train.csv. Anything you write into out_dir
    is kept.

    The same code runs against sample/, which has the same layout.
    """
    # Named rather than globbed over everything. The dataset is 351 GB: the
    # emotion-video recordings are 150-280 MB each, resting-state about 20.
    bdf_path_rest = sorted(data_dir.glob("PREPROCESSED/P0[0-6]*/*_day-1_task-resting-state_*.bdf"))
    bdf_path_emotion = sorted(data_dir.glob("PREPROCESSED/P0[0-6]*/P*_day-1_task-emotion-video_multimodal.bdf"))
    labels = pd.read_csv(Path(data_dir / "labels_train.csv"), na_values=["TESTSUBJECT"])
    labels = labels.dropna(subset=["final_emotion_label"])
    sfreq = 1000
    
    bdf_path_rest = bdf_path_rest[:100]
    bdf_path_emotion = bdf_path_emotion[:100]
    
    rows,indices = recursive_process(bdf_path_rest,bdf_path_emotion,labels,handlers,sfreq,load_bdf)
    if rows:
        df_emotion = xr.concat(rows,dim=xr.DataArray([bdf_path_rest[i].stem.split("_")[0] for i in indices],dims="participant_id",name="participant_id"),join="outer")
        df_panda = df_emotion.to_pandas()
    else:
        print("Aucun fichier trouvé.")
    
    df_panda.to_csv(out_dir / "features.csv")
    
    np_emotion = df_emotion.to_numpy().copy()
    flat_cells = [[flatten_dict(c)
              for c in person
              if isinstance(c, dict) and len(c) > 0] for person in np_emotion]
    
    feat = len(flat_cells[0][0])
    x_emotion = np.full(np_emotion.shape + (feat,), np.nan)
    for i,p in enumerate(np_emotion):
        for j,v in enumerate(p):
            dico = np_emotion[i,j]
            if isinstance(dico, dict) and len(dico) > 0:
                x_emotion[i,j] = flatten_dict(dico)

    X = x_emotion.reshape(x_emotion.shape[0], -1)
    
    X = StandardScaler().fit_transform(X)
    X_dist = pairwise_distances(X,metric="nan_euclidean")
    participants = df_emotion["participant_id"].values

    fig,ax = plt.subplots()
    im = plt.imshow(X_dist)
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("distance", rotation=-90, va="bottom")

    ax.set_xticks(range(X_dist.shape[1]), labels=participants, rotation=-30, rotation_mode="default")
    ax.set_yticks(range(X_dist.shape[0]), labels=participants)

    # for i in range(len(participants)):
    #     for j in range(len(participants)):
    #         text = ax.text(j, i, round(X_dist[i, j],2), ha="center", va="center", color="w")
            
    fig.tight_layout()
    plt.plot()
    plt.savefig(Path(out_dir / "distance_matrix.png"))
    plt.close(fig)
    
    X_clust = (X_dist + X_dist.transpose())//2
    Z = linkage(squareform(X_clust), method="average", metric="cityblock")
    labels = fcluster(Z, t=384//2, criterion="maxclust")

    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, ax=ax)
    fig.savefig(out_dir / "dendrogram.png")
    plt.close(fig)

    np.save(out_dir / "linkage.npy", Z)
    pd.DataFrame({"index": np.arange(len(labels)), "cluster": labels}).to_csv(out_dir / "labels.csv", index=False)
 
