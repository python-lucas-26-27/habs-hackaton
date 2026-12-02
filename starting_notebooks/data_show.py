from typing import cast
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from mne.time_frequency import psd_array_welch
import pandas as pd
   

def show(data_df,channels,eeg_channels,start_sample,stop_sample):
    segment_df = data_df.iloc[start_sample:stop_sample].copy()
    # Convert from the BDF header unit to microvolts for display.
    unit_to_volts = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "µV": 1e-6, "μV": 1e-6, "nV": 1e-9}
    header_unit_by_channel = channels.set_index("bdf_label")["header_unit"].to_dict()
    other_channels = channels.loc[channels["mne_type"] != "eeg", "bdf_label"].tolist()
    # Skip the detailed 3D eye-model channels in this overview.
    other_channels: list[str] = [ch for ch in other_channels
                    if not ch.lower().startswith(("eyeballcenter", "opticalaxis"))]
    plot_channels = eeg_channels[:4] + other_channels

    fig, axes = plt.subplots(
        len(plot_channels),
        1,
        sharex=True,
        figsize=(12, 1.5 * len(plot_channels)),
        squeeze=False,
    )
    for item, ch in zip(axes[:, 0], plot_channels, strict=True):
        values = segment_df[ch].to_numpy()
        unit = header_unit_by_channel[ch]
        if ch in eeg_channels:
                values = values * unit_to_volts[unit] * 1e6
                unit = "µV"
        valid = np.isfinite(values)
        ax = cast(Axes, item)
        if valid.all():
            ax.plot(segment_df["time_s"], values, linewidth=0.7)
        elif valid.any():
            ax.plot(segment_df["time_s"][valid], values[valid], ".", markersize=1)
        else:
            ax.text(0.5, 0.5, "No aligned samples available", transform=ax.transAxes)
        ax.set_ylabel(f"{ch}\n({unit})")
    cast(Axes, axes[-1, 0]).set_xlabel("Time from BDF start (s)")
    fig.tight_layout()
    plt.show()
    return


def extract_data_rest(data_df,channels,eeg_channels,start_sample,stop_sample,markers):
    # start_sample2, stop_sample2 = start_sample[stop_sample<=len(data_df)], stop_sample[stop_sample<=len(data_df)]
    # markers2 = markers[stop_sample<=len(data_df)]
    markers2 = markers
    start_sample2, stop_sample2 = start_sample, stop_sample
    segment_df = [data_df.iloc[s:e] for s, e in zip(start_sample2, stop_sample2)].copy()
    other_channels = channels.loc[channels["mne_type"] != "eeg", "bdf_label"].tolist()
    # Skip the detailed 3D eye-model channels in this overview, the gaze and pupil diameter
    other_channels: list[str] = [ch for ch in other_channels
                    if not ch.lower().startswith(("eyeballcenter", "opticalaxis","gaze_x","gaze_y","pupildiameter_le","pupildiameter_ri"))]
    #select useful eeg channels : Fp1,Fp2,F3,F4,Fz,T7,T8, P3, P4
    idx = [0,1,4,5,6,13,16,23,25]
    plot_channels = [eeg_channels[i] for i in idx] + list(other_channels)
    
    #welch transform for eeg channels
    row = np.empty((len(markers2),len(plot_channels)),dtype=object)
    for i,segment in enumerate(segment_df):
        for j,ch in enumerate(plot_channels) :
            row[i,j] = segment[ch]
                
    return xr.DataArray(row,dims=("markers","channels"),coords={"markers":markers2,"channels":plot_channels})

def extract_data_video(data_df,channels,eeg_channels,start_sample,stop_sample,markers,labels,pid):
    # start_sample2, stop_sample2 = start_sample[stop_sample<=len(data_df)], stop_sample[stop_sample<=len(data_df)]
    # markers2 = markers[stop_sample<=len(data_df)]
    markers2 = markers
    start_sample2, stop_sample2 = start_sample, stop_sample
    segment_df = [data_df.iloc[s:e] for s, e in zip(start_sample2, stop_sample2)].copy()
    other_channels = channels.loc[channels["mne_type"] != "eeg", "bdf_label"].tolist()
    # Skip the detailed 3D eye-model channels in this overview, the gaze and pupil diameter
    other_channels: list[str] = [ch for ch in other_channels
                    if not ch.lower().startswith(("resp","eyeballcenter", "opticalaxis","gaze_x","gaze_y","pupildiameter_le","pupildiameter_ri"))]
    #select useful eeg channels : Fp1,Fp2,F3,F4,Fz,T7,T8, P3, P4
    idx = [0,1,4,5,6,13,16,23,25]
    plot_channels = [eeg_channels[i] for i in idx] + list(other_channels)
    
    row = np.empty((len(markers2),len(plot_channels)),dtype=object)
    for i,segment in enumerate(segment_df):
        for j,ch in enumerate(plot_channels) :
            row[i,j] = segment[ch]
    sub = labels.loc[labels["participant_id"] == pid]
    videos = sub.loc[sub["start_marker"].isin(markers2),"video"].values
    
    return xr.DataArray(row,dims=("videos","channels"),coords={"videos":videos,"channels":plot_channels})


def select_segment(
    data_df,
    sfreq,
    events,
    marker_description,
    marker_occurrence = 0
) -> tuple[int, int, int]:
    matches = events.loc[events["description"] == str(marker_description), "onset_s"]
    if marker_occurrence < 0 or marker_occurrence >= len(matches):
        raise ValueError(
            f"Marker {marker_description!r} occurrence {marker_occurrence} not found; inspect events above."
        )
    start_s = float(matches.iloc[marker_occurrence])
    duration_s = 10
    start_sample = round(start_s * sfreq)
    n_samples = round(duration_s * sfreq)
    stop_sample = start_sample + n_samples
    if start_s < 0 or duration_s <= 0 or n_samples < 2:
        raise ValueError(
            "Segment must contain at least two samples and fit inside the recording."
        )
    print(
        f"Selected samples {start_sample}:{stop_sample} ({start_sample / sfreq:.3f}–{stop_sample / sfreq:.3f} s)"
    )

    return start_sample, stop_sample, n_samples

def to_reference(dico,ref):
    for k in dico.keys():
        if k in ref.keys() and isinstance(ref[k],float):
            dico[k] = dico[k]/ref[k]
        elif k in ref.keys() and k=="Power":
            ind = dico["Power"]["Channel"]
            dico[k] = dico[k][["Gamma","Beta","Alpha"]].div(ref[k][["Gamma","Beta","Alpha"]],fill_value=0.)
            dico[k].index = ind
    return dico