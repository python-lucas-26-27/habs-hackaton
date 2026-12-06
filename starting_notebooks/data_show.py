from typing import cast
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from mne.time_frequency import psd_array_welch
import pandas as pd
from itertools import chain
   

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


def features(segment,handlers):
    out = {}
    if segment is not None:
        for fn,ch in handlers.items() :
            out.update(fn(segment[ch])) if len(ch)>1 else out.update(fn(segment[ch[0]]))
    return out

def extract_data_rest(data_df,handlers,start_sample,stop_sample):
    # start_sample2, stop_sample2 = start_sample[stop_sample<=len(data_df)], stop_sample[stop_sample<=len(data_df)]
    # markers2 = markers[stop_sample<=len(data_df)]
    segment = data_df.iloc[start_sample:stop_sample].copy()
    
    row = features(segment,handlers)
                
    return row

def extract(ref,handlers,segment,row,i=0):
    if i==len(segment):
        return row
    else :
        out = features(segment[i],handlers)
        row[i] = to_reference(out,ref)
        return extract(ref,handlers,segment,row,i=i+1)

def extract_data_video(data_df,handlers,ref,start_sample,stop_sample,markers,labels,pid):

    segment_df = [data_df.iloc[s:e] for s, e in zip(start_sample, stop_sample)].copy()
    
    row = np.empty((len(markers)),dtype=object)
    row = extract(ref,handlers,segment_df,row,i=0)
    sub = labels.loc[labels["participant_id"] == pid]
    videos = sub.loc[sub["start_marker"].isin(markers),"video"].values
    
    return xr.DataArray(row,dims=("videos"),coords={"videos":videos})

def process_person(bdf_rest,bdf_emotion,labels,handlers,sfreq,load_bdf) :
    raw, data_df, channels = load_bdf(bdf_rest)
    
    id_p = bdf_rest.stem.split("_")[0]
    sub = labels.loc[labels["participant_id"] == id_p]
    markers_videos = sub.loc[~sub["video"].duplicated(keep="first"), "start_marker"]#for videos, what about resting state ?
    marker_rest = "10002"
    
    #reference : rest
    annotations = raw.annotations
    events= pd.DataFrame(
        {
            "onset_s": annotations.onset - raw.first_time,
            "description": annotations.description,
        }
    )
    start_rest,stop_rest = select_segment(data_df,1000,events,marker_rest)
    ref = extract_data_rest(data_df,handlers,start_rest,stop_rest)
    
    #videos
    
    raw, data_df, channels = load_bdf(bdf_emotion)
    annotations = raw.annotations
    events = pd.DataFrame(
        {
            "onset_s": annotations.onset - raw.first_time,
            "description": annotations.description,
        }
    )
    markers = events["description"].values
    markers_videos = np.array([int(m) for m in markers if (int(m) in markers_videos.values or m in markers_videos.values)])
    
    sample = np.array([select_segment(data_df,sfreq,events,m,0) for m in markers_videos]).transpose()
    if len(sample) > 0:
        row = extract_data_video(data_df,handlers,ref,sample[0],sample[1],markers_videos, labels, id_p)
        print(id_p)
        return row
    else :
        print(f"no sample selected for {id_p}")
        return None

def recursive_process(bdf_rest,bdf_emotion,labels,handlers,sfreq,load_bdf,rows=[],indices=[],i=0):
    if i==len(bdf_rest):
        return rows,indices
    else :
        row = process_person(bdf_rest[i],bdf_emotion[i],labels,handlers,sfreq,load_bdf)
        if row is not None:
            indices.append(i)
            rows.append(row)
            return recursive_process(bdf_rest,bdf_emotion,labels,handlers,sfreq,load_bdf,rows,indices,i=i+1)
        else :
            return recursive_process(bdf_rest,bdf_emotion,labels,handlers,sfreq,load_bdf,rows,indices,i=i+1)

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
    # print(
    #     f"Selected samples {start_sample}:{stop_sample} ({start_sample / sfreq:.3f}–{stop_sample / sfreq:.3f} s)"
    # )

    return start_sample, stop_sample

def to_reference(dico,ref):
    for k in dico.keys():
        if k in ref.keys() and isinstance(ref[k],float):
            dico[k] = dico[k]/ref[k]
        elif k in ref.keys() and k=="Power":
            ind = dico["Power"]["Channel"]
            dico[k] = dico[k][["Gamma","Beta","Alpha"]].div(ref[k][["Gamma","Beta","Alpha"]],fill_value=0.)
            dico[k].index = ind
    return dico
