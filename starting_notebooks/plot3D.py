import sys
from pathlib import Path
import pandas as pd
import numpy as np
import mne
import xarray as xr
from itertools import chain
from starting_notebooks.data_show import extract_data_rest, extract_data_video, select_segment, to_reference

cwd = Path.cwd().resolve()

if (cwd / "starting_notebooks" / "bdf_loader.py").is_file():
    ROOT = cwd / "habs-hackathon-template" 
elif cwd.name == "starting_notebooks" and (cwd / "bdf_loader.py").is_file():
    ROOT = cwd.parent
else:
    raise RuntimeError("Start the kernel in the repository root or starting_notebooks/.")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from starting_notebooks.bdf_loader import load_bdf

def create_set_reference(bdf_path,labels,all_markers):
    ids = [f.stem.split("_")[0] for f in bdf_path]
    rows = []

    for i,bdf in enumerate(bdf_path) :
        raw, data_df, channels = load_bdf(bdf)
        sfreq = float(raw.info["sfreq"])
        eeg_channels = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()#a python list of channels

        markers_videos = labels.loc[labels["participant_id"]==ids[i], "start_marker"]#for videos, what about resting state ?
        all_start_markers = all_markers["Start Marker"].values
        
        annotations = raw.annotations
        events, event_id = mne.events_from_annotations(raw)
        events = pd.DataFrame(
            {
                "onset_s": annotations.onset - raw.first_time,
                "duration_s": annotations.duration,
                "description": annotations.description,
            }
        )
        markers = events["description"].values
        markers_right = np.array([m for m in markers if int(m) in all_start_markers])
        
        sample = np.array([select_segment(data_df,sfreq,events,m,0) for m in markers_right]).transpose()
        row = extract_data_rest(data_df,channels,eeg_channels,sample[0],sample[1],markers_right)
        rows.append(row)
        print(bdf)

    if rows:
        table3d = xr.concat(rows,dim=xr.DataArray(ids,dims="participant_id",name="participant_id"),join="outer")
    else:
        print("Aucun fichier trouvé.")
    return table3d

def create_set(bdf_path,labels):
    rows = []
    ids = [f.stem.split("_")[0] for f in bdf_path]

    for i,bdf in enumerate(bdf_path) :
        raw, data_df, channels = load_bdf(bdf)
        sfreq = float(raw.info["sfreq"])
        eeg_channels = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()#a python list of channels

        #check if the participant has not watched twice the same video
        sub = labels.loc[labels["participant_id"] == ids[i]]
        markers_videos = sub.loc[~sub["video"].duplicated(keep="first"), "start_marker"]
        
        pid = ids[i]
        
        annotations = raw.annotations
        events, event_id = mne.events_from_annotations(raw)
        events = pd.DataFrame(
            {
                "onset_s": annotations.onset - raw.first_time,
                "duration_s": annotations.duration,
                "description": annotations.description,
            }
        )
        markers = events["description"].values
        markers_right = np.array([int(m) for m in markers if int(m) in markers_videos.values])
        sample = np.array([select_segment(data_df,sfreq,events,m,0) for m in markers_right]).transpose()
        
        row = extract_data_video(data_df,channels,eeg_channels,sample[0],sample[1],markers_right,labels,pid)
        rows.append(row)
        print(bdf)

    if rows:
        table3d = xr.concat(rows,dim=xr.DataArray(ids,dims="participant_id",name="participant_id"),join="outer")
    else:
        print("Aucun fichier trouvé.")
    return table3d

def process_rest(table3d,handlers):
    sub = table3d.sel(channels=list(chain.from_iterable(handlers.values()))).transpose("participant_id", "markers", "channels")
    persons = sub["participant_id"].values
    markers = sub["markers"].values

    results = np.empty((len(persons),len(markers)), dtype=dict)
    for p in range(len(persons)):
        for m in range(len(markers)):
            out = dict()
            t = sub[p, m]
            for fn, ch in handlers.items():
                sig = t.sel(channels=ch) if len(ch)> 1 else t.sel(channels=ch[0])
                if sig is not None:
                    sig = pd.DataFrame({c: s.item() for c, s in zip(ch, sig)}) if len(ch) > 1 else sig.item()
                    out.update(fn(sig))
                    print(persons[p],markers[m],ch)
            results[p,m] = out

    df_rest = pd.DataFrame(results, index=persons, columns=markers)
    df_rest.index.name = "person"
    df_rest.columns.name = "marker"
    return df_rest

def process_video(table3d,handlers,reference):
    """
    extract useful features (BPM, HRV, SCL, ...) from data
    
    Parameters
    -------------------
        table3d:xarray.DataArray --> a dataArray with dimensions participant id, videos, and channels and dtype object
        handlers:dict[fn: list[str]] --> a dictionary relationing function (fn, returning a dictionary) with its list
                                        of channels it should apply to
        reference:pandas.DataFrame --> a DataFrame with rows participant id, and columns the channels. 
                                    Correspond to marker 10002 a resting state for each participant
    
    Output
    -------------------
        pandas.DataFrame --> a DataFrame with rows participant id, columns the channels and each tile 
                            a dictionnary with keys the keys of the output of each funtion in handlers
    """
    sub = table3d.sel(channels=list(chain.from_iterable(handlers.values()))).transpose("participant_id", "videos", "channels")
    persons = sub["participant_id"].values
    videos = sub["videos"].values

    results = np.empty((len(persons),len(videos)), dtype=dict)
    for p in range(len(persons)):
        ref = reference[persons[p]]
        for m in range(len(videos)):
            out = dict()
            t = sub[p, m]
            for fn, ch in handlers.items():
                sig = t.sel(channels=ch) if len(ch)> 1 else t.sel(channels=ch[0])
                if sig is not None and not sig.isnull().all():
                    sig = pd.DataFrame({c: s.item() for c, s in zip(ch, sig)}) if len(ch) > 1 else sig.item()
                    print(f"person={persons[p]}\nvideo={videos[m]}\nchannel={ch}")
                    dico = fn(sig)
                    dico = to_reference(dico,ref)
                    out.update(dico)
            results[p,m] = out
    #ds = xr.DataArray(results, dims=("person", "videos"), coords={"person": persons, "videos": videos})

    df = pd.DataFrame(results, index=persons, columns=videos)
    df.index.name = "person"
    df.columns.name = "videos"
    return df