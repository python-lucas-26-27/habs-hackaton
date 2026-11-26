import sys
from pathlib import Path
import pandas as pd
import numpy as np
import mne
import xarray as xr
from itertools import chain
from data_show import extract_data_video, select_segment

cwd = Path.cwd().resolve()

if (cwd / "starting_notebooks" / "bdf_loader.py").is_file():
    ROOT = cwd / "habs-hackathon-template" 
elif cwd.name == "starting_notebooks" and (cwd / "bdf_loader.py").is_file():
    ROOT = cwd.parent
else:
    raise RuntimeError("Start the kernel in the repository root or starting_notebooks/.")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bdf_loader import load_bdf

def create_set(bdf_path,labels):
    rows = []
    ids = [f.stem.split("_")[0] for f in bdf_path]

    for i,bdf in enumerate(bdf_path) :
        raw, data_df, channels = load_bdf(bdf)
        sfreq = float(raw.info["sfreq"])
        eeg_channels = channels.loc[channels["mne_type"] == "eeg", "bdf_label"].tolist()#a python list of channels

        markers_videos = labels.loc[labels["participant_id"]==ids[i], "start_marker"]#for videos, what about resting state ?
        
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
        print(events)
        
        sample = np.array([select_segment(data_df,sfreq,events,m,0) for m in markers if m in markers_videos]).transpose()
        row = extract_data_video(data_df,channels,eeg_channels,sample[0],sample[1],markers,labels)
        rows.append(row)
        print(bdf)

    if rows:
        table3d = xr.concat(rows,dim=xr.DataArray(ids,dims="participant_id",name="participant_id"),join="outer")
    else:
        print("Aucun fichier trouvé.")
    return table3d

def process_video(table3d,handlers,reference):
    sub = table3d.sel(channel=list(chain.from_iterable(handlers.values()))).transpose("person", "videos", "channel")
    persons = sub["person"].values
    videos = sub["videos"].values

    results = np.empty((len(persons),len(videos)), dtype=dict)
    for p in range(len(persons)):
        ref = reference.loc[persons[p]].values
        for m in range(len(videos)):
            out = dict()
            t = sub[p, m]
            for fn, ch in handlers.items():
                sig = t.sel(channel=ch) if len(ch)> 1 else t.sel(channel=ch[0])
                if sig is not None:
                    dico = fn(sig)
                    dico = {k : dico[k]/ref[k] for k in dico.keys() if k in ref.keys}
                    out.update(dico)
            results[p,m] = out
    #ds = xr.DataArray(results, dims=("person", "videos"), coords={"person": persons, "videos": videos})

    df = pd.DataFrame(results, index=persons, columns=videos)
    df.index.name = "person"
    df.columns.name = "videos"
    return df