# Golf swing analysis from a single camera: camera placement and keypoint noise

Code for: *How Far Can a Single Phone Camera Be Trusted for Golf Swing Analysis?
Camera-Placement and Keypoint-Noise Error of 2-D Swing Metrics Against Motion Capture*
(R. A. Karnavat, A. R. Kulkarni).

## Run

    pip install -r requirements.txt
    python get_cmu_data.py                          # downloads the motion-capture files (needs git)
    python run_3d.py                                # writes results3d/
    python make_figs_3d.py results3d/metrics3d.json # writes figs3d/

The full run took about 25 minutes on a 2-core CPU.

## Files

- `golf3d/` : BVH reader, virtual cameras, swing events and metrics, triangulation, lifting network
- `run_3d.py` : all experiments
- `per_swing_errors.csv` : mean absolute error (degrees) per swing at 5 px noise
- `reference_metrics3d.json` : results from one complete run

## Reproducibility

2-D and triangulation errors at 5 px noise match Table 1 of the paper.
The lifting network is retrained on each run, and its values can differ from the paper by a few degrees.

## Data

The motion-capture data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.
The data files are not included here; `get_cmu_data.py` fetches them from
github.com/una-dinosauria/cmu-mocap.
