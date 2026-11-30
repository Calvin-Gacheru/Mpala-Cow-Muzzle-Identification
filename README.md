# MPALA: Muzzle Pattern Analysis & Livestock Authentication

Identify individual cattle from a close-up photo of the muzzle. The muzzle's bead-and-ridge pattern is unique and permanent, like a fingerprint, so it offers a non-invasive alternative to ear tags and branding.

*DSA4050A Deep Learning for Computer Vision, USIU-Africa · Term project by **Lesala** and **Calvin Gacheru** · Lecturer: Dr. Edward Ombui*

## Results at a glance

Measured on **39 cows never seen in training** (4,986 photos of 242 cattle, split 70/15/15 by animal with verified zero leakage):

| | |
|---|---|
| Muzzle detection (YOLO), test mAP@0.5 | **0.856** |
| Re-identification rank-1, best model | **90.4 %** (mAP 0.520) |
| Rank-1 after whole-photo JPEG compression to quality 25 | 83.7 % (−1.2 points vs. uncompressed, 128-d model) |
| One-shot accuracy (one enrolment photo per cow) | ≈ 45 % |
| Open-set rejection of unregistered cows, equal-error rate | 43 % |

The full write-up is in [`report/MPALA_Final_Report.pdf`](report/MPALA_Final_Report.pdf).

## Pipeline

```
photo → YOLO muzzle box → 300×300 crop → CLAHE + unsharp mask → ResNet50 → embedding → nearest registered cow
```

## Quick start

```bash
uv sync                                   # Python 3.11 + CPU PyTorch
cp .env.example .env                      # add ROBOFLOW_API_KEY
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=mpala --ExecutePreprocessor.timeout=-1 \
    Week1_Data_EDA_and_Split.ipynb        # then Weeks 2, 3 and 4 in order
uv run streamlit run app/streamlit_app.py # register cows and identify photos
```

## Repository

| Path | What it is |
|---|---|
| `Week1_…` – `Week4_….ipynb` | The four weekly notebooks: data and split; detection, enhancement and baselines; imbalance, augmentation and triplet loss; robustness, latency and demo |
| `src/mpala/` | Reusable package used by every notebook and the app |
| `app/streamlit_app.py` | Web app to register cows and identify uploaded muzzle photos |
| `outputs/` | All results (CSVs, JSON, figures), versioned |
| `report/` | Final report (PDF and Markdown source) |
| `docs/CODE_DOCUMENTATION.md` | Code documentation: setup, pipeline, module reference, checkpoint contract |
| `docs/TEAM_CONTRIBUTIONS.md` | Division of work between the team members |

Images and model checkpoints (about 5 GB) are kept outside the repository in `~/mpala_data/`; see the code documentation.
