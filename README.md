# CSE382 City Hotel (H2) ML Project

GitHub: <PASTE REPO URL>
Submitted commit SHA: <PASTE SHA>

## Setup
```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

## Run
```
python main.py analyze
python main.py train --task regression --model random_forest
python main.py train --task classification --model xgboost
python main.py tune --task regression --model xgboost
python main.py evaluate --task classification --model all
python main.py cluster --algorithm kmeans
python main.py predict --task regression
python main.py predict --task classification
```

## Tests
```
pytest
```

See docs/TEAM.md for team roles and workflow.
